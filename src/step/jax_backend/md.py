"""Fixed-cell JAX-MD dynamics with the STEP v3 magnetic potential."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import ase.io
import jax
import jax.numpy as jnp
import numpy as np
from ase import Atoms, units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.extxyz import output_column_format
from ase.neighborlist import neighbor_list
from jax_md import partition, simulate, space
from scipy.spatial import cKDTree

from ..training import load_model_and_config
from .model import JAXModel, device_for
from .sib import SpinSIB, _rotate


def type_indices(reference, elements, symbols):
    """Map chemical symbols to the checkpoint's element order."""
    if len(set(elements)) != reference.num_types or len(elements) != reference.num_types:
        raise ValueError("Checkpoint element order is inconsistent with num_types")
    symbols = tuple(symbols)
    unknown = set(symbols) - set(elements)
    if unknown:
        raise ValueError(f"Undeclared elements: {sorted(unknown)}")
    return np.array([elements.index(s) for s in symbols], dtype=np.int32)


def make_energy_fn(model, params, numbers, moments, displacement_fn):
    """Build a scalar JAX-MD energy function for one minimum-image system.

    Pass a JAX-MD NeighborList as the 'neighbor' keyword. Without one all
    distinct pairs are used. The caller manages allocation, updates and
    overflow. Pass magmoms or weights at call time to differentiate them.
    With moments=None, supply the moments on each call as energy(R, M).
    """
    numbers = np.asarray(numbers)
    if numbers.ndim != 1 or not len(numbers) or numbers.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty array of STEP integer type indices")
    if np.any((numbers < 0) | (numbers >= len(model.references))):
        raise ValueError("Invalid STEP type indices")
    n = len(numbers)
    numbers = jnp.asarray(numbers)
    if moments is not None:
        moments = jnp.asarray(moments)
        if moments.shape != (n, 3):
            raise ValueError("Expected moment vectors of shape (N, 3)")

    def energy(position, magmoms=moments, *, neighbor=None, weights=params, **kwargs):
        if magmoms is None or position.shape != (n, 3) or magmoms.shape != (n, 3):
            raise ValueError("Position and moment arrays must have shape (N, 3)")
        if neighbor is None or neighbor.format == partition.Dense:
            # All-pairs and dense neighbor lists have one row per receiver.
            dst = jnp.arange(n)[:, None]
            if neighbor is None:
                cols = jnp.arange(n - 1)
                src = cols + (cols >= dst)
            else:
                src = neighbor.idx
            edges = jnp.stack((jnp.broadcast_to(dst, src.shape).ravel(), src.ravel()))
        elif neighbor.format == partition.OrderedSparse:
            edges = jnp.concatenate((neighbor.idx, neighbor.idx[::-1]), axis=1)
        elif neighbor.format == partition.Sparse:
            edges = neighbor.idx
        else:
            raise ValueError(f"Unknown JAX-MD neighbor format {neighbor.format}")
        valid = ((edges >= 0) & (edges < n)).all(axis=0) & (edges[0] != edges[1])
        # Spread masked slots over nodes, including Dense row padding.
        padding = jnp.arange(edges.shape[1], dtype=edges.dtype) % n
        edges = jnp.where(valid, edges, padding)
        dst, src = edges
        vectors = jax.vmap(lambda a, b: displacement_fn(a, b, **kwargs))(
            position[src], position[dst]
        )
        graph = dict(numbers=numbers, magmoms=magmoms, edge_index=edges, edge_mask=valid)
        if model.cueq_edge_tp == "fc" and (neighbor is None or neighbor.format == partition.Dense):
            graph["fc_rows"] = jnp.arange(edges.shape[1], dtype=jnp.int32).reshape(n, -1)
        total = model.atomic_from_vectors(weights, graph, vectors).sum()
        if neighbor is not None:
            # Do not silently integrate forces from a truncated neighbor list.
            total *= jnp.where(neighbor.error.code == 0, 1.0, jnp.nan)
        return total

    return energy


def _image_neighbors(atoms, radius):
    """Return all directed pairs and their lattice shifts, including the skin."""
    box = atoms.cell.diagonal()
    if not (atoms.pbc.all() and atoms.cell.orthorhombic and np.all(box > 2 * radius)):
        # A minimum-image search would discard valid images in small cells.
        return neighbor_list("ijS", atoms, radius, self_interaction=False)

    # Each pair has at most one image. Search in the wrapped cell, but
    # reconstruct the shifts from the unwrapped coordinates used by Verlet.
    position = atoms.positions
    wrapped = np.remainder(position, box)
    wrapped[wrapped == box] = 0  # Rounding just below zero can give exactly L.
    tree = cKDTree(wrapped, boxsize=box)
    # Include candidates within a few ulps of the boundary, then apply ASE's
    # strict distance test in the original coordinates.
    tol = 8 * np.finfo(float).eps * max(box.max(), np.abs(position).max())
    i, j = tree.query_pairs(radius + tol, output_type="ndarray").T
    delta = position[j] - position[i]
    images = -np.rint(delta / box).astype(int)
    keep = np.linalg.norm(delta + images * box, axis=1) < radius
    i, j, images = i[keep], j[keep], images[keep]
    dst, src = np.concatenate((i, j)), np.concatenate((j, i))
    order = np.argsort(dst, kind="stable")
    return dst[order], src[order], np.concatenate((images, -images))[order]


def _neighbors(atoms, position, radius, device, model, capacity=0):
    atoms.positions[:] = np.asarray(position)
    dst, src, images = _image_neighbors(atoms, radius)
    n = len(dst)
    # Keep a reusable shape across rebuilds. Grow before padding if more
    # neighbors enter the skin, never truncate a real edge.
    if n > capacity or not capacity:
        capacity = n + max(1, n // 8)
    edge_index = np.pad(np.stack([dst, src]), ((0, 0), (0, capacity - n)))
    # Avoid concentrating the masked scatter updates on a single atom.
    edge_index[:, n:] = np.arange(capacity - n) % len(atoms)
    graph = dict(
        edge_index=edge_index,
        shifts=np.pad(images @ atoms.cell.array, ((0, capacity - n), (0, 0))),
        edge_mask=np.arange(capacity) < n,
    )
    # Keep a None entry on fallback so a rebuild replaces any previous layout.
    graph.update(model.edge_layout((dst, src), images, len(atoms), capacity))
    return jax.device_put(graph, device)


@jax.jit
def _rebuild(position, reference, skin):
    return jnp.any(jnp.sum((position - reference) ** 2, axis=1) >= (0.5 * skin) ** 2)


@partial(jax.jit, static_argnums=(1, 2))
def _spin_noise(key, n, width):
    """Draw independent noise for the two spin half-steps."""
    key, sample = jax.random.split(key)
    first, second = jax.random.normal(sample, (2, n, width), dtype=jnp.float64)
    return key, first, second


def _integrator(model, dt_fs, kT, friction, spin_rate, spin_bath):
    _, shift = space.free()
    dt = dt_fs * units.fs

    @jax.jit
    def predict(params, graph, position, moments):
        return model.predict(params, dict(graph, pos=position, magmoms=moments))

    @jax.jit
    def magnetic_field(params, graph, position, moments):
        return predict(params, graph, position, moments)["magnetic_forces"]

    @jax.jit
    def spin_half(params, graph, position, moments, field, noise=None):
        def field_fn(m):
            return magnetic_field(params, graph, position, m)

        if spin_bath is not None:
            return spin_bath.half_step(
                moments,
                field,
                field_fn,
                dt_fs,
                noise,
                magnetic_mask=model.magnetic_mask(graph["numbers"]),
                fixed_lengths=graph.get("spin_lengths"),
            )
        scale = 0.5 * spin_rate * dt_fs
        mid = _rotate(moments, field, 0.5 * scale)
        return _rotate(moments, field_fn(mid), scale)

    @jax.jit
    def drift(state):
        # jax_md.simulate.velocity_verlet casts dt to float32. Compose the
        # same JAX-MD primitives here so dt and both kicks stay in float64.
        state = simulate.momentum_step(state, dt / 2)
        if friction is None:
            return simulate.position_step(state, shift, dt)
        state = simulate.position_step(state, shift, dt / 2)
        state = simulate.stochastic_step(state, dt, kT, friction / units.fs)
        return simulate.position_step(state, shift, dt / 2)

    @jax.jit
    def finish(state, force):
        return simulate.momentum_step(state.set(force=force), dt / 2)

    return predict, magnetic_field, spin_half, drift, finish


def _frame(atoms, state, moments, pred, step, dt_fs, moment_key, force_key, spin_bath):
    position, momentum, mag, result = jax.device_get(
        (state.position, state.momentum, moments, pred)
    )
    frame = Atoms(
        numbers=atoms.numbers,
        positions=position,
        cell=atoms.cell,
        pbc=atoms.pbc,
        masses=atoms.get_masses(),
        momenta=momentum,
    )
    energy = float(result["energy"][0])
    frame.calc = SinglePointCalculator(frame, energy=energy, forces=result["forces"])
    frame.set_array(moment_key, np.array(mag))
    frame.set_array(force_key, np.array(result["magnetic_forces"]))
    ke = frame.get_kinetic_energy()
    frame.info.update(
        step=step,
        time_fs=step * dt_fs,
        kinetic_energy=ke,
        total_energy=energy + ke,
        temperature_K=frame.get_temperature(),
        virial=result["virial"][0],
    )
    if spin_bath is not None:
        frame.info["spin_bath_temperature_K"] = spin_bath.temperature_K
    if not np.isfinite(ke + energy) or not all(
        np.isfinite(x).all() for x in (position, mag, *result.values())
    ):
        raise FloatingPointError(f"Non-finite MD state at step {step}")
    return frame


def run_md(
    reference,
    config,
    atoms,
    *,
    steps,
    dt_fs=1.0,
    every=1,
    ensemble="nve",
    temperature_K=None,
    friction=0.01,
    seed=0,
    skin=0.5,
    spin_rate=0.0,
    spin_bath: SpinSIB | None = None,
    spin_seed=None,
    freeze_lattice=False,
    device="auto",
    moment_key=None,
    tp_backend="native",
):
    """Yield ASE frames at step zero, each output interval, and the final step.

    Time is in fs, energy in eV, lengths in Å, masses in u and moments in μB.
    Input momenta use ASE units and take precedence over thermal initialization.
    The friction is in inverse fs. A nonzero spin_rate (μB/eV/fs) enables a
    midpoint precession half-step before and after each atomic step. Supply
    a SpinSIB bath instead for FIX-SIB dynamics. The lattice and spin baths
    have independent random streams. freeze_lattice holds R and P fixed.
    """
    if not len(atoms) or atoms.constraints:
        raise ValueError("MD requires a nonempty, unconstrained structure")
    if steps < 0 or every < 1 or dt_fs <= 0 or skin < 0:
        raise ValueError("Require steps >= 0, every >= 1, dt_fs > 0 and skin >= 0")
    if ensemble not in ("nve", "nvt"):
        raise ValueError("ensemble must be nve or nvt")
    if ensemble == "nvt" and (temperature_K is None or friction <= 0):
        raise ValueError("NVT requires a temperature and positive friction")
    if temperature_K is not None and temperature_K < 0:
        raise ValueError("temperature_K must be nonnegative")
    if spin_bath is not None and spin_rate:
        raise ValueError("Choose either spin_rate or spin_bath")
    if spin_seed is not None and spin_bath is None:
        raise ValueError("spin_seed requires a spin bath")
    if freeze_lattice:
        if ensemble != "nve" or temperature_K:
            raise ValueError("A frozen lattice cannot use a lattice thermostat or temperature")
        if spin_bath is None and not spin_rate:
            raise ValueError("A frozen lattice requires spin dynamics")
    if not np.isfinite([dt_fs, skin, spin_rate, friction, temperature_K or 0]).all():
        raise ValueError("MD options must be finite")
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError("Positions and cell must be finite")
    if atoms.pbc.any() and np.linalg.matrix_rank(atoms.cell.array[atoms.pbc]) != atoms.pbc.sum():
        raise ValueError("Periodic directions require independent cell vectors")
    if not (np.isfinite(atoms.get_masses()) & (atoms.get_masses() > 0)).all():
        raise ValueError("Atomic masses must be finite and positive")
    if not np.isfinite(atoms.get_momenta()).all():
        raise ValueError("Initial momenta must be finite")

    numbers = type_indices(reference, config["elements"], atoms.get_chemical_symbols())
    moment_key = moment_key or config["data"]["magnetic_moment_key"]
    force_key = config["data"].get("magnetic_force_key") or "magnetic_force"
    if moment_key == force_key or {moment_key, force_key} & {
        "positions",
        "numbers",
        "symbols",
        "momenta",
        "masses",
        "forces",
    }:
        raise ValueError("Moment and magnetic-force keys must be distinct from other XYZ fields")
    initial = atoms.arrays.get(moment_key)
    if initial is None and not reference.embedding.magnetic_type_indices.numel():
        initial = np.zeros_like(atoms.positions)
    if initial is None or initial.shape != (len(atoms), 3) or not np.isfinite(initial).all():
        raise ValueError(f"Expected finite {moment_key} vectors with shape (N, 3)")
    if spin_bath is not None:
        magnetic = np.isin(numbers, reference.embedding.magnetic_type_indices.tolist())
        if not np.any(initial[magnetic]):
            raise ValueError("A spin bath needs at least one nonzero magnetic moment")

    device = device_for(device)
    model, params = JAXModel.from_torch(reference, device, double=True, tp_backend=tp_backend)
    atoms = atoms.copy()
    kT = (temperature_K or 0) * units.kB
    predict, magnetic_field, spin_half, drift, finish = _integrator(
        model, dt_fs, kT, friction if ensemble == "nvt" else None, spin_rate, spin_bath
    )
    position, mag, masses, momentum = jax.device_put(
        (
            atoms.positions.copy(),
            np.asarray(initial, dtype=np.float64),
            atoms.get_masses()[:, None],
            atoms.get_momenta(),
        ),
        device,
    )
    graph = jax.device_put(
        dict(
            numbers=numbers,
            batch=np.zeros(len(atoms), dtype=np.int32),
            energy=np.zeros(1),
        ),
        device,
    )
    radius = model.cutoff + skin
    origin = position
    if spin_bath is not None and spin_bath.gamma_L is None:
        graph["spin_lengths"] = jnp.linalg.norm(mag, axis=1)
    graph.update(_neighbors(atoms, position, radius, device, model))
    pred = predict(params, graph, position, mag)
    key, thermal_key = jax.random.split(jax.device_put(jax.random.PRNGKey(seed), device))
    spin_key = None
    if spin_bath is not None and spin_bath.temperature_K:
        # Reserve a separate stream even when the two seeds are equal.
        base = jax.random.PRNGKey(seed if spin_seed is None else spin_seed)
        spin_key = jax.random.fold_in(jax.device_put(base, device), 2)
    args = (position, momentum, pred["forces"], masses)
    state = simulate.NVEState(*args) if ensemble == "nve" else simulate.NVTLangevinState(*args, key)
    if not atoms.has("momenta") and kT:
        state = simulate.initialize_momenta(state, thermal_key, kT)

    yield _frame(atoms, state, mag, pred, 0, dt_fs, moment_key, force_key, spin_bath)
    for step in range(1, steps + 1):
        first = second = None
        if spin_key is not None:
            spin_key, first, second = _spin_noise(spin_key, len(atoms), spin_bath.noise_width)
        if spin_rate or spin_bath is not None:
            mag = spin_half(params, graph, state.position, mag, pred["magnetic_forces"], first)
        if not freeze_lattice:
            # FIX-SIB kicks with the old endpoint force. The legacy precession
            # scheme uses the spins after the first half-step for both kicks.
            if spin_rate:
                state = state.set(force=predict(params, graph, state.position, mag)["forces"])
            state = drift(state)
            if bool(_rebuild(state.position, origin, skin)):
                origin = state.position
                capacity = graph["edge_index"].shape[1]
                graph.update(_neighbors(atoms, origin, radius, device, model, capacity))
        if spin_bath is not None:
            field = magnetic_field(params, graph, state.position, mag)
            mag = spin_half(params, graph, state.position, mag, field, second)
        pred = predict(params, graph, state.position, mag)
        if not freeze_lattice:
            state = finish(state, pred["forces"])
        if spin_rate:
            mag = spin_half(params, graph, state.position, mag, pred["magnetic_forces"])
            pred = predict(params, graph, state.position, mag)
            state = state.set(force=pred["forces"])
        if step % every == 0 or step == steps:
            yield _frame(atoms, state, mag, pred, step, dt_fs, moment_key, force_key, spin_bath)


def _write_frame(handle, frame):
    # ASE's default XYZ writer rounds all vector components to eight decimals.
    # Keep its header and column conventions but round-trip binary64 values.
    arrays = {"symbols": np.array(frame.get_chemical_symbols())}
    arrays.update((k, v) for k, v in frame.arrays.items() if k != "numbers")
    arrays["forces"] = frame.get_forces()
    frame.info["energy"] = frame.get_potential_energy()
    header, _, _, _ = output_column_format(frame, list(arrays), arrays)
    print(len(frame), header, sep="\n", file=handle)
    values = np.column_stack([v for k, v in arrays.items() if k != "symbols"])
    for symbol, row in zip(arrays["symbols"], values):
        print(symbol, *(format(x, ".17g") for x in row), file=handle)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="step-potential md", description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="STEP v3 checkpoint")
    parser.add_argument(
        "--input", type=Path, required=True, help="ASE structure with moment vectors"
    )
    parser.add_argument("--output", type=Path, required=True, help="new extended XYZ trajectory")
    parser.add_argument("--index", type=int, default=0, help="initial frame (default 0)")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--dt-fs", type=float, default=1.0)
    parser.add_argument("--every", type=int, default=1, help="save every N steps")
    parser.add_argument("--ensemble", choices=("nve", "nvt"), default="nve")
    parser.add_argument(
        "--temperature-K",
        type=float,
        help="initial lattice temperature and lattice NVT target in K",
    )
    parser.add_argument(
        "--friction", type=float, default=0.01, help="NVT Langevin friction in 1/fs"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skin", type=float, default=0.5, help="neighbor skin in Angstrom")
    spin = parser.add_mutually_exclusive_group()
    spin.add_argument("--spin-rate", type=float, default=0, help="precession rate in muB/(eV fs)")
    spin.add_argument(
        "--spin-langevin",
        dest="spin_bath",
        type=float,
        nargs=2,
        metavar=("T_K", "ALPHA_T"),
        help="fixed-length SIB spin bath with transverse damping",
    )
    spin.add_argument(
        "--spin-glangevin",
        dest="spin_bath",
        type=float,
        nargs=3,
        metavar=("T_K", "ALPHA_T", "GAMMA_L"),
        help="variable-length SIB spin bath, GAMMA_L in muB^2/(eV ps)",
    )
    parser.add_argument("--spin-seed", type=int, help="spin noise seed (default uses --seed)")
    parser.add_argument("--freeze-lattice", action="store_true", help="evolve only the spins")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--tp-backend",
        choices=("native", "cueq"),
        default="native",
        help="JAX tensor product implementation",
    )
    parser.add_argument("--moment-key", help="override moment field name")
    args = vars(parser.parse_args(argv))
    if args["spin_bath"] is not None:
        try:
            args["spin_bath"] = SpinSIB(*args["spin_bath"])
        except ValueError as exc:
            parser.error(str(exc))
    output = args.pop("output")
    if output.exists() or output.suffix.lower() not in (".xyz", ".extxyz"):
        parser.error("Choose a new .extxyz or .xyz output path")
    model, config = load_model_and_config(args.pop("model"))
    atoms = ase.io.read(args.pop("input"), index=args.pop("index"))
    frames = run_md(model, config, atoms, **args)
    try:
        first = next(frames)
    except ValueError as exc:
        parser.error(str(exc))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        _write_frame(handle, first)
        last = first
        for last in frames:
            _write_frame(handle, last)
    print(f"Step {last.info['step']} | E_total={last.info['total_energy']:.16g} eV | {output}")
