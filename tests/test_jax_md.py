"""Cross-check JAX-MD with ASE integration and independently rebuilt STEP graphs."""

from pathlib import Path

import ase.io
import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.md.verlet import VelocityVerlet
from ase.neighborlist import neighbor_list

from step.cli import main
from step.config import load_config
from step.model_for_hub import STEPModel
from step.training import predictions_with_derivatives, save_checkpoint

pytest.importorskip("jax_md")

from step.jax_backend import md  # noqa: E402
from step.jax_backend.md import run_md  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic"


@pytest.fixture
def system(request):
    torch.manual_seed(234)
    model = STEPModel(
        2,
        [0],
        edge_tp=getattr(request, "param", "fc"),
        cutoff=2.8,
        num_layers=2,
        num_features=3,
        lmax_position=2,
        radial_hidden_dims=[4],
        readout_hidden_dims=[4],
        energy_scale=2.3,
        avg_num_neighbors=3.0,
        magnetic_moment_reference=1.2,
    ).double()
    atoms = Atoms(
        "FeOFe",
        positions=[[0.2, 0.6, 0.8], [1.32, 0.1, 0.54], [1.2, 2.2, 1.17]],
        cell=[[2.7, 0.1, 0.2], [0.2, 3.2, 0.1], [0.03, -0.5, 3.5]],
        pbc=True,
        momenta=[[0.2, -0.3, 0.1], [0.1, 0.3, 0.5], [-0.3, 0.0, -0.6]],
    )
    atoms.set_array("magnetic_moment", np.array([[0.7, 1.3, -0.4], [0, 0, 0], [1.1, -0.3, 0.8]]))
    config = load_config(str(EXAMPLE / "config.yaml"))
    config.update(elements=["Fe", "O"], magnetic_elements=["Fe"])
    return model, config, atoms


def _reference(model, atoms):
    i, j, s = neighbor_list("ijS", atoms, model.cutoff)
    graph = dict(
        numbers=torch.tensor([int(a.symbol == "O") for a in atoms]),
        pos=torch.tensor(atoms.positions),
        magmoms=torch.tensor(atoms.arrays["magnetic_moment"]),
        edge_index=torch.tensor(np.stack([i, j])),
        shifts=torch.tensor(s @ atoms.cell.array),
        batch=torch.zeros(len(atoms), dtype=torch.long),
        energy=torch.zeros(1, dtype=torch.float64),
    )
    return {
        k: v.detach().numpy() for k, v in predictions_with_derivatives(model, graph, False).items()
    }


@pytest.mark.parametrize("radius", [2.0, 2.5, 5.2])
def test_image_neighbors_match_ase(radius):
    # Include coincident images, an atom just below 0, unwrapped positions,
    # and pairs one floating-point step either side of the search boundary.
    positions = np.array(
        [
            [0, 0, 0],
            [-1e-18, 0, 0],
            [np.nextafter(2.0, 0.0), 0, 0],
            [2, 0, 0],
            [np.nextafter(2.0, 3.0), 0, 0],
            [10, 21, 0],
        ]
    )
    atoms = Atoms("Fe6", positions=positions, cell=[5, 6, 7], pbc=True)

    def sorted_edges(graph):
        edges = np.column_stack(graph)
        return edges[np.lexsort(edges.T[::-1])]

    actual = md._image_neighbors(atoms, radius)
    expected = neighbor_list("ijS", atoms, radius, self_interaction=False)
    np.testing.assert_array_equal(sorted_edges(actual), sorted_edges(expected))


@pytest.mark.parametrize(
    "system,geometry,tp_backend",
    [
        ("fc", "triclinic", "native"),
        ("fc", "open", "native"),
        ("fc", "open", "cueq"),
        ("uvu", "open", "cueq"),
        ("fc", "orthorhombic", "cueq"),
        ("uvu", "orthorhombic", "cueq"),
    ],
    indirect=["system"],
)
def test_velocity_verlet_matches_ase_and_torch(system, geometry, tp_backend):
    if tp_backend == "cueq":
        pytest.importorskip("cuequivariance_jax")
    model, config, atoms = system
    if geometry == "orthorhombic":
        atoms.set_cell([12.0, 10.0, 11.0])
        atoms.positions[1] += atoms.cell[0]
    elif geometry == "open":
        # Initially no interactions. Atoms enter the cutoff during the run.
        atoms.pbc = False
        atoms.positions[:] = [[0, 0, 0], [3.01, 0, 0], [0, 5.2, 0]]
        atoms.set_velocities([[0.3, 0, 0], [-0.3, 0, 0], [0, 0, 0]])

    class Reference(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.pred = _reference(model, atoms)
            self.results = dict(energy=self.pred["energy"][0], forces=self.pred["forces"])

    atoms.calc = Reference()
    dt_fs = 0.723456789
    dynamics = VelocityVerlet(atoms, timestep=dt_fs * units.fs)
    errors = {}
    seen_force = False
    frames = run_md(model, config, atoms, steps=20, dt_fs=dt_fs, skin=0.07, tp_backend=tp_backend)
    for step, frame in enumerate(frames):
        if step:
            dynamics.step()
        forces = atoms.get_forces()
        seen_force |= bool(np.max(np.abs(forces)) > 1e-10)
        values = {
            "position": (frame.positions, atoms.positions),
            "momentum": (frame.get_momenta(), atoms.get_momenta()),
            "energy": (frame.get_potential_energy(), atoms.get_potential_energy()),
            "forces": (frame.get_forces(), forces),
            "magnetic_forces": (frame.arrays["magnetic_force"], atoms.calc.pred["magnetic_forces"]),
            "virial": (frame.info["virial"], atoms.calc.pred["virial"][0]),
        }
        for name, (actual, expected) in values.items():
            np.testing.assert_allclose(actual, expected, rtol=5e-15, atol=5e-15, err_msg=name)
            errors[name] = max(errors.get(name, 0), float(np.max(np.abs(actual - expected))))
    assert seen_force and step == 20
    print("trajectory max abs", errors)


def test_langevin_spin_and_round_trip(tmp_path, system, monkeypatch):
    model, config, atoms = system
    model_path = tmp_path / "model.pth"
    save_checkpoint(model_path, model, config, 1, 0.0)
    source = tmp_path / "start.extxyz"
    ase.io.write(source, atoms)
    output = tmp_path / "out.extxyz"
    args = [
        "md",
        "--model",
        str(model_path),
        "--input",
        str(source),
        "--output",
        str(output),
        "--steps",
        "5",
        "--every",
        "3",
        "--dt-fs",
        "0.5",
        "--ensemble",
        "nvt",
        "--temperature-K",
        "300",
        "--spin-rate",
        "1.5",
        "--seed",
        "27",
    ]

    def values(frame):
        return {
            **{
                key: frame.get_array(key)
                for key in ("positions", "momenta", "magnetic_moment", "magnetic_force")
            },
            "forces": frame.get_forces(),
            "virial": frame.info["virial"].copy(),
            "energy": frame.get_potential_energy(),
        }

    before_write = []
    write_frame = md._write_frame

    def record(handle, frame):
        before_write.append(values(frame))
        write_frame(handle, frame)

    monkeypatch.setattr(md, "_write_frame", record)
    main(args)
    saved = ase.io.read(output, index=":")
    assert [a.info["step"] for a in saved] == [0, 3, 5]
    expected = list(
        run_md(
            model,
            config,
            atoms,
            steps=5,
            every=3,
            dt_fs=0.5,
            ensemble="nvt",
            temperature_K=300,
            spin_rate=1.5,
            seed=27,
        )
    )
    for frame, original, ref in zip(saved, before_write, expected, strict=True):
        # Serialization must be lossless. Independent GPU reductions may round differently.
        replay = values(ref)
        for key, actual in values(frame).items():
            np.testing.assert_array_equal(actual, original[key], err_msg=key)
            np.testing.assert_allclose(actual, replay[key], rtol=5e-15, atol=5e-15, err_msg=key)
    start, end = [a.arrays["magnetic_moment"] for a in (saved[0], saved[-1])]
    assert np.abs(end - start).max() > 1e-8
    np.testing.assert_array_equal(start[1], end[1])
    np.testing.assert_allclose(
        np.linalg.norm(end, axis=1), np.linalg.norm(start, axis=1), rtol=5e-15, atol=5e-15
    )
    final = _reference(model, saved[-1])
    np.testing.assert_allclose(saved[-1].get_forces(), final["forces"], rtol=5e-15, atol=5e-15)
    with pytest.raises(SystemExit):
        main(args)


def test_md_rejects_invalid_input(system):
    model, config, atoms = system
    with pytest.raises(ValueError, match="temperature"):
        next(run_md(model, config, atoms, steps=1, ensemble="nvt"))
    with pytest.raises(ValueError, match="dt_fs"):
        next(run_md(model, config, atoms, steps=1, dt_fs=0))
    atoms.set_array("magnetic_moment", None)
    with pytest.raises(ValueError, match="magnetic_moment"):
        next(run_md(model, config, atoms, steps=1))


@pytest.mark.parametrize(
    "system,tp_backend", [("fc", "native"), ("uvu", "cueq"), ("fc", "cueq")], indirect=["system"]
)
def test_jax_smd_checkpoint(system, tmp_path, tp_backend):
    import jax
    from jax_md import partition, space

    from step.jax_smd import load_potential

    if tp_backend == "cueq":
        pytest.importorskip("cuequivariance_jax")
    model, config, atoms = system
    path = tmp_path / "model.pth"
    # Promote a real float32 checkpoint, including its rounded Wigner buffers.
    if tp_backend == "cueq":
        model.float()
    save_checkpoint(path, model, config, 1, 0.0)
    model.double()
    atoms.cell = np.eye(3) * 10
    atoms.positions[0, 0] += 10.0
    displacement, _ = space.periodic(10.0)
    potential = load_potential(
        path, atoms.get_chemical_symbols(), displacement, tp_backend=tp_backend
    )
    for use_list in (False, True):
        moments = atoms.arrays["magnetic_moment"]
        neighbors = None
        if use_list:
            atoms.positions[1, 1] += 0.17
            moments[0] = [1.2, -0.5, 0.3]
            lists = partition.neighbor_list(displacement, 10.0, model.cutoff, 0.3)
            neighbors = lists.allocate(jax.device_put(atoms.positions))
        value, forces, magnetic = potential(atoms.positions, moments, neighbor=neighbors)
        expected = _reference(model, atoms)
        assert value.shape == () and value.dtype == np.float64
        np.testing.assert_allclose(value, expected["energy"][0], rtol=5e-15, atol=5e-15)
        np.testing.assert_allclose(forces, expected["forces"], rtol=5e-15, atol=5e-15)
        np.testing.assert_allclose(magnetic, expected["magnetic_forces"], rtol=5e-15, atol=5e-15)
        # Under time reversal E and F are even, while the magnetic force is odd.
        reversed_state = potential(atoms.positions, -moments, neighbor=neighbors)
        for result, target in zip(reversed_state, (value, forces, -magnetic)):
            np.testing.assert_allclose(result, target, rtol=5e-15, atol=5e-15)


@pytest.mark.parametrize("layout", ["Dense", "Sparse", "OrderedSparse", None])
def test_native_energy_and_neighbor_lists(system, layout):
    import jax
    import jax.numpy as jnp
    from jax_md import partition, space

    from step.jax_backend import JAXModel
    from step.jax_backend.md import make_energy_fn

    ref, _, atoms = system
    atoms.cell = np.eye(3) * 10
    atoms.positions[0, 0] += 10.0
    expected = _reference(ref, atoms)
    model, p = JAXModel.from_torch(ref)
    displacement, _ = space.periodic(10.0)
    position = jnp.asarray(atoms.positions)
    moments = jnp.asarray(atoms.arrays["magnetic_moment"])
    energy_fn = make_energy_fn(model, p, [0, 1, 0], moments, displacement)
    neighbor = None
    if layout:
        lists = partition.neighbor_list(
            displacement,
            10.0,
            model.cutoff,
            0.3,
            format=getattr(partition, layout),
            disable_cell_list=True,
        )
        neighbor = lists.allocate(position, extra_capacity=1)
        assert not neighbor.did_buffer_overflow

    def energy(r, m, nl):
        return energy_fn(r, magmoms=m, neighbor=nl)

    value, (dr, dm) = jax.jit(jax.value_and_grad(energy, (0, 1)))(position, moments, neighbor)
    for result, key in [(value, "energy"), (-dr, "forces"), (-dm, "magnetic_forces")]:
        np.testing.assert_allclose(result, expected[key], rtol=5e-15, atol=5e-15)


def test_langevin_matches_jax_md(system):
    import jax
    import jax.numpy as jnp
    from jax_md import simulate, space

    from step.jax_backend import JAXModel
    from step.jax_backend.md import make_energy_fn

    ref, config, atoms = system
    atoms.pbc = False
    model, p = JAXModel.from_torch(ref)
    displacement, shift = space.free()
    energy = make_energy_fn(model, p, [0, 1, 0], atoms.arrays["magnetic_moment"], displacement)
    init, apply = simulate.nvt_langevin(
        energy, shift, 0.81 * units.fs, 260 * units.kB, gamma=0.1 / units.fs
    )
    state = init(
        jax.random.PRNGKey(131),
        jnp.asarray(atoms.positions),
        mass=jnp.asarray(atoms.get_masses()),
        momenta=jnp.asarray(atoms.get_momenta()),
    )
    for step, frame in enumerate(
        run_md(
            ref,
            config,
            atoms,
            steps=6,
            dt_fs=0.81,
            ensemble="nvt",
            temperature_K=260,
            friction=0.1,
            seed=131,
        )
    ):
        if step:
            state = apply(state)
        np.testing.assert_allclose(frame.positions, state.position, rtol=5e-15, atol=5e-15)
        np.testing.assert_allclose(frame.get_momenta(), state.momentum, rtol=5e-15, atol=5e-15)


@pytest.mark.parametrize(
    "system,tp_backend", [("fc", "native"), ("uvu", "cueq"), ("fc", "cueq")], indirect=["system"]
)
def test_spin_lattice_step_against_torch(system, tp_backend):
    from scipy.spatial.transform import Rotation

    if tp_backend == "cueq":
        pytest.importorskip("cuequivariance_jax")
    model, config, atoms = system
    dt_fs = 0.6
    rate = 1.8
    ref = atoms.copy()

    def rotate(m, field, dt):
        # Independent rotation-vector construction for the midpoint Cayley update.
        length = np.linalg.norm(field, axis=-1, keepdims=True)
        angles = -2 * np.arctan(0.5 * dt * rate * length)
        vector = field * angles / np.where(length == 0, 1, length)
        return Rotation.from_rotvec(vector).apply(m)

    def spin_half():
        m = ref.get_array("magnetic_moment")
        field = _reference(model, ref)["magnetic_forces"]
        ref.set_array("magnetic_moment", rotate(m, field, dt_fs / 4))
        mid = _reference(model, ref)["magnetic_forces"]
        ref.set_array("magnetic_moment", rotate(m, mid, dt_fs / 2))

    for step, frame in enumerate(
        run_md(model, config, atoms, steps=4, dt_fs=dt_fs, spin_rate=rate, tp_backend=tp_backend)
    ):
        if step:
            spin_half()
            dt = dt_fs * units.fs
            p = ref.get_momenta() + dt / 2 * _reference(model, ref)["forces"]
            ref.positions += dt * p / ref.get_masses()[:, None]
            ref.set_momenta(p + dt / 2 * _reference(model, ref)["forces"])
            spin_half()
        for key in ("positions", "momenta", "magnetic_moment"):
            np.testing.assert_allclose(frame.arrays[key], ref.arrays[key], rtol=5e-15, atol=5e-15)


def test_md_promotes_legacy_weights_without_mutating_source(system):
    reference, config, atoms = system
    reference.float()
    frame = next(run_md(reference, config, atoms, steps=0))
    assert reference.energy_scale.dtype == torch.float32
    expected = _reference(reference.double(), atoms)
    assert frame.get_forces().dtype == np.float64
    for actual, ref in (
        (frame.get_potential_energy(), expected["energy"][0]),
        (frame.get_forces(), expected["forces"]),
        (frame.arrays["magnetic_force"], expected["magnetic_forces"]),
        (frame.info["virial"], expected["virial"][0]),
    ):
        np.testing.assert_allclose(actual, ref, rtol=5e-15, atol=5e-15)
