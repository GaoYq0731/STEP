"""Cross-check JAX-MD with ASE integration and independently rebuilt STEP graphs."""

from inspect import signature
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
from step.jax_smd import SpinSIB  # noqa: E402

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
    bath = SpinSIB(300, 0.05, 235.75)
    with pytest.raises(ValueError, match="either"):
        next(run_md(model, config, atoms, steps=1, spin_rate=1.5, spin_bath=bath))
    with pytest.raises(ValueError, match="spin_seed"):
        next(run_md(model, config, atoms, steps=1, spin_seed=1))
    with pytest.raises(ValueError, match="frozen"):
        next(run_md(model, config, atoms, steps=1, freeze_lattice=True))
    with pytest.raises(ValueError, match="frozen"):
        next(
            run_md(
                model,
                config,
                atoms,
                steps=1,
                freeze_lattice=True,
                spin_bath=bath,
                ensemble="nvt",
                temperature_K=300,
            )
        )
    atoms.arrays["magnetic_moment"][:] = 0
    with pytest.raises(ValueError, match="nonzero"):
        next(run_md(model, config, atoms, steps=1, spin_bath=bath))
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
    # JAX-MD 0.2.28 samples thermal momenta even when given a momenta keyword.
    # Start both integrators from the supplied ASE momenta on all versions.
    momenta = jnp.asarray(atoms.get_momenta())
    accepts_momenta = "momenta" in signature(init).parameters
    state = init(
        jax.random.PRNGKey(131),
        jnp.asarray(atoms.positions),
        mass=jnp.asarray(atoms.get_masses()),
        **({"momenta": momenta} if accepts_momenta else {}),
    )
    if not accepts_momenta:
        state = state.set(momentum=momenta)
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


def _sib_reference(model, atoms, bath, dt_fs, normal):
    """FIX-SIB half-step via explicit 3x3 linear solves and PyTorch fields."""
    h = dt_fs / 2000
    hbar = 4.135667403e-3 / (2 * np.pi)
    kT = 8.617343e-5 * bath.temperature_K
    alpha = bath.alpha_t
    gamma = bath.gamma_L or 0
    active = atoms.numbers == 26
    vectors = atoms.arrays["magnetic_moment"]
    m = np.linalg.norm(vectors[active], axis=1, keepdims=True)
    s = vectors[active] / m
    sigma = np.sqrt(2 * alpha * (1 + alpha**2) * kT / (hbar * h))

    def solve(direction, magnitude, force):
        omega = magnitude * force / hbar
        omega -= alpha * np.cross(omega, direction)
        theta = h * (omega + sigma * normal[active, :3]) / (1 + alpha**2)
        skew = np.cross(theta[:, None, :], np.eye(3)).transpose(0, 2, 1)
        rhs = (np.eye(3) + skew / 2) @ s[:, :, None]
        result = np.linalg.solve(np.eye(3) - skew / 2, rhs)[:, :, 0]
        return result / np.linalg.norm(result, axis=1, keepdims=True)

    force = _reference(model, atoms)["magnetic_forces"][active]
    parallel = np.sum(s * force, axis=1, keepdims=True)
    trial = m + gamma * h * parallel
    midpoint = (s + solve(s, m, force)) / 2
    vectors[active] = trial * midpoint
    mid_force = _reference(model, atoms)["magnetic_forces"][active]
    if gamma:
        axis = midpoint / np.linalg.norm(midpoint, axis=1, keepdims=True)
        m += gamma * h / 2 * (parallel + np.sum(axis * mid_force, axis=1, keepdims=True))
        m += np.sqrt(2 * gamma * kT * h) * normal[active, 3:4]
    assert np.min([trial, m]) > 0  # Reflection is tested separately.
    vectors[active] = m * solve(midpoint, trial, mid_force)


@pytest.mark.parametrize(
    "system,tp_backend,bath_params",
    [
        ("fc", "native", (300, 0.05, 235.75)),
        ("uvu", "native", (0, 0.1, 200)),
        ("fc", "cueq", (280, 0.08)),
        ("uvu", "cueq", (300, 0.05, 235.75)),
    ],
    indirect=["system"],
)
def test_sib_trajectory_against_torch(system, tp_backend, bath_params):
    import jax

    if tp_backend == "cueq":
        pytest.importorskip("cuequivariance_jax")
    bath = SpinSIB(*bath_params)
    model, config, atoms = system
    # Even nonzero moments on a nonmagnetic type must not receive bath noise.
    atoms.arrays["magnetic_moment"][1] = [0.2, 0.3, -0.5]
    ref = atoms.copy()
    dt_fs = 0.5
    dt = dt_fs * units.fs
    frames = run_md(
        model,
        config,
        atoms,
        steps=6,
        dt_fs=dt_fs,
        skin=0,
        spin_bath=bath,
        spin_seed=12345,
        tp_backend=tp_backend,
    )
    errors = {}
    for step, frame in enumerate(frames):
        if not step:
            key = jax.random.fold_in(jax.random.PRNGKey(12345), 2)
        else:
            key, sample = jax.random.split(key)
            noise = np.asarray(
                jax.random.normal(sample, (2, len(atoms), bath.noise_width), dtype=np.float64)
            )
            p = ref.get_momenta() + dt / 2 * _reference(model, ref)["forces"]
            _sib_reference(model, ref, bath, dt_fs, noise[0])
            ref.positions += dt * p / ref.get_masses()[:, None]
            _sib_reference(model, ref, bath, dt_fs, noise[1])
            ref.set_momenta(p + dt / 2 * _reference(model, ref)["forces"])
        expected = _reference(model, ref)
        values = {
            "position": (frame.positions, ref.positions),
            "momentum": (frame.get_momenta(), ref.get_momenta()),
            "moments": (frame.arrays["magnetic_moment"], ref.arrays["magnetic_moment"]),
            "energy": (frame.get_potential_energy(), expected["energy"][0]),
            "forces": (frame.get_forces(), expected["forces"]),
            "magnetic_forces": (frame.arrays["magnetic_force"], expected["magnetic_forces"]),
            "virial": (frame.info["virial"], expected["virial"][0]),
        }
        for name, (actual, target) in values.items():
            np.testing.assert_allclose(actual, target, rtol=5e-15, atol=5e-15, err_msg=name)
            errors[name] = max(errors.get(name, 0), float(np.max(np.abs(actual - target))))
    assert step == 6
    print("SIB trajectory max abs", errors)


def test_sib_lammps_half_step():
    """Replay site 1 from spin/step + glangevin/spin/sib, Spin-MLIPs a86c14c."""
    # LAMMPS stable_2Aug2023_update3, metal units, 5 Fe sites, RanMars seed 12345.
    # Recording both raw fields isolates the integrator from FP32 model inference.
    m = np.array([[1.25, 1.4300000000000002, 0.93]])
    field = np.array([[0.004575137048959732, 0.005233188159763813, 0.003425183705985546]])
    noise = np.array(
        [[-0.22060725448637514, -0.473224025462307, 1.175174027117459, 0.029170877343962863]]
    )

    def field_fn(trial):
        expected = [[1.2165399785079112, 1.4558619760068754, 0.9343023126823233]]
        np.testing.assert_allclose(trial, expected, rtol=0, atol=2e-15)
        return np.array([[0.004452803172171116, 0.005327997729182243, 0.003440783591940999]])

    result = SpinSIB(300, 0.05, 235.75).half_step(m, field, field_fn, 0.5, noise)
    expected = [[1.183762407389505, 1.4826504112355066, 0.9388829618411497]]
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=0, atol=2e-15)


def test_sib_independent_baths(system):
    model, config, atoms = system
    # Remove physical spin-lattice coupling so the only differences come from the RNG.
    model.energy_scale.zero_()

    def evolve(seed, spin_seed):
        frames = run_md(
            model,
            config,
            atoms,
            steps=3,
            every=3,
            dt_fs=0.5,
            ensemble="nvt",
            temperature_K=100,
            spin_bath=SpinSIB(350, 0.05, 235.75),
            seed=seed,
            spin_seed=spin_seed,
        )
        return list(frames)[-1]

    original = evolve(7, None)
    lattice = evolve(8, 7)
    spins = evolve(7, 8)
    np.testing.assert_array_equal(original.get_momenta(), spins.get_momenta())
    assert not np.array_equal(original.get_momenta(), lattice.get_momenta())
    key = "magnetic_moment"
    np.testing.assert_array_equal(original.arrays[key], lattice.arrays[key])
    assert not np.array_equal(original.arrays[key], spins.arrays[key])


def test_sib_reflection_and_zero_moments():
    moments = np.array([[0.2, 0, 0], [0, 0, 0], [0, 0, 1e-14], [0.6, 0.8, 0]])
    field = np.array([[-2.0, 0, 0], [1.0, 2, 3], [0.0, 0, 0], [0.0, 1, 0]])
    mask = np.array([True, True, True, False])
    trial = []

    def field_fn(vectors):
        trial.append(np.asarray(vectors))
        return field

    result = SpinSIB(0, 0, 1000).half_step(moments, field, field_fn, 1.0, magnetic_mask=mask)
    expected = moments.copy()
    expected[0, 0] = 0.8 + 1e-10
    expected[2, 2] = 1e-10
    for actual in (trial[0], result):
        np.testing.assert_allclose(actual, expected, rtol=5e-15, atol=0)


def test_sib_invalid_parameters():
    for args in [(-1, 0), (0, -0.01), (0, 0, 0), (np.nan, 0), (300, np.inf), (0, 0, np.inf)]:
        with pytest.raises(ValueError):
            SpinSIB(*args)
    m = np.ones((2, 3))
    bath = SpinSIB(300, 0.05, 235.75)
    with pytest.raises(ValueError, match="dt_fs"):
        bath.half_step(m, m, lambda v: v, -1.0)
    with pytest.raises(ValueError, match="noise"):
        bath.half_step(m, m, lambda v: v, 1.0)
    with pytest.raises(ValueError, match="noise"):
        bath.half_step(m, m, lambda v: v, 1.0, noise=m)
    args = "md --model unused.pth --input unused.xyz --output out.xyz --steps 2".split()
    with pytest.raises(SystemExit):
        main(args + ["--spin-rate", "1.5", "--spin-langevin", "300", "0.05"])


@pytest.mark.parametrize("frozen", [False, True])
def test_sib_cli(system, tmp_path, frozen):
    model, config, atoms = system
    source = tmp_path / "input.extxyz"
    model_path = tmp_path / "model.pth"
    output = tmp_path / "output.extxyz"
    save_checkpoint(model_path, model, config, 1, 0.0)
    ase.io.write(source, atoms)
    args = ["md", "--model", str(model_path), "--input", str(source), "--output", str(output)]
    args += ["--steps", "120", "--dt-fs", "0.5", "--every", "100", "--spin-seed", "42"]
    if frozen:
        args += ["--spin-glangevin", "300", "0.05", "235.75", "--freeze-lattice"]
    else:
        args += ["--spin-langevin", "300", "0.05", "--ensemble", "nvt", "--temperature-K", "100"]
    main(args)
    frames = ase.io.read(output, index=":")
    assert [a.info["step"] for a in frames] == [0, 100, 120]
    for frame in frames:
        assert frame.info["spin_bath_temperature_K"] == 300
        assert frame.info["temperature_K"] == pytest.approx(frame.get_temperature())
        if frozen:
            np.testing.assert_array_equal(frame.positions, atoms.positions)
            np.testing.assert_array_equal(frame.get_momenta(), atoms.get_momenta())
    start, end = [frame.arrays["magnetic_moment"] for frame in (frames[0], frames[-1])]
    np.testing.assert_array_equal(start[1], end[1])
    assert np.max(np.abs(start - end)) > 1e-4
    change = np.linalg.norm(start, axis=1) - np.linalg.norm(end, axis=1)
    if frozen:
        assert np.max(np.abs(change)) > 1e-4
    else:
        np.testing.assert_allclose(change, 0, atol=5e-15)
        assert not np.array_equal(frames[-1].positions, atoms.positions)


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
