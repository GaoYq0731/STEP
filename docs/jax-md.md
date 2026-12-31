# JAX training and JAX-MD

The optional backend reads STEP v3 checkpoints and the same labelled graphs as
the PyTorch workflow. Both FC and UVU support the same and expanded message
spaces. The JAX energy uses the checkpoint's e3nn tensor-product instructions,
Wigner buffers, gate normalizations, radial frequencies and elemental references.
For time reversal it reuses radial weights for both orientations, including
checkpoints created in `separate` mode.

## Run the Fe₂ example

From a clean checkout, use a fresh output directory and install the extra.

```sh
python -m pip install -e ".[jax,dev]"
step-potential train --backend jax --config examples/synthetic/config.yaml --output-dir results/jax
step-potential evaluate --backend jax --verify-torch --model results/jax/best_model.pth --input examples/synthetic/test.extxyz --output results/jax/precision.json
step-potential md --model results/jax/best_model.pth --input examples/synthetic/test.extxyz --output results/jax/nve.extxyz --steps 100 --dt-fs 0.5 --temperature-K 300
```

The example checks the implementation. Use a trained, validated potential for
material simulations. For UVU, add `--edge-tp uvu` and choose another run
directory. `python -m step` accepts the same arguments.

On Windows, if importing `jax_md` with JAX-MD 0.2.29 fails because
`jaxlib.mlir._mlir_libs._triton_ext` is missing, try
`python -m pip install "jax-md==0.2.28"` in the same environment.
Run `python -m step md --help` to check the import.

## JAX-SMD interface

Load the STEP v3 checkpoint once. The caller advances positions and moments.
For the periodic 10 Å Fe₂ example above, both inputs have shape `(N, 3)`.

```python
import ase.io
from jax_md import space
from step.jax_smd import load_potential

atoms = ase.io.read("examples/synthetic/test.extxyz", index=0)
displacement, _ = space.periodic(10.0)
potential = load_potential("results/jax/best_model.pth", atoms.get_chemical_symbols(), displacement)
energy, forces, magnetic_forces = potential(atoms.positions, atoms.arrays["magnetic_moment"])
```

The function is JIT-compiled on first use. It evaluates in FP64 and returns
`E` in eV, `−∂E/∂R` in eV/Å
and `−∂E/∂M` in eV/μB. Magnetic forces are unprojected. Pass the current
JAX-MD neighbor list with `neighbor=` or omit it to use all distinct pairs.
Use `space.free()` for open boundaries. A periodic box must allow the
minimum-image convention at the model cutoff. For multiple periodic images
per pair, use [the fixed-cell MD driver](#fixed-cell-molecular-dynamics).

## Training and precision

Use `--backend jax` or set the following fields in an existing training YAML.

```yaml
training:
  backend: jax
  dtype: float64
  device: cpu
  allow_tf32: false
```

- PyTorch training defaults to float32. JAX training defaults to float64.
  For a matched run use the **same dtype** on both commands, for example
  `--backend torch --dtype float64` and `--backend jax --dtype float64`.
  Keep the graph inputs, split, seed, architecture and batch size identical.
  Initialization at different dtypes can draw different weights even with the
  same seed.
- A fresh graph directory preserves input values at the training dtype.
  When building graphs separately use `preprocess --dtype float64`.
  Loading older float32 graphs or weights in float64 retains their original
  rounding. Use fresh graphs built from the raw structures for full precision.
- Use `--device auto`, `cpu`, `gpu` or `cuda:0` with the appropriate JAX runtime.
  Importing the optional backend for a double model enables JAX x64 in that
  process. TF32 is disabled by default.
- STEP uses PyTorch on the host for the existing graph loader, split,
  normalization statistics, parameter initialization, learning-rate schedule
  and v3 serialization. JAX JIT computes atomic energies, forces, magnetic
  forces, virials, MAE or MSE, mixed derivatives with respect to parameters,
  gradient clipping, Adam or AMSGrad and EMA. Variable graph sizes use masked
  padding. Missing magnetic-force and cell labels never contribute to the loss.
- `best_model.pth` contains the best validation EMA. `last_checkpoint.pth`
  contains raw parameters, optimizer, EMA, scheduler, history and the data
  shuffle RNG state. Both backends can resume a training checkpoint at the
  same precision. Set `training.resume_from`, increase `training.epochs` and
  choose a fresh run directory. Keep the companion best model with the
  checkpoint. [LAMMPS export](export.md) retains its float32 interface.

Evaluation uses the checkpoint dtype unless overridden with `--dtype`. Pass
`--backend jax --verify-torch` to run a PyTorch CPU reference on the same
weights and graphs. The JSON `jax_vs_torch.max_abs_error` reports errors in
atomic and total energy (eV), forces (eV/Å), full magnetic forces (eV/μB)
and the full virial (eV), including quantities without labels. The command
fails on nonfinite values or a component outside
`abs(JAX - Torch) <= atol + rtol * abs(Torch)`. Both tolerances are 128 times
machine epsilon for the evaluation dtype. The separate `metrics` section
compares predictions to the dataset labels.

## Running on a GPU

Use an environment with a CUDA-enabled JAX runtime. The example configuration
selects the CPU, so override its device explicitly. The following commands
check device visibility and use a private persistent compilation cache.

```sh
python -c 'import jax; print(jax.devices("gpu"))'
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/step-jax"
mkdir -p -m 700 "$JAX_COMPILATION_CACHE_DIR"
export JAX_ENABLE_COMPILATION_CACHE=true
step-potential train --backend jax --device cuda --dtype float64 --config examples/synthetic/config.yaml --output-dir results/jax-gpu
step-potential evaluate --backend jax --device cuda --verify-torch --model results/jax-gpu/best_model.pth --input examples/synthetic/test.extxyz
```

Use the same environment variables for `step-potential md --device cuda`.
The first call compiles the computation for its input shapes. A subsequent
process can reuse the compiled code on a matching system. A different model,
precision, batch shape or runtime can trigger new compilations. When timing a
short simulation, include initialization, compilation and trajectory output.

To reproduce the GPU memory measurements below, set
`export XLA_PYTHON_CLIENT_PREALLOCATE=false` before starting Python. This
lets JAX allocate memory as needed. Its default pool can otherwise dominate
the usage shown by `nvidia-smi`. Allocating on demand can also increase
[fragmentation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html).

### cuEquivariance

The optional `cueq` implementation accelerates both FC and UVU with the same
STEP v3 weights. In a working CUDA 12 JAX environment, install the matching
NVIDIA operators and check a checkpoint against PyTorch.

```sh
python -m pip install -e ".[cueq]" "cuequivariance-ops-jax-cu12==0.14.1"
step-potential evaluate --backend jax --tp-backend cueq --device cuda --verify-torch --model results/jax/best_model.pth --input examples/synthetic/test.extxyz
```

For CUDA 13 use `cuequivariance-ops-jax-cu13==0.14.1`. CPU tests only need
`.[cueq]` and use the JAX reference implementation of the operators.

The [two-layer example](../examples/synthetic/jax-2x32.yaml) uses 32 channels
and 32-wide radial and readout networks. It trains FC for two epochs on the
provided Fe pairs. Use a fresh output directory for each run.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
step-potential train --config examples/synthetic/jax-2x32.yaml --device cuda --output-dir results/fe-2x32
step-potential evaluate --backend jax --tp-backend cueq --device cuda --verify-torch --model results/fe-2x32/best_model.pth --input examples/synthetic/test.extxyz
step-potential md --tp-backend cueq --device cuda --model results/fe-2x32/best_model.pth --input examples/synthetic/test.extxyz --dt-fs 0.5 --steps 100 --temperature-K 300 --spin-rate 1.5 --output results/fe-2x32/spin.extxyz
```

- For training, use `--backend jax --tp-backend cueq --device cuda` or set
  `training.backend: jax`, `training.tp_backend: cueq` and `training.device: cuda`.
  The separate `--edge-tp` option selects the model architecture. For each
  allowed angular coupling of 32 input and output channels, a fully
  connected (FC) edge tensor product uses a 32 × 32 matrix of radial
  weights. UVU uses one radial weight per input channel and mixes channels
  after summing over neighbors. Train a separate checkpoint for each.
- For MD, add `--tp-backend cueq --device cuda`. In Python, pass
  `tp_backend="cueq"` to `load_potential`, `run_md` or `JAXModel.from_torch`.
  Reuse the compiled function and pass an updated neighbor list for larger systems.
- The default `native` implementation requires only `.[jax]`. You can switch
  implementations on an existing checkpoint, including when resuming training.

On NVIDIA GPUs, UVU uses a [segmented polynomial](https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance_jax.segmented_polynomial.html)
to fuse the neighbor gather, weighted tensor product and sum. FC uses the
same API for the angular terms, then accumulates radial and angular products
in blocks before applying the final linear projection. This avoids allocating
a dense channel matrix for every edge. The dense FP64 path applies the
cutoff-weighted bias separately. Receivers with many neighbors can span
multiple blocks without dropping edges. On reciprocal STEP graphs, UVU
shares radial weights between opposite bonds after checking both atom
indices and image shifts. Both implementations retain the checkpoint's
coupling coefficients and path order.

## Fixed-cell molecular dynamics

The MD command reads one ASE frame (`--index 0` by default) and requires
species, Cartesian positions and the checkpoint's three-component moment
field. `--moment-key` overrides the field name. A model without magnetic
types can omit moments. Energy and force labels are optional. Constraints
are unsupported. The trajectory contains step zero, each `--every` interval
and the final step. Each extended XYZ frame includes the cell, periodic
flags, unwrapped positions, masses, ASE momenta, magnetic moments, atomic
and magnetic forces, virial, potential and kinetic energies, total energy,
temperature and elapsed time. Vector values use 17 significant digits.

- `--ensemble nve` is the default. It uses velocity Verlet assembled from
  JAX-MD momentum and position updates to keep the time step in float64.
  MD promotes float32 checkpoints to float64 before computing forces.
- `--ensemble nvt` uses JAX-MD Langevin BAOAB. Set `--temperature-K` and
  optionally `--friction` in fs⁻¹ (default 0.01). The thermostat acts on
  atomic momenta. Existing input momenta take precedence. Otherwise
  `--temperature-K` samples initial momenta with `--seed` (default 0).
  The initial kinetic temperature fluctuates, especially for small systems.
  NVE starts from rest if neither temperature nor momenta are supplied.
- `--dt-fs` is the time step in fs. The code uses ASE units for time
  conversion, eV for energy, Å for distance and u for mass. In a fully
  periodic axis-aligned box with each side longer than twice the cutoff
  plus twice the skin, the CLI uses a periodic SciPy `cKDTree` search.
  Otherwise it uses ASE neighbor lists to retain multiple periodic images,
  self images and triclinic or partially periodic cells. Lists rebuild at
  half the skin displacement. `--skin 0` rebuilds every step. The default
  skin is 0.5 Å.
- Moments remain fixed by default. A nonzero `--spin-rate` supplies the
  signed coefficient γ in μB/(eV fs) for
  `dM/dt = γ M × F_m`, with `F_m = -∂E/∂M`. A midpoint Cayley rotation
  advances the spins half a step on each side of the lattice step,
  preserving each moment length. At `--dt-fs 0.5` this gives two 0.25 fs
  spin updates per 0.5 fs lattice step. The coefficient is system dependent.
  This option models precession with no magnetic damping or spin thermostat.
  Check convergence with decreasing time step for the chosen coefficient.

```sh
step-potential md --model results/jax/best_model.pth --input examples/synthetic/test.extxyz --output results/jax/nvt.extxyz --ensemble nvt --temperature-K 300 --friction 0.01 --seed 7 --steps 100 --dt-fs 0.5 --every 10
```

### SIB spin thermostats

Choose one spin mode per run. These two options follow the STEP pair style
and [FIX-SIB in Spin-MLIPs](https://github.com/luowh35/spin-mlips/tree/a86c14c43062b4d6200e4efdcb10b8fb0891b799/interface/FIX-SIB).

| Spin option | LAMMPS fix | Dynamics |
| --- | --- | --- |
| `--spin-langevin T_K ALPHA_T` | `langevin/spin/sib` | Precession, transverse damping and noise at fixed length |
| `--spin-glangevin T_K ALPHA_T GAMMA_L` | `glangevin/spin/sib` | Also updates the length by longitudinal drift and noise |

For example, couple the lattice and variable-length spins to separate
300 K baths, or hold the lattice fixed and evolve only the spin directions.

```sh
step-potential md --model results/jax/best_model.pth --input examples/synthetic/test.extxyz \
  --steps 100 --dt-fs 0.5 --ensemble nvt --temperature-K 300 --seed 7 \
  --spin-glangevin 300 0.05 235.75 --spin-seed 12345 --output results/jax/variable.extxyz
step-potential md --model results/jax/best_model.pth --input examples/synthetic/test.extxyz \
  --steps 100 --dt-fs 0.5 --freeze-lattice \
  --spin-langevin 300 0.05 --spin-seed 12345 --output results/jax/directions.extxyz
```

- `T_K` is the spin bath target in kelvin. Zero removes noise and keeps
  damping. `ALPHA_T` is nonnegative, dimensionless Gilbert damping.
  `GAMMA_L` is a positive mobility in μB²/(eV ps), written as 1/(eV ps)
  in FIX-SIB with moments in μB. The values above illustrate the interface.
  Validate the longitudinal energy and full magnetic force across the
  sampled moment range before using a checkpoint for fluctuating moments.
- `--temperature-K` and `--ensemble` apply to the lattice. A spin bath can
  exchange energy even with the default lattice Verlet integrator.
  `--freeze-lattice` holds positions and momenta fixed. Omit lattice
  temperature and NVT in this mode. Trajectory field `temperature_K` is
  the kinetic temperature, and `spin_bath_temperature_K` records the spin
  target. No instantaneous spin temperature is estimated.
- Set `--spin-seed` to choose the spin noise stream. By default it is
  derived independently from `--seed`. JAX and LAMMPS use different random
  generators, so equal integers give different noise histories.
- The driver updates magnetic types only. An exactly zero vector has no
  direction and stays zero. Give each active site a nonzero initial moment.

Each time step uses the initial and final atomic forces for the two momentum
kicks. The spins advance by half a step at the old positions and half a
step at the new positions. Each half-step uses the full field
`F_m = −∂E/∂M`. For unit direction `s`, the FIX-SIB precession convention
is `ds/dt = Ω × s` with `Ω = |M| F_m / ℏ` before damping and noise.
The predictor and corrector share one transverse noise sample.
For fluctuating moments, the Euler predictor uses the initial longitudinal
force. The Heun corrector averages the initial and predicted projections
and adds one independent Gaussian increment of variance
`2 γ_L k_B T h` for half-step duration `h` in ps. The length reflects at
zero. Check convergence with decreasing time step.

The time step can affect the sampled distribution. For example, in the
radial harmonic potential `E = κ (|M| − m₀)² / 2` with no transverse
damping and no boundary crossings, the discrete update multiplies the
deviation by `a = 1 − γ_L κ h + (γ_L κ h)² / 2` before adding noise.
Its stationary variance is `2 γ_L k_B T h / (1 − a²)` when `|a| < 1`.
For κ = 1 eV/μB², γ_L = 235.75 and T = 300 K, this gives
`κ Var(|M|) / k_B` of 318.2 K at `--dt-fs 0.5` and 303.6 K at
`--dt-fs 0.1`. The time step needed for a particular material depends
on its longitudinal stiffness.

In Python, pass `spin_bath=SpinSIB(300, 0.05, 235.75)` and `spin_seed=12345`
to `step.jax_backend.md.run_md`. Omit the third bath parameter for fixed
lengths. A custom [JAX-SMD loop](#jax-smd-interface) can supply its own
noise. Constructing `SpinSIB` enables JAX x64, as does `load_potential`.
Do this before converting double-precision inputs to JAX arrays.
This example advances the Fe₂ spins by 0.25 fs at fixed positions.

```python
import jax
from step.jax_smd import SpinSIB

bath = SpinSIB(300, 0.05, 235.75)
R, M = atoms.positions, atoms.arrays["magnetic_moment"]
key, sample = jax.random.split(jax.random.PRNGKey(12345))
noise = jax.random.normal(sample, (len(M), bath.noise_width), dtype=magnetic_forces.dtype)
M_half = bath.half_step(M, magnetic_forces, lambda m: potential(R, m)[2], dt_fs=0.5, noise=noise)
```

Use fresh noise for the next half-step. For mixed species, pass a boolean
`magnetic_mask` of shape `(N,)`. For fixed lengths, pass the initial
`fixed_lengths` of shape `(N,)` to prevent cumulative roundoff.

## Use the potential inside JAX-MD

For a single minimum-image box, `make_energy_fn` accepts JAX-MD Dense,
Sparse or OrderedSparse neighbors. Without `neighbor` it evaluates all
distinct pairs. For FC with similar neighbor counts per atom, try Dense
first so the backend can use one row per receiver. Supply STEP type
indices in checkpoint order. This example
uses the 10 Å cubic Fe₂ test cell and its 3.5 Å interaction radius.

```python
import ase.io
import jax
import jax.numpy as jnp
from jax_md import partition, space

from step.jax_backend import JAXModel
from step.jax_backend.md import make_energy_fn
from step.training import load_model_and_config

reference, cfg = load_model_and_config("results/jax/best_model.pth")
model, params = JAXModel.from_torch(reference, double=True)
atoms = ase.io.read("examples/synthetic/test.extxyz", index=0)
types = [cfg["elements"].index(s) for s in atoms.get_chemical_symbols()]
r = jnp.asarray(atoms.positions)
m = jnp.asarray(atoms.arrays[cfg["data"]["magnetic_moment_key"]])
displacement, shift = space.periodic(10.0)
energy = make_energy_fn(model, params, types, m, displacement)
lists = partition.neighbor_list(displacement, 10.0, model.cutoff,
                                dr_threshold=0.3, format=partition.Dense)
neighbors = lists.allocate(r)
value, gradient = jax.jit(jax.value_and_grad(energy))(r, neighbor=neighbors)
forces = -gradient
```

Update and check the neighbor list for overflow as positions change.
The energy function returns NaN for an invalid list. Supply `magmoms=`
or `weights=` to vary these arguments under JAX transformations.
For boxes requiring multiple images per atom pair, use `run_md` or the
CLI, which preserve the full STEP graph. The Python trajectory iterator
performs host-side graph rebuilding and frame output.

## Regression checks

```sh
python -m pytest -q -s tests/test_jax_backend.py tests/test_jax_md.py
```

The tests compare each output, loss, parameter gradient, optimizer state
and EMA against PyTorch. They also compare NVE to ASE Velocity Verlet with
PyTorch forces, NVT to JAX-MD, and spin steps to independent rotations with
PyTorch magnetic forces. The SIB tests rebuild the PyTorch graph at each
stage, use the same Gaussian samples and solve the implicit 3 × 3 systems
independently. They check moments, positions, momenta, energy, both forces
and virial. One test replays the fields and noise recorded in a LAMMPS
`glangevin/spin/sib` half-step, without requiring LAMMPS at test time.
These are matched-input and short-trajectory
checks. Floating-point reduction order, optimization decisions and chaotic
dynamics can amplify small differences over long runs. Integration error
and error against physical reference data are separate from backend parity.

For a direct LAMMPS check we used `stable_2Aug2023_update3`, Spin-MLIPs
`a86c14c`, five noncollinear Fe moments and two-layer, 32-channel FC and
UVU models. Ten runs of ten 0.5 fs steps covered both baths, 0 and 300 K,
and moving and frozen lattices. Replaying the recorded magnetic forces
and Gaussian samples in JAX gave a maximum absolute moment component
difference of 3.77e-15 μB across 20 consecutive half-steps. Recomputing
the forces with the same weights in JAX FP64 and the LAMMPS FP32 export
gave 3.32e-9 μB with the same noise.

### JAX-SMD timings with cuEquivariance

The function returned by `load_potential` computes the total energy,
atomic forces and magnetic forces. Positions, moments and a JAX-MD neighbor
list were already on one RTX 4090. The table shows median FP64 milliseconds
over seven groups of 20 synchronized calls after warm-up. It excludes
neighbor construction and integration.

| Layers × channels | Model | Atoms | List | Original JAX | With cuEquivariance | Speedup |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 2 × 32 | UVU | 2,000 | Dense | 70.04 | 22.33 | 3.14× |
| 3 × 32 | FC | 128 | Dense | 48.49 | 10.57 | 4.59× |
| 3 × 32 | FC | 128 | Sparse | 49.09 | 14.99 | 3.27× |
| 3 × 64 | UVU | 128 | Sparse | 18.33 | 8.75 | 2.10× |
| 3 × 64 | UVU | 432 | Dense | 57.24 | 27.18 | 2.11× |

Each comparison used the same weights, geometry and GPU. Original JAX
was `8db113d` with an explicit `jax.jit`. The two-layer run used `dfbc54e`
and the three-layer runs used `fe2eab2`, both with `tp_backend="cueq"`.
The two-layer UVU call with `tp_backend="native"` at `dfbc54e` took 42.56 ms.
Switching on cuEquivariance at that revision gave a further 1.91× speedup.
With the later FC bias optimization at `c12a00b`, a two-layer 32-channel
potential on 2,000 Fe sites took 58.61 ms for FC and 21.55 ms for UVU
with Dense neighbors. In a separate same-card test, the FC model took
58.79 ms with Dense and 123.79 ms with Sparse.

### Training and MD timings with cuEquivariance

For two layers and 32 channels we compared PyTorch on `main` (`bfab62c`)
with optimized JAX. The FC FP64 update used `c12a00b`. UVU updates and
fixed-moment UVU NVE used `126832f`. Other rows used `1e2e827`. We used one
RTX 4090 per comparison, the same initial weights and inputs, separate
processes, TF32 disabled and `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
The GPU environment used JAX 0.10.2, JAX-MD 0.2.29, cuEquivariance 0.14.1
and PyTorch 2.13.0+cu129. The speedups include all backend changes.

| Task | Model | Atoms | PyTorch ms | JAX ms | Speedup | Peak MiB, PyTorch → JAX |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP64 update | FC | 128 | 310.73 | 12.78 | 24.32× | 7,858 → 1,470 |
| FP32 update | FC | 128 | 142.73 | 4.19 | 34.07× | 4,214 → 958 |
| FP64 NVE | FC | 128 | 116.81 | 6.01 | 19.44× | 14,850 → 992 |
| FP64 update | UVU | 2,000 | 783.41 | 51.92 | 15.09× | 13,678 → 3,036 |
| FP32 update | UVU | 2,000 | 325.37 | 22.80 | 14.27× | 7,160 → 1,742 |
| FP64 NVE | UVU | 2,000 | 274.12 | 17.88 | 15.33× | 12,476 → 2,014 |
| FP64 NVE with spin | UVU | 2,000 | 1,343.94 | 69.14 | 19.44× | 8,446 → 2,014 |

Timings are medians over seven groups after warm-up. Each group contained
10 updates at 128 atoms, four at 2,000 atoms, 20 fixed-moment NVE steps
or 10 NVE steps with spin rate 1.5 μB/(eV fs).
Each update used one graph, all four losses, gradient clipping, AMSGrad
and EMA. The measurements include transfers and synchronization. They
exclude validation, checkpoint copies and file I/O. The MD reference used
PyTorch forces with ASE Velocity Verlet for fixed moments or an independent
Verlet and SciPy rotation loop for precession. Over 91 frames with spin,
the largest position and moment differences were 3.55e-15 Å and
2.62e-14 μB. NVML process peaks include device pools and the CUDA context.

The 2,000-atom FC input exhausted device memory on `main` in both training
precisions and during MD. With `1e2e827`, an FP64 update took 157.37 ms
at 10,946 MiB peak and an FP32 update took 35.60 ms at 5,568 MiB peak.
Fixed-moment FP64 NVE took 63.64 ms per step at 8,672 MiB peak over the
short benchmark. Larger neighbor lists can increase these requirements.

For this FC workload we also tested smaller preallocated pools with
`XLA_PYTHON_CLIENT_PREALLOCATE=true` on JAX 0.10.2. With
`XLA_CLIENT_MEM_FRACTION=0.18`, a separate 4,000-step FP64 NVE run with
fixed moments averaged 70.00 ms per step after warm-up at 4,818 MiB peak.
FP64 training with a fraction of 0.32 took 157.56 ms per update at
8,162 MiB. The fraction sizes the pool. Actual process usage includes
other allocations. Test larger neighbor lists and batches before choosing
a fraction for production.

We also checked seven FP64 frames of the 2,000-atom FC system against
PyTorch. To fit the reference on the GPU, we called the original layers
in blocks of 256 receiving atoms, keeping every incoming edge and joining
all nodes after each layer. We verified the blocked reference against the
unmodified one on 128 atoms and excluded it from timing comparisons.
The maximum absolute differences were 3.69e-13 eV for total energy,
7.12e-19 eV/Å for forces, 1.95e-18 eV/μB for magnetic forces and
6.80e-16 eV for virial components.

For one full 2,000-atom FC update we also recomputed the PyTorch layers
and their derivatives in blocks of 128 receiving atoms. We checked this
reference against an ordinary 128-atom training step. For both FP64 and
FP32 the total loss agreed exactly on the large batch. The maximum
absolute differences over all 764,800 updated parameters were 8.97e-15
and 2.38e-7 respectively. EMA and optimizer states also passed the
elementwise tolerance checks.

For the 2,000-atom UVU model, the largest FP64 absolute differences against
PyTorch were 1.78e-14 eV for total energy, 2.60e-19 eV/Å for forces,
2.17e-18 eV/μB for magnetic forces and 5.27e-16 for first-update weights.
In FP32 the total energy differed by 3.66e-4 eV across 2,000 atoms. With
both sets of atomic energies summed using Python's `math.fsum`, the
difference was 1.08e-5 eV. All checks used the same 128-epsilon absolute
and relative tolerances as `--verify-torch`.

#### Projected daily throughput for 2,000 Fe atoms

We ran 4,000 FP64 NVE steps per case on one RTX 4090 at `1e2e827`.
For comparison, we also timed 1,000 steps per case at `c12a00b`.
The periodic bcc Fe system had 10 × 10 × 10 conventional cells, a 2.86 Å
lattice constant, a 300 K initial kinetic temperature, a 5 Å cutoff and
a 0.5 Å skin. Each model used two layers, 32 channels, one 32-wide radial
hidden layer, one 32-wide readout hidden layer and time reversal.

| Model | Spin rate (μB/eV/fs) | 1,000 steps, ms/step | 4,000 steps, ms/step | Million steps/day | ns/day |
| --- | ---: | ---: | ---: | ---: | ---: |
| UVU | 0 | 17.59 | 18.35 | 4.709 | 2.354 |
| UVU | 1.5 | 69.41 | 71.57 | 1.207 | 0.604 |
| FC | 0 | 63.68 | 69.06 | 1.251 | 0.626 |
| FC | 1.5 | 279.94 | 300.05 | 0.288 | 0.144 |

Daily projections use the mean over steps 41–4,000. Both runs discard
the first 40 steps and exclude initial compilation and trajectory output.
The times include neighbor-list rebuilds, shape changes that trigger
compilation and returning an ASE frame to the host every step. The driver
builds its own periodic lists and can reuse reciprocal bonds. JAX-SMD
calls with an externally supplied Dense list have different costs.

The fixed-moment FC trajectory required 70 neighbor-list rebuilds. The
maximum number of neighbors grew from 58 to 88. In a separate same-card
comparison, allowing one wider dense row size reduced the average time
over the last 1,000 steps from 123.71 ms to 72.28 ms. Both paths kept
every neighbor.

One lattice step is 0.5 fs in all four cases. Nonzero spin rate adds two
0.25 fs spin half-steps. The integrator then performs five potential or
derivative evaluations in total per lattice step. The initial field
carries over from the previous step. The models had random weights.
Throughput and dynamics with a trained potential depend on its interactions,
neighbor density, temperature and output settings.

We timed the SIB baths separately for 1,000 steps on the same synthetic
system. Each run used one RTX 4090, cuEquivariance, FP64, lattice Verlet,
0.5 fs steps, a 300 K spin target, α = 0.05 and spin seed 12345. The
variable-length runs used γ_L = 235.75. The average covers steps 41–1,000
and includes rebuilding the list and returning each frame to the host.

| Model | Fixed length, ms/step | Variable length, ms/step | Variable length, million steps/day |
| --- | ---: | ---: | ---: |
| UVU | 47.60 | 47.41 | 1.823 |
| FC | 199.12 | 202.35 | 0.427 |

Both SIB modes reuse the previous endpoint field. Each full lattice step
needs three magnetic force evaluations and one final evaluation of all
observables. The random weights do not constrain the moment length to the
physical range of Fe. These timings measure computational cost only.

For the first four variable-length steps, we independently integrated
the same inputs and noise using 3 × 3 linear solves and forces from
PyTorch `main` (`bfab62c`). The FC reference processed 128 receivers per
block with all their neighbors. The maximum absolute component differences
were 3.11e-15 μB (UVU) and 2.22e-15 μB (FC) for moments. Positions agreed
exactly. Across both models the maximum total energy difference was
2.98e-13 eV for the whole cell, within the 128-epsilon check.

#### Three-layer reference and compilation time

For three layers and 64 channels we compared `main`, original JAX
(`8db113d`) and cuEquivariance (`fe2eab2`). The table gives FP64 median
milliseconds per step and process peaks. Each comparison used the
[reference protocol below](#single-gpu-reference-run).

| Workload | Atoms | PyTorch | Original JAX | Optimized JAX | vs PyTorch | Peak MiB, PyTorch → optimized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FC update | 16 | 298.56 | 99.94 | 16.60 | 17.98× | 5,914 → 1,482 |
| UVU update | 128 | 193.17 | 45.99 | 21.69 | 8.90× | 3,304 → 1,992 |
| UVU update | 432 | 574.48 | 153.61 | 75.87 | 7.57× | 9,382 → 3,528 |
| FC NVE | 16 | 110.32 | 29.95 | 7.00 | 15.75× | 3,152 → 738 |
| UVU NVE | 128 | 73.61 | 15.51 | 7.97 | 9.24× | 1,842 → 994 |
| UVU NVE | 432 | 202.31 | 49.42 | 23.58 | 8.58× | 6,024 → 2,018 |

With Langevin NVT at 300 K on the 128-atom UVU case, fixed-moment steps
took 70.11 ms with PyTorch and 8.57 ms with optimized JAX. With spin rate
1.5 μB/(eV fs) the times were 356.11 and 32.87 ms. Over 91 frames per
case the largest position and moment differences were 1.78e-15 Å and
2.13e-14 μB against an independent BAOAB and spin integrator.

In a separate 16-atom FC run including initial forces and compilation,
180 NVE steps took 22.36 s on `main` and 41.75 s with optimized JAX.
The full 2,000 steps took 221.30 s and 65.46 s (3.38×). A new JAX process
reusing the compilation cache took 4.29 s for 180 steps. These times
exclude Python startup, model loading and disk output.

### CPU reference run

The following maximum absolute differences were measured on CPU before
the cuEquivariance optimizations, with Python
3.12, PyTorch 2.15.0, e3nn 0.5.9, JAX 0.12.1, e3nn-jax 0.21.0 and JAX-MD
0.2.29. The first six rows cover the four parameterized double-precision
model and loss comparisons. The training rows use two epochs on Fe₂.
The last rows compare every frame of the two 20-step double-precision NVE
tests at 0.723456789 fs, one periodic and one with a changing neighbor list.

| Quantity | Maximum absolute difference |
| --- | ---: |
| Total energy (eV) | 4.44e-16 |
| Force (eV/Å) | 2.35e-17 |
| Magnetic force (eV/μB) | 5.55e-17 |
| Virial (eV) | 2.08e-17 |
| Weighted loss | 1.78e-15 |
| Parameter gradient | 4.44e-16 |
| FC weights, float64 | 4.44e-16 |
| UVU weights, float64 | 1.11e-16 |
| UVU weights, float32 | 5.96e-8 |
| NVE position (Å) | 1.16e-23 |
| NVE momentum (ASE units) | 5.55e-17 |

### Single-GPU reference run

These are measurements of `jax-md` at `23aa546` and `main` at `bfab62c`
on one RTX 4090. Both backends used FP64, the same initial weights and
the same input on the same GPU, in separate processes. The environment
used Python 3.11.18, PyTorch 2.13.0+cu129, e3nn 0.5.9, JAX 0.10.2,
e3nn-jax 0.21.0 and JAX-MD 0.2.29. TF32 and JAX GPU memory preallocation
were disabled.

Each synthetic periodic bcc Fe graph had 58 directed edges per atom at a
5 Å cutoff. The models had three layers, 64 channels and time reversal
enabled. The table gives **PyTorch / JAX** milliseconds per step after
warm-up, taking the median of seven groups. Each group contained ten
optimizer updates or twenty velocity Verlet steps.

| Model and size | Update (ms) | Speedup | NVE (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| FC, 16 atoms | 296.13 / 99.79 | 2.97× | 110.23 / 29.98 | 3.68× |
| UVU, 16 atoms | 175.87 / 11.40 | 15.42× | 64.60 / 4.25 | 15.21× |
| UVU, 128 atoms | 194.13 / 45.43 | 4.27× | 70.40 / 15.97 | 4.41× |
| UVU, 432 atoms | 579.08 / 152.70 | 3.79× | 201.06 / 50.01 | 4.02× |

An update used one preassembled structure, all four loss terms,
gradient clipping, AMSGrad and EMA. It includes transfers to the GPU
and synchronization. Validation, checkpoint synchronization and file I/O
are excluded. The original PyTorch Python training function accepted a
double model and graph directly. Its CLI only exposed FP32.

The NVE comparison used the original PyTorch potential with ASE
`VelocityVerlet` and the JAX potential with `run_md`. Both used fixed
magnetic moments, a 0.5 fs time step, a 0.5 Å skin and host retrieval at
each step. LAMMPS was outside this comparison. With initial forces and
compilation included, 180 steps for 16-atom UVU took 13.46 s in PyTorch
and 18.09 s in JAX. Small systems show the largest steady-state speedups
in this test and can still take longer in short runs. In separate 2,000-step
runs spanning 1 ps, the corresponding times were 132.41 s and 25.91 s for
16 atoms (5.11×) and 144.53 s and 57.59 s for 128 atoms (2.51×).
These times exclude process startup, model loading and disk output.

Across these four FP64 cases the largest absolute differences were
approximately 2.13e-14 eV for the initial total energy, 3.15e-19 eV/Å
for forces and 1.86e-15 for any weight after the first update.
These results describe the tested inputs. For a new model, check the
observables with `--verify-torch` and measure the complete workload.

For Langevin NVT we also compared all 91 frames of 128-atom UVU runs
at 300 K and 0.01 fs⁻¹ friction with fixed moments and with spin
precession (γ = 1.5 μB/(eV fs)). The reference used PyTorch forces,
independent BAOAB and rotation code, and the same random draws. Maximum
position and moment differences were 1.78e-15 Å and 2.13e-14 μB.
