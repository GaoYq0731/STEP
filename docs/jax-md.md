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
  conversion, eV for energy, Å for distance and u for mass. The CLI uses
  ASE neighbor lists to include multiple periodic images, self images and
  triclinic or partially periodic cells. It rebuilds at half the skin
  displacement. `--skin 0` rebuilds every step. The default skin is 0.5 Å.
- Moments remain fixed by default. A nonzero `--spin-rate` supplies the
  signed coefficient γ in μB/(eV fs) for
  `dM/dt = γ M × F_m`, with `F_m = -∂E/∂M`. A midpoint Cayley rotation
  advances the spins half a step on each side of the lattice step,
  preserving each moment length. The coefficient is system dependent.
  This option models precession with no magnetic damping or spin thermostat.
  Check convergence with decreasing time step for the chosen coefficient.

```sh
step-potential md --model results/jax/best_model.pth --input examples/synthetic/test.extxyz --output results/jax/nvt.extxyz --ensemble nvt --temperature-K 300 --friction 0.01 --seed 7 --steps 100 --dt-fs 0.5 --every 10
```

## Use the potential inside JAX-MD

For a single minimum-image box, `make_energy_fn` accepts JAX-MD Dense,
Sparse or OrderedSparse neighbors. Without `neighbor` it evaluates all
distinct pairs. Supply STEP type indices in checkpoint order. This example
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
                                dr_threshold=0.3, format=partition.Sparse)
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
PyTorch magnetic forces. These are matched-input and short-trajectory
checks. Floating-point reduction order, optimization decisions and chaotic
dynamics can amplify small differences over long runs. Integration error
and error against physical reference data are separate from backend parity.

### CPU reference run

The following maximum absolute differences were measured on CPU with Python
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
