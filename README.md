<p align="center">
  <img src="docs/assets/step-logo.png" alt="STEP in yellow clay letters on purple steps" width="400">
</p>

# STEP: Spin Tensor Equivariant Potential

[中文快速入门](docs/quickstart.zh-CN.md) · [Training and evaluation](docs/training.md) · [JAX training and JAX-MD](docs/jax-md.md) · [LAMMPS export](docs/export.md)

STEP is an SO(3)-equivariant interatomic potential for magnetic materials.
It represents the total energy as a sum of atomic contributions that depend on
chemical species, atomic positions and vector magnetic moments. Differentiating
the energy gives atomic forces, magnetic forces and the cell virial.

The energy is invariant under joint rotations of positions and magnetic moments.
The `model.enforce_time_reversal` option also enforces invariance under reversal
of all magnetic moments.

## Installation

STEP requires Python 3.10 or later and a TorchScript-compatible PyTorch (2.6–2.15). For GPU training,
install a CUDA build of PyTorch compatible with your system first.

From the repository root, run

```sh
python -m pip install .
step-potential --help
```

The same commands are available through `python -m step`.

## Choosing a backend

PyTorch is the default for training and evaluation. Existing configurations
work without JAX. Use the same checkout for all three options.

| Backend | Installation from source | Flags for `train` and `evaluate` |
| --- | --- | --- |
| PyTorch (default) | `python -m pip install .` | None, or `--backend torch` |
| JAX | `python -m pip install ".[jax]"` | `--backend jax` |
| JAX with cuEquivariance | [Install the matching CUDA operators](docs/jax-md.md#cuequivariance) | `--backend jax --tp-backend cueq` |

For a like-for-like training comparison, set the same `--dtype` on both
backends and build fresh graphs at that precision. PyTorch defaults to
`float32` and JAX to `float64`.
To reproduce the original PyTorch-only code, use the
[`pytorch-original` tag](https://github.com/GaoYq0731/STEP/tree/pytorch-original).

## Quick start

The [synthetic Fe₂ dataset](examples/synthetic/) contains ten structures for
training and validation and three for testing. A harmonic bond and an isotropic
spin interaction provide the reference energies and forces. This example tests
the implementation only.

### Training

```sh
step-potential train --config examples/synthetic/config.yaml --output-dir results/fc
```

STEP builds the neighbor graphs on the first run and trains for two epochs on
the CPU with this configuration. Each run requires a new or empty output directory.
To build graphs separately, run `step-potential preprocess --config examples/synthetic/config.yaml`
and add `--preprocessed` to the training command. Set `data.graph_cutoff` to
use a larger neighbor list than the model cutoff.

| Checkpoint | Contents |
| --- | --- |
| `best_model.pth` | Exponential moving average weights from the epoch with the lowest validation loss |
| `last_checkpoint.pth` | Model and optimizer state, learning rate schedule and training history for resuming training |

### Evaluation

```sh
step-potential evaluate --model results/fc/best_model.pth --input examples/synthetic/test.extxyz
```

STEP reports the mean absolute error (MAE) and root mean square error (RMSE)
for energy per atom, atomic forces and any available magnetic force or virial
labels. Add `--output results/fc/metrics.json` to save the metrics or
`--plot results/fc/parity.png` to save density plots as a 600 dpi PNG and a PDF.
For preprocessed test data, pass the graph directory to `--input` and set
`--batch-size` and `--num-workers`, or use an [evaluation YAML](configs/evaluate.yaml).

### JAX training and JAX-MD

The optional JAX backend trains and evaluates FC and UVU potentials with
the same STEP v3 checkpoints. JAX training and MD default to float64.

```sh
python -m pip install ".[jax]"
step-potential train --backend jax --config examples/synthetic/config.yaml --output-dir results/jax
step-potential evaluate --backend jax --verify-torch --model results/jax/best_model.pth --input examples/synthetic/test.extxyz
step-potential md --model results/jax/best_model.pth --input examples/synthetic/test.extxyz --steps 100 --dt-fs 0.5 --temperature-K 300 --output results/jax/nve.extxyz
```

For a spin–lattice dynamics loop, [the JAX-SMD interface](docs/jax-md.md#jax-smd-interface)
returns energy, atomic forces and magnetic forces from positions and moments.
For GPU acceleration, install [cuEquivariance](docs/jax-md.md#cuequivariance)
and pass `--tp-backend cueq` on the CLI or `tp_backend="cueq"` to `load_potential`.
The [two-layer example](examples/synthetic/jax-2x32.yaml) uses 32 channels.
See the [JAX guide](docs/jax-md.md) for graph precision, backend comparisons,
NVE, Langevin NVT, spin precession and the JAX-MD energy function.
The [SIB spin thermostats](docs/jax-md.md#sib-spin-thermostats) support both
fixed and fluctuating moment lengths, with an independent lattice temperature.

### LAMMPS export

```sh
step-potential export-lammps --model results/fc/best_model.pth --output results/fc.pt --report results/export.json
```

The exporter compares the TorchScript model's energies and gradients with those
of the Python model and writes the verification results to `results/export.json`.
To use the exported `.pt` model in LAMMPS, build LAMMPS with the `USER-SPIN-STEP`
interface from [Spin-MLIPs](https://github.com/luowh35/spin-mlips) and a compatible
LibTorch runtime, then select `pair_style spin/step` in your input script.

## Model architecture

The `model.edge_tp` setting selects the tensor product used to construct edge messages.

| Setting | Edge tensor product |
| --- | --- |
| `fc` (default) | Fully connected tensor product with channel mixing on each edge |
| `uvu` | Channel-preserving tensor product with channel mixing after neighbor aggregation |

UVU uses fewer edge-dependent weights but can increase the message dimension.
The two architectures share the same input graphs and require separate training
because their parameter shapes differ. Evaluation and export recover the
architecture from the checkpoint.

To train UVU on the same dataset, override `model.edge_tp` on the command line.

```sh
step-potential train --config examples/synthetic/config.yaml --edge-tp uvu --output-dir results/uvu
step-potential evaluate --model results/uvu/best_model.pth --input examples/synthetic/test.extxyz
```

## Data format

Training and evaluation read extended XYZ files. Each structure must include
atomic species, positions, three-component magnetic moments, total energy and
atomic forces. Use zero moment vectors for nonmagnetic atoms. Magnetic forces
and cell labels (virial or stress) are optional.

See the [sample structures](examples/synthetic/train.extxyz) and
[configuration template](configs/example.yaml) for the input format.
The [training guide](docs/training.md) covers units, sign conventions, dataset
splits, graph caching and checkpoint recovery.

## Development

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check src tests
```

## Citation

If you use STEP in your research, please cite the following work.

*STEP: Spin Tensor Equivariant Potential for Data-Efficient Learning of Magnetic Potential Energy Surfaces*.

## License

[MIT License](LICENSE) · Copyright (c) 2026 The STEP Authors
