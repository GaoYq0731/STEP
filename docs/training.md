# Training and evaluation

## Prepare extended XYZ files

Each frame should include atomic symbols, Cartesian positions, periodic flags and
cell vectors where appropriate. Keep one consistent unit system from training to
evaluation and export. The examples use the following units.

| Field | Shape | Unit | When required |
| --- | --- | --- | --- |
| Positions | N × 3 | Å | Always |
| `magnetic_moment` | N × 3 | μB | Always, use zero vectors for nonmagnetic sites |
| `energy` | Scalar | eV | Training and evaluation, total per structure |
| `forces` | N × 3 | eV/Å | Training and evaluation, negative spatial gradient |
| `magnetic_force` | N × 3 | eV/μB | Optional, negative gradient with respect to moments |
| `virial` | 3 × 3 or 6 | eV | Optional, negative homogeneous strain derivative |
| `stress` | 3 × 3 or 6 | eV/Å³ | Optional alternative using the ASE sign convention |

See [the synthetic input](../examples/synthetic/train.extxyz). Store vector
fields as per-atom arrays. Rename custom fields using `data.magnetic_moment_key`
and `data.magnetic_force_key`. Collinear moments still require three components.

Use `cell_label_kind: none` to disable cell labels. For virials use `virial` with
`cell_label_key: virial`. For ASE stress use `ase_stress` and `cell_label_key: stress`.
STEP converts stress to virial by multiplying by minus the cell volume. Six-component
inputs follow xx, yy, zz, yz, xz, xy. Missing optional labels are masked per frame.
Check the actual field names before interpreting a zero training loss for an optional
label. Magnetic-force errors include only sites selected by `magnetic_elements`.
When `training.project_magnetic_forces` is true, both reference and predicted
magnetic forces are projected perpendicular to the moments in training and evaluation.
The exported model retains full energy derivatives.

## Specify a split

Paths inside YAML are relative to the YAML file. Command-line paths are relative
to the working directory. Declare every species in `elements` in a fixed order, and
list the magnetic subset under `magnetic_elements`. Training fits elemental reference
energies, force scale, neighbor statistics and magnetic normalization on the training
split. Each declared species must occur there.

The [example](../configs/example.yaml) uses a random split of one file or a directory
of XYZ files. Set a fixed seed and `validation_fraction`. To use an existing split,
replace the data section with the following block, adjusting paths and label keys.

```yaml
data:
  split_mode: explicit
  train_input_path: train.extxyz
  validation_input_path: valid.extxyz
  train_processed_dir: graphs/train
  validation_processed_dir: graphs/valid
  magnetic_moment_key: magnetic_moment
  magnetic_force_key: magnetic_force
  cell_label_kind: none
```

Reserve a separate test set. Keep correlated frames from one trajectory together
when the goal is generalization to other trajectories.

```sh
step-potential train --config configs/example.yaml --device auto --output-dir results/fc
step-potential evaluate --model results/fc/best_model.pth --input data/test.extxyz --output results/metrics.json
```

Training creates the graph directory automatically. On subsequent runs it checks
a SHA-256 digest of the ordered input contents and validates the cutoff, element
order, label mapping and graph count. Keep the XYZ files available. For new data or
changed graph settings, set a new `processed_dir` (or new explicit split directories).
FC and UVU can share graphs. Only use trusted graphs and checkpoint files.

### Build graphs separately

```sh
step-potential preprocess --config configs/example.yaml
step-potential train --config configs/example.yaml --preprocessed --output-dir results/run2
```

`data.graph_cutoff` defaults to `model.cutoff`. For a 10 Å neighbor list and a
7 Å interaction radius, set these to 10 and 7 respectively. All graph edges
contribute to the mean neighbor count used for normalization. Keep both radii
fixed when reproducing a run.

With `--preprocessed`, raw input paths are optional and the input digest is
not checked. STEP checks graph metadata when available. For older directories
containing only `.pt` files, verify the element order, cutoff and label mapping
yourself. To prepare a test set, use a separate configuration with
`split_mode: random`, the test input and a new graph directory. Preprocessing
converts all frames. Splitting happens only during training.

## Model and restart settings

- Set `model.edge_tp` to `fc` or `uvu`. The command-line `--edge-tp` takes precedence.
- `model.enforce_time_reversal` defaults to true. With this enabled, `separate`
  evaluates the two moment orientations independently. `shared_radial` reuses
  distance-dependent radial weights. Select it with `model.time_reversal_mode`.
- Set `training.device` to `cpu`, `cuda`, `cuda:0` or `auto`. The synthetic example selects CPU.
- Set `training.backend` to `torch` (default) or `jax`. Override `training.dtype`
  with `--dtype float32` or `--dtype float64`. See [JAX and JAX-MD](jax-md.md)
  for matched precision and verification.
- For JAX with [cuEquivariance](jax-md.md#cuequivariance), set
  `training.tp_backend: cueq` or pass `--tp-backend cueq`. The
  [two-layer example](../examples/synthetic/jax-2x32.yaml) uses this option.
- Without `--output-dir`, training creates a timestamped subdirectory under
  `training.output_dir`. The default base is `results` next to the YAML.
- For evaluation and export use `best_model.pth`, selected by validation loss with exponential
  moving average weights. To resume training, point `training.resume_from` at
  `last_checkpoint.pth`, keep its companion best model nearby, increase the total
  epoch count and choose a fresh output directory. Keep the architecture, seed,
  split and normalization unchanged. Resume restores optimizer and scheduler state.
  New checkpoints save the CPU shuffle RNG state. Older files lack this state,
  so their batch order may differ after resuming.

## Evaluation

Evaluate `best_model.pth` on a separate labelled XYZ file or directory. Use the same
field names as training. The `--moment-key` option overrides the moment field name.
Energy errors use one value per structure after dividing by its atom count.
Force, magnetic-force and virial errors use individual labelled components.
Each metric includes the count, MAE and RMSE. JSON uses the units in the table
above. The terminal summary and plot annotations use meV in place of eV.
Evaluation collects labelled values and predictions in memory.

```sh
step-potential evaluate --config configs/evaluate.yaml
step-potential evaluate --model results/fc/best_model.pth --input graphs/test --batch-size 64 --num-workers 4
```

Set `data_dir` in the [evaluation YAML](../configs/evaluate.yaml) to an XYZ file
or a directory of XYZ files or saved graphs. Workers load saved graphs only.
Command-line options take precedence. Use `--project-magnetic-forces` for
transverse components or `--no-project-magnetic-forces` for full gradients.
The default (`null` in YAML) follows the checkpoint.

The YAML command and `--plot` both write a 600 dpi PNG and a vector PDF.
Choose a fresh filename stem. Force panels use the 99.9th percentile of absolute
reference components with a 10% margin and an atomic force limit of 15 eV/Å.
All labelled components contribute to the metrics, including points outside the plot.
