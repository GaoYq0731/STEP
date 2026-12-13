# LAMMPS export

```sh
step-potential export-lammps --model results/fc/best_model.pth --output results/fc.pt --report results/export.json
```

The exporter embeds `config.json` in the archive and compares energies and gradients
against the Python model on multiple graphs, including periodic images and empty
neighborhoods. A training checkpoint uses EMA by default, with `--weights raw`
available to select the current parameters.

The model accepts a dictionary of tensors. Supply contiguous zero-based type indices
in the checkpoint element order as `numbers`, positions as `pos`, vector moments
as `magmoms`, a 2 × E destination/source `edge_index` and Cartesian `shifts`.
The output is one energy per atom. The calling code must build periodic neighborhoods,
sum owned atomic energies and differentiate with respect to positions, moments
and strain. LAMMPS deployment requires a compatible spin/step interface and LibTorch
runtime. This package supplies the exporter only. Check the deployed interface against
Python on your own structures before running dynamics. Treat runtime logs, traces and
exported model archives as potentially containing local filenames.
