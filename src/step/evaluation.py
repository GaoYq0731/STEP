"""Evaluate a STEP checkpoint on labelled structures or saved graphs."""

import argparse
import json
import sys
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import GraphDataset, collate_graphs
from .preprocessing import atoms_to_graph, iter_structures
from .training import (
    _device,
    element_numbers,
    load_model_and_config,
    predictions_with_derivatives,
    project_magnetic_forces,
)


class _Evaluator:
    """Load a checkpoint once and use the same neighbour convention as training."""

    def __init__(self, checkpoint, device="auto", moment_key=None):
        self.device = _device(device)
        model, config = load_model_and_config(checkpoint)
        self.model = model.eval().to(self.device)
        data = config["data"]
        self.project = config["training"].get("project_magnetic_forces", False)
        self.fields = dict(
            cutoff=data.get("graph_cutoff", self.model.cutoff),
            atomic_numbers=element_numbers(config["elements"]),
            magnetic_moment_key=moment_key or data["magnetic_moment_key"],
            magnetic_force_key=data["magnetic_force_key"],
            cell_label_kind=data["cell_label_kind"],
            cell_label_key=data["cell_label_key"],
        )

    @torch.enable_grad()
    def predict_graph(self, graph):
        pred = predictions_with_derivatives(self.model, graph, create_graph=False)
        return {key: value.detach() for key, value in pred.items()}


def _batches(evaluator, path, batch_size, num_workers):
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative")
    manifest = path / "graphs.json"
    if path.is_dir() and (manifest.exists() or any(path.glob("*.pt"))):
        dataset = GraphDataset(path, {"atomic_numbers": evaluator.fields["atomic_numbers"]})
        if manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if saved["cutoff"] < evaluator.model.cutoff:
                raise ValueError("Graph cutoff is smaller than the model cutoff")
        yield from DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_graphs,
            pin_memory=evaluator.device.type == "cuda",
        )
        return
    graphs = (atoms_to_graph(atoms, **evaluator.fields) for _, atoms in iter_structures(path))
    while group := list(islice(graphs, batch_size)):
        yield collate_graphs(group)


def observations(evaluator, batch):
    graph = {k: v.to(evaluator.device) for k, v in batch.items()}
    pred = evaluator.predict_graph(graph)
    counts = torch.bincount(graph["batch"]).float()
    yield "energy_per_atom", graph["energy"] / counts, pred["energy"] / counts
    yield "forces", graph["forces"], pred["forces"]
    mask = (
        torch.isin(graph["numbers"], evaluator.model.embedding.magnetic_type_indices)
        & graph["magnetic_force_mask"]
    )
    if mask.any():
        target, estimate = graph["magnetic_forces"][mask], pred["magnetic_forces"][mask]
        if evaluator.project:
            target = project_magnetic_forces(target, graph["magmoms"][mask])
            estimate = project_magnetic_forces(estimate, graph["magmoms"][mask])
        yield "magnetic_forces", target, estimate
    mask = graph["virial_mask"]
    if mask.any():
        yield "virial", graph["virial"][mask], pred["virial"][mask]


LABELS = {
    "energy_per_atom": ("Energy", "eV/atom"),
    "forces": ("Forces", "eV/Å"),
    "magnetic_forces": ("Magnetic forces", "eV/μB"),
    "virial": ("Virial", "eV"),
}


def _title(key, project):
    title = LABELS[key][0]
    if key == "magnetic_forces":
        title += " (Projected)" if project else " (Full Gradient)"
    return title


def _stats(key, row):
    unit = "m" + LABELS[key][1]
    return "\n".join(f"{k.upper()} = {1000 * row[k]:.3f} {unit}" for k in ("rmse", "mae"))


def _plot(points, report, path, bins=200, colormap="viridis", font_size=10):
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    keys = list(LABELS)[:3]
    if "virial" in points:
        keys.append("virial")
    with plt.rc_context({"font.size": font_size}):
        fig = plt.figure(figsize=(16 * len(keys) / 3, 5.5))
        grid = fig.add_gridspec(2, len(keys), height_ratios=[10, 0.5], hspace=0.5, wspace=0.3)
        try:
            for i, key in enumerate(keys):
                ax = fig.add_subplot(grid[0, i])
                ax.set_title(_title(key, report["project_magnetic_forces"]))
                if key not in points:
                    ax.text(0.5, 0.5, "No labels", ha="center", va="center")
                    ax.set_axis_off()
                    continue
                x, y = points[key]
                extent = None
                if key in ("forces", "magnetic_forces"):
                    limit = max(float(np.percentile(np.abs(x), 99.9)) * 1.1, 1e-5)
                    if key == "forces":
                        limit = min(limit, 15.0)
                    limits = (-limit, limit)
                    extent = limits * 2
                else:
                    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
                    margin = 0.05 * (hi - lo) or 0.1
                    limits = (lo - margin, hi + margin)
                hb = ax.hexbin(
                    x,
                    y,
                    gridsize=bins,
                    cmap=colormap,
                    norm=LogNorm(),
                    mincnt=1,
                    linewidths=0,
                    extent=extent,
                )
                ax.plot(limits, limits, "k--", lw=1, alpha=0.5)
                unit = LABELS[key][1]
                ax.set(
                    xlim=limits,
                    ylim=limits,
                    xlabel=f"Reference ({unit})",
                    ylabel=f"STEP ({unit})",
                    aspect="equal",
                )
                ax.text(
                    0.05,
                    0.95,
                    _stats(key, report["metrics"][key]),
                    transform=ax.transAxes,
                    va="top",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
                )
                if hb.get_array().size:
                    fig.colorbar(
                        hb, cax=fig.add_subplot(grid[1, i]), orientation="horizontal", label="Count"
                    )
            path.parent.mkdir(parents=True, exist_ok=True)
            for suffix in (".png", ".pdf"):
                fig.savefig(path.with_suffix(suffix), dpi=600, bbox_inches="tight")
        finally:
            plt.close(fig)


def evaluate(evaluator, path, plot=None, *, batch_size=1, num_workers=0, **style):
    samples = defaultdict(list)
    for batch in _batches(evaluator, Path(path), batch_size, num_workers):
        for key, target, estimate in observations(evaluator, batch):
            samples[key].append(torch.stack((target.flatten(), estimate.flatten())).cpu().numpy())
    if not samples:
        raise ValueError("No labelled structures found")
    metrics, points = {}, {}
    for key, parts in samples.items():
        x, y = np.concatenate(parts, axis=1)
        parts.clear()
        delta = y - x
        metrics[key] = dict(
            count=delta.size,
            mae=float(np.mean(np.abs(delta))),
            rmse=float(np.sqrt(float(np.mean(delta**2)))),
        )
        if plot:
            points[key] = (x, y)
    report = dict(
        edge_tp=evaluator.model.edge_tp, project_magnetic_forces=evaluator.project, metrics=metrics
    )
    if plot:
        _plot(points, report, Path(plot), **style)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="step-potential evaluate", description=__doc__)
    parser.add_argument("--config", type=Path, help="evaluation YAML file")
    parser.add_argument("--model", type=Path, help="STEP v3 checkpoint")
    parser.add_argument(
        "--input", type=Path, help="extxyz file or directory of structures or graphs"
    )
    parser.add_argument("--device")
    parser.add_argument("--moment-key", help="override the checkpoint's moment field name")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, help="loader processes for saved graphs")
    parser.add_argument("--project-magnetic-forces", action=argparse.BooleanOptionalAction)
    parser.add_argument("--output", type=Path, help="new JSON file (default: stdout)")
    parser.add_argument("--plot", type=Path, help="write both PNG and PDF parity plots")
    args = parser.parse_args(argv)
    cfg = {}
    if args.config:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        base = args.config.resolve().parent
        args.model = args.model or base / cfg["checkpoint_path"]
        args.input = args.input or base / cfg["data_dir"]
        args.plot = args.plot or base / cfg["output_dir"] / cfg.get(
            "output_filename", "final_dpi600.png"
        )
    if not args.model or not args.input:
        parser.error("Provide --model and --input or --config")
    outputs = [args.output] if args.output else []
    if args.plot:
        if args.plot.suffix not in (".png", ".pdf"):
            parser.error("Choose a .png or .pdf filename")
        outputs.extend(args.plot.with_suffix(ext) for ext in (".png", ".pdf"))
    if len(set(p.resolve() for p in outputs)) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("Use new, distinct output paths")
    evaluator = _Evaluator(args.model, args.device or cfg.get("device", "auto"), args.moment_key)
    for key, default in (
        ("batch_size", 64 if args.config else 1),
        ("num_workers", 4 if args.config else 0),
        ("project_magnetic_forces", None),
    ):
        if getattr(args, key) is None:
            setattr(args, key, cfg.get(key, default))
    if args.project_magnetic_forces is not None:
        if not isinstance(args.project_magnetic_forces, bool):
            parser.error("project_magnetic_forces must be true, false or null")
        evaluator.project = args.project_magnetic_forces
    style = {k: cfg[k] for k in ("bins", "colormap", "font_size") if k in cfg}
    report = evaluate(
        evaluator,
        args.input,
        args.plot,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        **style,
    )
    for key, row in report["metrics"].items():
        print(_title(key, evaluator.project), _stats(key, row).replace("\n", ", "), file=sys.stderr)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            print(text, file=handle)
    else:
        print(text)
