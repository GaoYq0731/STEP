"""Create an isolated run directory and start STEP training."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import torch

from step.config import graph_cutoff, load_config, resolve_path, training_dtype
from step.data import GraphDataset
from step.preprocessing import preprocess_dataset
from step.training import element_numbers, train


def _prepare_graphs(config):
    data = config["data"]
    prefixes = ("",) if data["split_mode"] == "random" else ("train_", "validation_")
    paths = [
        (
            resolve_path(config, data[p + "input_path"]),
            resolve_path(config, data[p + "processed_dir"]),
        )
        for p in prefixes
    ]
    if len(paths) == 2:
        if paths[0][0] == paths[1][0]:
            raise ValueError("Training and validation inputs must be distinct")
        if paths[0][1] == paths[1][1]:
            raise ValueError("Training and validation graphs need separate directories")
    for source, destination in paths:
        fields = dict(
            cutoff=graph_cutoff(config),
            atomic_numbers=element_numbers(config["elements"]),
            magnetic_moment_key=data["magnetic_moment_key"],
            magnetic_force_key=data["magnetic_force_key"],
            cell_label_kind=data["cell_label_kind"],
            cell_label_key=data["cell_label_key"],
        )
        preprocess_dataset(
            input_path=source,
            output_dir=destination,
            dtype=getattr(torch, training_dtype(config)),
            **fields,
        )
        GraphDataset(destination, fields)


def preprocess_main(argv=None):
    parser = argparse.ArgumentParser(
        prog="step-potential preprocess", description="Build graph files from labelled structures"
    )
    parser.add_argument("--config", required=True, help="training YAML file")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.dtype:
        config["training"]["dtype"] = args.dtype
    _prepare_graphs(config)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="step-potential train", description="Run one timestamped STEP training job"
    )
    parser.add_argument("--config", required=True, help="training YAML file")
    parser.add_argument(
        "--output-dir",
        help="exact run directory; otherwise a timestamped directory is created",
    )
    parser.add_argument("--edge-tp", choices=("fc", "uvu"), help="override model.edge_tp")
    parser.add_argument("--device", help="override training.device")
    parser.add_argument("--backend", choices=("torch", "jax"), help="override training.backend")
    parser.add_argument(
        "--tp-backend", choices=("native", "cueq"), help="JAX tensor product implementation"
    )
    parser.add_argument("--dtype", choices=("float32", "float64"), help="override training.dtype")
    parser.add_argument(
        "--preprocessed",
        action="store_true",
        help="use existing graph files without reading raw structures",
    )
    args = parser.parse_args(argv)

    fields = ("device", "backend", "tp_backend", "dtype")
    overrides = {key: getattr(args, key) for key in fields if getattr(args, key) is not None}
    config = load_config(args.config, preprocessed=args.preprocessed, training_overrides=overrides)
    if args.edge_tp:
        config["model"]["edge_tp"] = args.edge_tp
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        base_dir = resolve_path(config, config["training"].get("output_dir", "results"))
        output_dir = base_dir / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"training run directory is not empty: {output_dir}")
    if not args.preprocessed:
        _prepare_graphs(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    config["training"]["output_dir"] = str(output_dir)

    resume_from = config["training"].get("resume_from")
    if resume_from:
        resume_path = resolve_path(config, str(resume_from))
        previous_best = resume_path.parent / "best_model.pth"
        current_best = output_dir / "best_model.pth"
        if previous_best.is_file() and previous_best.resolve() != current_best.resolve():
            shutil.copy2(previous_best, current_best)

    print("Edge tensor product:", config["model"]["edge_tp"])
    checkpoint = train(config)
    print(f"Best checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
