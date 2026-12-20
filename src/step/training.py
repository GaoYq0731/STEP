"""Training utilities and the portable STEP checkpoint format."""

from __future__ import annotations

import copy
import random
import warnings
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from ase.data import atomic_numbers as ase_atomic_numbers
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import (
    graph_cutoff,
    public_config,
    resolve_path,
    training_dtype,
    validate_training_backend,
)
from .data import GraphDataset, collate_graphs, fit_element_reference_energies
from .model_for_hub import STEPModel

CHECKPOINT_FORMAT = "STEP"
CHECKPOINT_VERSION = 3


def seed_everything(seed: int) -> None:
    """Seed the host and CUDA generators used by the training workflow."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def element_numbers(symbols: Sequence[str]) -> List[int]:
    try:
        return [int(ase_atomic_numbers[symbol]) for symbol in symbols]
    except KeyError as exc:
        raise ValueError(f"unknown chemical symbol: {exc.args[0]}") from exc


def magnetic_type_indices(symbols: Sequence[str], magnetic_symbols: Sequence[str]) -> List[int]:
    type_by_symbol = {symbol: index for index, symbol in enumerate(symbols)}
    try:
        return [type_by_symbol[symbol] for symbol in magnetic_symbols]
    except KeyError as exc:
        raise ValueError(f"magnetic element is not declared: {exc.args[0]}") from exc


def fit_training_statistics(
    graphs: Sequence[Dict[str, torch.Tensor]],
    num_types: int,
    magnetic_type_indices: Sequence[int],
    magnetic_moment_padding: float,
    fallback_energy_scale: float = 1.0,
    fallback_avg_num_neighbors: float = 1.0,
) -> Dict[str, object]:
    """Fit every data-dependent normalization using the training split only."""
    if not graphs:
        raise ValueError("training statistics require at least one graph")

    references = fit_element_reference_energies(graphs, num_types)
    force_square_sum = torch.zeros((), dtype=torch.float64)
    force_value_count = 0
    edge_count = 0
    atom_count = 0
    maximum_magnetic_moment = 0.0
    magnetic_types_tensor = torch.as_tensor(magnetic_type_indices, dtype=torch.long)

    for graph in graphs:
        forces = graph["forces"].to(torch.float64)
        force_square_sum += forces.square().sum()
        force_value_count += forces.numel()
        atom_count += int(graph["numbers"].numel())
        edge_count += int(graph["edge_index"].shape[1])

        if magnetic_types_tensor.numel() > 0:
            numbers = graph["numbers"].to(torch.long)
            mask = torch.isin(numbers, magnetic_types_tensor)
            if bool(mask.any()):
                moments = graph["magmoms"].to(torch.float64)[mask]
                maximum_magnetic_moment = max(
                    maximum_magnetic_moment,
                    float(moments.norm(dim=-1).max()),
                )

    if force_value_count == 0:
        raise ValueError("training structures do not contain atomic-force values")
    force_rms = float(torch.sqrt(force_square_sum / force_value_count))
    if not np.isfinite(force_rms) or force_rms <= torch.finfo(torch.float64).eps:
        force_rms = float(fallback_energy_scale)
    if force_rms <= 0.0:
        raise ValueError("the fallback energy scale must be positive")

    avg_num_neighbors = edge_count / atom_count if atom_count else 0.0
    if avg_num_neighbors <= 0.0:
        avg_num_neighbors = float(fallback_avg_num_neighbors)
    if avg_num_neighbors <= 0.0:
        raise ValueError("the average-neighbor normalization must be positive")

    magnetic_moment_reference = max(maximum_magnetic_moment * float(magnetic_moment_padding), 1.0)
    return {
        "element_reference_energies": references,
        "energy_scale": force_rms,
        "avg_num_neighbors": avg_num_neighbors,
        "maximum_magnetic_moment": maximum_magnetic_moment,
        "magnetic_moment_reference": magnetic_moment_reference,
    }


def build_model(
    config: Dict[str, object], statistics: Optional[Mapping[str, object]] = None
) -> STEPModel:
    symbols = config["elements"]
    magnetic_symbols = config.get("magnetic_elements", symbols)
    element_numbers(symbols)  # Validate symbols before assigning their ordered type IDs.
    model_config = dict(config["model"])
    padding = float(model_config.pop("magnetic_moment_padding"))
    configured_scale = float(model_config.pop("energy_scale"))
    configured_neighbors = float(model_config.pop("avg_num_neighbors"))
    if statistics is None:
        references = None
        energy_scale = configured_scale
        avg_num_neighbors = configured_neighbors
        magnetic_moment_reference = 1.0
    else:
        references = statistics["element_reference_energies"]
        energy_scale = float(statistics["energy_scale"])
        avg_num_neighbors = float(statistics["avg_num_neighbors"])
        magnetic_moment_reference = float(statistics["magnetic_moment_reference"])
    del padding  # Padding is used while fitting statistics, never inside the model.
    return STEPModel(
        num_types=len(symbols),
        magnetic_type_indices=magnetic_type_indices(symbols, magnetic_symbols),
        element_reference_energies=(
            torch.as_tensor(references).tolist() if references is not None else None
        ),
        energy_scale=energy_scale,
        avg_num_neighbors=avg_num_neighbors,
        magnetic_moment_reference=magnetic_moment_reference,
        **model_config,
    )


class ExponentialMovingAverage:
    """EMA of trainable model parameters with temporary application support."""

    def __init__(self, model: STEPModel, decay: float) -> None:
        if not 0.0 <= float(decay) < 1.0:
            raise ValueError("EMA decay must lie in [0, 1)")
        self.decay = float(decay)
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self.backup: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: STEPModel) -> None:
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                self.shadow[name].mul_(self.decay).add_(parameter.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def store(self, model: STEPModel) -> None:
        if self.backup is not None:
            raise RuntimeError("EMA parameters are already applied")
        self.backup = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def copy_to(self, model: STEPModel) -> None:
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model: STEPModel) -> None:
        if self.backup is None:
            raise RuntimeError("EMA parameters were not stored")
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(self.backup[name])
        self.backup = None

    def state_dict(self) -> Dict[str, object]:
        return {
            "decay": self.decay,
            "shadow": {name: value.detach().clone() for name, value in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.decay = float(state["decay"])
        incoming = state["shadow"]
        if set(incoming) != set(self.shadow):
            raise ValueError("EMA state does not match the current model")
        self.shadow = {
            name: incoming[name].detach().to(value.device, value.dtype).clone()
            for name, value in self.shadow.items()
        }


def aggregate_atomic_energies(
    atomic_energies: torch.Tensor, batch_index: torch.Tensor, graph_count: int
) -> torch.Tensor:
    totals = atomic_energies.new_zeros(graph_count)
    totals.index_add_(0, batch_index, atomic_energies.squeeze(-1))
    return totals


def _loss(prediction: torch.Tensor, target: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "mae":
        return F.l1_loss(prediction, target)
    if loss_type == "mse":
        return F.mse_loss(prediction, target)
    raise ValueError(f"unsupported loss_type: {loss_type!r}")


def _masked_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    if bool(mask.any()):
        return _loss(prediction[mask], target[mask], loss_type)
    return prediction.sum() * 0.0


def project_magnetic_forces(
    forces: torch.Tensor, magmoms: torch.Tensor, epsilon: float = 1.0e-12
) -> torch.Tensor:
    """Remove the component of each magnetic force parallel to its moment."""
    if forces.shape != magmoms.shape or forces.shape[-1] != 3:
        raise ValueError("forces and magmoms must have the same shape (N, 3)")
    unit_moments = magmoms / magmoms.norm(dim=-1, keepdim=True).clamp_min(epsilon)
    parallel = (forces * unit_moments).sum(dim=-1, keepdim=True) * unit_moments
    return forces - parallel


def predictions_with_derivatives(
    model: STEPModel,
    batch: Dict[str, torch.Tensor],
    create_graph: bool,
) -> Dict[str, torch.Tensor]:
    positions = batch["pos"].detach().requires_grad_(True)
    magmoms = batch["magmoms"].detach().requires_grad_(True)
    graph_count = batch["energy"].shape[0]
    strain = positions.new_zeros((graph_count, 3, 3), requires_grad=True)
    atom_strain = strain[batch["batch"]]
    edge_graph = batch["batch"][batch["edge_index"][0]]
    edge_strain = strain[edge_graph]
    strained_positions = positions + torch.einsum("ni,nij->nj", positions, atom_strain)
    strained_shifts = batch["shifts"] + torch.einsum("ei,eij->ej", batch["shifts"], edge_strain)
    model_input = {
        "numbers": batch["numbers"],
        "pos": strained_positions,
        "magmoms": magmoms,
        "edge_index": batch["edge_index"],
        "shifts": strained_shifts,
    }
    atomic_energies = model(model_input)
    total_energies = aggregate_atomic_energies(atomic_energies, batch["batch"], graph_count)
    position_gradient, magnetic_gradient, strain_gradient = torch.autograd.grad(
        total_energies.sum(),
        (positions, magmoms, strain),
        create_graph=create_graph,
        retain_graph=create_graph,
        allow_unused=True,
    )
    if position_gradient is None:
        position_gradient = torch.zeros_like(positions)
    if magnetic_gradient is None:
        magnetic_gradient = torch.zeros_like(magmoms)
    if strain_gradient is None:
        strain_gradient = torch.zeros_like(strain)
    return {
        "atomic_energy": atomic_energies,
        "energy": total_energies,
        "forces": -position_gradient,
        "magnetic_forces": -magnetic_gradient,
        "virial": -strain_gradient,
    }


def compute_losses(
    prediction: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    weights: Dict[str, float],
    loss_type: str,
    magnetic_type_indices: Sequence[int],
    project_magnetic_force_components: bool,
) -> Dict[str, torch.Tensor]:
    atom_counts = torch.bincount(batch["batch"], minlength=batch["energy"].shape[0]).to(
        prediction["energy"].dtype
    )
    per_atom_energy_error = (prediction["energy"] - batch["energy"]) / atom_counts
    energy = _loss(per_atom_energy_error, torch.zeros_like(per_atom_energy_error), loss_type)
    forces = _loss(prediction["forces"], batch["forces"], loss_type)
    virial = _masked_loss(prediction["virial"], batch["virial"], batch["virial_mask"], loss_type)
    predicted_magnetic_forces = prediction["magnetic_forces"]
    target_magnetic_forces = batch["magnetic_forces"]
    if project_magnetic_force_components:
        predicted_magnetic_forces = project_magnetic_forces(
            predicted_magnetic_forces, batch["magmoms"]
        )
        target_magnetic_forces = project_magnetic_forces(target_magnetic_forces, batch["magmoms"])
    magnetic_types = torch.as_tensor(
        magnetic_type_indices, dtype=torch.long, device=batch["numbers"].device
    )
    if magnetic_types.numel() == 0:
        magnetic_atom_mask = torch.zeros_like(batch["numbers"], dtype=torch.bool)
    else:
        magnetic_atom_mask = torch.isin(batch["numbers"], magnetic_types)
    magnetic_force_mask = batch["magnetic_force_mask"] & magnetic_atom_mask
    magnetic_forces = _masked_loss(
        predicted_magnetic_forces,
        target_magnetic_forces,
        magnetic_force_mask,
        loss_type,
    )
    total = (
        float(weights["energy_weight"]) * energy
        + float(weights["force_weight"]) * forces
        + float(weights["virial_weight"]) * virial
        + float(weights["magnetic_force_weight"]) * magnetic_forces
    )
    return {
        "total": total,
        "energy": energy,
        "forces": forces,
        "virial": virial,
        "magnetic_forces": magnetic_forces,
    }


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _move(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _split_indices(
    length: int, validation_fraction: float, seed: int
) -> Tuple[List[int], List[int]]:
    if length < 2:
        raise ValueError("at least two structures are required for train/validation splitting")
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(length, generator=generator).tolist()
    training_count = min(length - 1, max(1, int(length * (1.0 - validation_fraction))))
    return permutation[:training_count], permutation[training_count:]


def _subset(dataset: GraphDataset, indices: Sequence[int]) -> List[Dict[str, torch.Tensor]]:
    return [dataset[index] for index in indices]


def load_graph_splits(
    config: Dict[str, object], seed: int
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    """Load either a reproducible random split or two explicit processed datasets."""
    expected = {
        "atomic_numbers": element_numbers(config["elements"]),
        "cutoff": graph_cutoff(config),
        **{
            key: config["data"][key]
            for key in (
                "magnetic_moment_key",
                "magnetic_force_key",
                "cell_label_kind",
                "cell_label_key",
            )
        },
    }
    if config["data"]["split_mode"] == "random":
        dataset = GraphDataset(resolve_path(config, config["data"]["processed_dir"]), expected)
        train_indices, validation_indices = _split_indices(
            len(dataset), float(config["training"]["validation_fraction"]), seed
        )
        return _subset(dataset, train_indices), _subset(dataset, validation_indices)

    if resolve_path(config, config["data"]["train_processed_dir"]) == resolve_path(
        config, config["data"]["validation_processed_dir"]
    ):
        raise ValueError("Training and validation graphs need separate directories")
    train_dataset = GraphDataset(
        resolve_path(config, config["data"]["train_processed_dir"]), expected
    )
    validation_dataset = GraphDataset(
        resolve_path(config, config["data"]["validation_processed_dir"]), expected
    )
    return (
        _subset(train_dataset, range(len(train_dataset))),
        _subset(validation_dataset, range(len(validation_dataset))),
    )


def _mean_metrics(metric_rows: List[Dict[str, float]]) -> Dict[str, float]:
    return {key: float(np.mean([row[key] for row in metric_rows])) for key in metric_rows[0]}


def _run_epoch(
    model: STEPModel,
    loader: DataLoader,
    device: torch.device,
    weights: Dict[str, float],
    loss_type: str,
    magnetic_type_indices: Sequence[int],
    project_magnetic_force_components: bool,
    optimizer: Optional[torch.optim.Optimizer],
    ema: Optional[ExponentialMovingAverage] = None,
    gradient_clip_norm: Optional[float] = None,
    progress_description: Optional[str] = None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    rows: List[Dict[str, float]] = []
    batches = (
        tqdm(loader, desc=progress_description, leave=False, mininterval=10.0)
        if progress_description is not None
        else loader
    )
    for cpu_batch in batches:
        batch = _move(cpu_batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            prediction = predictions_with_derivatives(model, batch, create_graph=training)
            losses = compute_losses(
                prediction,
                batch,
                weights,
                loss_type,
                magnetic_type_indices,
                project_magnetic_force_components,
            )
            if training:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(gradient_clip_norm))
                optimizer.step()
                if ema is not None:
                    ema.update(model)
        rows.append({key: float(value.detach().cpu()) for key, value in losses.items()})
    return _mean_metrics(rows)


def _model_checkpoint(
    model: STEPModel,
    config: Dict[str, object],
    epoch: int,
    validation_loss: float,
) -> Dict[str, object]:
    return {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_VERSION,
        "checkpoint_kind": "model",
        "model_state_dict": model.state_dict(),
        "model_init": model.initialization_config(),
        "model_config": public_config(config),
        "epoch": int(epoch),
        "validation_loss": float(validation_loss),
    }


def save_checkpoint(
    path: Path,
    model: STEPModel,
    config: Dict[str, object],
    epoch: int,
    validation_loss: float,
) -> None:
    torch.save(_model_checkpoint(model, config, epoch, validation_loss), path)


def _validate_checkpoint(checkpoint: Mapping[str, object]) -> None:
    if (
        checkpoint.get("format") != CHECKPOINT_FORMAT
        or checkpoint.get("format_version") != CHECKPOINT_VERSION
    ):
        raise ValueError(
            f"unsupported checkpoint format; only STEP format version "
            f"{CHECKPOINT_VERSION} is accepted"
        )


def load_checkpoint(path: Path, map_location: Union[str, torch.device] = "cpu") -> STEPModel:
    return load_model_and_config(path, map_location)[0]


def load_model_and_config(path, map_location="cpu"):
    """Restore a model and its portable configuration in a single read."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    _validate_checkpoint(checkpoint)
    dtype = checkpoint["model_state_dict"]["energy_scale"].dtype
    model = STEPModel(**checkpoint["model_init"]).to(dtype=dtype)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint["model_config"]


def _save_training_checkpoint(
    path: Path,
    model: STEPModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    ema: ExponentialMovingAverage,
    config: Dict[str, object],
    epoch: int,
    best: float,
    patience: int,
    history: Dict[str, List[float]],
) -> None:
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_VERSION,
        "checkpoint_kind": "training",
        "shuffle_rng_state": torch.get_rng_state(),
        "model_state_dict": model.state_dict(),
        "model_init": model.initialization_config(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "model_config": public_config(config),
        "epoch": int(epoch),
        "best_validation_loss": float(best),
        "early_stopping_counter": int(patience),
        "history": copy.deepcopy(history),
    }
    torch.save(checkpoint, path)


def _restore_training_checkpoint(
    path: Path,
    model: STEPModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    ema: ExponentialMovingAverage,
    device: torch.device,
) -> Tuple[int, float, int, Dict[str, List[float]]]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    _validate_checkpoint(checkpoint)
    if checkpoint.get("checkpoint_kind") != "training":
        raise ValueError("resume_from must point to a STEP training checkpoint")
    saved_dtype = checkpoint["model_state_dict"]["energy_scale"].dtype
    if saved_dtype != model.energy_scale.dtype:
        raise ValueError(
            f"Resume with --dtype {str(saved_dtype).split('.')[-1]} to match checkpoint precision"
        )
    if checkpoint["model_init"] != model.initialization_config():
        raise ValueError("resume checkpoint model/statistics do not match this training run")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    ema.load_state_dict(checkpoint["ema_state_dict"])
    if "shuffle_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["shuffle_rng_state"].cpu())
    history = checkpoint.get("history", {"train": [], "validation": []})
    return (
        int(checkpoint["epoch"]),
        float(checkpoint["best_validation_loss"]),
        int(checkpoint["early_stopping_counter"]),
        history,
    )


def _plot(history: Dict[str, List[float]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(history["train"], label="train")
    axis.plot(history["validation"], label="validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Weighted loss")
    axis.set_yscale("log")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _empty_history() -> Dict[str, List[float]]:
    return {
        "train": [],
        "validation": [],
        "train_energy": [],
        "validation_energy": [],
        "train_forces": [],
        "validation_forces": [],
        "train_virial": [],
        "validation_virial": [],
        "train_magnetic_forces": [],
        "validation_magnetic_forces": [],
        "learning_rate": [],
    }


def _complete_history(history: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Add detailed metric series missing from older STEP training checkpoints."""
    complete = _empty_history()
    complete.update(history)
    completed_epochs = len(complete["train"])
    for key in complete:
        missing = completed_epochs - len(complete[key])
        if missing > 0:
            complete[key] = [float("nan")] * missing + list(complete[key])
    return complete


def _plot_detailed(history: Dict[str, List[float]], path: Path, loss_type: str) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    panels = (
        ("train", "validation", "Weighted loss", "Weighted loss"),
        ("train_energy", "validation_energy", f"Energy loss ({loss_type.upper()})", "Loss"),
        ("train_forces", "validation_forces", f"Atomic-force loss ({loss_type.upper()})", "Loss"),
        (
            "train_magnetic_forces",
            "validation_magnetic_forces",
            f"Magnetic-force loss ({loss_type.upper()})",
            "Loss",
        ),
        ("train_virial", "validation_virial", f"Virial loss ({loss_type.upper()})", "Loss"),
    )
    for axis, (train_key, validation_key, title, ylabel) in zip(axes.flat, panels):
        train_values = history[train_key]
        validation_values = history[validation_key]
        axis.plot(range(1, len(train_values) + 1), train_values, label="train")
        axis.plot(
            range(1, len(validation_values) + 1),
            validation_values,
            label="validation",
        )
        finite_positive = [
            value
            for value in (*train_values, *validation_values)
            if np.isfinite(value) and value > 0.0
        ]
        if finite_positive:
            axis.set_yscale("log")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", alpha=0.35)
        axis.legend()

    learning_rate_axis = axes.flat[-1]
    learning_rates = history["learning_rate"]
    learning_rate_axis.plot(range(1, len(learning_rates) + 1), learning_rates)
    finite_positive_lr = [value for value in learning_rates if np.isfinite(value) and value > 0.0]
    if finite_positive_lr:
        learning_rate_axis.set_yscale("log")
    learning_rate_axis.set_title("Learning rate")
    learning_rate_axis.set_xlabel("Epoch")
    learning_rate_axis.set_ylabel("Learning rate")
    learning_rate_axis.grid(True, which="both", alpha=0.35)

    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def train(config: Dict[str, object]) -> Path:
    config = copy.deepcopy(config)
    backend = config["training"].setdefault("backend", "torch")
    validate_training_backend(config)
    config["training"]["dtype"] = training_dtype(config)
    dtype = getattr(torch, training_dtype(config))
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    # Keep accuracy comparisons independent from reduced-precision matmul.
    allow_tf32 = bool(config["training"].get("allow_tf32", False))
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    output_dir = resolve_path(config, config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_graphs, validation_graphs = load_graph_splits(config, seed)
    if dtype == torch.float64 and any(
        graph["pos"].dtype == torch.float32 for graph in train_graphs + validation_graphs
    ):
        warnings.warn(
            "Promoting cached float32 data. Use a fresh graph directory for float64 input precision.",
            RuntimeWarning,
            stacklevel=2,
        )
    for graph in train_graphs + validation_graphs:
        for key, tensor in graph.items():
            if tensor.is_floating_point():
                graph[key] = tensor.to(dtype)
    symbols = config["elements"]
    magnetic_types = magnetic_type_indices(symbols, config.get("magnetic_elements", symbols))
    model_section = config["model"]
    statistics = fit_training_statistics(
        train_graphs,
        len(symbols),
        magnetic_types,
        float(model_section["magnetic_moment_padding"]),
        fallback_energy_scale=float(model_section["energy_scale"]),
        fallback_avg_num_neighbors=float(model_section["avg_num_neighbors"]),
    )

    # Initialize directly at the selected precision (including e3nn's Wigner buffers).
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        model = build_model(config, statistics)
    finally:
        torch.set_default_dtype(previous_dtype)
    device = torch.device("cpu") if backend == "jax" else _device(str(config["training"]["device"]))
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
        amsgrad=bool(config["training"]["amsgrad"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(config["training"]["scheduler_factor"]),
        patience=int(config["training"]["scheduler_patience"]),
        min_lr=float(config["training"]["scheduler_min_lr"]),
    )
    ema = ExponentialMovingAverage(model, float(config["training"]["ema_decay"]))
    workers = int(config["data"]["num_workers"])
    loader_options = dict(
        batch_size=int(config["training"]["batch_size"]),
        collate_fn=collate_graphs,
        num_workers=workers,
        # Do not fork the multithreaded JAX runtime on Linux.
        multiprocessing_context="spawn" if backend == "jax" and workers else None,
    )
    train_loader = DataLoader(train_graphs, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_graphs, shuffle=False, **loader_options)
    weights = {
        name: float(config["training"][name])
        for name in (
            "energy_weight",
            "force_weight",
            "virial_weight",
            "magnetic_force_weight",
        )
    }
    loss_type = str(config["training"]["loss_type"])
    project_magnetic_force_components = bool(config["training"]["project_magnetic_forces"])
    saved_config = copy.deepcopy(config)
    saved_config.pop("_config_dir", None)
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(saved_config, handle, sort_keys=False)

    print(
        "Training statistics | "
        f"force_rms={statistics['energy_scale']:.6g} "
        f"avg_neighbors={statistics['avg_num_neighbors']:.6g} "
        f"S_ref={statistics['magnetic_moment_reference']:.6g}"
    )
    best = float("inf")
    patience = 0
    start_epoch = 0
    history = _empty_history()
    resume_from = config["training"].get("resume_from")
    if resume_from:
        resume_path = resolve_path(config, str(resume_from))
        start_epoch, best, patience, history = _restore_training_checkpoint(
            resume_path, model, optimizer, scheduler, ema, device
        )
        history = _complete_history(history)
        print(f"Resumed training after epoch {start_epoch}")

    best_path = output_dir / "best_model.pth"
    last_path = output_dir / "last_checkpoint.pth"
    runner = None
    if backend == "jax":
        from .jax_backend.training import JAXRunner

        runner = JAXRunner(model, optimizer, ema, config["training"])
    tp_label = f" | TP {config['training'].get('tp_backend', 'native')}" if runner else ""
    print(f"Backend {backend} | {dtype} | {runner.device if runner else device}{tp_label}")

    def run_epoch(loader, training, description=None):
        if runner is not None:
            return runner.epoch(loader, training, description)
        return _run_epoch(
            model,
            loader,
            device,
            weights,
            loss_type,
            magnetic_types,
            project_magnetic_force_components,
            optimizer if training else None,
            ema=ema if training else None,
            gradient_clip_norm=float(config["training"]["gradient_clip_norm"]),
            progress_description=description,
        )

    for epoch in range(start_epoch, int(config["training"]["epochs"])):
        train_metrics = run_epoch(train_loader, True, f"Epoch {epoch + 1} [Train]")
        ema.store(model)
        ema.copy_to(model)
        try:
            validation_metrics = run_epoch(validation_loader, False)
            current_lr = float(optimizer.param_groups[0]["lr"])
            history["train"].append(train_metrics["total"])
            history["validation"].append(validation_metrics["total"])
            history["train_energy"].append(train_metrics["energy"])
            history["validation_energy"].append(validation_metrics["energy"])
            history["train_forces"].append(train_metrics["forces"])
            history["validation_forces"].append(validation_metrics["forces"])
            history["train_virial"].append(train_metrics["virial"])
            history["validation_virial"].append(validation_metrics["virial"])
            history["train_magnetic_forces"].append(train_metrics["magnetic_forces"])
            history["validation_magnetic_forces"].append(validation_metrics["magnetic_forces"])
            history["learning_rate"].append(current_lr)
            print(
                f"Epoch {epoch + 1:03d} "
                f"[LR={current_lr:.1e}] | "
                f"Train: {train_metrics['total']:.4f} | "
                f"Val: {validation_metrics['total']:.4f} "
                f"(E:{validation_metrics['energy']:.2e} "
                f"F:{validation_metrics['forces']:.2e} "
                f"V:{validation_metrics['virial']:.2e} "
                f"MF:{validation_metrics['magnetic_forces']:.2e})"
            )
            if validation_metrics["total"] < best:
                best = validation_metrics["total"]
                patience = 0
                save_checkpoint(best_path, model, config, epoch + 1, best)
            else:
                patience += 1
        finally:
            ema.restore(model)

        scheduler.step(validation_metrics["total"])
        _save_training_checkpoint(
            last_path,
            model,
            optimizer,
            scheduler,
            ema,
            config,
            epoch + 1,
            best,
            patience,
            history,
        )
        _plot(history, output_dir / "training_curve.png")
        _plot_detailed(history, output_dir / "training_metrics.png", loss_type)
        if patience >= int(config["training"]["early_stopping_patience"]):
            break

    _plot(history, output_dir / "training_curve.png")
    _plot_detailed(history, output_dir / "training_metrics.png", loss_type)
    return best_path
