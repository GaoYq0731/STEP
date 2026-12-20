"""Configuration loading and validation."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "model": {
        "cutoff": 5.0,
        "cutoff_polynomial_order": 6,
        "num_layers": 3,
        "num_features": 64,
        "lmax_magnetic": 1,
        "lmax_position": 3,
        "num_radial_basis": 8,
        "radial_hidden_dims": [64],
        "readout_hidden_dims": [64],
        "message_irreps_mode": "same",
        "edge_tp": "fc",
        "avg_num_neighbors": 25.0,
        "enforce_time_reversal": True,
        "time_reversal_mode": "separate",
        "magnetic_moment_padding": 1.1,
        "energy_scale": 1.0,
    },
    "data": {
        "split_mode": "random",
        "cell_label_kind": "none",
        "cell_label_key": None,
        "magnetic_moment_key": "magnetic_moment",
        "magnetic_force_key": "magnetic_force",
        "num_workers": 0,
    },
    "training": {
        "seed": 7,
        "validation_fraction": 0.1,
        "loss_type": "mae",
        "project_magnetic_forces": False,
        "batch_size": 4,
        "epochs": 200,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "amsgrad": True,
        "scheduler_factor": 0.5,
        "scheduler_patience": 20,
        "scheduler_min_lr": 1.0e-7,
        "ema_decay": 0.99,
        "gradient_clip_norm": 15.0,
        "energy_weight": 1.0,
        "force_weight": 10.0,
        "virial_weight": 0.1,
        "magnetic_force_weight": 1.0,
        "early_stopping_patience": 30,
        "device": "auto",
        "allow_tf32": False,
        "resume_from": None,
    },
}


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _positive_int(section: Dict[str, Any], name: str, allow_zero: bool = False) -> None:
    value = section[name]
    minimum = 0 if allow_zero else 1
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}")


def graph_cutoff(config):
    radius = float(config["model"]["cutoff"])
    value = config["data"].get("graph_cutoff")
    cutoff = radius if value is None else float(value)
    if not math.isfinite(cutoff) or not cutoff >= radius:
        raise ValueError("data.graph_cutoff must be finite and at least model.cutoff")
    return cutoff


def training_dtype(config):
    settings = config["training"]
    default = "float64" if settings.get("backend") == "jax" else "float32"
    return settings.get("dtype", default)


def validate_training_backend(config):
    settings = config["training"]
    backend = settings.get("backend", "torch")
    if backend not in ("torch", "jax"):
        raise ValueError("training.backend must be torch or jax")
    tp_backend = settings.get("tp_backend", "native")
    if tp_backend not in ("native", "cueq"):
        raise ValueError("training.tp_backend must be native or cueq")
    if tp_backend == "cueq" and backend != "jax":
        raise ValueError("cuEquivariance requires training.backend=jax")


def validate_config(config: Dict[str, Any], *, preprocessed=False) -> None:
    if not isinstance(config.get("elements"), list) or not config["elements"]:
        raise ValueError("elements must be a non-empty list of chemical symbols")
    if len(set(config["elements"])) != len(config["elements"]):
        raise ValueError("elements must not contain duplicates")
    magnetic_elements = config.get("magnetic_elements", config["elements"])
    if not isinstance(magnetic_elements, list):
        raise ValueError("magnetic_elements must be a list of chemical symbols")
    if len(set(magnetic_elements)) != len(magnetic_elements):
        raise ValueError("magnetic_elements must not contain duplicates")
    unknown_magnetic = set(magnetic_elements).difference(config["elements"])
    if unknown_magnetic:
        raise ValueError(
            f"magnetic_elements are not declared in elements: {sorted(unknown_magnetic)}"
        )

    model = config["model"]
    for name in ("num_layers", "num_features", "num_radial_basis", "cutoff_polynomial_order"):
        _positive_int(model, name)
    for name in ("lmax_magnetic", "lmax_position"):
        _positive_int(model, name, allow_zero=True)
    if float(model["cutoff"]) <= 0:
        raise ValueError("model.cutoff must be positive")
    if float(model["avg_num_neighbors"]) <= 0:
        raise ValueError("model.avg_num_neighbors must be positive")
    if float(model["magnetic_moment_padding"]) <= 0:
        raise ValueError("model.magnetic_moment_padding must be positive")
    if model["message_irreps_mode"] not in {"same", "expanded"}:
        raise ValueError("model.message_irreps_mode must be same or expanded")
    if model["edge_tp"] not in {"fc", "uvu"}:
        raise ValueError("model.edge_tp must be fc or uvu")
    if model["time_reversal_mode"] not in {"separate", "shared_radial"}:
        raise ValueError("model.time_reversal_mode must be separate or shared_radial")
    if not isinstance(model["enforce_time_reversal"], bool):
        raise ValueError("model.enforce_time_reversal must be true or false")
    for name in ("radial_hidden_dims", "readout_hidden_dims"):
        values = model[name]
        if not isinstance(values, list) or any(not isinstance(v, int) or v <= 0 for v in values):
            raise ValueError(f"model.{name} must be a list of positive integers")

    data = config["data"]
    split_mode = data["split_mode"]
    if split_mode not in {"random", "explicit"}:
        raise ValueError("data.split_mode must be random or explicit")
    required_paths = (
        ("input_path", "processed_dir")
        if split_mode == "random"
        else (
            "train_input_path",
            "validation_input_path",
            "train_processed_dir",
            "validation_processed_dir",
        )
    )
    graph_cutoff(config)
    if preprocessed:
        required_paths = [key for key in required_paths if key.endswith("processed_dir")]
    missing_paths = [name for name in required_paths if not data.get(name)]
    if missing_paths:
        raise ValueError(f"data.split_mode={split_mode!r} requires: {', '.join(missing_paths)}")
    if data["cell_label_kind"] not in {"virial", "ase_stress", "none"}:
        raise ValueError("data.cell_label_kind must be virial, ase_stress, or none")
    if data["cell_label_kind"] != "none" and not data.get("cell_label_key"):
        raise ValueError("data.cell_label_key is required when cell labels are enabled")

    train = config["training"]
    validate_training_backend(config)
    if training_dtype(config) not in {"float32", "float64"}:
        raise ValueError("training.dtype must be float32 or float64")
    if split_mode == "random" and not 0.0 < float(train["validation_fraction"]) < 1.0:
        raise ValueError("training.validation_fraction must lie strictly between 0 and 1")
    if train["loss_type"] not in {"mae", "mse"}:
        raise ValueError("training.loss_type must be mae or mse")
    if not isinstance(train["project_magnetic_forces"], bool):
        raise ValueError("training.project_magnetic_forces must be true or false")
    for name in ("batch_size", "epochs", "early_stopping_patience"):
        _positive_int(train, name)
    _positive_int(train, "scheduler_patience", allow_zero=True)
    if not 0.0 < float(train["scheduler_factor"]) < 1.0:
        raise ValueError("training.scheduler_factor must lie strictly between 0 and 1")
    if float(train["scheduler_min_lr"]) < 0.0:
        raise ValueError("training.scheduler_min_lr must be non-negative")
    if not 0.0 <= float(train["ema_decay"]) < 1.0:
        raise ValueError("training.ema_decay must lie in [0, 1)")
    if float(train["gradient_clip_norm"]) <= 0.0:
        raise ValueError("training.gradient_clip_norm must be positive")
    if not isinstance(train["amsgrad"], bool):
        raise ValueError("training.amsgrad must be true or false")
    if not isinstance(train["allow_tf32"], bool):
        raise ValueError("training.allow_tf32 must be true or false")


def load_config(path: str, *, preprocessed=False, training_overrides=None) -> Dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    config = _deep_update(copy.deepcopy(DEFAULT_CONFIG), user_config)
    if training_overrides:
        # Validate the effective backend and tensor product implementation together.
        config["training"].update(training_overrides)
    validate_config(config, preprocessed=preprocessed)
    config["_config_dir"] = str(config_path.parent)
    return config


def resolve_path(config: Dict[str, Any], value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(config["_config_dir"]) / path
    return path.resolve()


def public_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return checkpoint-safe configuration without local filesystem locations."""
    data_keys = [
        "split_mode",
        "cell_label_kind",
        "cell_label_key",
        "magnetic_moment_key",
        "magnetic_force_key",
    ]
    if config["data"].get("graph_cutoff") is not None:
        data_keys.append("graph_cutoff")
    return {
        "elements": list(config["elements"]),
        "magnetic_elements": list(config.get("magnetic_elements", config["elements"])),
        "model": copy.deepcopy(config["model"]),
        "training": {
            key: copy.deepcopy(value)
            for key, value in config["training"].items()
            if key not in {"device", "output_dir", "resume_path", "resume_from"}
        },
        "data": {key: copy.deepcopy(config["data"][key]) for key in data_keys},
    }
