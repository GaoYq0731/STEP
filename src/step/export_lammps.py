#!/usr/bin/env python3
"""Export a STEP v3 checkpoint to the existing spin/step LibTorch contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch
import yaml
from ase.data import atomic_numbers
from e3nn import __version__ as e3nn_version
from e3nn.util import jit

from step.model_for_hub import STEPModel


def read_export_config(path):
    """Resolve the two deployment paths relative to the YAML file."""
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"checkpoint_path", "output_path"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError("Export config must contain only checkpoint_path and output_path")
    paths = []
    for key in ("checkpoint_path", "output_path"):
        value = config[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be set to a file path")
        resolved = Path(value).expanduser()
        if not resolved.is_absolute():
            resolved = Path(path).resolve().parent / resolved
        paths.append(resolved.resolve())
    checkpoint, output = paths
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")
    if output.suffix.lower() != ".pt":
        raise ValueError("output_path must name a .pt file, not a directory")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    return checkpoint, output


def load_model(path, weights="ema"):
    if weights not in ("ema", "raw"):
        raise ValueError("weights must be 'ema' or 'raw'")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or (
        checkpoint.get("format") != "STEP" or checkpoint.get("format_version") != 3
    ):
        raise ValueError("Expected a STEP version 3 checkpoint")
    kind = checkpoint.get("checkpoint_kind")
    if kind not in ("model", "training"):
        raise ValueError("Unsupported checkpoint_kind")
    model = STEPModel(**checkpoint["model_init"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    selected = "model_state_dict"
    if kind == "training" and weights == "ema":
        shadow = checkpoint["ema_state_dict"]["shadow"]
        parameters = dict(model.named_parameters())
        if set(shadow) != set(parameters):
            raise ValueError("EMA parameters do not match the model")
        with torch.no_grad():
            for name, parameter in parameters.items():
                if parameter.shape != shadow[name].shape:
                    raise ValueError(f"EMA shape mismatch: {name}")
                parameter.copy_(shadow[name])
        selected = "ema_state_dict.shadow"
    model = model.float().cpu().eval()
    model.requires_grad_(False)  # Input gradients remain enabled.
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Checkpoint contains non-finite weights or buffers")
    elements = checkpoint["model_config"]["elements"]
    if len(elements) != model.num_types or len(set(elements)) != len(elements):
        raise ValueError("Checkpoint elements must be unique and match num_types")
    if any(element not in atomic_numbers or atomic_numbers[element] == 0 for element in elements):
        raise ValueError("Checkpoint contains an unknown chemical element")
    # USER-SPIN-STEP's element_to_number table currently covers H through U.
    if any(atomic_numbers[element] > 92 for element in elements):
        raise ValueError("spin/step supports elements H through U (atomic number <= 92)")
    if not math.isfinite(model.cutoff) or model.cutoff <= 0 or model.num_layers < 1:
        raise ValueError("LAMMPS requires a positive cutoff and at least one message layer")
    if model.avg_num_neighbors <= 0 or not math.isfinite(model.avg_num_neighbors):
        raise ValueError("avg_num_neighbors must be positive and finite")
    if float(model.embedding.magnetic_moment_reference) <= 0:
        raise ValueError("magnetic_moment_reference must be positive")
    metadata = {
        "export_format": "step_spin_lammps",
        "export_version": 1,
        "checkpoint_format_version": 3,
        "checkpoint_kind": kind,
        "weights": selected,
        "model_definition": "STEP_v3",
        "r_max": model.cutoff,
        "num_layers": model.num_layers,
        "num_types": model.num_types,
        "num_features": model.num_features,
        "lmax": model.lmax_magnetic,
        "lmax_magnetic": model.lmax_magnetic,
        "lmax_position": model.lmax_position,
        "message_irreps_mode": model.message_irreps_mode,
        "edge_tp": model.edge_tp,
        "time_reversal_mode": model.time_reversal_mode,
        "enforce_time_reversal": model.enforce_time_reversal,
        "avg_num_neighbors": model.avg_num_neighbors,
        "elements": elements,
        "atom_types_map": {str(atomic_numbers[s]): i for i, s in enumerate(elements)},
        "magnetic_atom_types": model.embedding.magnetic_type_indices.tolist(),
        "S_ref": float(model.embedding.magnetic_moment_reference),
        "energy_scale": float(model.energy_scale),
        "element_reference_energies": model.element_reference_energies.tolist(),
        "project_target_mag_force": False,
        "supports_stress": True,
        "stress_mode": "external_autograd_strain",
        "dtype": "float32",
        "torch_version": str(torch.__version__),
        "e3nn_version": e3nn_version,
        "model_source_sha256": hashlib.sha256(
            Path(__file__).with_name("model_for_hub.py").read_bytes()
        ).hexdigest(),
    }
    return model, metadata


def probe_graph(model, n=4, empty=False, zero_spin=False, periodic=False, beyond=False):
    """Small deterministic graphs; tensor sizes differ from the tracing graph."""
    generator = torch.Generator().manual_seed(73 + n)
    pos = torch.randn(n, 3, generator=generator) * (model.cutoff * 0.12)
    mag = torch.randn(n, 3, generator=generator)
    if zero_spin:
        mag.zero_()
    numbers = torch.arange(n, dtype=torch.long) % model.num_types
    pairs = [] if empty else [(i, j) for i in range(n) for j in range(n) if i != j]
    edges = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
    shifts = torch.zeros(len(pairs), 3)
    if periodic and pairs:
        shifts[0] = torch.tensor([0.2, -0.1, 0.15]) * model.cutoff
        shifts[n - 1] = -shifts[0]
    if beyond and pairs:
        shifts[:, 0] = 2.0 * model.cutoff
    return {"pos": pos, "magmoms": mag, "numbers": numbers, "edge_index": edges, "shifts": shifts}


def observables(model, graph, owned=None):
    pos = graph["pos"].clone().requires_grad_(True)
    mag = graph["magmoms"].clone().requires_grad_(True)
    strain = torch.zeros(3, 3, requires_grad=True)
    deformation = torch.eye(3) + strain
    data = dict(graph, pos=pos @ deformation, magmoms=mag, shifts=graph["shifts"] @ deformation)
    atomic = model(data)
    if atomic.shape != (pos.shape[0], 1):
        raise ValueError("Model must return shape (N, 1)")
    energy = atomic[:owned].sum() if owned is not None else atomic.sum()
    inputs = (pos, mag, strain)
    grads = (
        torch.autograd.grad(energy, inputs, allow_unused=True)
        if energy.requires_grad
        else (None,) * 3
    )
    values = (atomic.detach(),) + tuple(
        -grad.detach() if grad is not None else torch.zeros_like(value)
        for value, grad in zip(inputs, grads)
    )
    if any(not torch.isfinite(value).all() for value in values):
        raise ValueError("Non-finite exported energy or derivative")
    return values


def halo_probe(model):
    """A sparse chain extending beyond one center's L-hop environment."""
    n = 2 * model.num_layers + 5
    generator = torch.Generator().manual_seed(97)
    positions = torch.zeros(n, 3)
    positions[:, 0] = torch.arange(n) * (0.65 * model.cutoff)
    positions[:, 1] = torch.sin(torch.arange(n).float()) * (0.04 * model.cutoff)
    edges = [(i, j) for i in range(n) for j in (i - 1, i + 1) if 0 <= j < n]
    return {
        "pos": positions,
        "magmoms": torch.randn(n, 3, generator=generator),
        "numbers": torch.arange(n, dtype=torch.long) % model.num_types,
        "edge_index": torch.tensor(edges, dtype=torch.long).T.contiguous(),
        "shifts": torch.zeros(len(edges), 3),
    }


def center_graph(graph, center, depth):
    """Build one owned center's graph using spin/step's breadth-first expansion."""
    nodes = [center]
    mapping = {center: 0}
    selected_edges = []
    pairs = graph["edge_index"].T.tolist()
    begin = 0
    for _ in range(depth):
        end = len(nodes)
        for node in nodes[begin:end]:
            for edge, (destination, source) in enumerate(pairs):
                if destination != node:
                    continue
                if source not in mapping:
                    mapping[source] = len(nodes)
                    nodes.append(source)
                selected_edges.append(edge)
        begin = end
    pairs = [(mapping[pairs[e][0]], mapping[pairs[e][1]]) for e in selected_edges]
    local = {
        "pos": graph["pos"][nodes] - graph["pos"][center],
        "magmoms": graph["magmoms"][nodes],
        "numbers": graph["numbers"][nodes],
        "edge_index": torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        "shifts": graph["shifts"][selected_edges],
    }
    return local, nodes


def verify_halo_batches(reference, exported):
    """Compare full-graph derivatives with accumulated owned-center batches."""
    graph = halo_probe(reference)
    expected = observables(reference, graph)
    accumulated = tuple(torch.zeros_like(value) for value in expected)
    for center in range(graph["pos"].shape[0]):
        local, nodes = center_graph(graph, center, reference.num_layers)
        atomic, force, magnetic_force, virial = observables(exported, local, owned=1)
        accumulated[0][center] = atomic[0]
        accumulated[1][nodes] += force
        accumulated[2][nodes] += magnetic_force
        accumulated[3].add_(virial)
    errors = {}
    for label, left, right in zip(
        ("atomic_energy", "force", "magnetic_force", "virial"), expected, accumulated
    ):
        torch.testing.assert_close(right, left, atol=2e-6, rtol=2e-5)
        errors[label] = float((right - left).abs().max())
    return errors


def verify_export(reference, exported):
    report = {}
    cases = {
        "different_size": probe_graph(reference, n=7),
        "periodic_shifts": probe_graph(reference, n=3, periodic=True),
        "isolated": probe_graph(reference, n=1, empty=True),
        "no_edges": probe_graph(reference, n=5, empty=True),
        "zero_spin": probe_graph(reference, n=3, zero_spin=True),
        "outside_cutoff": probe_graph(reference, n=3, beyond=True),
    }
    # Serial LAMMPS maps periodic copies to owned nodes, including self-image edges.
    images = probe_graph(reference, n=2, empty=True)
    images["edge_index"] = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
    images["shifts"] = (
        torch.tensor([[0.7, 0.1, 0.0], [-0.7, -0.1, 0.0], [0.0, 0.7, 0.1], [0.0, -0.7, -0.1]])
        * reference.cutoff
    )
    cases["periodic_self_images"] = images
    for name, graph in cases.items():
        errors = {}
        for owned in (None, 1):  # MPI sums energies of owned centers only.
            left = observables(reference, graph, owned)
            right = observables(exported, graph, owned)
            for label, expected, actual in zip(
                ("atomic_energy", "force", "magnetic_force", "virial"), left, right
            ):
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                errors[label] = max(errors.get(label, 0.0), float((actual - expected).abs().max()))
        report[name] = errors
    report["layer_halo_batches"] = verify_halo_batches(reference, exported)
    return report


def export_model(checkpoint_path, output_path, weights="ema"):
    output = Path(output_path).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    model, metadata = load_model(checkpoint_path, weights)
    # Compile e3nn children before tracing the unchanged Python model forward.
    compiled = jit.compile(model, in_place=False)
    traced = torch.jit.trace(compiled, (probe_graph(model),), strict=False)
    frozen = torch.jit.freeze(traced.eval())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        candidate = Path(temporary) / "model.pt"
        # Python file handles support Unicode paths on Windows as well as Linux.
        with candidate.open("wb") as handle:
            torch.jit.save(frozen, handle, _extra_files={"config.json": json.dumps(metadata)})
        extra = {"config.json": ""}
        with candidate.open("rb") as handle:
            reloaded = torch.jit.load(handle, map_location="cpu", _extra_files=extra).eval()
        if json.loads(extra["config.json"]) != metadata:
            raise ValueError("Embedded metadata failed round-trip verification")
        report = verify_export(model, reloaded)
        # Publish atomically without replacing a file created by another process.
        # The candidate lives under output.parent, so both paths use one filesystem.
        os.link(candidate, output)
    return metadata, report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="step-potential export-lammps", description=__doc__)
    parser.add_argument("-m", "--model", type=Path, help="best_model.pth or last_checkpoint.pth")
    parser.add_argument("-o", "--output", type=Path, help="New TorchScript .pt file")
    parser.add_argument("--config", type=Path, help="YAML with checkpoint_path and output_path")
    parser.add_argument(
        "--report", type=Path, help="Save the numerical verification report as JSON"
    )
    parser.add_argument(
        "--weights",
        choices=("ema", "raw"),
        default="ema",
        help="Training checkpoints use EMA by default; model checkpoints keep their saved weights",
    )
    args = parser.parse_args(argv)
    if args.config is not None:
        if args.model is not None or args.output is not None:
            parser.error("Use either --config or --model/--output")
        args.model, args.output = read_export_config(args.config)
    elif args.model is None or args.output is None:
        parser.error("Provide --config or both --model and --output")
    if args.report is not None:
        report_path = args.report.resolve()
        if report_path in (args.model.resolve(), args.output.resolve()):
            parser.error("--report must differ from the checkpoint and model output")
        if report_path.exists():
            raise FileExistsError(f"Report already exists: {report_path}")
    torch.set_num_threads(1)
    metadata, report = export_model(args.model, args.output, args.weights)
    result = json.dumps(
        {"output": str(args.output.resolve()), "metadata": metadata, "verification": report},
        indent=2,
        ensure_ascii=False,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
