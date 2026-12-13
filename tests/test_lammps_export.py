"""Numerical regression for the real STEP v3 architecture and export contract."""

import copy
import json
import os
import subprocess
import sys

import pytest
import torch
import yaml

from step.config import DEFAULT_CONFIG
from step.export_lammps import export_model, load_model, observables, probe_graph
from step.model_for_hub import STEPModel
from step.training import save_checkpoint

torch.set_num_threads(1)


def checkpoint(
    tmp_path,
    mode="same",
    reversal=True,
    magnetic=(0,),
    lmax=1,
    edge_tp="fc",
    time_reversal_mode="separate",
):
    torch.manual_seed(31)
    model = STEPModel(
        num_types=2,
        magnetic_type_indices=magnetic,
        cutoff=3.2,
        num_layers=2,
        num_features=3,
        lmax_magnetic=lmax,
        lmax_position=2,
        num_radial_basis=3,
        radial_hidden_dims=[4, 5],
        readout_hidden_dims=[4],
        message_irreps_mode=mode,
        enforce_time_reversal=reversal,
        avg_num_neighbors=2.7,
        magnetic_moment_reference=2.3,
        energy_scale=1.7,
        element_reference_energies=[-2.1, 0.7],
        edge_tp=edge_tp,
        time_reversal_mode=time_reversal_mode,
    ).eval()
    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(elements=["Fe", "O"], magnetic_elements=["Fe"])
    config["training"]["project_magnetic_forces"] = True
    path = tmp_path / "best_model.pth"
    save_checkpoint(path, model, config, epoch=1, validation_loss=0.1)
    value = torch.load(path, weights_only=True)
    return path, value, model


@pytest.mark.parametrize(
    "mode,reversal,magnetic,lmax,edge_tp,time_reversal_mode",
    [
        ("same", True, (0,), 1, "fc", "separate"),
        ("expanded", False, (0, 1), 2, "fc", "separate"),
        ("same", False, (), 0, "fc", "separate"),
        ("same", True, (0,), 1, "uvu", "shared_radial"),
        ("expanded", False, (0, 1), 2, "uvu", "separate"),
        ("same", False, (), 0, "uvu", "separate"),
    ],
)
def test_export_dynamic_graphs_and_gradients(
    tmp_path,
    mode,
    reversal,
    magnetic,
    lmax,
    edge_tp,
    time_reversal_mode,
):
    path, _, original = checkpoint(
        tmp_path, mode, reversal, magnetic, lmax, edge_tp, time_reversal_mode
    )
    output = tmp_path / "step.pt"
    metadata, report = export_model(path, output)
    assert set(report) == {
        "different_size",
        "periodic_shifts",
        "isolated",
        "no_edges",
        "zero_spin",
        "outside_cutoff",
        "periodic_self_images",
        "layer_halo_batches",
    }
    assert metadata["atom_types_map"] == {"26": 0, "8": 1}
    assert metadata["r_max"] == 3.2 and metadata["num_layers"] == 2
    assert metadata["edge_tp"] == edge_tp
    assert metadata["time_reversal_mode"] == time_reversal_mode
    # Training projection is a loss choice. Longitudinal dynamics still need full dE/dm.
    assert metadata["project_target_mag_force"] is False
    assert metadata["S_ref"] == pytest.approx(2.3)
    extra = {"config.json": ""}
    with output.open("rb") as handle:
        loaded = torch.jit.load(handle, _extra_files=extra)
    assert json.loads(extra["config.json"]) == metadata
    # LibTorch passes c10::Dict<string, Tensor> and expects a Tensor result.
    schema = loaded.forward.schema
    argument = schema.arguments[1].type
    assert argument.kind() == "DictType"
    assert str(argument.getKeyType()) == "str"
    assert argument.getValueType().kind() == "TensorType"
    assert schema.returns[0].type.kind() == "TensorType"
    assert "prim::PythonOp" not in str(loaded.inlined_graph)
    assert all(op.startswith(("aten::", "prim::")) for op in torch.jit.export_opnames(loaded))
    if reversal:
        graph = probe_graph(original)
        torch.testing.assert_close(loaded(graph), loaded(dict(graph, magmoms=-graph["magmoms"])))
    # Compare derivatives against independently perturbed energies as well.
    graph = probe_graph(original)
    _, forces, magnetic_forces, virial = observables(loaded, graph)
    delta = 0.002
    for field, derivative in (("pos", forces), ("magmoms", magnetic_forces)):
        plus = {key: value.clone() for key, value in graph.items()}
        minus = {key: value.clone() for key, value in graph.items()}
        plus[field][0, 0] += delta
        minus[field][0, 0] -= delta
        estimate = -(loaded(plus).sum() - loaded(minus).sum()) / (2 * delta)
        torch.testing.assert_close(derivative[0, 0], estimate, atol=2e-4, rtol=0.02)
    energies = []
    for sign in (1, -1):
        deformation = torch.eye(3)
        deformation[0, 1] += sign * delta
        data = dict(graph, pos=graph["pos"] @ deformation, shifts=graph["shifts"] @ deformation)
        energies.append(loaded(data).sum())
    estimate = -(energies[0] - energies[1]) / (2 * delta)
    torch.testing.assert_close(virial[0, 1], estimate, atol=2e-4, rtol=0.02)


def test_training_checkpoint_ema_and_raw(tmp_path):
    path, value, original = checkpoint(tmp_path)
    shadow = {
        name: parameter.detach().clone() + 0.05 for name, parameter in original.named_parameters()
    }
    value.update(checkpoint_kind="training", ema_state_dict={"shadow": shadow, "decay": 0.99})
    torch.save(value, path)
    ema, metadata = load_model(path)
    raw, raw_metadata = load_model(path, weights="raw")
    assert metadata["weights"] == "ema_state_dict.shadow"
    assert raw_metadata["weights"] == "model_state_dict"
    for name, parameter in ema.named_parameters():
        torch.testing.assert_close(parameter, shadow[name])
    for name, parameter in raw.named_parameters():
        torch.testing.assert_close(parameter, dict(original.named_parameters())[name])


def test_rejects_incompatible_checkpoint_and_preserves_existing_output(tmp_path):
    path, value, _ = checkpoint(tmp_path)
    value["format_version"] = 2
    torch.save(value, path)
    with pytest.raises(ValueError, match="version 3"):
        load_model(path)
    output = tmp_path / "existing.pt"
    output.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        export_model(path, output)
    assert output.read_bytes() == b"preserve"

    torch.save({"config": {}}, path)
    with pytest.raises(ValueError, match="version 3"):
        load_model(path)


def test_rejects_mismatched_elements_and_ema(tmp_path):
    path, value, _ = checkpoint(tmp_path)
    value["model_config"]["elements"] = ["Fe"]
    torch.save(value, path)
    with pytest.raises(ValueError, match="elements"):
        load_model(path)
    value["model_config"]["elements"] = ["Fe", "O"]
    value.update(checkpoint_kind="training", ema_state_dict={"shadow": {}})
    torch.save(value, path)
    with pytest.raises(ValueError, match="EMA"):
        load_model(path)


def test_rejects_elements_outside_upstream_table(tmp_path):
    path, value, _ = checkpoint(tmp_path)
    value["model_config"]["elements"] = ["Fe", "Np"]
    torch.save(value, path)
    with pytest.raises(ValueError, match="H through U"):
        load_model(path)


def test_cli_uses_installed_model(tmp_path):
    path, _, _ = checkpoint(tmp_path)
    output = tmp_path / "cli.pt"
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "step",
            "export-lammps",
            "--model",
            str(path),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
    )
    report = json.loads(result.stdout)
    assert report["output"] == str(output.resolve())
    assert report["metadata"]["model_definition"] == "STEP_v3"
    assert STEPModel.__module__ == "step.model_for_hub"


def test_cli_accepts_relative_paths_and_writes_report(tmp_path):
    path, _, _ = checkpoint(tmp_path)
    output = tmp_path / "exported model.pt"
    snapshot = tmp_path / "export.yaml"
    snapshot.write_text(
        yaml.safe_dump({"checkpoint_path": path.name, "output_path": output.name}),
        encoding="utf-8",
    )
    report_path = tmp_path / "verification.json"
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "step",
            "export-lammps",
            "--config",
            str(snapshot),
            "--report",
            str(report_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report == json.loads(result.stdout)
    assert output.is_file()


def test_concurrent_output_is_not_overwritten(tmp_path, monkeypatch):
    from step import export_lammps

    path, _, _ = checkpoint(tmp_path)
    output = tmp_path / "step.pt"

    def concurrent_writer(*_args):
        output.write_bytes(b"other export")
        return {}

    monkeypatch.setattr(export_lammps, "verify_export", concurrent_writer)
    with pytest.raises(FileExistsError):
        export_model(path, output)
    assert output.read_bytes() == b"other export"
