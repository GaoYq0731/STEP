"""Exercise both architectures using only the installed package."""

import json
import math
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from step.cli import main
from step.config import load_config
from step.fit import _prepare_graphs
from step.training import load_graph_splits


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "examples" / "synthetic",
        tmp_path / "sample input",
        ignore=shutil.ignore_patterns("graphs", "results"),
    )
    path = tmp_path / "sample input" / "config.yaml"
    return path


@pytest.mark.parametrize("variant", ["fc", "uvu"])
def test_installed_workflow(example, variant, tmp_path):
    config = yaml.safe_load(example.read_text(encoding="utf-8"))
    config["model"].pop("edge_tp")
    config["training"]["epochs"] = 1
    example.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / variant
    args = ["train", "--config", str(example), "--output-dir", str(output)]
    if variant == "uvu":
        args.extend(["--edge-tp", "uvu"])
    main(args)
    path = output / "best_model.pth"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    assert saved["model_init"].get("edge_tp", "fc") == variant
    assert str(tmp_path) not in str(saved["model_config"])
    common = ["--model", str(path), "--device", "cpu"]
    main(
        [
            "evaluate",
            *common,
            "--input",
            str(example.parent / "test.extxyz"),
            "--output",
            "metrics.json",
        ]
    )
    report = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert report["edge_tp"] == variant
    metrics = report["metrics"]
    assert "virial" not in metrics
    assert metrics["energy_per_atom"]["count"] == 3
    assert metrics["forces"]["count"] == metrics["magnetic_forces"]["count"] == 18
    assert all(math.isfinite(row["rmse"]) for row in metrics.values())
    with pytest.raises(FileExistsError):
        main(args)


def test_graph_reuse(example):
    config = load_config(str(example))
    _prepare_graphs(config)
    config["model"]["edge_tp"] = "uvu"
    _prepare_graphs(config)
    train, valid = load_graph_splits(config, 7)
    assert (len(train), len(valid)) == (8, 2)
    config["model"]["cutoff"] += 0.1
    with pytest.raises(ValueError, match="cutoff mismatch"):
        load_graph_splits(config, 7)
    (example.parent / "graphs" / ".incomplete").touch()
    with pytest.raises(ValueError, match="Incomplete"):
        _prepare_graphs(config)


def test_changed_data_rejected(example):
    config = load_config(str(example))
    _prepare_graphs(config)
    source = example.parent / "train.extxyz"
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Input changed"):
        _prepare_graphs(config)


def test_explicit_split(example):
    config = load_config(str(example))
    config["data"].update(
        split_mode="explicit",
        train_input_path="train.extxyz",
        validation_input_path="test.extxyz",
        train_processed_dir="a",
        validation_processed_dir="b",
    )
    _prepare_graphs(config)
    train, valid = load_graph_splits(config, 7)
    assert (len(train), len(valid)) == (10, 3)


def test_public_commands():
    from step.cli import COMMANDS

    assert set(COMMANDS) == {"preprocess", "train", "evaluate", "md", "export-lammps"}


def test_separate_preprocessing_and_evaluation(example, tmp_path, capsys):
    config = yaml.safe_load(example.read_text(encoding="utf-8"))
    config["data"]["graph_cutoff"] = 3.0
    example.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="graph_cutoff"):
        main(["preprocess", "--config", str(example)])
    config["data"]["graph_cutoff"] = 4.5
    config["training"]["epochs"] = 1
    example.write_text(yaml.safe_dump(config), encoding="utf-8")
    main(["preprocess", "--config", str(example)])
    graphs = example.parent / "graphs"
    assert json.loads((graphs / "graphs.json").read_text())["cutoff"] == 4.5
    raw = example.parent / config["data"].pop("input_path")
    example.write_text(yaml.safe_dump(config), encoding="utf-8")
    main(["train", "--config", str(example), "--preprocessed", "--output-dir", "run"])
    model = "run/best_model.pth"
    assert torch.load(model, weights_only=True)["model_config"]["data"]["graph_cutoff"] == 4.5
    main(
        [
            "evaluate",
            "--model",
            model,
            "--input",
            str(raw),
            "--batch-size",
            "3",
            "--no-project-magnetic-forces",
            "--output",
            "raw.json",
        ]
    )
    task = dict(
        checkpoint_path=model,
        data_dir=str(graphs),
        output_dir="figures",
        output_filename="test.png",
        batch_size=3,
        num_workers=0,
        project_magnetic_forces=False,
        bins=30,
    )
    Path("eval.yaml").write_text(yaml.safe_dump(task), encoding="utf-8")
    main(["evaluate", "--config", "eval.yaml", "--output", "graphs.json"])
    assert "meV/atom" in capsys.readouterr().err
    report = json.loads(Path("graphs.json").read_text())
    assert report == json.loads(Path("raw.json").read_text())
    assert report["project_magnetic_forces"] is False
    assert Path("figures/test.pdf").read_bytes().startswith(b"%PDF")
    from PIL import Image

    with Image.open("figures/test.png") as img:
        assert round(img.info["dpi"][0]) == 600
    with pytest.raises(SystemExit):
        main(["evaluate", "--config", "eval.yaml"])
