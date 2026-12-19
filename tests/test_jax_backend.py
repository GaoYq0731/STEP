"""Float64 comparisons against STEP itself, including mixed second derivatives."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from step.cli import main
from step.config import DEFAULT_CONFIG
from step.data import collate_graphs
from step.model_for_hub import STEPModel
from step.training import compute_losses, load_checkpoint, predictions_with_derivatives

jax = pytest.importorskip("jax")
pytest.importorskip("e3nn_jax")

from step.jax_backend import JAXModel, as_jax  # noqa: E402
from step.jax_backend.loss import losses  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic"


def _graph(labels=True):
    graph = dict(
        pos=torch.tensor(
            [[0.2, 0.1, -0.3], [1.4, 0.51, 0.63], [-0.8, 1.1, 0.4]], dtype=torch.float64
        ),
        magmoms=torch.tensor(
            [[1.1, -0.3, 0.2], [0.2, 0.6, -1.2], [0.3, -0.4, -0.2]], dtype=torch.float64
        ),
        numbers=torch.tensor([0, 0, 1]),
        edge_index=torch.tensor([[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]]),
        shifts=torch.zeros(6, 3, dtype=torch.float64),
        cell=torch.eye(3, dtype=torch.float64) * 3.2,
        energy=torch.tensor(0.7, dtype=torch.float64),
        forces=torch.randn(3, 3, dtype=torch.float64),
    )
    graph["shifts"][3, 0] = 3.2
    graph["shifts"][5, 0] = -3.2
    if labels:
        graph["magnetic_forces"] = torch.randn(3, 3, dtype=torch.float64)
        graph["virial"] = torch.randn(3, 3, dtype=torch.float64)
    else:
        graph["magmoms"][0].zero_()
        graph["pos"][0, 2] += 0.3
    return graph


def _model(variant, expanded, reversal, lmax):
    return STEPModel(
        num_types=2,
        magnetic_type_indices=[0],
        num_layers=2,
        num_features=3,
        lmax_magnetic=lmax,
        lmax_position=3,
        cutoff=3.0,
        avg_num_neighbors=1.5,
        num_radial_basis=3,
        radial_hidden_dims=[4],
        readout_hidden_dims=[5],
        message_irreps_mode="expanded" if expanded else "same",
        edge_tp=variant,
        enforce_time_reversal=reversal,
        time_reversal_mode="shared_radial" if expanded else "separate",
        element_reference_energies=[-1.2, 0.3],
        energy_scale=2.1,
        magnetic_moment_reference=1.5,
    ).double()


def _compare(actual, expected):
    errors = {}
    assert set(actual) == set(expected)
    for name, value in expected.items():
        ref = value.detach().numpy()
        array = np.asarray(actual[name])
        assert array.dtype == ref.dtype == np.float64
        np.testing.assert_allclose(
            array, ref, rtol=5e-15, atol=5e-15, err_msg=name, equal_nan=False
        )
        errors[name] = np.abs(array - ref).max(initial=0)
    return {name: float(value) for name, value in errors.items()}


@pytest.mark.parametrize(
    "variant,expanded,reversal,lmax,loss_type",
    [
        ("fc", False, True, 1, "mae"),
        ("uvu", True, True, 1, "mse"),
        ("fc", True, False, 2, "mse"),
        ("uvu", False, False, 0, "mae"),
    ],
)
def test_jax_derivatives_and_training_gradients(variant, expanded, reversal, lmax, loss_type):
    torch.manual_seed(331)
    reference = _model(variant, expanded, reversal, lmax)
    batch = collate_graphs([_graph(), _graph(False)])
    settings = dict(
        DEFAULT_CONFIG["training"], loss_type=loss_type, project_magnetic_forces=expanded
    )
    pred = predictions_with_derivatives(reference, batch, create_graph=True)
    target = compute_losses(pred, batch, settings, loss_type, [0], expanded)
    target["total"].backward()
    model, p = JAXModel.from_torch(reference)
    graph = as_jax(batch)
    print("prediction max abs", _compare(jax.jit(model.predict)(p, graph), pred))

    def objective(params):
        metrics = losses(model, params, graph, settings)
        return metrics["total"], metrics

    (_, values), grads = jax.jit(jax.value_and_grad(objective, has_aux=True))(p)
    print("loss max abs", _compare(values, target))
    expected = {key: par.grad for key, par in reference.named_parameters()}
    print("gradient max abs", max(_compare(grads, expected).values()))


@pytest.mark.parametrize(
    "variant,dtype", [("fc", "float64"), ("uvu", "float64"), ("uvu", "float32")]
)
def test_train_evaluate_resume(tmp_path, variant, dtype):
    tol = 5e-15 if dtype == "float64" else 3e-7
    config = yaml.safe_load((EXAMPLE / "config.yaml").read_text())
    config["data"].update(input_path=str(EXAMPLE / "train.extxyz"))
    config["model"]["edge_tp"] = variant
    config["training"].update(backend="jax", dtype=dtype)
    if variant == "uvu":
        config["training"].update(amsgrad=False, weight_decay=0.01, gradient_clip_norm=0.001)
    path = tmp_path / "config.yaml"

    def run(backend, folder):
        path.write_text(yaml.safe_dump(config))
        main(["train", "--config", str(path), "--backend", backend, "--output-dir", str(folder)])
        return torch.load(folder / "last_checkpoint.pth", weights_only=True)

    def verify(actual, expected):
        for key in (
            "history",
            "model_state_dict",
            "optimizer_state_dict",
            "ema_state_dict",
            "shuffle_rng_state",
        ):
            torch.testing.assert_close(actual[key], expected[key], rtol=tol, atol=tol)
        for key, value in expected["scheduler_state_dict"].items():
            saved = actual["scheduler_state_dict"][key]
            if key == "best":
                assert saved == pytest.approx(value, rel=tol, abs=tol)
            else:
                assert saved == value
        print(
            "weight max abs",
            max(
                (v - expected["model_state_dict"][name]).abs().max().item()
                for name, v in actual["model_state_dict"].items()
                if v.numel() and v.is_floating_point()
            ),
        )

    torch_run = run("torch", tmp_path / "torch")
    jax_run = run("jax", tmp_path / "jax")
    verify(jax_run, torch_run)
    best = tmp_path / "jax/best_model.pth"
    assert load_checkpoint(best).energy_scale.dtype == getattr(torch, dtype)
    metrics = {}
    for backend in ("torch", "jax"):
        output = tmp_path / f"{backend}.json"
        main(
            [
                "evaluate",
                "--backend",
                backend,
                "--model",
                str(best),
                "--input",
                str(EXAMPLE / "test.extxyz"),
                "--batch-size",
                "3",
                "--output",
                str(output),
            ]
            + (["--verify-torch"] if backend == "jax" else [])
        )
        report = json.loads(output.read_text())
        metrics[backend] = report["metrics"]
        if backend == "jax":
            errors = report["jax_vs_torch"]["max_abs_error"]
            assert set(errors) == {"atomic_energy", "energy", "forces", "magnetic_forces", "virial"}
            assert max(errors.values()) < tol
    torch.testing.assert_close(metrics["jax"], metrics["torch"], rtol=tol, atol=tol)

    config["training"]["epochs"] = 1
    # Check both directions of the optimizer and EMA bridge, plus JAX-to-JAX.
    run("torch" if dtype == "float32" else "jax", tmp_path / "first")
    config["training"].update(epochs=2, resume_from="first/last_checkpoint.pth")
    resumed = run(
        "torch" if variant == "uvu" and dtype == "float64" else "jax", tmp_path / "resumed"
    )
    verify(resumed, jax_run)


def test_empty_graph_cutoff_padding_and_masks():
    from step.jax_backend.training import _batch

    torch.manual_seed(12)
    model = STEPModel(
        2,
        [],
        cutoff=3.0,
        lmax_position=0,
        num_layers=1,
        num_features=2,
        edge_tp="uvu",
        message_irreps_mode="expanded",
        radial_hidden_dims=[],
        readout_hidden_dims=[],
    ).double()
    potential, params = JAXModel.from_torch(model)
    graph = _graph(False)
    graph["pos"] = torch.tensor([[0, 0, 0], [3, 0, 0], [-4, 0, 0]], dtype=torch.float64)
    graph["shifts"].zero_()
    settings = dict(DEFAULT_CONFIG["training"], loss_type="mse", project_magnetic_forces=True)
    for empty in (False, True):
        if empty:
            graph["edge_index"] = torch.empty(2, 0, dtype=torch.long)
            graph["shifts"] = torch.empty(0, 3, dtype=torch.float64)
        batch = collate_graphs([graph])
        pred = predictions_with_derivatives(model, batch, create_graph=True)
        padded = _batch(batch, potential, jax.devices("cpu")[0])
        values = jax.jit(potential.predict)(params, padded)
        for key in ("atomic_energy", "forces", "magnetic_forces"):
            assert np.count_nonzero(values[key][3:]) == 0
            values[key] = values[key][:3]
        _compare(values, pred)
        for key in ("forces", "virial", "magnetic_forces"):
            assert np.count_nonzero(values[key]) == 0
        target = compute_losses(pred, batch, settings, "mse", [], True)
        model.zero_grad()
        target["total"].backward()
        grads = jax.jit(jax.grad(lambda p: losses(potential, p, padded, settings)["total"]))(params)
        _compare(grads, {k: v.grad for k, v in model.named_parameters()})


def test_default_model_float64():
    # Exercise the production-width tensor paths and full three-layer recursion.
    torch.manual_seed(207)
    reference = STEPModel(num_types=2, magnetic_type_indices=[0, 1]).double()
    graph = collate_graphs([_graph()])
    pred = predictions_with_derivatives(reference, graph, create_graph=False)
    model, p = JAXModel.from_torch(reference)
    print("prediction max abs", _compare(jax.jit(model.predict)(p, as_jax(graph)), pred))


def test_uvu_periodic_float64_update():
    """Exercise all 64 channels and the 128-site gate used by the GPU training JIT."""
    from copy import deepcopy

    from ase.build import bulk
    from ase.neighborlist import neighbor_list

    from step.jax_backend.training import JAXRunner
    from step.training import ExponentialMovingAverage

    rng = np.random.default_rng(108)
    atoms = bulk("Fe", "bcc", a=2.86, cubic=True).repeat((4, 4, 4))
    atoms.positions += rng.normal(0, 0.008, atoms.positions.shape)
    dst, src, images = neighbor_list("ijS", atoms, 5.0)
    n = len(atoms)
    graph = dict(
        numbers=torch.zeros(n, dtype=torch.long),
        pos=torch.from_numpy(atoms.positions),
        cell=torch.from_numpy(atoms.cell.array),
        edge_index=torch.from_numpy(np.stack((dst, src))).long(),
        shifts=torch.from_numpy(images @ atoms.cell.array),
        magmoms=torch.from_numpy(rng.normal(0, 1.1, (n, 3))),
        energy=torch.tensor(-0.2 * n, dtype=torch.float64),
        forces=torch.from_numpy(rng.normal(size=(n, 3))),
        magnetic_forces=torch.from_numpy(rng.normal(size=(n, 3))),
        virial=torch.from_numpy(rng.normal(size=(3, 3))),
    )
    batch = collate_graphs([graph])
    settings = dict(DEFAULT_CONFIG["training"], device="auto")
    torch.manual_seed(708)
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        reference = STEPModel(
            1, [0], edge_tp="uvu", avg_num_neighbors=len(dst) / n, magnetic_moment_reference=3.8
        )
    finally:
        torch.set_default_dtype(dtype)
    model = deepcopy(reference)
    optimizer = torch.optim.Adam(reference.parameters(), amsgrad=True)
    opt = torch.optim.Adam(model.parameters(), amsgrad=True)
    ema = ExponentialMovingAverage(model, settings["ema_decay"])
    runner = JAXRunner(model, opt, ema, settings)
    pred = predictions_with_derivatives(reference, batch, create_graph=True)
    target = compute_losses(pred, batch, settings, settings["loss_type"], [0], False)
    loss = target["total"].item()
    target["total"].backward()
    del pred, target
    torch.nn.utils.clip_grad_norm_(reference.parameters(), settings["gradient_clip_norm"])
    optimizer.step()
    actual = runner.epoch([batch], True, None)
    assert actual["total"] == pytest.approx(loss, abs=5e-15, rel=5e-15)
    print(
        "periodic UVU weight max abs",
        max(
            (p.detach() - r.detach()).abs().max().item()
            for p, r in zip(model.parameters(), reference.parameters(), strict=True)
        ),
    )
    for (name, p), ref in zip(model.named_parameters(), reference.parameters(), strict=True):
        # Adam magnifies gradient discrepancies near its denominator epsilon.
        torch.testing.assert_close(
            p, ref, rtol=5e-15, atol=5e-15, msg=lambda reason: f"{name}\n{reason}"
        )
        torch.testing.assert_close(
            opt.state[p],
            optimizer.state[ref],
            rtol=5e-15,
            atol=5e-15,
            msg=lambda reason: f"{name}\n{reason}",
        )
