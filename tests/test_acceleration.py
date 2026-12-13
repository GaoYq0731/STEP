"""Physical and numerical regressions for both tensor product variants."""

import copy

import pytest
import torch
import yaml
from ase import Atoms
from ase.neighborlist import neighbor_list
from e3nn import o3

from step.config import load_config
from step.model_for_hub import STEPLayer, STEPModel, edge_so3_irreps, so3_irreps
from step.training import load_checkpoint, predictions_with_derivatives, train


def model_for_test(edge_tp, reversal_mode="separate", message_mode="same"):
    torch.manual_seed(17)
    return STEPModel(
        num_types=2,
        magnetic_type_indices=[0, 1],
        cutoff=2.5,
        num_layers=2,
        num_features=3,
        lmax_magnetic=1,
        lmax_position=2,
        num_radial_basis=3,
        radial_hidden_dims=[5],
        readout_hidden_dims=[4],
        message_irreps_mode=message_mode,
        edge_tp=edge_tp,
        enforce_time_reversal=True,
        time_reversal_mode=reversal_mode,
    ).double()


def batch_graph(atoms):
    i, j, s = neighbor_list("ijS", atoms, 2.5)
    n = len(atoms)
    return {
        "pos": torch.tensor(atoms.positions, dtype=torch.float64),
        "magmoms": torch.tensor(atoms.get_array("spin"), dtype=torch.float64),
        "numbers": torch.tensor(atoms.numbers % 2, dtype=torch.long),
        "edge_index": torch.tensor([i.tolist(), j.tolist()], dtype=torch.long),
        "shifts": torch.tensor(s @ atoms.cell.array, dtype=torch.float64),
        "batch": torch.zeros(n, dtype=torch.long),
        "energy": torch.zeros(1, dtype=torch.float64),
    }


@pytest.fixture
def atoms():
    a = Atoms("FeO", positions=[[0.1, 0.2, 0.3], [1.2, 1.3, 0.8]], cell=[2.8, 3.0, 3.2], pbc=True)
    a.set_array("spin", torch.tensor([[0.8, -0.2, 0.4], [0.1, 0.5, -0.3]]).numpy())
    return a


@pytest.mark.parametrize("edge_tp", ["fc", "uvu"])
@pytest.mark.parametrize("message_mode", ["same", "expanded"])
def test_symmetries_derivatives_extensivity(edge_tp, message_mode, atoms):
    model = model_for_test(edge_tp, "shared_radial", message_mode)
    batch = batch_graph(atoms)
    pred = predictions_with_derivatives(model, batch, create_graph=False)
    rotation = o3.rand_matrix(dtype=torch.float64)
    rotated = dict(
        batch,
        pos=batch["pos"] @ rotation.T,
        magmoms=batch["magmoms"] @ rotation.T,
        shifts=batch["shifts"] @ rotation.T,
    )
    rot = predictions_with_derivatives(model, rotated, create_graph=False)
    torch.testing.assert_close(rot["energy"], pred["energy"], atol=1e-8, rtol=1e-6)
    for field in ("forces", "magnetic_forces"):
        torch.testing.assert_close(rot[field], pred[field] @ rotation.T, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(
        rot["virial"], rotation @ pred["virial"] @ rotation.T, atol=1e-8, rtol=1e-6
    )
    inv = predictions_with_derivatives(model, dict(batch, magmoms=-batch["magmoms"]), False)
    for field in ("energy", "forces", "virial", "magnetic_forces"):
        sign = -1 if field == "magnetic_forces" else 1
        torch.testing.assert_close(inv[field], sign * pred[field], atol=1e-10, rtol=1e-8)
    supercell = batch_graph(atoms.repeat((2, 2, 1)))
    sup = predictions_with_derivatives(model, supercell, False)
    torch.testing.assert_close(sup["energy"], 4 * pred["energy"], atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(sup["virial"], 4 * pred["virial"], atol=1e-8, rtol=1e-6)
    for field in ("forces", "magnetic_forces", "atomic_energy"):
        torch.testing.assert_close(sup[field], pred[field].repeat((4, 1)), atol=1e-8, rtol=1e-6)

    delta = 1e-5
    for key, force in (("pos", "forces"), ("magmoms", "magnetic_forces")):
        plus, minus = batch[key].clone(), batch[key].clone()
        plus[0, 0] += delta
        minus[0, 0] -= delta
        estimate = -(
            model(dict(batch, **{key: plus})).sum() - model(dict(batch, **{key: minus})).sum()
        ) / (2 * delta)
        torch.testing.assert_close(estimate, pred[force][0, 0], atol=1e-8, rtol=1e-5)
    energies = []
    for sign in (1, -1):
        strain = torch.eye(3, dtype=torch.float64)
        strain[0, 1] += sign * delta
        energies.append(
            model(dict(batch, pos=batch["pos"] @ strain, shifts=batch["shifts"] @ strain)).sum()
        )
    torch.testing.assert_close(
        -(energies[0] - energies[1]) / (2 * delta), pred["virial"][0, 0, 1], atol=1e-8, rtol=1e-5
    )


@pytest.mark.parametrize("edge_tp", ["fc", "uvu"])
def test_shared_radial_same_weights_and_double_backward(edge_tp, atoms):
    separate = model_for_test(edge_tp)
    shared = copy.deepcopy(separate)
    shared.time_reversal_mode = "shared_radial"
    batch = batch_graph(atoms)
    results = []
    gradients = []
    for model in (separate, shared):
        result = predictions_with_derivatives(model, batch, create_graph=True)
        loss = sum(
            result[key].square().mean() for key in ("energy", "forces", "magnetic_forces", "virial")
        )
        loss.backward()
        results.append(result)
        gradients.append([p.grad for p in model.parameters()])
    for key in results[0]:
        torch.testing.assert_close(results[0][key], results[1][key], atol=1e-10, rtol=1e-8)
    assert any(g is not None and g.abs().max() > 0 for g in gradients[0])
    for left, right in zip(*gradients):
        assert (left is None) == (right is None)
        if left is not None:
            assert torch.isfinite(left).all() and torch.isfinite(right).all()
            torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("width,lmax,position,paths", [(64, 1, 3, 6), (8, 2, 2, 15)])
def test_radial_weight_counts_and_cutoff(width, lmax, position, paths):
    irreps = so3_irreps(width, lmax)
    for mode, expected in (("fc", paths * width**2), ("uvu", paths * width)):
        layer = STEPLayer(
            irreps, irreps, edge_so3_irreps(position), 5.0, 6, 25.0, 8, [8], "same", edge_tp=mode
        ).double()
        assert layer.tensor_product.weight_numel == expected
        distance = torch.tensor([[5.0]], dtype=torch.float64, requires_grad=True)
        weights = layer._edge_weights(distance)
        assert torch.count_nonzero(weights) == 0
        first = torch.autograd.grad(weights.sum(), distance, create_graph=True)[0]
        second = torch.autograd.grad(first.sum(), distance)[0]
        assert first.item() == second.item() == 0.0


def test_constructor_schema():
    original = model_for_test("fc")
    init = original.initialization_config()
    assert "edge_tp" not in init and "time_reversal_mode" not in init
    restored = STEPModel(**init).double()
    restored.load_state_dict(original.state_dict(), strict=True)
    accelerated = model_for_test("uvu", "shared_radial")
    init = accelerated.initialization_config()
    assert init["edge_tp"] == "uvu" and init["time_reversal_mode"] == "shared_radial"
    restored = STEPModel(**init).double()
    restored.load_state_dict(accelerated.state_dict(), strict=True)


def test_training_and_resume_with_uvu(tmp_path, atoms):
    graph = batch_graph(atoms)
    graph.pop("batch")
    graph = {
        key: value.float() if value.is_floating_point() else value for key, value in graph.items()
    }
    graph["numbers"] = torch.tensor([0, 1])
    graph["cell"] = torch.tensor(atoms.cell.array, dtype=torch.float32)
    graph["forces"] = torch.ones_like(graph["pos"]) * 0.1
    graph["magnetic_forces"] = torch.zeros_like(graph["magmoms"])
    graph["virial"] = torch.zeros((3, 3))
    for folder in ("training", "validation"):
        directory = tmp_path / folder
        directory.mkdir()
        torch.save(graph, directory / "graph.pt")
    document = {
        "elements": ["Fe", "O"],
        "magnetic_elements": ["Fe"],
        "model": {
            "cutoff": 2.5,
            "num_layers": 1,
            "num_features": 2,
            "lmax_magnetic": 1,
            "lmax_position": 2,
            "num_radial_basis": 3,
            "radial_hidden_dims": [3],
            "readout_hidden_dims": [3],
            "edge_tp": "uvu",
            "time_reversal_mode": "shared_radial",
        },
        "data": {
            "split_mode": "explicit",
            "train_input_path": "unused",
            "validation_input_path": "unused",
            "train_processed_dir": "training",
            "validation_processed_dir": "validation",
        },
        "training": {"epochs": 1, "batch_size": 1, "device": "cpu", "output_dir": "run"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    config = load_config(str(path))
    best = train(config)
    loaded = load_checkpoint(best)
    assert loaded.edge_tp == "uvu" and loaded.time_reversal_mode == "shared_radial"
    config["training"].update(epochs=2, resume_from="run/last_checkpoint.pth", output_dir="resumed")
    train(config)
    value = torch.load(tmp_path / "resumed/last_checkpoint.pth", weights_only=True)
    assert value["epoch"] == 2
