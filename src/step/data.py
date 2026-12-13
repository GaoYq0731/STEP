"""Processed graph dataset, collation, and elemental energy references."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
from torch.utils.data import Dataset


class GraphDataset(Dataset):
    def __init__(self, directory: Path, expected=None) -> None:
        if (directory / ".incomplete").exists():
            raise ValueError(f"Incomplete preprocessing in {directory}. Rebuild the graphs first.")
        self.files = sorted(directory.glob("*.pt"))
        if not self.files:
            raise ValueError(f"no processed graph files found in {directory}")
        metadata = directory / "graphs.json"
        if metadata.exists():
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            for field, value in {**(expected or {}), "count": len(self.files)}.items():
                if saved.get(field) != value:
                    raise ValueError(f"Graph {field} mismatch in {directory}. Rebuild the graphs.")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return torch.load(self.files[index], map_location="cpu", weights_only=True)


def collate_graphs(graphs: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not graphs:
        raise ValueError("cannot collate an empty graph list")
    numbers: List[torch.Tensor] = []
    atomic_numbers: List[torch.Tensor] = []
    positions: List[torch.Tensor] = []
    magmoms: List[torch.Tensor] = []
    forces: List[torch.Tensor] = []
    edge_indices: List[torch.Tensor] = []
    shifts: List[torch.Tensor] = []
    batches: List[torch.Tensor] = []
    cells: List[torch.Tensor] = []
    energies: List[torch.Tensor] = []
    virials: List[torch.Tensor] = []
    virial_mask: List[bool] = []
    magnetic_forces: List[torch.Tensor] = []
    magnetic_force_mask: List[torch.Tensor] = []
    offset = 0

    for graph_index, graph in enumerate(graphs):
        atom_count = graph["numbers"].shape[0]
        numbers.append(graph["numbers"])
        if "atomic_numbers" in graph:
            atomic_numbers.append(graph["atomic_numbers"])
        positions.append(graph["pos"])
        magmoms.append(graph["magmoms"])
        forces.append(graph["forces"])
        cells.append(graph["cell"])
        energies.append(graph["energy"].reshape(()))
        edge_indices.append(graph["edge_index"] + offset)
        shifts.append(graph["shifts"])
        batches.append(torch.full((atom_count,), graph_index, dtype=torch.long))

        has_virial = "virial" in graph
        virial_mask.append(has_virial)
        virials.append(
            graph["virial"] if has_virial else torch.full((3, 3), torch.nan, dtype=torch.float32)
        )
        has_magnetic_forces = "magnetic_forces" in graph
        magnetic_force_mask.append(torch.full((atom_count,), has_magnetic_forces, dtype=torch.bool))
        magnetic_forces.append(
            graph["magnetic_forces"]
            if has_magnetic_forces
            else torch.full((atom_count, 3), torch.nan, dtype=torch.float32)
        )
        offset += atom_count

    batch = {
        "numbers": torch.cat(numbers),
        "pos": torch.cat(positions),
        "magmoms": torch.cat(magmoms),
        "forces": torch.cat(forces),
        "edge_index": torch.cat(edge_indices, dim=1),
        "shifts": torch.cat(shifts),
        "batch": torch.cat(batches),
        "cell": torch.stack(cells),
        "energy": torch.stack(energies),
        "virial": torch.stack(virials),
        "virial_mask": torch.as_tensor(virial_mask, dtype=torch.bool),
        "magnetic_forces": torch.cat(magnetic_forces),
        "magnetic_force_mask": torch.cat(magnetic_force_mask),
    }
    if len(atomic_numbers) == len(graphs):
        batch["atomic_numbers"] = torch.cat(atomic_numbers)
    return batch


def composition_matrix(graphs: Iterable[Dict[str, torch.Tensor]], num_types: int) -> torch.Tensor:
    if int(num_types) <= 0:
        raise ValueError("num_types must be positive")
    rows = []
    for graph in graphs:
        numbers = graph["numbers"].to(torch.long)
        valid = (numbers >= 0) & (numbers < int(num_types))
        if not bool(valid.all()):
            invalid = torch.unique(numbers[~valid]).tolist()
            raise ValueError(f"training data contains invalid type indices: {invalid}")
        rows.append(torch.stack([(numbers == type_index).sum() for type_index in range(num_types)]))
    if not rows:
        raise ValueError("the training split is empty")
    return torch.stack(rows).to(torch.float64)


def fit_element_reference_energies(
    graphs: Sequence[Dict[str, torch.Tensor]], num_types: int
) -> torch.Tensor:
    matrix = composition_matrix(graphs, num_types)
    missing = (matrix.sum(dim=0) == 0).nonzero(as_tuple=False).flatten()
    if missing.numel():
        raise ValueError(
            f"declared element type indices absent from the training split: {missing.tolist()}"
        )
    rank = int(torch.linalg.matrix_rank(matrix).item())
    if rank < int(num_types):
        warnings.warn(
            "training compositions do not have full rank, so the individual elemental "
            "reference energies are not uniquely identifiable; using the minimum-norm "
            "least-squares solution as a composition baseline",
            RuntimeWarning,
            stacklevel=2,
        )
    targets = torch.stack([graph["energy"].reshape(()) for graph in graphs]).to(torch.float64)
    return torch.linalg.lstsq(matrix, targets).solution
