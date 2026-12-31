"""Conversion from ASE-readable structures to STEP graph files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence, Tuple

import ase.io
import numpy as np
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list
from tqdm import tqdm


def voigt_6_to_full(values: np.ndarray) -> np.ndarray:
    """Convert ASE order (xx, yy, zz, yz, xz, xy) to a symmetric matrix."""
    values = np.asarray(values)
    if values.size != 6:
        raise ValueError(f"expected 6 Voigt components, received {values.size}")
    xx, yy, zz, yz, xz, xy = values.reshape(6)
    return np.asarray(((xx, xy, xz), (xy, yy, yz), (xz, yz, zz)))


def full_cell_label(values: object) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 6:
        return voigt_6_to_full(array)
    if array.size == 9:
        return array.reshape(3, 3)
    raise ValueError(f"cell label must have 6 or 9 components; received {array.size}")


def _result(atoms: Atoms, key: str) -> Optional[object]:
    if key in atoms.info:
        return atoms.info[key]
    if atoms.calc is not None and key in getattr(atoms.calc, "results", {}):
        return atoms.calc.results[key]
    return None


def _energy(atoms: Atoms) -> float:
    try:
        return float(atoms.get_potential_energy())
    except Exception:
        for key in ("energy", "free_energy", "total_energy"):
            value = _result(atoms, key)
            if value is not None:
                return float(value)
    raise ValueError("required total-energy label is missing")


def _forces(atoms: Atoms) -> np.ndarray:
    try:
        values = np.asarray(atoms.get_forces(), dtype=np.float64)
    except Exception:
        values = None
        for key in ("forces", "force", "atomic_forces"):
            if key in atoms.arrays:
                values = np.asarray(atoms.arrays[key], dtype=np.float64)
                break
    if values is None:
        raise ValueError("required atomic-force labels are missing")
    if values.shape != (len(atoms), 3):
        raise ValueError(f"forces must have shape (N, 3); received {values.shape}")
    return values


def _vector_array(atoms: Atoms, key: str, required: bool) -> Optional[np.ndarray]:
    if key not in atoms.arrays:
        if required:
            raise ValueError(f"required per-atom array {key!r} is missing")
        return None
    values = np.asarray(atoms.arrays[key], dtype=np.float64)
    if values.shape != (len(atoms), 3):
        raise ValueError(f"{key} must have shape (N, 3); received {values.shape}")
    return values


def _cell_target(
    atoms: Atoms,
    cell_label_kind: str,
    cell_label_key: Optional[str],
) -> Optional[np.ndarray]:
    if cell_label_kind == "none":
        return None
    if cell_label_kind not in {"virial", "ase_stress"}:
        raise ValueError("cell_label_kind must be virial, ase_stress, or none")
    if not cell_label_key:
        raise ValueError("cell_label_key must be explicit when cell labels are enabled")
    value = _result(atoms, cell_label_key)
    if value is None:
        return None
    tensor = full_cell_label(value)
    if cell_label_kind == "ase_stress":
        tensor = -atoms.get_volume() * tensor
    return tensor


def atoms_to_graph(
    atoms: Atoms,
    cutoff: float,
    atomic_numbers: Sequence[int],
    magnetic_moment_key: str,
    magnetic_force_key: str,
    cell_label_kind: str,
    cell_label_key: Optional[str],
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    atomic_numbers = [int(number) for number in atomic_numbers]
    if not atomic_numbers or len(set(atomic_numbers)) != len(atomic_numbers):
        raise ValueError("atomic_numbers must be non-empty and unique")
    atomic_numbers_np = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
    type_by_atomic_number = {
        int(number): type_index for type_index, number in enumerate(atomic_numbers)
    }
    unknown = sorted(set(atomic_numbers_np.tolist()).difference(type_by_atomic_number))
    if unknown:
        raise ValueError(f"structure contains undeclared atomic numbers: {unknown}")
    type_indices_np = np.asarray(
        [type_by_atomic_number[int(number)] for number in atomic_numbers_np],
        dtype=np.int64,
    )
    magmoms = _vector_array(atoms, magnetic_moment_key, required=True)

    destination, source, lattice_offsets = neighbor_list(
        "ijS", atoms, cutoff=float(cutoff), self_interaction=False
    )
    cell = np.asarray(atoms.cell, dtype=np.float64)
    shifts = np.asarray(lattice_offsets, dtype=np.float64) @ cell
    graph: Dict[str, torch.Tensor] = {
        "numbers": torch.as_tensor(type_indices_np, dtype=torch.long),
        "atomic_numbers": torch.as_tensor(atomic_numbers_np, dtype=torch.long),
        "pos": torch.as_tensor(atoms.positions, dtype=dtype),
        "cell": torch.as_tensor(cell, dtype=dtype),
        "magmoms": torch.as_tensor(magmoms, dtype=dtype),
        "edge_index": torch.as_tensor(np.stack((destination, source), axis=0), dtype=torch.long),
        "shifts": torch.as_tensor(shifts, dtype=dtype),
    }
    graph["energy"] = torch.tensor(_energy(atoms), dtype=dtype)
    graph["forces"] = torch.as_tensor(_forces(atoms), dtype=dtype)
    magnetic_forces = _vector_array(atoms, magnetic_force_key, required=False)
    virial = _cell_target(atoms, cell_label_kind, cell_label_key)
    if virial is not None:
        graph["virial"] = torch.as_tensor(virial, dtype=dtype)
    if magnetic_forces is not None:
        graph["magnetic_forces"] = torch.as_tensor(magnetic_forces, dtype=dtype)
    return graph


def _input_files(path: Path):
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in {".xyz", ".extxyz"}
        )
        if files:
            return files
        raise ValueError(f"No XYZ files in {path}")
    raise FileNotFoundError(f"Input path does not exist: {path}")


def iter_structures(path: Path) -> Iterator[Tuple[str, Atoms]]:
    for source in _input_files(path):
        for index, atoms in enumerate(ase.io.iread(str(source), index=":")):
            yield f"{source.name}:{index}", atoms


def _input_digest(path: Path) -> str:
    """Hash ordered file contents without recording local paths."""
    digest = hashlib.sha256()
    for source in _input_files(path):
        part = hashlib.sha256()
        with source.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                part.update(chunk)
        digest.update(part.digest())
    return digest.hexdigest()


def preprocess_dataset(
    input_path: Path,
    output_dir: Path,
    cutoff: float,
    atomic_numbers: Sequence[int],
    magnetic_moment_key: str,
    magnetic_force_key: str,
    cell_label_kind: str,
    cell_label_key: Optional[str],
    dtype: torch.dtype = torch.float32,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / ".incomplete"
    manifest = output_dir / "graphs.json"
    if marker.exists():
        raise ValueError(
            f"Incomplete preprocessing in {output_dir}. Choose a fresh graph directory."
        )
    digest = _input_digest(input_path)
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved.get("input_sha256") != digest:
            raise ValueError(
                f"Input changed. Choose a fresh graph directory instead of {output_dir}."
            )
        # GraphDataset also checks element order, cutoff, field names and graph count.
        print(f"Reusing graphs in {output_dir}")
        return int(saved["count"])
    if any(output_dir.glob("*.pt")):
        raise FileExistsError(f"Unverified graphs in {output_dir}. Choose a fresh graph directory.")
    marker.touch(exist_ok=False)
    count = 0
    for count, (source_name, atoms) in enumerate(
        tqdm(iter_structures(input_path), desc="Converting structures"), start=1
    ):
        output_path = output_dir / f"data_{count - 1:06d}.pt"
        try:
            graph = atoms_to_graph(
                atoms,
                cutoff,
                atomic_numbers,
                magnetic_moment_key,
                magnetic_force_key,
                cell_label_kind,
                cell_label_key,
                dtype=dtype,
            )
        except Exception as exc:
            raise ValueError(f"failed to convert {source_name}: {exc}") from exc
        torch.save(graph, output_path)
    if count == 0:
        raise ValueError(f"no structures were found in {input_path}")
    metadata = {
        "dtype": str(dtype).split(".")[-1],
        "input_sha256": digest,
        "count": count,
        "cutoff": cutoff,
        "atomic_numbers": list(atomic_numbers),
        "magnetic_moment_key": magnetic_moment_key,
        "magnetic_force_key": magnetic_force_key,
        "cell_label_kind": cell_label_kind,
        "cell_label_key": cell_label_key,
    }
    manifest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    marker.unlink()
    return count
