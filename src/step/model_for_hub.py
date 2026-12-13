"""STEP: an SO(3)-equivariant magnetic interatomic potential.

All representation parity tags are even by construction.  They are bookkeeping
labels used to disable inversion selection rules; the model constrains proper
rotations only.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from e3nn import o3
from e3nn.nn import Gate
from torch import nn


def so3_irreps(multiplicity: int, lmax: int) -> o3.Irreps:
    return o3.Irreps([(multiplicity, (ell, 1)) for ell in range(lmax + 1)])


def edge_so3_irreps(lmax: int) -> o3.Irreps:
    return o3.Irreps([(1, (ell, 1)) for ell in range(lmax + 1)])


def make_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    output_bias: bool = True,
) -> nn.Sequential:
    layers: List[nn.Module] = []
    previous = input_dim
    for width in hidden_dims:
        layers.extend((nn.Linear(previous, width), nn.SiLU()))
        previous = width
    layers.append(nn.Linear(previous, output_dim, bias=output_bias))
    return nn.Sequential(*layers)


class PolynomialCutoff(nn.Module):
    def __init__(self, cutoff: float, order: int = 6) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.order = int(order)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        x = distance / self.cutoff
        p = self.order
        envelope = (
            1.0
            - ((p + 1.0) * (p + 2.0) / 2.0) * x.pow(p)
            + p * (p + 2.0) * x.pow(p + 1)
            - (p * (p + 1.0) / 2.0) * x.pow(p + 2)
        )
        return envelope * (distance < self.cutoff).to(distance.dtype)


class BesselBasis(nn.Module):
    def __init__(self, cutoff: float, num_basis: int, cutoff_order: int) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.register_buffer("frequencies", torch.arange(1, num_basis + 1) * math.pi)
        self.cutoff_fn = PolynomialCutoff(cutoff, cutoff_order)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        scaled = distance / self.cutoff
        values = torch.sin(scaled * self.frequencies)
        prefactor = math.sqrt(2.0 / self.cutoff) / (distance + 1.0e-9)
        return values * prefactor * self.cutoff_fn(distance)


class MagneticEmbedding(nn.Module):
    def __init__(
        self,
        num_types: int,
        num_features: int,
        lmax_magnetic: int,
        magnetic_type_indices: Sequence[int],
        magnetic_moment_reference: float,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.lmax_magnetic = int(lmax_magnetic)
        if float(magnetic_moment_reference) <= 0.0:
            raise ValueError("magnetic_moment_reference must be positive")
        self.register_buffer(
            "magnetic_moment_reference",
            torch.tensor(float(magnetic_moment_reference)),
        )
        self.species_embedding = nn.Embedding(num_types, num_features)
        nn.init.normal_(self.species_embedding.weight, std=1.0 / math.sqrt(num_features))
        self.magnitude_mlp = make_mlp(1, [num_features], num_features)
        self.magnetic_irreps = edge_so3_irreps(lmax_magnetic)
        self.irreps_out = so3_irreps(num_features, lmax_magnetic)
        self.register_buffer(
            "magnetic_type_indices", torch.as_tensor(magnetic_type_indices, dtype=torch.long)
        )

    def forward(self, type_indices: torch.Tensor, magmoms: torch.Tensor) -> torch.Tensor:
        if magmoms.ndim != 2 or magmoms.shape != (type_indices.shape[0], 3):
            raise ValueError(f"magmoms must have shape (N, 3); received {tuple(magmoms.shape)}")
        if self.magnetic_type_indices.numel() == 0:
            mask = torch.zeros_like(type_indices, dtype=magmoms.dtype).unsqueeze(-1)
        else:
            mask = (
                torch.isin(type_indices, self.magnetic_type_indices).to(magmoms.dtype).unsqueeze(-1)
            )

        scaled_magmoms = magmoms / self.magnetic_moment_reference
        magnitude_squared = scaled_magmoms.square().sum(dim=-1, keepdim=True) * mask
        species = self.species_embedding(type_indices)
        scalar_weights = species * self.magnitude_mlp(magnitude_squared)
        harmonics = o3.spherical_harmonics(
            self.magnetic_irreps,
            scaled_magmoms,
            normalize=False,
            normalization="component",
        )
        if self.lmax_magnetic > 0:
            harmonics = torch.cat((harmonics[:, :1], harmonics[:, 1:] * mask), dim=-1)

        parts = []
        offset = 0
        for ell in range(self.lmax_magnetic + 1):
            width = 2 * ell + 1
            angular = harmonics[:, offset : offset + width]
            parts.append((scalar_weights.unsqueeze(-1) * angular.unsqueeze(1)).flatten(1))
            offset += width
        return torch.cat(parts, dim=-1)


class STEPLayer(nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_out: o3.Irreps,
        edge_irreps: o3.Irreps,
        cutoff: float,
        cutoff_polynomial_order: int,
        avg_num_neighbors: float,
        num_radial_basis: int,
        radial_hidden_dims: Sequence[int],
        message_irreps_mode: str,
        edge_tp: str = "fc",
    ) -> None:
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.edge_irreps = o3.Irreps(edge_irreps)
        self.avg_num_neighbors = float(avg_num_neighbors)

        self.message_irreps_mode = str(message_irreps_mode)
        if self.message_irreps_mode == "same":
            self.message_irreps = self.irreps_in
        elif self.message_irreps_mode == "expanded":
            hidden_lmax = max((ir.l for _, ir in self.irreps_in), default=0)
            multiplicity = self.irreps_in[0].mul if len(self.irreps_in) else 1
            self.message_irreps = so3_irreps(multiplicity, 2 * hidden_lmax)
        else:
            raise ValueError(
                "message_irreps_mode must be either 'same' or 'expanded'; "
                f"received {self.message_irreps_mode!r}"
            )

        self.linear_input = o3.Linear(self.irreps_in, self.irreps_in)
        self.radial_basis = BesselBasis(cutoff, num_radial_basis, cutoff_polynomial_order)
        self.edge_tp = str(edge_tp)
        if self.edge_tp == "fc":
            self.edge_message_irreps = self.message_irreps
            self.tensor_product = o3.FullyConnectedTensorProduct(
                self.irreps_in,
                self.edge_irreps,
                self.edge_message_irreps,
                shared_weights=False,
                internal_weights=False,
                irrep_normalization="component",
            )
        elif self.edge_tp == "uvu":
            # Keep each allowed angular-momentum path separate until after
            # neighbor summation. uvu preserves the first input's channels;
            # one edge harmonic per irrep means one radial weight per channel.
            mid = []
            instructions = []
            for i, (mul, ir_in) in enumerate(self.irreps_in):
                for j, (edge_mul, ir_edge) in enumerate(self.edge_irreps):
                    if edge_mul != 1:
                        raise ValueError("STEP uvu requires unit edge multiplicities")
                    for ir_out in ir_in * ir_edge:
                        if ir_out in self.message_irreps:
                            instructions.append((i, j, len(mid), "uvu", True))
                            mid.append((mul, ir_out))
            self.edge_message_irreps = o3.Irreps(mid)
            self.tensor_product = o3.TensorProduct(
                self.irreps_in,
                self.edge_irreps,
                self.edge_message_irreps,
                instructions,
                shared_weights=False,
                internal_weights=False,
                irrep_normalization="component",
            )
        else:
            raise ValueError("edge_tp must be 'fc' or 'uvu'")
        self.edge_message_dim = self.edge_message_irreps.dim
        radial_layers: List[nn.Module] = []
        radial_width = num_radial_basis
        for width in radial_hidden_dims:
            radial_layers.extend((nn.Linear(radial_width, width), nn.SiLU()))
            radial_width = width
        self.radial_mlp = nn.Sequential(*radial_layers)
        self.tp_weight_proj = nn.Linear(radial_width, self.tensor_product.weight_numel)

        self.linear_environment = o3.Linear(self.edge_message_irreps, self.message_irreps)
        self.linear_center = o3.Linear(self.irreps_in, self.irreps_in)
        self.center_environment_product = o3.FullyConnectedTensorProduct(
            self.message_irreps,
            self.irreps_in,
            self.irreps_in,
            internal_weights=True,
            shared_weights=True,
            irrep_normalization="component",
        )
        self.gate = self._build_gate(self.irreps_in)
        self.to_gate = o3.Linear(self.irreps_in, self.gate.irreps_in)
        self.output_linear = o3.Linear(self.gate.irreps_out, self.irreps_out)
        self.skip = o3.Linear(self.irreps_in, self.irreps_out)

    @staticmethod
    def _build_gate(irreps: o3.Irreps) -> Gate:
        scalar_terms = [(mul, ir) for mul, ir in irreps if ir.l == 0]
        tensor_terms = [(mul, ir) for mul, ir in irreps if ir.l > 0]
        scalar_irreps = o3.Irreps(scalar_terms)
        tensor_irreps = o3.Irreps(tensor_terms)
        gate_irreps = o3.Irreps([(mul, (0, 1)) for mul, _ in tensor_terms])
        scalar_acts = [nn.SiLU() for _ in scalar_terms]
        gate_acts = [nn.Sigmoid() for _ in tensor_terms]
        return Gate(scalar_irreps, scalar_acts, gate_irreps, gate_acts, tensor_irreps)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_length: torch.Tensor,
        edge_harmonics: torch.Tensor,
    ) -> torch.Tensor:
        weights = self._edge_weights(edge_length)
        return self._update(node_features, edge_index, edge_harmonics, weights)

    def _edge_weights(self, edge_length: torch.Tensor) -> torch.Tensor:
        radial = self.radial_basis(edge_length)
        weights = self.tp_weight_proj(self.radial_mlp(radial))
        return weights * self.radial_basis.cutoff_fn(edge_length)

    def forward_pair(
        self,
        positive: torch.Tensor,
        negative: torch.Tensor,
        edge_index: torch.Tensor,
        edge_length: torch.Tensor,
        edge_harmonics: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Radial weights depend on positions, not on the sign of magnetization.
        # Reuse the same differentiable tensor; neither detach nor duplicate it.
        weights = self._edge_weights(edge_length)
        return (
            self._update(positive, edge_index, edge_harmonics, weights),
            self._update(negative, edge_index, edge_harmonics, weights),
        )

    def _update(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_harmonics: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        destination, source = edge_index[0], edge_index[1]
        transformed = self.linear_input(node_features) / math.sqrt(self.avg_num_neighbors)
        messages = self.tensor_product(transformed[source], edge_harmonics, weights)
        environment = transformed.new_zeros((transformed.shape[0], self.edge_message_dim))
        environment.index_add_(0, destination, messages)
        environment = self.linear_environment(environment)
        center = self.linear_center(node_features)
        coupled = self.center_environment_product(environment, center)
        gated = self.gate(self.to_gate(coupled))
        return self.output_linear(gated) + self.skip(node_features)


class STEPModel(nn.Module):
    """Per-atom energy model equivariant to proper three-dimensional rotations."""

    FORMAT_VERSION = 3

    def __init__(
        self,
        num_types: int,
        magnetic_type_indices: Optional[Sequence[int]] = None,
        cutoff: float = 5.0,
        cutoff_polynomial_order: int = 6,
        num_layers: int = 3,
        num_features: int = 64,
        lmax_magnetic: int = 1,
        lmax_position: int = 3,
        num_radial_basis: int = 8,
        radial_hidden_dims: Sequence[int] = (64,),
        readout_hidden_dims: Sequence[int] = (64,),
        message_irreps_mode: str = "same",
        avg_num_neighbors: float = 25.0,
        enforce_time_reversal: bool = True,
        magnetic_moment_reference: float = 1.0,
        energy_scale: float = 1.0,
        element_reference_energies: Optional[Sequence[float]] = None,
        edge_tp: str = "fc",
        time_reversal_mode: str = "separate",
    ) -> None:
        super().__init__()
        self.num_types = int(num_types)
        if self.num_types <= 0:
            raise ValueError("num_types must be positive")
        magnetic_indices = sorted(set(int(index) for index in (magnetic_type_indices or [])))
        invalid_magnetic = [
            index for index in magnetic_indices if index < 0 or index >= self.num_types
        ]
        if invalid_magnetic:
            raise ValueError(
                f"magnetic_type_indices must lie in [0, num_types); received {invalid_magnetic}"
            )

        self.cutoff = float(cutoff)
        self.lmax_magnetic = int(lmax_magnetic)
        self.lmax_position = int(lmax_position)
        self.enforce_time_reversal = bool(enforce_time_reversal)
        self.cutoff_polynomial_order = int(cutoff_polynomial_order)
        self.num_layers = int(num_layers)
        self.num_features = int(num_features)
        self.num_radial_basis = int(num_radial_basis)
        self.radial_hidden_dims = tuple(int(width) for width in radial_hidden_dims)
        self.readout_hidden_dims = tuple(int(width) for width in readout_hidden_dims)
        self.message_irreps_mode = str(message_irreps_mode)
        self.edge_tp = str(edge_tp)
        self.time_reversal_mode = str(time_reversal_mode)
        if self.edge_tp not in ("fc", "uvu"):
            raise ValueError("edge_tp must be 'fc' or 'uvu'")
        if self.time_reversal_mode not in ("separate", "shared_radial"):
            raise ValueError("time_reversal_mode must be 'separate' or 'shared_radial'")
        self.avg_num_neighbors = float(avg_num_neighbors)

        if element_reference_energies is None:
            element_reference_energies = [0.0] * self.num_types
        if len(element_reference_energies) != self.num_types:
            raise ValueError("one element reference energy is required per declared element")
        self.register_buffer(
            "element_reference_energies",
            torch.as_tensor(element_reference_energies, dtype=torch.get_default_dtype()),
        )
        self.register_buffer("energy_scale", torch.tensor(float(energy_scale)))

        self.embedding = MagneticEmbedding(
            self.num_types,
            num_features,
            lmax_magnetic,
            magnetic_indices,
            magnetic_moment_reference,
        )
        hidden_irreps = so3_irreps(num_features, lmax_magnetic)
        self.edge_irreps = edge_so3_irreps(lmax_position)
        self.layers = nn.ModuleList(
            [
                STEPLayer(
                    hidden_irreps,
                    hidden_irreps,
                    self.edge_irreps,
                    cutoff,
                    cutoff_polynomial_order,
                    avg_num_neighbors,
                    num_radial_basis,
                    radial_hidden_dims,
                    self.message_irreps_mode,
                    self.edge_tp,
                )
                for _ in range(num_layers)
            ]
        )
        self.scalar_indices = self._scalar_indices(hidden_irreps)
        self.readouts = nn.ModuleList(
            [
                make_mlp(len(self.scalar_indices), readout_hidden_dims, 1, output_bias=False)
                for _ in range(num_layers + 1)
            ]
        )

    def initialization_config(self) -> Dict[str, object]:
        """Return the complete, path-free constructor state for a checkpoint."""
        magnetic_indices = self.embedding.magnetic_type_indices.detach().cpu().tolist()
        config = {
            "num_types": self.num_types,
            "magnetic_type_indices": magnetic_indices,
            "cutoff": self.cutoff,
            "cutoff_polynomial_order": self.cutoff_polynomial_order,
            "num_layers": self.num_layers,
            "num_features": self.num_features,
            "lmax_magnetic": self.lmax_magnetic,
            "lmax_position": self.lmax_position,
            "num_radial_basis": self.num_radial_basis,
            "radial_hidden_dims": list(self.radial_hidden_dims),
            "readout_hidden_dims": list(self.readout_hidden_dims),
            "message_irreps_mode": self.message_irreps_mode,
            "avg_num_neighbors": self.avg_num_neighbors,
            "enforce_time_reversal": self.enforce_time_reversal,
            "magnetic_moment_reference": float(
                self.embedding.magnetic_moment_reference.detach().cpu()
            ),
            "energy_scale": float(self.energy_scale.detach().cpu()),
            "element_reference_energies": (self.element_reference_energies.detach().cpu().tolist()),
        }
        # Missing fields are the original v3 defaults. Keep the legacy FC
        # checkpoint constructor schema intact, including exact-resume checks.
        if self.edge_tp != "fc":
            config["edge_tp"] = self.edge_tp
        if self.time_reversal_mode != "separate":
            config["time_reversal_mode"] = self.time_reversal_mode
        return config

    @staticmethod
    def _scalar_indices(irreps: o3.Irreps) -> List[int]:
        indices: List[int] = []
        offset = 0
        for multiplicity, irrep in irreps:
            if irrep.l == 0:
                indices.extend(range(offset, offset + multiplicity))
            offset += multiplicity * irrep.dim
        return indices

    def _validate_type_indices(self, numbers: torch.Tensor) -> torch.Tensor:
        valid = (numbers >= 0) & (numbers < self.num_types)
        if not bool(valid.all()):
            invalid = torch.unique(numbers[~valid]).detach().cpu().tolist()
            raise ValueError(
                f"numbers must contain element type indices in [0, {self.num_types}); "
                f"received {invalid}"
            )
        return numbers

    def _layer_scalars(
        self,
        type_indices: torch.Tensor,
        magmoms: torch.Tensor,
        edge_index: torch.Tensor,
        edge_length: torch.Tensor,
        edge_harmonics: torch.Tensor,
    ) -> List[torch.Tensor]:
        features = self.embedding(type_indices, magmoms)
        scalars = [features[:, self.scalar_indices]]
        for layer in self.layers:
            features = layer(features, edge_index, edge_length, edge_harmonics)
            scalars.append(features[:, self.scalar_indices])
        return scalars

    def _shared_radial_scalars(
        self,
        type_indices: torch.Tensor,
        magmoms: torch.Tensor,
        edge_index: torch.Tensor,
        edge_length: torch.Tensor,
        edge_harmonics: torch.Tensor,
    ) -> List[torch.Tensor]:
        positive = self.embedding(type_indices, magmoms)
        negative = self.embedding(type_indices, -magmoms)
        scalars = [(positive[:, self.scalar_indices] + negative[:, self.scalar_indices]) * 0.5]
        for layer in self.layers:
            positive, negative = layer.forward_pair(
                positive, negative, edge_index, edge_length, edge_harmonics
            )
            scalars.append(
                (positive[:, self.scalar_indices] + negative[:, self.scalar_indices]) * 0.5
            )
        return scalars

    def forward(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        positions = data["pos"]
        numbers = data["numbers"].to(torch.long)
        magmoms = data["magmoms"]
        edge_index = data["edge_index"].to(torch.long)
        shifts = data.get("shifts")
        if shifts is None:
            shifts = positions.new_zeros((edge_index.shape[1], 3))
        if magmoms.ndim != 2 or magmoms.shape != (positions.shape[0], 3):
            raise ValueError(f"magmoms must have shape (N, 3); received {tuple(magmoms.shape)}")

        destination, source = edge_index[0], edge_index[1]
        edge_vectors = positions[source] - positions[destination] + shifts
        edge_lengths = edge_vectors.norm(dim=-1, keepdim=True)
        edge_harmonics = o3.spherical_harmonics(
            self.edge_irreps,
            edge_vectors,
            normalize=True,
            normalization="component",
        )
        type_indices = self._validate_type_indices(numbers)
        if self.enforce_time_reversal and self.time_reversal_mode == "shared_radial":
            scalar_layers = self._shared_radial_scalars(
                type_indices, magmoms, edge_index, edge_lengths, edge_harmonics
            )
        else:
            positive = self._layer_scalars(
                type_indices, magmoms, edge_index, edge_lengths, edge_harmonics
            )
            if self.enforce_time_reversal:
                negative = self._layer_scalars(
                    type_indices, -magmoms, edge_index, edge_lengths, edge_harmonics
                )
                scalar_layers = [(left + right) * 0.5 for left, right in zip(positive, negative)]
            else:
                scalar_layers = positive

        learned = sum(readout(values) for readout, values in zip(self.readouts, scalar_layers))
        references = self.element_reference_energies[type_indices].unsqueeze(-1)
        return learned * self.energy_scale + references
