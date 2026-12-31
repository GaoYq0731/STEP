"""JAX implementation of the STEP energy and all its input derivatives.

The host model supplies the *layout* of e3nn's flattened weights and its
constant buffers. No Torch operation is traced or called by the JAX potential.
Each irrep block is an array of shape (items, multiplicity, 2*l + 1).
"""

from __future__ import annotations

import math

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
import numpy as np


def device_for(name):
    if name == "auto":
        return jax.devices()[0]
    platform, _, index = name.partition(":")
    if platform == "cuda":
        platform = "gpu"
    devices = jax.devices(platform)
    i = int(index or 0)
    if not 0 <= i < len(devices):
        raise ValueError(f"No JAX device {name}")
    return devices[i]


def as_jax(values, device=None):
    """Transfer a dictionary of CPU tensors, preserving floating-point precision."""
    arrays = {key: value.detach().cpu().numpy() for key, value in values.items()}
    if not jax.config.x64_enabled and any(x.dtype == np.float64 for x in arrays.values()):
        raise ValueError("Enable jax_enable_x64 before transferring double-precision inputs")
    return jax.device_put(arrays, device)


def _paths(module):
    start = 0
    for ins in module.instructions:
        end = start + math.prod(ins.path_shape)
        yield ins, slice(start, end)
        start = end
    if start != module.weight_numel:
        raise ValueError("Unexpected e3nn weight layout")


def _linear(module):
    paths = list(_paths(module))
    shapes = [(mul, ir.dim) for mul, ir in module.irreps_out]

    def apply(x, weights):
        out = [None] * len(shapes)
        for ins, part in paths:
            w = weights[part].reshape(ins.path_shape)
            value = jnp.einsum("uw,nui->nwi", w, x[ins.i_in]) * ins.path_weight
            prev = out[ins.i_out]
            out[ins.i_out] = value if prev is None else prev + value
        # Expanded message spaces can include unreachable angular momenta.
        return [
            y if y is not None else jnp.zeros((len(x[0]), *shape), x[0].dtype)
            for y, shape in zip(out, shapes)
        ]

    return apply


def _couplings(module):
    # Use the actual v3 buffers, including their original rounding when a
    # float32 checkpoint is promoted to float64 for dynamics.
    wigner = {
        name.split(".")[-1]: value.detach().cpu().numpy().copy()
        for name, value in module.named_buffers()
        if "_w3j_" in name
    }
    for ins, part in _paths(module):
        a = module.irreps_in1[ins.i_in1].ir.l
        b = module.irreps_in2[ins.i_in2].ir.l
        c = module.irreps_out[ins.i_out].ir.l
        # e3nn specializes scalar paths with an exact 1/sqrt(dim) factor.
        cg = wigner[f"_w3j_{a}_{b}_{c}"] if min(a, b, c) else None
        yield ins, part, cg, c


def _angular_product(x, y, cg, ell):
    if cg is not None:
        return jnp.einsum("nui,nvj,ijk->nuvk", x, y, cg)
    if ell == 0:
        return jnp.einsum("nui,nvi->nuv", x, y)[..., None] / math.sqrt(x.shape[-1])
    return x[:, :, None, :] * y[:, None, :, :] / math.sqrt(2 * ell + 1)


def _channel_product(x, y, w, cg, ell):
    """Contract shared channel weights along the smallest angular dimension."""
    dz = 2 * ell + 1
    if dz <= min(x.shape[2], y.shape[2]):
        return jnp.einsum("uvw,nuvk->nwk", w, _angular_product(x, y, cg, ell))
    if x.shape[2] <= y.shape[2]:
        wx = jnp.einsum("uvw,nui->niwv", w, x)
        xy = jnp.einsum("niwv,nvj->nwij", wx, y)
    else:
        wy = jnp.einsum("uvw,nvj->njwu", w, y)
        xy = jnp.einsum("njwu,nui->nwij", wy, x)
    if cg is None:
        return xy.reshape(*xy.shape[:2], dz) / math.sqrt(dz)
    return jnp.einsum("nwij,ijk->nwk", xy, cg)


def _embedding_product(x, scalar, w, direction, cg, ell):
    """First layer only. Channel weights and moment harmonics are separable.

    For both orientations use the same per-atom channel matrix. The sign of
    the magnetic harmonic carries the entire dependence on time reversal.
    """
    n = len(scalar)
    if len(x) != n:
        sign = (-1) ** (direction.shape[2] // 2)
        direction = jnp.concatenate((direction, sign * direction))
    if ell == 0:
        # Keep the scalar reduction order (particularly sensitive in FP32).
        y = scalar if len(x) == n else jnp.concatenate((scalar, scalar))
        return _channel_product(x, y * direction, w, cg, ell)
    channels = jnp.einsum("uvw,nv->nuw", w, scalar[..., 0])
    angular = _angular_product(x, direction, cg, ell)[:, :, 0]
    grouped = angular.reshape(-1, n, x.shape[1], 2 * ell + 1)
    return jnp.einsum("nuw,anuk->anwk", channels, grouped).reshape(len(x), w.shape[2], -1)


def _tensor_product(module):
    paths = list(_couplings(module))
    shapes = [(mul, ir.dim) for mul, ir in module.irreps_out]
    shared = module.shared_weights

    def apply(left, right, weights, basis=None):
        n = len(left[0])
        out = [None] * len(shapes)
        for ins, part, cg, ell in paths:
            x, y = left[ins.i_in1], right[ins.i_in2]
            w = weights[..., part].reshape((*weights.shape[:-1], *ins.path_shape))
            if basis is not None:
                value = _embedding_product(x, y, w, basis[ins.i_in2], cg, ell)
            elif shared:
                value = _channel_product(x, y, w, cg, ell)
            else:
                xy = _angular_product(x, y, cg, ell)
                if ins.connection_mode == "uvu":
                    value = jnp.einsum("nuv,nuvk->nuk", w, xy)
                else:
                    value = jnp.einsum("nuvw,nuvk->nwk", w, xy)
            value = value * ins.path_weight
            prev = out[ins.i_out]
            out[ins.i_out] = value if prev is None else prev + value
        return [
            y if y is not None else jnp.zeros((n, *shape), left[0].dtype)
            for y, shape in zip(out, shapes)
        ]

    return apply


def _harmonics(vectors, lmax):
    irreps = e3nn.Irreps([(1, (ell, 1)) for ell in range(lmax + 1)])
    return e3nn.spherical_harmonics(
        irreps,
        vectors,
        normalize=False,
        normalization="component",
        algorithm=("recursive", "dense"),
    ).chunks


def _dense(p, name, x):
    y = x @ p[name + ".weight"].T
    return y + p[name + ".bias"] if name + ".bias" in p else y


def _mlp(p, name, x, hidden, output=True):
    for i in range(hidden):
        x = jax.nn.silu(_dense(p, f"{name}.{2 * i}", x))
    return _dense(p, f"{name}.{2 * hidden}", x) if output else x


class _Layer:
    def __init__(self, layer, index, tp_backend, device):
        self.prefix = f"layers.{index}."
        self.linear = {
            name: _linear(getattr(layer, name))
            for name in (
                "linear_input",
                "linear_environment",
                "linear_center",
                "to_gate",
                "output_linear",
                "skip",
            )
        }
        tp = layer.tensor_product
        # Only the first layer has a known magnetic parity per input block.
        # UVU and the fused FC implementation keep each path separate.
        self.fc_groups = None
        if tp_backend == "cueq" and layer.edge_tp == "fc":
            self.fc_groups = [
                ([i for i, t in enumerate(tp.instructions) if t.i_out == k], mul, ir.dim)
                for k, (mul, ir) in enumerate(tp.irreps_out)
            ]
        self.reversal_signs = None
        if index == 0 and (layer.edge_tp == "uvu" or self.fc_groups is not None):
            self.reversal_signs = tuple(
                (-1) ** tp.irreps_in1[ins.i_in1].ir.l for ins in tp.instructions
            )
        if tp_backend == "cueq":
            from .cueq import edge_convolution

            self.convolution = edge_convolution(
                tp, _couplings(tp), device, fc=layer.edge_tp == "fc"
            )
        else:
            self.convolution = None
            self.edge = _tensor_product(tp)
        self.center = _tensor_product(layer.center_environment_product)
        self.scale = math.sqrt(layer.avg_num_neighbors)
        self.scalar_norm = layer.gate.act_scalars.acts[0].cst
        gates = layer.gate.act_gates.acts
        self.gate_norm = gates[0].cst if len(gates) else 1.0
        self.frequencies = layer.radial_basis.frequencies.detach().cpu().numpy().copy()
        self.hidden = len(layer.radial_mlp) // 2

    def weights(self, p, scaled, prefactor, envelope):
        radial = jnp.sin(scaled * self.frequencies) * prefactor * envelope
        hidden = _mlp(p, self.prefix + "radial_mlp", radial, self.hidden, output=False)
        name = self.prefix + "tp_weight_proj"
        if self.fc_groups is not None:
            kernel = jnp.concatenate([p[name + ".weight"], p[name + ".bias"][:, None]], axis=1)
            radial = jnp.concatenate([hidden, jnp.ones_like(envelope)], axis=1) * envelope
            return radial, kernel
        return _dense(p, name, hidden) * envelope

    def environment(self, p, x, edges, harmonics, weights):
        dst, src = edges
        inputs = self.linear["linear_input"](x, p[self.prefix + "linear_input.weight"])
        transformed = [v / self.scale for v in inputs]
        if self.convolution is not None:
            return self.convolution(transformed, harmonics, weights, src, dst)
        messages = self.edge([v[src] for v in transformed], harmonics, weights)
        return [jax.ops.segment_sum(m, dst, len(x[0])) for m in messages]

    def update(self, p, x, env, basis):
        def linear(name, features):
            return self.linear[name](features, p[self.prefix + name + ".weight"])

        if self.fc_groups is not None:
            env = [
                sum(env[i] for i in inputs)
                if inputs
                else jnp.zeros((len(x[0]), mul, dim), x[0].dtype)
                for inputs, mul, dim in self.fc_groups
            ]
        # In the embedding every magnetic irrep shares the same scalar factor.
        # Apply its channel map before multiplying by the irrep's harmonic.
        center = x if basis is None else [x[0][: len(basis[0])]] * len(x)
        coupled = self.center(
            linear("linear_environment", env),
            linear("linear_center", center),
            p[self.prefix + "center_environment_product.weight"],
            basis,
        )
        gate_input = linear("to_gate", coupled)
        # Slice the scalar channels and each l>0 gate independently. The VJP of
        # jnp.split concatenates their gradients, which XLA on CUDA can fuse
        # incorrectly with the reduction over the 2*l+1 components.
        scalars = gate_input[0]
        width = scalars.shape[1] // len(x)
        gated = [jax.nn.silu(scalars[:, :width]) * self.scalar_norm]
        for ell, tensor in enumerate(gate_input[1:], 1):
            gate = scalars[:, ell * width : (ell + 1) * width]
            gated.append(tensor * (jax.nn.sigmoid(gate) * self.gate_norm))
        return [a + b for a, b in zip(linear("output_linear", gated), linear("skip", x))]

    def update_pair(self, p, positive, negative, edges, angular, weights, basis):
        env = self.environment(p, positive, edges, angular, weights)
        if self.reversal_signs is not None:
            reverse = [sign * v for sign, v in zip(self.reversal_signs, env)]
        else:
            reverse = self.environment(p, negative, edges, angular, weights)

        # Node operations are independent, so both orientations share one
        # batch without duplicating any per-edge data.
        def join(a, b):
            return [jnp.concatenate((u, v)) for u, v in zip(a, b)]

        n = len(positive[0])
        out = self.update(p, join(positive, negative), join(env, reverse), basis)
        return [v[:n] for v in out], [v[n:] for v in out]


class JAXModel:
    """Static STEP architecture. Pass parameters explicitly to jit, grad or vmap."""

    def __init__(self, model, *, tp_backend="native", device=None):
        if tp_backend not in ("native", "cueq"):
            raise ValueError("tp_backend must be native or cueq")
        if model.energy_scale.element_size() == 8:
            jax.config.update("jax_enable_x64", True)
        self.layers = [_Layer(layer, i, tp_backend, device) for i, layer in enumerate(model.layers)]
        self.cueq_edge_tp = model.edge_tp if tp_backend == "cueq" else None
        self.cutoff = model.cutoff
        self.order = model.cutoff_polynomial_order
        self.lmax_position = model.lmax_position
        self.lmax_magnetic = model.lmax_magnetic
        self.magnetic_types = tuple(model.embedding.magnetic_type_indices.tolist())
        self.reference = float(model.embedding.magnetic_moment_reference)
        self.references = model.element_reference_energies.detach().cpu().numpy().copy()
        self.scale = float(model.energy_scale)
        self.reversal = (
            model.enforce_time_reversal and self.lmax_magnetic > 0 and bool(self.magnetic_types)
        )
        self.readout_hidden = len(model.readout_hidden_dims)

    @classmethod
    def from_torch(cls, model, device=None, *, double=False, tp_backend="native"):
        """Return the static model and a trainable pytree keyed by STEP parameter name."""
        potential = cls(model, tp_backend=tp_backend, device=device)
        if double:
            jax.config.update("jax_enable_x64", True)
        params = jax.device_put(
            {
                name: np.array(value.detach().cpu().numpy(), dtype=np.float64 if double else None)
                for name, value in model.named_parameters()
            },
            device,
        )
        return potential, params

    def edge_layout(self, edges, shifts, nodes, capacity):
        """Plan the cuEquivariance layout on the host when building a graph."""
        if self.cueq_edge_tp is None:
            return {}
        from .cueq import dense_rows, edge_pairs

        if self.cueq_edge_tp == "fc":
            return {"fc_rows": dense_rows(edges[0], nodes, capacity)}
        return {"edge_pairs": edge_pairs(*edges, shifts, nodes, capacity)}

    def magnetic_mask(self, numbers):
        return jnp.isin(numbers, jnp.asarray(self.magnetic_types, dtype=numbers.dtype))

    def _embedding(self, p, numbers, moments):
        mask = self.magnetic_mask(numbers)[:, None]
        m = moments / self.reference
        magnitude = jnp.sum(m**2, axis=-1, keepdims=True) * mask
        species = p["embedding.species_embedding.weight"][numbers]
        scalar = species * _mlp(p, "embedding.magnitude_mlp", magnitude, 1)
        angular = _harmonics(m, self.lmax_magnetic)
        basis = [angular[0]] + [y * mask[..., None] for y in angular[1:]]
        return [scalar[..., None] * y for y in basis], basis

    def __call__(self, params, graph):
        """Return (N, 1) atomic energies on a directed STEP graph."""
        pos = graph["pos"]
        dst, src = graph["edge_index"]
        vec = pos[src] - pos[dst] + graph.get("shifts", 0.0)
        return self.atomic_from_vectors(params, graph, vec)

    def atomic_from_vectors(self, params, graph, vec):
        """Evaluate using externally computed source-minus-destination vectors."""
        numbers, edges = graph["numbers"], graph["edge_index"]
        mask = graph.get("edge_mask")
        rows = graph.get("fc_rows")
        if rows is not None:
            # Pack vectors and indices once so every FC layer can use batched
            # matrix products without reordering large intermediate arrays.
            # Source gradients of masked slots are zero, but their scatter
            # updates still run. Keep these local to the same neighbor row.
            take = jnp.where(rows >= 0, rows, jnp.maximum(rows[:, :1], 0))
            edges = edges[:, take]
            vec = vec[take.ravel()]
            valid = rows.ravel() >= 0
            mask = valid if mask is None else valid & mask[take.ravel()]
        pairs = graph.get("edge_pairs")
        if pairs is not None:
            # Both directions contribute to the sum. They share a distance
            # and their harmonics differ only by (-1)**ell.
            edges = edges[:, pairs.ravel()]
            vec = vec[pairs[0]]
            if mask is not None:
                mask = mask[pairs[0]]
        if mask is not None:
            # The dummy direction has nonzero norm and exactly zero cutoff.
            dummy = jnp.array([self.cutoff, 0.0, 0.0], dtype=vec.dtype)
            vec = jnp.where(mask[:, None], vec, dummy)
        # torch.norm chooses a zero subgradient at coinciding sites.
        squared = jnp.sum(vec**2, axis=-1, keepdims=True)
        length = jnp.where(squared == 0, 0, jnp.sqrt(jnp.where(squared == 0, 1, squared)))
        directions = vec / jnp.maximum(length, 1e-12)
        angular = _harmonics(directions, self.lmax_position)
        if pairs is not None:
            angular = [jnp.concatenate((y, (-1) ** ell * y)) for ell, y in enumerate(angular)]
        x, k = length / self.cutoff, self.order
        envelope = (
            1.0
            - (k + 1) * (k + 2) / 2 * x**k
            + k * (k + 2) * x ** (k + 1)
            - k * (k + 1) / 2 * x ** (k + 2)
        ) * (length < self.cutoff)
        prefactor = math.sqrt(2.0 / self.cutoff) / (length + 1e-9)
        positive, basis = self._embedding(params, numbers, graph["magmoms"])
        if self.reversal:
            # Y_l(-m) = (-1)^l Y_l(m). Both orientations share the radial graph.
            negative = [(-1) ** ell * y for ell, y in enumerate(positive)]
        scalars = [positive[0][..., 0]]
        for layer in self.layers:
            weights = layer.weights(params, x, prefactor, envelope)
            if self.reversal:
                positive, negative = layer.update_pair(
                    params, positive, negative, edges, angular, weights, basis
                )
                values = (positive[0] + negative[0]) * 0.5
            else:
                env = layer.environment(params, positive, edges, angular, weights)
                positive = layer.update(params, positive, env, basis)
                values = positive[0]
            basis = None
            scalars.append(values[..., 0])
        learned = sum(
            _mlp(params, f"readouts.{i}", features, self.readout_hidden)
            for i, features in enumerate(scalars)
        )
        atomic = learned * self.scale + jnp.asarray(self.references)[numbers, None]
        if "atom_mask" in graph:
            atomic = atomic * graph["atom_mask"][:, None]
        return atomic

    def predict(self, params, graph):
        """Differentiate the batched energy, including the strain of periodic shifts."""
        batch = graph["batch"]
        count = graph["energy"].shape[0]
        strain = jnp.zeros((count, 3, 3), dtype=graph["pos"].dtype)

        def energy(pos, magmoms, deformation):
            shifts = graph["shifts"]
            if count == 1:
                # All images share one strain. Differentiate two matrix
                # products without scattering every edge into the same 3x3 cell.
                positions = pos + pos @ deformation[0]
                shifts = shifts + shifts @ deformation[0]
            else:
                edge_batch = batch[graph["edge_index"][0]]
                positions = pos + jnp.einsum("ni,nij->nj", pos, deformation[batch])
                shifts = shifts + jnp.einsum("ni,nij->nj", shifts, deformation[edge_batch])
            atomic = self(params, dict(graph, pos=positions, magmoms=magmoms, shifts=shifts))
            if count == 1:
                totals = jnp.sum(atomic, axis=0)
            else:
                totals = jax.ops.segment_sum(atomic[:, 0], batch, count)
            return totals.sum(), (atomic, totals)

        (_, (atomic, totals)), (dr, dm, ds) = jax.value_and_grad(energy, (0, 1, 2), has_aux=True)(
            graph["pos"], graph["magmoms"], strain
        )
        return dict(
            atomic_energy=atomic, energy=totals, forces=-dr, magnetic_forces=-dm, virial=-ds
        )
