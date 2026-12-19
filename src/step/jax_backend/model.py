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


def _tensor_product(module):
    # Use the actual v3 buffers, including their original rounding when a
    # float32 checkpoint is promoted to float64 for dynamics.
    wigner = {
        name.split(".")[-1]: value.detach().cpu().numpy().copy()
        for name, value in module.named_buffers()
        if "_w3j_" in name
    }
    paths = []
    for ins, part in _paths(module):
        a = module.irreps_in1[ins.i_in1].ir.l
        b = module.irreps_in2[ins.i_in2].ir.l
        c = module.irreps_out[ins.i_out].ir.l
        # e3nn specializes scalar paths with an exact 1/sqrt(dim) factor.
        cg = wigner[f"_w3j_{a}_{b}_{c}"] if min(a, b, c) else None
        paths.append((ins, part, cg, c))
    shapes = [(mul, ir.dim) for mul, ir in module.irreps_out]
    shared = module.shared_weights

    def apply(left, right, weights):
        n = len(left[0])
        out = [None] * len(shapes)
        for ins, part, cg, ell in paths:
            x, y = left[ins.i_in1], right[ins.i_in2]
            w = weights[..., part].reshape((*weights.shape[:-1], *ins.path_shape))
            if cg is not None:
                xy = jnp.einsum("nui,nvj,ijk->nuvk", x, y, cg)
            elif ell == 0:
                xy = jnp.einsum("nui,nvi->nuv", x, y)[..., None] / math.sqrt(x.shape[-1])
            else:
                xy = x[:, :, None, :] * y[:, None, :, :] / math.sqrt(2 * ell + 1)
            if shared:
                value = jnp.einsum("uvw,nuvk->nwk", w, xy)
            elif ins.connection_mode == "uvu":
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
    def __init__(self, layer, index):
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
        self.edge = _tensor_product(layer.tensor_product)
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
        return _dense(p, self.prefix + "tp_weight_proj", hidden) * envelope

    def update(self, p, x, edges, harmonics, weights):
        def linear(name, features):
            return self.linear[name](features, p[self.prefix + name + ".weight"])

        dst, src = edges
        transformed = [(v / self.scale)[src] for v in linear("linear_input", x)]
        messages = self.edge(transformed, harmonics, weights)
        env = [jax.ops.segment_sum(m, dst, len(x[0])) for m in messages]
        coupled = self.center(
            linear("linear_environment", env),
            linear("linear_center", x),
            p[self.prefix + "center_environment_product.weight"],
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


class JAXModel:
    """Static STEP architecture. Pass parameters explicitly to jit, grad or vmap."""

    def __init__(self, model):
        if model.energy_scale.element_size() == 8:
            jax.config.update("jax_enable_x64", True)
        self.layers = [_Layer(layer, i) for i, layer in enumerate(model.layers)]
        self.cutoff = model.cutoff
        self.order = model.cutoff_polynomial_order
        self.lmax_position = model.lmax_position
        self.lmax_magnetic = model.lmax_magnetic
        self.magnetic_types = tuple(model.embedding.magnetic_type_indices.tolist())
        self.reference = float(model.embedding.magnetic_moment_reference)
        self.references = model.element_reference_energies.detach().cpu().numpy().copy()
        self.scale = float(model.energy_scale)
        self.reversal = model.enforce_time_reversal
        self.readout_hidden = len(model.readout_hidden_dims)

    @classmethod
    def from_torch(cls, model, device=None, *, double=False):
        """Return the static model and a trainable pytree keyed by STEP parameter name."""
        potential = cls(model)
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

    def magnetic_mask(self, numbers):
        return jnp.isin(numbers, jnp.asarray(self.magnetic_types, dtype=numbers.dtype))

    def _embedding(self, p, numbers, moments):
        mask = self.magnetic_mask(numbers)[:, None]
        m = moments / self.reference
        magnitude = jnp.sum(m**2, axis=-1, keepdims=True) * mask
        species = p["embedding.species_embedding.weight"][numbers]
        scalar = species * _mlp(p, "embedding.magnitude_mlp", magnitude, 1)
        angular = _harmonics(m, self.lmax_magnetic)
        return [scalar[..., None]] + [
            scalar[..., None] * (y * mask[..., None]) for y in angular[1:]
        ]

    def __call__(self, params, graph):
        """Return (N, 1) atomic energies on a directed STEP graph."""
        pos = graph["pos"]
        dst, src = graph["edge_index"]
        vec = pos[src] - pos[dst] + graph.get("shifts", 0.0)
        return self.atomic_from_vectors(params, graph, vec)

    def atomic_from_vectors(self, params, graph, vec):
        """Evaluate using externally computed source-minus-destination vectors."""
        numbers, edges = graph["numbers"], graph["edge_index"]
        if "edge_mask" in graph:
            # The dummy direction has nonzero norm and exactly zero cutoff.
            dummy = jnp.array([self.cutoff, 0.0, 0.0], dtype=vec.dtype)
            vec = jnp.where(graph["edge_mask"][:, None], vec, dummy)
        # torch.norm chooses a zero subgradient at coinciding sites.
        squared = jnp.sum(vec**2, axis=-1, keepdims=True)
        length = jnp.where(squared == 0, 0, jnp.sqrt(jnp.where(squared == 0, 1, squared)))
        directions = vec / jnp.maximum(length, 1e-12)
        angular = _harmonics(directions, self.lmax_position)
        x, k = length / self.cutoff, self.order
        envelope = (
            1.0
            - (k + 1) * (k + 2) / 2 * x**k
            + k * (k + 2) * x ** (k + 1)
            - k * (k + 1) / 2 * x ** (k + 2)
        ) * (length < self.cutoff)
        prefactor = math.sqrt(2.0 / self.cutoff) / (length + 1e-9)
        positive = self._embedding(params, numbers, graph["magmoms"])
        if self.reversal:
            # Y_l(-m) = (-1)^l Y_l(m). Both orientations share the radial graph.
            negative = [(-1) ** ell * y for ell, y in enumerate(positive)]
        scalars = [positive[0][..., 0]]
        for layer in self.layers:
            weights = layer.weights(params, x, prefactor, envelope)
            positive = layer.update(params, positive, edges, angular, weights)
            values = positive[0]
            if self.reversal:
                negative = layer.update(params, negative, edges, angular, weights)
                values = (values + negative[0]) * 0.5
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
