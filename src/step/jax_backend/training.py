"""JIT-compiled STEP training, with a v3 Adam/EMA checkpoint bridge."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.flatten_util import ravel_pytree
from torch.nn.functional import pad
from tqdm import tqdm

from .loss import losses
from .model import JAXModel, as_jax, device_for


def _capacity(size):
    # Bound the number of compilations on variable-size graphs without padding
    # every batch to the largest structure in the dataset.
    return 1 << (size - 1).bit_length() if size else 1


def _batch(batch, model, device):
    numbers, edges = batch["numbers"], batch["edge_index"]
    n, m = len(numbers), edges.shape[1]
    if not n or (numbers < 0).any() or (numbers >= len(model.references)).any():
        raise ValueError("Invalid STEP type indices")
    if (edges < 0).any() or (edges >= n).any():
        raise ValueError("Edge index outside graph")
    a, e = _capacity(n), _capacity(m)
    inputs = {key: batch[key] for key in ("energy", "virial", "virial_mask")}
    for key in (
        "numbers",
        "batch",
        "magnetic_force_mask",
        "pos",
        "magmoms",
        "forces",
        "magnetic_forces",
    ):
        x = batch[key]
        inputs[key] = pad(x, (0, 0) * (x.ndim - 1) + (0, a - n))
    # Masked messages are zero, but their scatter updates still run. Spread
    # them over the atoms so a large padded batch doesn't serialize on atom 0.
    padding = torch.arange(e - m, dtype=edges.dtype, device=edges.device) % n
    inputs.update(
        atom_mask=torch.arange(a) < n,
        edge_index=torch.cat((edges, padding.expand(2, -1)), dim=1),
        shifts=pad(batch["shifts"], (0, 0, 0, e - m)),
        edge_mask=torch.arange(e) < m,
    )
    layout = model.edge_layout(
        edges.detach().cpu().numpy(), batch["shifts"].detach().cpu().numpy(), a, e
    )
    inputs.update({k: torch.from_numpy(v) for k, v in layout.items() if v is not None})
    return as_jax(inputs, device)


def predictor(reference, device, *, tp_backend="native"):
    """Adapt the pure JAX predictor to the common host-side metrics and plots."""
    device = device_for(device)
    model, params = JAXModel.from_torch(reference, device, tp_backend=tp_backend)
    evaluate = jax.jit(model.predict)

    def predict(batch):
        with jax.default_matmul_precision("highest"):
            result = jax.device_get(evaluate(params, _batch(batch, model, device)))
        n = len(batch["numbers"])
        return {
            key: torch.from_numpy(np.array(value if key in {"energy", "virial"} else value[:n]))
            for key, value in result.items()
        }

    return predict


def _training_step(model, unpack, settings, group, decay):
    beta1, beta2 = group["betas"]
    eps, amsgrad = group["eps"], group["amsgrad"]
    weight_decay = group["weight_decay"]
    clip = float(settings["gradient_clip_norm"])

    def objective(flat, batch):
        metrics = losses(model, unpack(flat), batch, settings)
        return metrics["total"], metrics

    def step(state, batch, lr):
        flat, shadow, first, second, peak, count = state
        (_, metrics), grad = jax.value_and_grad(objective, has_aux=True)(flat, batch)
        # Match torch.optim.Adam, including coupled L2 decay *after* clipping
        # and AMSGrad's maximum of the uncorrected second moment.
        grad *= jnp.minimum(1.0, clip / (jnp.linalg.norm(grad) + 1e-6))
        grad += weight_decay * flat
        first += (grad - first) * (1 - beta1)
        second = beta2 * second + (1 - beta2) * grad**2
        if amsgrad:
            peak = jnp.maximum(peak, second)
        count += 1
        if flat.dtype == jnp.float32:
            # Avoid cancellation in 1 - 0.999**count for small counts.
            correction1 = -jnp.expm1(count * float(np.log(beta1)))
            correction2 = -jnp.expm1(count * float(np.log(beta2)))
        else:
            correction1 = 1 - beta1**count
            correction2 = 1 - beta2**count
        denom = (
            jnp.sqrt(peak if amsgrad else second) / jnp.sqrt(correction2).astype(flat.dtype) + eps
        )
        flat -= (lr / correction1).astype(flat.dtype) * first / denom
        # Match PyTorch's shadow.mul_(decay).add_(flat, alpha=1-decay).
        # Keep the new term first so XLA can fuse it with the addition.
        shadow = (1 - decay) * flat + jax.lax.optimization_barrier(decay * shadow)
        return (flat, shadow, first, second, peak, count), metrics

    # Each step replaces its entire state. Reuse those device buffers for
    # the updated parameters, EMA and Adam slots.
    return jax.jit(step, donate_argnums=(0,))


class JAXRunner:
    """Keep weights and optimizer on the JAX device between checkpoint writes."""

    def __init__(self, reference, optimizer, ema, settings):
        self.device = device_for(settings["device"])
        self.model, params = JAXModel.from_torch(
            reference, self.device, tp_backend=settings.get("tp_backend", "native")
        )
        self.parameters = dict(reference.named_parameters())
        self.ema = ema
        self.optimizer = optimizer
        self.group = optimizer.param_groups[0]
        self.keys = ["exp_avg", "exp_avg_sq"]
        if self.group["amsgrad"]:
            self.keys.append("max_exp_avg_sq")
        flat, self.unpack = ravel_pytree(params)
        shadow, _ = ravel_pytree(as_jax(ema.shadow, self.device))
        slots = [jnp.zeros_like(flat) for _ in self.keys]
        count = 0
        if optimizer.state:
            states = {name: optimizer.state[p] for name, p in self.parameters.items()}
            steps = {int(state["step"]) for state in states.values()}
            if len(steps) != 1:
                raise ValueError("Expected the same Adam step for every STEP parameter")
            count = steps.pop()
            for i, key in enumerate(self.keys):
                tensors = {name: state[key] for name, state in states.items()}
                slots[i], _ = ravel_pytree(as_jax(tensors, self.device))
        if not self.group["amsgrad"]:
            slots.append(None)
        self.state = (flat, shadow, *slots, jax.device_put(np.int32(count), self.device))
        self.step = _training_step(self.model, self.unpack, settings, self.group, ema.decay)
        self.validate = jax.jit(lambda x, b: losses(self.model, self.unpack(x), b, settings))
        self.precision = "high" if settings["allow_tf32"] else "highest"

    @torch.no_grad()
    def _sync_checkpoint(self):
        # The host optimizer is the serialization format. Only JAX updates it.
        flat, shadow, *slots, count = self.state
        params, averages, *moments = jax.device_get(
            [self.unpack(x) for x in (flat, shadow, *slots) if x is not None]
        )
        step = int(count)
        for name, parameter in self.parameters.items():
            parameter.copy_(torch.tensor(params[name]))
            self.ema.shadow[name].copy_(torch.tensor(averages[name]))
            state = self.optimizer.state[parameter]
            state["step"] = torch.tensor(float(step), dtype=torch.float32)
            for key, moment in zip(self.keys, moments):
                state[key] = torch.tensor(moment[name])

    def epoch(self, loader, training, description):
        rows = []
        batches = tqdm(loader, desc=description, leave=False) if description else loader
        with jax.default_matmul_precision(self.precision):
            for batch in batches:
                inputs = _batch(batch, self.model, self.device)
                if training:
                    self.state, metrics = self.step(self.state, inputs, self.group["lr"])
                else:
                    metrics = self.validate(self.state[1], inputs)
                rows.append(metrics)
        rows = jax.device_get(rows)
        result = {key: float(np.mean([float(r[key]) for r in rows])) for key in rows[0]}
        if not all(np.isfinite(v) for v in result.values()):
            raise FloatingPointError(f"Non-finite STEP loss: {result}")
        if training:
            self._sync_checkpoint()
        return result
