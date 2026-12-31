"""Differentiable STEP loss on mixed labelled and unlabelled graphs."""

import jax
import jax.numpy as jnp


def _project(forces, moments):
    norm = jnp.linalg.norm(moments, axis=-1, keepdims=True)
    unit = moments / jnp.maximum(norm, 1e-12)
    return forces - (forces * unit).sum(axis=-1, keepdims=True) * unit


def losses(model, params, batch, training):
    pred = model.predict(params, batch)
    atoms = batch.get("atom_mask", jnp.ones_like(batch["numbers"], dtype=bool))
    counts = jax.ops.segment_sum(
        atoms.astype(pred["energy"].dtype), batch["batch"], len(batch["energy"])
    )

    def error(diff, mask):
        # Mask NaN placeholders *before* squaring. At a zero residual choose
        # the same zero MAE subgradient as torch.nn.functional.l1_loss.
        valid = jnp.broadcast_to(mask.reshape((-1,) + (1,) * (diff.ndim - 1)), diff.shape)
        diff = jnp.where(valid, diff, 0)
        if training["loss_type"] == "mae":
            values = diff * jnp.sign(diff)
        else:
            values = jnp.square(diff)
        return values.sum() / jnp.maximum(valid.sum(), 1)

    m_pred, m_true = pred["magnetic_forces"], batch["magnetic_forces"]
    if training["project_magnetic_forces"]:
        m_pred = _project(m_pred, batch["magmoms"])
        m_true = _project(m_true, batch["magmoms"])
    magnetic = atoms & batch["magnetic_force_mask"] & model.magnetic_mask(batch["numbers"])
    energy = error((pred["energy"] - batch["energy"]) / jnp.maximum(counts, 1), counts > 0)
    forces = error(pred["forces"] - batch["forces"], atoms)
    virial = error(pred["virial"] - batch["virial"], batch["virial_mask"])
    mag = error(m_pred - m_true, magnetic)
    total = (
        float(training["energy_weight"]) * energy
        + float(training["force_weight"]) * forces
        + float(training["virial_weight"]) * virial
        + float(training["magnetic_force_weight"]) * mag
    )
    return dict(total=total, energy=energy, forces=forces, virial=virial, magnetic_forces=mag)
