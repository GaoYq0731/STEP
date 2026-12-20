"""Use a STEP checkpoint in a JAX spin–lattice dynamics loop."""

from .jax_backend import JAXModel
from .jax_backend.md import make_energy_fn, type_indices
from .jax_backend.sib import SpinSIB
from .training import load_model_and_config

__all__ = ["SpinSIB", "load_potential"]


def load_potential(checkpoint, symbols, displacement_fn, *, tp_backend="native"):
    """Return a JAX function (positions, moments) -> (energy, forces, magnetic_forces).

    Give one chemical symbol per atom and a JAX-MD displacement function.
    Inputs have shape (N, 3) in Å and μB. Outputs are in eV, eV/Å and eV/μB.
    The optional neighbor= argument accepts a JAX-MD neighbor list. Periodic
    systems must satisfy the minimum-image convention for the model cutoff.
    Set tp_backend="cueq" for cuEquivariance edge operations on FC and UVU models.
    """
    import jax
    import jax.numpy as jnp

    reference, config = load_model_and_config(checkpoint)
    numbers = type_indices(reference, config["elements"], symbols)
    model, params = JAXModel.from_torch(reference, double=True, tp_backend=tp_backend)
    energy = make_energy_fn(model, params, numbers, None, displacement_fn)
    evaluate = jax.value_and_grad(energy, argnums=(0, 1))

    @jax.jit
    def potential(positions, moments, *, neighbor=None, **kwargs):
        r = jnp.asarray(positions, dtype=jnp.float64)
        m = jnp.asarray(moments, dtype=jnp.float64)
        value, (dr, dm) = evaluate(r, m, neighbor=neighbor, **kwargs)
        return value, -dr, -dm

    return potential
