"""Spin-MLIPs SIB spin baths for STEP magnetic moments in μB."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import jax
import jax.numpy as jnp

# Use the same metal-unit constants as LAMMPS for the spin equations.
_HBAR = 4.135667403e-3 / (2 * math.pi)  # eV ps
_KB = 8.617343e-5  # eV/K
_FLOOR = 1.0e-10


def _rotate(moments, field, angle_scale):
    """Cayley update for dM/dt = rate * M cross field."""
    v = (0.5 * angle_scale) * field
    cross = jnp.cross(moments, v)
    return moments + 2 * (cross + jnp.cross(cross, v)) / (1 + (v * v).sum(-1, keepdims=True))


def _unit(vectors):
    length = jnp.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / jnp.where(length > 0, length, 1.0), length


def _reflect(magnitude):
    return jnp.where(magnitude < _FLOOR, jnp.abs(magnitude) + _FLOOR, magnitude)


@dataclass(frozen=True)
class SpinSIB:
    """Semi-implicit B thermostat matching Spin-MLIPs' LAMMPS FIX-SIB.

    temperature_K is the spin bath target and alpha_t the transverse Gilbert
    damping. Supplying gamma_L (μB²/(eV ps)) enables longitudinal fluctuations.
    Like load_potential, constructing the bath enables JAX x64. Construct it
    before converting double-precision inputs to JAX arrays.
    """

    temperature_K: float
    alpha_t: float
    gamma_L: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.temperature_K) or self.temperature_K < 0:
            raise ValueError("Spin temperature must be finite and nonnegative")
        if not math.isfinite(self.alpha_t) or self.alpha_t < 0:
            raise ValueError("Spin alpha_t must be finite and nonnegative")
        if self.gamma_L is not None and (not math.isfinite(self.gamma_L) or self.gamma_L <= 0):
            raise ValueError("Spin gamma_L must be finite and positive")
        # Also preserve NumPy float64 inputs when used without a STEP potential.
        jax.config.update("jax_enable_x64", True)

    @property
    def noise_width(self):
        return 3 if self.gamma_L is None else 4

    def half_step(
        self, moments, field, field_fn, dt_fs, noise=None, *, magnetic_mask=None, fixed_lengths=None
    ):
        """Advance spins by half of the full lattice step dt_fs at fixed positions.

        field and field_fn(M) are full -dE/dM arrays in eV/μB. Pass fresh
        independent standard normals for each half-step, shape (N, 3) for
        fixed length or (N, 4) for variable length. The fourth component
        drives the longitudinal update. At zero K noise can be omitted.
        magnetic_mask selects the active sites. A zero vector has no direction.
        For fixed-length dynamics, pass the initial (N,) lengths on every
        call to keep roundoff from accumulating over a long trajectory.
        """
        if isinstance(dt_fs, Real) and (not math.isfinite(dt_fs) or dt_fs <= 0):
            raise ValueError("dt_fs must be finite and positive")
        if moments.ndim != 2 or moments.shape[1] != 3 or field.shape != moments.shape:
            raise ValueError("Expected (N, 3) moment and field arrays")
        if noise is None:
            if self.temperature_K:
                raise ValueError("A finite-temperature SIB step requires Gaussian noise")
            noise = jnp.zeros((len(moments), self.noise_width), dtype=moments.dtype)
        if noise.shape != (len(moments), self.noise_width):
            raise ValueError(f"Expected noise of shape (N, {self.noise_width})")
        direction, magnitude = _unit(moments)
        active = magnitude > 0
        if fixed_lengths is not None:
            if self.gamma_L is not None or fixed_lengths.shape != (len(moments),):
                raise ValueError("fixed_lengths requires a fixed-length bath and shape (N,)")
            magnitude = fixed_lengths[:, None]
        if magnetic_mask is not None:
            if magnetic_mask.shape != (len(moments),):
                raise ValueError("Expected a magnetic mask of shape (N,)")
            active &= magnetic_mask[:, None]

        h = dt_fs * 0.0005  # half-step in ps
        kT = _KB * self.temperature_K
        gilbert = 1.0 + self.alpha_t**2
        # Both solves use the same noise and start from the saved direction.
        fluctuation = jnp.sqrt(2 * self.alpha_t * gilbert * kT * h / _HBAR) * noise[:, :3]

        def solve(s, m, force):
            omega = jnp.where(m > _FLOOR, m * force / _HBAR, 0.0)
            damped = omega - self.alpha_t * jnp.cross(omega, s)
            angle = (h * damped + fluctuation) / gilbert
            # FIX-SIB uses angular field cross direction, opposite to --spin-rate.
            return _unit(_rotate(direction, angle, -1.0))[0]

        predicted = solve(direction, magnitude, field)
        midpoint = 0.5 * (direction + predicted)
        trial = magnitude
        if self.gamma_L is not None:
            # Euler predictor in |M| with the raw, unprojected magnetic force.
            parallel = (direction * field).sum(-1, keepdims=True)
            start = jnp.maximum(magnitude, _FLOOR)
            trial = _reflect(start + self.gamma_L * h * parallel)

        # The SIB midpoint is deliberately unnormalized for the STEP call.
        mid_field = field_fn(jnp.where(active, midpoint * trial, moments))
        if mid_field.shape != field.shape:
            raise ValueError("field_fn must return an (N, 3) magnetic force array")
        final = solve(midpoint, trial, mid_field)
        if self.gamma_L is not None:
            # Heun corrector. Normalize only for the longitudinal projection.
            axis, length = _unit(midpoint)
            mid_parallel = (axis * mid_field).sum(-1, keepdims=True)
            drift = 0.5 * self.gamma_L * h * (parallel + mid_parallel)
            diffusion = jnp.sqrt(2 * self.gamma_L * kT * h) * noise[:, 3:4]
            updated = _reflect(start + drift + diffusion)
            magnitude = jnp.where(length < _FLOOR, magnitude, updated)
        return jnp.where(active, magnitude * final, moments)
