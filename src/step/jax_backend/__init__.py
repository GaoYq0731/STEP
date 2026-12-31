"""Optional JAX backend for STEP v3 models."""

try:
    from .model import JAXModel, as_jax, device_for
except ModuleNotFoundError as exc:
    if exc.name in {"jax", "e3nn_jax", "jax_md"}:
        raise ImportError("Install the JAX backend with python -m pip install '.[jax]'") from exc
    raise

__all__ = ["JAXModel", "as_jax", "device_for"]
