"""cuEquivariance edge operations in the path order of the STEP checkpoint."""

import math
from importlib.util import find_spec

import jax
import jax.numpy as jnp
import numpy as np


def _edge_blocks(dst, nodes):
    """Group arbitrary directed edges into fixed-size blocks, one owner per block.

    A high-degree atom can own multiple blocks. Each atom needs at most
    width - 1 padding slots, so the static capacity never drops an edge.
    """
    edges = len(dst)
    width = min(64, 1 << ((edges - 1) // nodes).bit_length())
    blocks = (edges + nodes * (width - 1)) // width
    dst = dst.astype(jnp.int32)
    order = jnp.argsort(dst).astype(jnp.int32)
    counts = jnp.bincount(dst, length=nodes).astype(jnp.int32)
    padding = (-counts) % width
    offsets = jnp.cumsum(padding, dtype=jnp.int32) - padding
    slots = jnp.arange(edges, dtype=jnp.int32) + offsets[dst[order]]
    rows = jnp.full((blocks * width,), -1, jnp.int32).at[slots].set(order)
    return rows.reshape(blocks, width)


def _fc_reduce(angular, radial, kernel, dst, nodes, paths):
    """Use linearity of the final radial projection to avoid per-edge FC matrices.

    For angular features A, radial activations H (including a bias column),
    and projection P, sum_e A_e (H_e P) = (sum_e A_e H_e) P. Perform the
    first contraction within each block and sum partial outputs by atom.
    """
    rows = _edge_blocks(dst, nodes)
    take = jnp.maximum(rows, 0)
    owner = dst[take[:, 0]]
    features = jnp.where(rows[:, :, None] >= 0, radial[take], 0)
    moments = jnp.einsum("bes,ber->bsr", angular[take], features)
    result = []
    for region, part, dim, u, w in paths:
        projection = kernel[part].reshape(u, w, kernel.shape[1])
        block = moments[:, region].reshape(len(rows), dim, u, kernel.shape[1])
        mixed = jnp.einsum("bkur,uwr->bwk", block, projection)
        result.append(jax.ops.segment_sum(mixed, owner, nodes))
    return result


def edge_convolution(tp, couplings, device, *, fc):
    """Build the static polynomial once, outside JAX transformations."""
    try:
        import cuequivariance as cue
        import cuequivariance_jax as cuex
    except ImportError as exc:
        raise ImportError(
            "Install the optional STEP dependencies with pip install '.[cueq]'"
        ) from exc

    platform = device.platform if device is not None else jax.default_backend()
    method = "uniform_1d" if platform == "gpu" else "naive"
    if platform == "gpu" and find_spec("cuequivariance_ops_jax") is None:
        raise ImportError(
            "Install cuequivariance-ops-jax-cu12 or -cu13 matching your CUDA runtime and cuEquivariance version"
        )

    # UVU fuses gather, weight multiplication, tensor product and scatter.
    # FC keeps one angular block per path for the grouped channel mixing.
    stp = cue.SegmentedTensorProduct.from_subscripts("iu,j,ku+ijk" if fc else "u,iu,j,ku+ijk")
    first = 0 if fc else 1
    for mul, ir in tp.irreps_in1:
        stp.add_segment(first, (ir.dim, mul))
    n_harmonics = 1 + max(ins.i_in2 for ins in tp.instructions)
    for _, ir in tp.irreps_in2[:n_harmonics]:
        stp.add_segment(first + 1, (ir.dim,))
    paths = []
    start = 0
    for ins, part, cg, _ in couplings:
        i, j, k = ins.i_in1, ins.i_in2, ins.i_out
        u = tp.irreps_in1[i].mul
        w, out_ir = tp.irreps_out[k]
        dim = out_ir.dim
        if cg is None:
            # Scalar coupling is the identity or a dot product.
            shape = (tp.irreps_in1[i].ir.dim, tp.irreps_in2[j].ir.dim, dim)
            cg = np.eye(max(shape)).reshape(shape) / math.sqrt(max(shape))
        indices = (i, j, None) if fc else (None, i, j, None)
        stp.add_path(*indices, c=np.asarray(cg, np.float64) * ins.path_weight)
        paths.append((slice(start, start + dim * u), part, dim, u, w))
        start += dim * u
    poly = cue.SegmentedPolynomial.eval_last_operand(stp)

    def convolve(x, harmonics, weights, src, dst):
        n = len(x[0])
        if not len(src):
            return [jnp.zeros((n, w, dim), x[0].dtype) for _, _, dim, _, w in paths]
        # Only nodes need a layout change. Keep channels contiguous for CUDA.
        nodes = jnp.concatenate([v.swapaxes(1, 2).reshape(n, -1) for v in x], axis=1)
        angles = jnp.concatenate([v[:, 0] for v in harmonics[:n_harmonics]], axis=1)
        (out,) = cuex.segmented_polynomial(
            poly,
            [nodes, angles] if fc else [weights, nodes, angles],
            [jax.ShapeDtypeStruct((len(src) if fc else n, poly.outputs[0].size), nodes.dtype)],
            indices=[src, None, None] if fc else [None, src, None, dst],
            method=method,
        )
        if fc:
            return _fc_reduce(out, *weights, dst, n, paths)
        return [out[:, s].reshape(n, dim, u).swapaxes(1, 2) for s, _, dim, u, _ in paths]

    return convolve
