"""cuEquivariance edge operations in the path order of the STEP checkpoint."""

import math
from importlib.util import find_spec

import jax
import jax.numpy as jnp
import numpy as np


def edge_pairs(dst, src, shifts, nodes, capacity):
    """Pair directed bonds only if both endpoints and image shifts match.

    Self images and ambiguous image orderings can use the general kernel.
    A missing or unmatched reverse edge must never be inferred.
    """
    if not len(dst) or len(dst) % 2:
        return None
    left, right = np.flatnonzero(dst < src), np.flatnonzero(dst > src)
    if len(left) != len(right) or len(left) * 2 != len(dst):
        return None
    a = dst[left] * np.int64(nodes) + src[left]
    b = src[right] * np.int64(nodes) + dst[right]
    i, j = np.argsort(a, kind="stable"), np.argsort(b, kind="stable")
    if not np.array_equal(a[i], b[j]):
        return None
    left, right = left[i], right[j]
    if not np.array_equal(shifts[left], -shifts[right]):
        return None
    half = (capacity + 1) // 2
    # Keep masked edges distributed across atoms, too.
    order = np.tile(np.arange(half, dtype=np.int32) + len(left), (2, 1))
    order[0, : len(left)], order[1, : len(right)] = left, right
    return order


def dense_rows(dst, nodes, capacity):
    """Use one row per receiver if all real edges fit the current bucket."""
    width = (capacity + nodes - 1) // nodes
    counts = np.bincount(dst, minlength=nodes)
    peak = counts.max()
    # Allow one extra bucket for local density fluctuations. Very uneven
    # graphs use multiple blocks per receiver instead of padding every row.
    if width >= 16:
        width = ((width + 15) // 16) * 16
        if peak > width:
            width += 16
    if capacity < nodes or peak > width:
        return None
    cols = np.arange(width)
    slots = (counts.cumsum() - counts)[:, None] + cols
    slots[cols >= counts[:, None]] = len(dst)
    order = np.append(np.argsort(dst, kind="stable"), -1).astype(np.int32)
    return order[slots]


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
    first contraction once per atom or sum partial contractions by atom
    when arbitrary degrees require multiple blocks per receiver.
    """
    total = None
    if dst.ndim == 2:
        # Edges are in contiguous rows. Masked radial weights are exactly zero.
        a = angular.reshape(*dst.shape, -1)
        h = radial.reshape(*dst.shape, -1)
        # Keep the double-precision matrix products at the hidden width.
        # FP32 is faster with the bias folded into the same contraction.
        if h.dtype == jnp.float64:
            total = jnp.einsum("bes,be->bs", a, h[:, :, -1])
            h, kernel, bias = h[:, :, :-1], kernel[:, :-1], kernel[:, -1]
        moments = jnp.einsum("bes,ber->bsr", a, h)
    else:
        rows = _edge_blocks(dst, nodes)
        take = jnp.maximum(rows, 0)
        features = jnp.where(rows[:, :, None] >= 0, radial[take], 0)
        partial = jnp.einsum("bes,ber->bsr", angular[take], features)
        moments = jax.ops.segment_sum(partial, dst[take[:, 0]], nodes)
    result = []
    for region, part, dim, u, w in paths:
        projection = kernel[part].reshape(u, w, kernel.shape[1])
        block = moments[:, region].reshape(nodes, dim, u, kernel.shape[1])
        y = jnp.einsum("bkur,uwr->bwk", block, projection)
        if total is not None:
            shift = total[:, region].reshape(nodes, dim, u)
            y += jnp.einsum("bku,uw->bwk", shift, bias[part].reshape(u, w))
        result.append(y)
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
        src = src.ravel()
        if not len(src):
            return [jnp.zeros((n, w, dim), x[0].dtype) for _, _, dim, _, w in paths]
        # Only nodes need a layout change. Keep channels contiguous for CUDA.
        nodes = jnp.concatenate([v.swapaxes(1, 2).reshape(n, -1) for v in x], axis=1)
        angles = jnp.concatenate([v[:, 0] for v in harmonics[:n_harmonics]], axis=1)
        weight_index = None
        # For reciprocal pairs, both halves read the same radial weights.
        if not fc and 2 * len(weights) == len(src):
            weight_index = jnp.tile(jnp.arange(len(weights), dtype=jnp.int32), 2)
        (out,) = cuex.segmented_polynomial(
            poly,
            [nodes, angles] if fc else [weights, nodes, angles],
            [jax.ShapeDtypeStruct((len(src) if fc else n, poly.outputs[0].size), nodes.dtype)],
            indices=[src, None, None] if fc else [weight_index, src, None, dst],
            method=method,
        )
        if fc:
            return _fc_reduce(out, *weights, dst, n, paths)
        return [out[:, s].reshape(n, dim, u).swapaxes(1, 2) for s, _, dim, u, _ in paths]

    return convolve
