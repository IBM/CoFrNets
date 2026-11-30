# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Continuants and continued fractions, as plain functions of tensors.

Depth is always the last dimension; any leading shape is accepted.
"""

import torch

from .division import divide, parse_division


def continuants(a, b=None, *, sign=1):
    """Computes the continuants of continued fractions.

    The recurrence is K[..., k] = a[..., k] * K[..., k+1] + sign * b[..., k+1] * K[..., k+2],
    starting from K[..., depth] = 1 and K[..., depth-1] = a[..., depth-1].

    Args:
        a: (..., depth) partial denominators.
        b: (..., depth) partial numerators, or None for all ones.
        sign: +1 for a_0 + 1/(a_1 + ...), or -1 for the symmetric tridiagonal determinant form
            a_0 - 1/(a_1 - ...). The two describe the same function class under
            a_k -> (-1)^k a_k.

    Returns:
        (..., depth + 1) continuants, with K[..., 0] the full continuant and K[..., depth] = 1.

    Raises:
        ValueError: If depth is less than 1.
    """
    depth = a.shape[-1]
    if depth < 1:
        raise ValueError(f"depth must be at least 1, got {depth}")

    # Built from a list and stacked (no in-place writes), so autograd can differentiate it
    K = [None] * (depth + 1)
    K[depth] = torch.ones_like(a[..., 0])
    K[depth - 1] = a[..., depth - 1]
    for k in range(depth - 2, -1, -1):
        tail = K[k + 2] if b is None else b[..., k + 1] * K[k + 2]
        K[k] = a[..., k] * K[k + 1] + tail if sign > 0 else a[..., k] * K[k + 1] - tail

    return torch.stack(K, dim=-1)


def cont_frac(a, b=None, *, sign=1, division='logexp', backward='autograd',
              compute_dtype=torch.float32):
    """Evaluates continued fractions b_0 * K[1] / K[0].

    Args:
        a: (..., depth) partial denominators.
        b: (..., depth) partial numerators, or None for all ones.
        sign: +1 or -1, as in `continuants`.
        division: How the division by K[0] is protected: a `Division` object, a registered
            name, a dict, or None for exact division. See `cofrnet.division`.
        backward: 'autograd' (PyTorch differentiates the forward) or 'custom' (the hand-written
            backward, which computes the gradient from the forward's continuants).
        compute_dtype: Minimum precision for the recurrence, e.g. float32 under bf16 autocast.
            Inputs of higher precision are kept. None computes in the input's dtype.

    Returns:
        (...,) continued fraction values, in the dtype of `a`.

    Raises:
        ValueError: If `backward` is unknown.
    """
    division = parse_division(division)
    if backward not in ('autograd', 'custom'):
        raise ValueError(f"backward must be 'autograd' or 'custom', got {backward!r}")

    orig_dtype = a.dtype
    if compute_dtype is not None:
        dtype = torch.promote_types(a.dtype, compute_dtype)
        a = a.to(dtype)
        if b is not None:
            b = b.to(dtype)

    if backward == 'custom':
        # Imported here because _custom_grad itself uses continuants()
        from ._custom_grad import CoFrContinuant
        output = CoFrContinuant.apply(a, b, sign, division)
    else:
        K = continuants(a, b, sign=sign)
        output = divide(K[..., 1], K[..., 0], division)
        if b is not None:
            output = output * b[..., 0]

    return output.to(orig_dtype)
