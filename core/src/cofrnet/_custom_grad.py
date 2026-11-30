# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Hand-written backward for continued fractions (backward='custom').

By Lemma 2 of arXiv:2601.21766, the gradient of b_0 K[1] / K[0] with respect to a_k is
p[k+1] (K[k+1] / K[0])^2, where p is the cumulative product of the negated effective numerators.
So the backward needs only ratios of continuants already computed in the forward, rather than
the second (adjoint) recurrence that autograd runs. The forward also saves the prepared
denominator (e.g. the capped reciprocal of K[0]), so the forward and backward together divide
only once.

Where the forward's reciprocal is capped (|K[0]| < epsilon), the same formula is applied with the
capped reciprocal. That is a surrogate, not the gradient of the capped forward: it equals the
gradient of the uncapped continued fraction scaled by (K[0] / epsilon)^2.
"""

import torch

from .functional import continuants
from .division import apply, prepare


class CoFrContinuant(torch.autograd.Function):
    """Continued fractions b_0 K[1] / K[0] with the hand-written backward."""

    @staticmethod
    def forward(ctx, a, b, sign, division):
        """Evaluates the continued fractions and saves what the backward needs.

        Args:
            ctx: Autograd context.
            a: (..., depth) partial denominators.
            b: (..., depth) partial numerators, or None for all ones.
            sign: +1 or -1, as in `continuants`.
            division: `Division` object protecting the division by K[0], or None.

        Returns:
            (...,) continued fraction values.
        """
        K = continuants(a, b, sign=sign)
        # Prepared with a trailing singleton dim, so it broadcasts over all of K in the backward
        prepared = prepare(K[..., :1], division)
        output = apply(K[..., 1:2], prepared, division).squeeze(-1)
        if b is not None:
            output = output * b[..., 0]

        ctx.save_for_backward(K, b, *prepared)
        ctx.sign = sign
        ctx.division = division
        return output

    @staticmethod
    def backward(ctx, grad_output):
        K, b, *prepared = ctx.saved_tensors
        grad_a = grad_b = None
        depth = K.shape[-1] - 1

        # Ratios K[k] / K[0], reusing the forward's prepared denominator, so no further dividing
        K_ratio = apply(K, tuple(prepared), ctx.division)

        # Effective numerators: b_0 multiplies the output; sign * b_k (k >= 1) enters the recurrence
        if b is None:
            b_eff = torch.full((depth,), float(ctx.sign), dtype=K.dtype, device=K.device)
            b_eff[0] = 1.0
        else:
            b_eff = torch.cat((b[..., :1], ctx.sign * b[..., 1:]), dim=-1)
        # p[k] = prod_{j < k} (-b_eff[j]), with p[0] = 1
        p = torch.cat((torch.ones_like(b_eff[..., :1]), torch.cumprod(-b_eff, dim=-1)), dim=-1)

        if ctx.needs_input_grad[0]:
            grad_a = p[..., 1:] * K_ratio[..., 1:] ** 2 * grad_output.unsqueeze(-1)

        if b is not None and ctx.needs_input_grad[1]:
            # d/d b_eff[k] = p[k] K[k] K[k+1] / K[0]^2, then the chain rule through
            # b_eff[k] = sign * b_k for k >= 1. Checked against autograd in test_gradients.py.
            grad_b = p[..., :-1] * K_ratio[..., :-1] * K_ratio[..., 1:]
            if ctx.sign < 0:
                grad_b = torch.cat((grad_b[..., :1], -grad_b[..., 1:]), dim=-1)
            grad_b = grad_b * grad_output.unsqueeze(-1)

        return grad_a, grad_b, None, None
