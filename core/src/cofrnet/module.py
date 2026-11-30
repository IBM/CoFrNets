# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""The CoFrNet module: A linear combination of continued fractions plus a linear term."""

import torch
from torch import nn

from ._validate import dtype_name, resolve_options
from .clip import MinMaxClipper
from .functional import cont_frac

PRESETS = {
    # Non-Expanding Gated Continued Fraction Architecture (NeurIPS 2026). Different
    # configurations worked best for different models in its experiments; this one was the best
    # or close to it.
    'logexp': dict(sign=1, division={'name': 'logexp', 'epsilon': 0.1}, a_reparam=None,
                   clip=True, backward='custom', compute_dtype=None),
    # Spec-CoFrGeNet, whose experiments used this preset. The CoFrNet defaults are this preset.
    'spectral': dict(sign=-1, division=None,
                     a_reparam={'name': 'gershgorin_spd', 'margin': 1e-3}, clip=False,
                     backward='autograd', compute_dtype='float32'),
}


class CoFrNet(nn.Module):
    """A CoFrNet: y = linear_direct(x) + linear_output(continued fractions of x).

    Contains `width` continued fractions of depth `depth`. The partial denominators of these
    continued fractions are affine functions of the input, a = linear_den(x), optionally passed
    through `a_reparam`. With `generalized=True`, the partial numerators are affine too,
    b = linear_num(x). The continued fraction outputs are optionally clipped at evaluation time
    to the range seen in training, and combined linearly.

    The defaults are the 'spectral' preset, which the Spec-CoFrGeNet experiments used: the
    partial denominators are reparameterized by `GershgorinSPD` (margin 1e-3), the division is
    exact ('auto' resolves to None), the outputs are not clipped, and gradients are computed by
    autograd.

    Parameter names (`linear_direct`, `linear_den`, `linear_num`, `linear_output`, and the
    `clipper.min` / `clipper.max` buffers) are part of the public API, as are the layouts of
    `linear_den` and `linear_num`: their outputs are (width, depth) flattened, so row
    w * depth + k produces a_k of continued fraction w.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        width: Number of continued fractions. 0 gives the linear term only.
        depth: Depth of each continued fraction. 0 gives the linear term only.
        bias: Include bias terms in the linear layers (except `linear_output`).
        generalized: Learn the partial numerators b instead of fixing them at 1. Requires an
            `a_reparam` that supports it, or None; the Gershgorin reparameterizations, including
            the default, do not.
        sign: +1 for a_0 + 1/(a_1 + ...), or -1 (the default) for a_0 - 1/(a_1 - ...).
        division: How the division by K[0] is protected: a `Division` object, a registered name
            ('cap', 'logexp'), a dict, or None for exact division. 'auto' means None if
            `a_reparam` is a Gershgorin reparameterization and 'logexp' otherwise.
        a_reparam: Reparameterization of the partial denominators: a `Reparam` object, a
            registered name ('gershgorin_spd', the default, or 'gershgorin_pl'), a dict, or None
            for no reparameterization.
        clip: Clip continued fraction outputs at evaluation time (see `MinMaxClipper`). Off by
            default.
        backward: 'autograd' (the default) or 'custom' (the hand-written backward). They
            compute different gradients where the division is capped; see
            `cofrnet._custom_grad`.
        compute_dtype: Minimum precision of the continued fraction computation, as a torch.dtype,
            its name, or None for the input's dtype.

    Raises:
        ValueError, TypeError: For invalid or incompatible options.
    """

    def __init__(self, in_features, out_features, width, depth, *, bias=True, generalized=False,
                 sign=-1, division='auto', a_reparam='gershgorin_spd', clip=False,
                 backward='autograd', compute_dtype=torch.float32):
        super().__init__()
        self.division, self.a_reparam, self.compute_dtype = resolve_options(
            width=width, depth=depth, generalized=generalized, sign=sign, division=division,
            a_reparam=a_reparam, backward=backward, compute_dtype=compute_dtype)
        self.in_features = in_features
        self.out_features = out_features
        self.width = width
        self.depth = depth
        self.bias = bias
        self.generalized = generalized
        self.sign = sign
        self.clip = clip
        self.backward = backward

        self.linear_direct = nn.Linear(in_features, out_features, bias)
        if self.has_cont_frac:
            self.linear_den = nn.Linear(in_features, width * depth, bias)
            if generalized:
                self.linear_num = nn.Linear(in_features, width * depth, bias)
            if clip:
                self.clipper = MinMaxClipper(width)
            self.linear_output = nn.Linear(width, out_features, bias=False)

    @property
    def has_cont_frac(self):
        """Whether the module has continued fractions (width and depth both positive)."""
        return self.width > 0 and self.depth > 0

    @classmethod
    def from_preset(cls, name, in_features, out_features, width, depth, **overrides):
        """Constructs a CoFrNet from a named preset in `PRESETS`, with optional overrides.

        Raises:
            ValueError: If `name` is not a preset.
        """
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
        return cls(in_features, out_features, width, depth, **{**PRESETS[name], **overrides})

    def forward(self, x):
        """Computes the CoFrNet output.

        Args:
            x: (..., in_features) inputs.

        Returns:
            (..., out_features) outputs.
        """
        output = self.linear_direct(x)
        if not self.has_cont_frac:
            return output

        a, b = self.partial_dens_nums(x)
        cf = cont_frac(a, b, sign=self.sign, division=self.division, backward=self.backward,
                       compute_dtype=self.compute_dtype)
        if self.clip:
            cf = self.clipper(cf)
        # The continued fractions may be in higher precision than the linear layers
        return output + self.linear_output(cf.to(self.linear_output.weight.dtype))

    def partial_dens_nums(self, x):
        """Computes the partial denominators and numerators of the continued fractions.

        These are the inputs that `forward` passes to `cont_frac`, so that the continued
        fractions, or their continuants, can be inspected separately.

        Args:
            x: (..., in_features) inputs.

        Returns:
            A tuple (a, b) of (..., width, depth) tensors: the partial denominators after
            `a_reparam`, and the partial numerators, or None if not `generalized`.

        Raises:
            ValueError: If the module has no continued fractions.
        """
        if not self.has_cont_frac:
            raise ValueError("module has no continued fractions (width or depth is 0)")
        a = self.linear_den(x).unflatten(-1, (self.width, self.depth))
        b = self.linear_num(x).unflatten(-1, (self.width, self.depth)) if self.generalized else None
        if self.a_reparam is not None:
            a = self.a_reparam(a)
        return a, b

    def reset_clip(self):
        """Forgets the clipping range recorded in training, if clipping is enabled."""
        if self.has_cont_frac and self.clip:
            self.clipper.reset()

    def config(self):
        """Returns the constructor arguments as plain data, so that CoFrNet(**config()) rebuilds
        the same configuration and the result can be stored in a checkpoint."""
        return dict(
            in_features=self.in_features, out_features=self.out_features, width=self.width,
            depth=self.depth, bias=self.bias, generalized=self.generalized, sign=self.sign,
            division=None if self.division is None else self.division.to_dict(),
            a_reparam=None if self.a_reparam is None else self.a_reparam.to_dict(),
            clip=self.clip, backward=self.backward, compute_dtype=dtype_name(self.compute_dtype))

    def extra_repr(self):
        parts = [f'in_features={self.in_features}', f'out_features={self.out_features}',
                 f'width={self.width}', f'depth={self.depth}', f'sign={self.sign:+d}',
                 f'division={self.division}', f'a_reparam={self.a_reparam}',
                 f'backward={self.backward!r}']
        if self.generalized:
            parts.append('generalized=True')
        return ', '.join(parts)
