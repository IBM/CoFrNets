# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Reparameterizations of the partial denominators a, applied before the continuant recurrence.

The Gershgorin maps make the tridiagonal matrix with diagonal a and unit off-diagonals strictly
diagonally dominant by at least `margin`. This keeps the 0 eigen value off the spectra of the matrix
for either sign convention making it non-singular and hence invertible.

Options take the same three forms as division options: `GershgorinSPD(margin=1e-2)`,
`'gershgorin_spd'` (the defaults), or `{'name': 'gershgorin_spd', 'margin': 1e-2}`.
"""

import dataclasses
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F

from .division import _parse

_REGISTRY = {}


class Reparam:
    """Base class for partial-denominator reparameterizations.

    Subclasses are frozen dataclasses, registered with `register_reparam`.

    Attributes:
        supports_generalized: Whether the map remains valid with learned partial numerators b.
            False by default, so that each reparameterization has to opt in explicitly.
    """

    name: ClassVar[str]
    supports_generalized: ClassVar[bool] = False

    def __call__(self, raw_a):
        """Maps unconstrained (..., depth) partial denominators to constrained ones."""
        raise NotImplementedError

    def to_dict(self):
        """Returns this option as plain data, e.g. {'name': 'gershgorin_spd', 'margin': 0.001}."""
        return {'name': self.name, **dataclasses.asdict(self)}


def register_reparam(name):
    """Returns a class decorator that registers a `Reparam` subclass under `name`."""
    def register(cls):
        if name in _REGISTRY:
            raise ValueError(f"a_reparam {name!r} is already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return register


def parse_reparam(value):
    """Converts an option object, registered name, dict or None to a `Reparam` or None.

    Raises:
        TypeError: If `value` has none of these forms.
        ValueError: If the name is not registered or a dict has no 'name' key.
    """
    return _parse(value, Reparam, _REGISTRY, 'a_reparam')


def gershgorin_radii(depth, device=None, dtype=None):
    """Returns the Gershgorin radii of a depth x depth tridiagonal matrix with unit off-diagonals.

    The radii are 1 for the two boundary rows, 2 for interior rows, and 0 when depth == 1.
    """
    R = torch.full((depth,), 2.0, device=device, dtype=dtype)
    R[0] = R[-1] = 1.0
    if depth == 1:
        R[0] = 0.0
    return R


class _Gershgorin(Reparam):
    # Not supported because the radii assume unit off-diagonals
    supports_generalized = False

    def __post_init__(self):
        if not self.margin > 0:
            raise ValueError(f"margin must be > 0, got {self.margin}")

    def _prepare(self, raw_a):
        # At least fp32 even under bf16: in bf16, softplus(raw) rounds to exactly 0 for very
        # negative raw, which would lose the margin
        raw_a = raw_a.to(torch.promote_types(raw_a.dtype, torch.float32))
        R = gershgorin_radii(raw_a.shape[-1], device=raw_a.device, dtype=raw_a.dtype)
        return raw_a, R + self.margin


@register_reparam('gershgorin_spd')
@dataclass(frozen=True)
class GershgorinSPD(_Gershgorin):
    """a_i = R_i + margin + softplus(raw_i): smooth, and positive definite with sign=-1."""

    margin: float = 1e-3

    def __call__(self, raw_a):
        raw_a, offset = self._prepare(raw_a)
        return offset + F.softplus(raw_a)


@register_reparam('gershgorin_pl')
@dataclass(frozen=True)
class GershgorinPL(_Gershgorin):
    """a_i = raw_i + (R_i + margin) if raw_i >= 0, else raw_i - (R_i + margin).

    Piecewise linear, and discontinuous at raw_i = 0.
    """

    margin: float = 1e-3

    def __call__(self, raw_a):
        raw_a, offset = self._prepare(raw_a)
        return torch.where(raw_a >= 0, raw_a + offset, raw_a - offset)
