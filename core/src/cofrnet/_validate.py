# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Resolution and compatibility checks for CoFrNet options."""

import warnings

import torch

from .division import LogExp, parse_division
from .reparam import _Gershgorin, parse_reparam

BACKWARDS = ('autograd', 'custom')


def resolve_options(*, width, depth, generalized, sign, division, a_reparam, backward,
                    compute_dtype):
    """Converts options to their canonical forms and checks that they are compatible.

    Args:
        width, depth, generalized, sign, division, a_reparam, backward, compute_dtype: As
            for `CoFrNet`.

    Returns:
        (division, a_reparam, compute_dtype): The `Division` object or None, the `Reparam`
        object or None, and the torch.dtype or None.

    Raises:
        ValueError: For combinations that cannot work.
        TypeError: For options of the wrong type.

    Warns:
        UserWarning: If the division by K[0] is unprotected.
    """
    for name, value in (('width', width), ('depth', depth)):
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    if sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {sign!r}")
    if backward not in BACKWARDS:
        raise ValueError(f"backward must be one of {BACKWARDS}, got {backward!r}")

    a_reparam = parse_reparam(a_reparam)
    gershgorin = isinstance(a_reparam, _Gershgorin)
    if isinstance(division, str) and division == 'auto':
        # The one default that depends on another option
        division = None if gershgorin else LogExp()
    else:
        division = parse_division(division)

    if generalized and a_reparam is not None and not a_reparam.supports_generalized:
        raise ValueError(f"a_reparam {a_reparam.name!r} does not support generalized=True; "
                         "pass a_reparam=None (or one that supports it)")
    if division is None and not gershgorin and width and depth:
        warnings.warn("division=None without a Gershgorin a_reparam: the division by K[0] is "
                      "unprotected", UserWarning, stacklevel=3)

    return division, a_reparam, _parse_dtype(compute_dtype)


def _parse_dtype(value):
    if value is None or isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        dtype = getattr(torch, value.removeprefix('torch.'), None)
        if isinstance(dtype, torch.dtype):
            return dtype
    raise TypeError(f"compute_dtype must be a torch.dtype, its name, or None, got {value!r}")


def dtype_name(dtype):
    """Returns 'float32' for torch.float32, and None for None."""
    return None if dtype is None else str(dtype).removeprefix('torch.')
