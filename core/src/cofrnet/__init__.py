# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Continued fraction networks (CoFrNets) in PyTorch."""

from .clip import MinMaxClipper
from .division import Cap, Division, LogExp, register_division
from .functional import cont_frac, continuants
from .module import PRESETS, CoFrNet
from .reparam import GershgorinPL, GershgorinSPD, Reparam, gershgorin_radii, register_reparam

__all__ = [
    'CoFrNet',
    'PRESETS',
    'cont_frac',
    'continuants',
    'Division',
    'Cap',
    'LogExp',
    'register_division',
    'Reparam',
    'GershgorinSPD',
    'GershgorinPL',
    'gershgorin_radii',
    'register_reparam',
    'MinMaxClipper',
]
