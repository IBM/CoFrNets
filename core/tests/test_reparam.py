# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
import dataclasses

import pytest
import torch

from cofrnet import GershgorinPL, GershgorinSPD, Reparam, gershgorin_radii
from cofrnet.reparam import parse_reparam


def test_gershgorin_radii():
    assert gershgorin_radii(1).tolist() == [0.0]
    assert gershgorin_radii(2).tolist() == [1.0, 1.0]
    assert gershgorin_radii(5).tolist() == [1.0, 2.0, 2.0, 2.0, 1.0]


def test_diagonal_dominance():
    raw = torch.randn(1000, 6, dtype=torch.float64)
    R = gershgorin_radii(6, dtype=torch.float64)
    for reparam in (GershgorinSPD(margin=0.01), GershgorinPL(margin=0.01)):
        assert (reparam(raw).abs() - R >= 0.01 - 1e-12).all()


def test_margin_survives_bfloat16_input():
    # In bf16, softplus(-100) rounds to exactly 0; the reparam computes in at least fp32
    raw = torch.full((3, 4), -100.0, dtype=torch.bfloat16)
    a = GershgorinSPD(margin=1e-3)(raw)
    assert a.dtype == torch.float32
    assert (a - gershgorin_radii(4) > 0).all()


def test_flags_and_options():
    assert Reparam.supports_generalized is False
    assert not GershgorinSPD.supports_generalized and not GershgorinPL.supports_generalized
    assert parse_reparam('gershgorin_pl') == GershgorinPL()
    assert parse_reparam({'name': 'gershgorin_spd', 'margin': 0.01}) == GershgorinSPD(0.01)
    assert GershgorinSPD(0.01).to_dict() == {'name': 'gershgorin_spd', 'margin': 0.01}
    with pytest.raises(ValueError, match='margin'):
        GershgorinSPD(margin=0.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        GershgorinPL().margin = 1.0
