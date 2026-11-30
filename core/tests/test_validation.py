# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
import warnings

import pytest
import torch

from cofrnet import Cap, CoFrNet, GershgorinSPD, LogExp


def make(**kwargs):
    return CoFrNet(4, 3, 2, 3, **kwargs)


def test_gershgorin_with_generalized_raises():
    with pytest.raises(ValueError, match='generalized'):
        make(a_reparam='gershgorin_pl', generalized=True)
    # Also with the default a_reparam, with a hint
    with pytest.raises(ValueError, match='a_reparam=None'):
        make(generalized=True)


def test_gershgorin_with_explicit_division_is_allowed_silently():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        net = make(a_reparam='gershgorin_pl', division=Cap(0.1))
    assert net.division == Cap(0.1)


def test_unprotected_division_warns():
    with pytest.warns(UserWarning, match='unprotected'):
        make(division=None, a_reparam=None)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        CoFrNet(4, 3, 0, 3, division=None, a_reparam=None)   # no continued fractions


def test_generalized_with_custom_backward_is_allowed():
    net = make(generalized=True, backward='custom', a_reparam=None)
    net(torch.randn(2, 4)).sum().backward()


def test_gershgorin_with_either_sign_is_allowed():
    make(a_reparam='gershgorin_spd', sign=1)
    make(a_reparam='gershgorin_spd', sign=-1)


def test_auto_division():
    assert make(a_reparam=None).division == LogExp()
    assert make().division is None   # the default a_reparam is Gershgorin
    assert make(a_reparam=GershgorinSPD(margin=0.01)).division is None
    assert make(a_reparam='gershgorin_pl').division is None


@pytest.mark.parametrize('kwargs, error', [
    (dict(sign=2), ValueError),
    (dict(backward='triton'), ValueError),
    (dict(division='tanh'), ValueError),
    (dict(division=3), TypeError),
    (dict(division={'name': 'cap', 'epsilon': -1.0}), ValueError),
    (dict(a_reparam={'name': 'gershgorin_spd', 'margin': 0.0}), ValueError),
    (dict(compute_dtype='float33'), TypeError),
])
def test_invalid_options(kwargs, error):
    with pytest.raises(error):
        make(**kwargs)


@pytest.mark.parametrize('width, depth', [(-1, 3), (2, 1.5)])
def test_invalid_sizes(width, depth):
    with pytest.raises(ValueError):
        CoFrNet(4, 3, width, depth)
