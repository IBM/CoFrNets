# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
import dataclasses

import pytest
import torch

from cofrnet import Cap, LogExp
from cofrnet.division import apply, divide, parse_division, prepare


def test_cap_values():
    num = torch.tensor([1.0, 1.0, 1.0, 1.0, 2.0], dtype=torch.float64)
    den = torch.tensor([0.5, -0.5, 0.05, -0.05, 0.0], dtype=torch.float64)
    # |den| >= eps: exact; |den| < eps: den -> sign(den) eps, with sign(0) = +1
    expected = torch.tensor([2.0, -2.0, 10.0, -10.0, 20.0], dtype=torch.float64)
    torch.testing.assert_close(Cap(0.1).ratio(num, den), expected)


def test_logexp_equals_cap_except_at_zero_denominator():
    torch.manual_seed(0)
    num = torch.randn(100000, dtype=torch.float64)
    den = torch.randn(100000, dtype=torch.float64) * 0.3   # many |den| < eps
    torch.testing.assert_close(LogExp(0.1).ratio(num, den), Cap(0.1).ratio(num, den))


def test_logexp_known_issue_at_zero_denominator():
    # Documented in LogExp: probably unintended, kept to reproduce existing results
    num, den = torch.tensor([2.0]), torch.tensor([0.0])
    assert LogExp(0.1).ratio(num, den).item() == 0.0
    assert Cap(0.1).ratio(num, den).item() == pytest.approx(20.0)


def test_logexp_autograd_gradient_finite_at_zero_numerator():
    num = torch.tensor([0.0, 2.0], requires_grad=True)
    value = LogExp(0.1).ratio(num, torch.tensor([1.0, 1.0]))
    grad, = torch.autograd.grad(value.sum(), num)
    assert torch.isfinite(grad).all()
    assert value.tolist() == [0.0, 2.0]


@pytest.mark.parametrize('division', [Cap(0.1), LogExp(0.1), None])
def test_prepare_apply_broadcast_matches_divide(division):
    torch.manual_seed(0)
    K = torch.randn(50, 7, dtype=torch.float64)
    # One prepared denominator serves every column
    prepared = prepare(K[..., :1], division)
    torch.testing.assert_close(apply(K, prepared, division), divide(K, K[..., :1], division))


def test_option_forms_are_equivalent():
    assert parse_division('cap') == Cap()
    assert parse_division({'name': 'cap', 'epsilon': 0.05}) == Cap(epsilon=0.05)
    assert parse_division(LogExp(0.2)) == LogExp(0.2)
    assert parse_division(None) is None
    assert parse_division(Cap(0.05).to_dict()) == Cap(0.05)
    assert Cap(0.05).to_dict() == {'name': 'cap', 'epsilon': 0.05}


def test_option_errors():
    with pytest.raises(ValueError, match='epsilon'):
        Cap(epsilon=0.0)
    with pytest.raises(ValueError, match='unknown division'):
        parse_division('tanh')
    with pytest.raises(ValueError, match="'name'"):
        parse_division({'epsilon': 0.1})
    with pytest.raises(TypeError):
        parse_division(0.1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        Cap().epsilon = 0.2
