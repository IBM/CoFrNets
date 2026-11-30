# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from cofrnet import cont_frac, continuants


def nested(a, b, sign):
    """Evaluates b_0 / (a_0 + sign b_1 / (a_1 + sign b_2 / (...))) directly, innermost first."""
    depth = a.shape[-1]
    value = a[..., depth - 1]
    for k in range(depth - 2, -1, -1):
        value = a[..., k] + sign * b[..., k + 1] / value
    return b[..., 0] / value


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('depth', range(1, 11))
@pytest.mark.parametrize('generalized', [False, True])
def test_matches_nested_evaluation(sign, depth, generalized):
    torch.manual_seed(depth)
    # |a| > 2 and b near 1 keep every intermediate denominator away from zero, for both signs
    a = (torch.rand(100, depth, dtype=torch.float64) + 2.5) * torch.where(
        torch.rand(100, depth) < 0.5, 1.0, -1.0).double()
    b = torch.rand(100, depth, dtype=torch.float64) * 0.5 + 0.75 if generalized else None
    expected = nested(a, b if generalized else torch.ones_like(a), sign)
    torch.testing.assert_close(cont_frac(a, b, sign=sign, division=None), expected)


def test_continuants_shape_and_boundary():
    a = torch.randn(4, 3, 5, dtype=torch.float64)
    K = continuants(a)
    assert K.shape == (4, 3, 6)
    torch.testing.assert_close(K[..., 5], torch.ones(4, 3, dtype=torch.float64))
    torch.testing.assert_close(K[..., 4], a[..., 4])


@pytest.mark.parametrize('depth', range(1, 9))
def test_sign_conventions_are_one_function_class(depth):
    torch.manual_seed(depth)
    a = torch.randn(1000, depth, dtype=torch.float64)
    alternating = torch.tensor([(-1.0) ** k for k in range(depth)], dtype=torch.float64)
    torch.testing.assert_close(cont_frac(a, sign=-1, division=None),
                               cont_frac(a * alternating, sign=1, division=None))


@pytest.mark.parametrize('shape', [(5,), (3, 5), (2, 3, 4, 5)])
def test_any_leading_shape(shape):
    a = torch.randn(*shape, dtype=torch.float64)
    flat = cont_frac(a.reshape(-1, shape[-1]))
    torch.testing.assert_close(cont_frac(a), flat.reshape(shape[:-1]))


def test_depth_zero_raises():
    with pytest.raises(ValueError, match='depth'):
        continuants(torch.zeros(3, 0))


def test_compute_dtype():
    a = torch.randn(10, 4)
    # Low precision is upcast for the computation, and the output is returned in the input dtype
    out = cont_frac(a.bfloat16(), compute_dtype=torch.float32)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, cont_frac(a).bfloat16())
    # Higher precision than compute_dtype is kept
    assert cont_frac(a.double(), compute_dtype=torch.float32).dtype == torch.float64


def test_unknown_backward_raises():
    with pytest.raises(ValueError, match='backward'):
        cont_frac(torch.randn(3, 2), backward='triton')
