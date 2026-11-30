# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from cofrnet import Cap, GershgorinPL, GershgorinSPD, LogExp, cont_frac, continuants

DIVISIONS = [Cap(0.1), LogExp(0.1), None]
EPS = 0.1


def well_conditioned(sign, depth, generalized, seed=0, n=20):
    """Inputs with |K0| well above epsilon, so no division is capped and gradients are smooth."""
    torch.manual_seed(seed)
    # sign=+1: positive a keeps all continuants >= 1; sign=-1: |a| > 3 keeps the matrix
    # diagonally dominant, even with numerators up to 1.25
    a = torch.rand(n, depth, dtype=torch.float64) + (1.0 if sign > 0 else 3.0)
    b = torch.rand(n, depth, dtype=torch.float64) * 0.5 + 0.75 if generalized else None
    return a.requires_grad_(), None if b is None else b.requires_grad_()


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('division', DIVISIONS, ids=lambda d: type(d).__name__)
@pytest.mark.parametrize('a_reparam', [None, GershgorinSPD(), GershgorinPL()],
                         ids=lambda r: type(r).__name__)
@pytest.mark.parametrize('generalized', [False, True])
def test_gradcheck_autograd(sign, division, a_reparam, generalized):
    if generalized and a_reparam is not None:
        pytest.skip('Gershgorin reparams do not support generalized=True')
    a, b = well_conditioned(sign, 4, generalized)

    def f(a, b):
        a = a if a_reparam is None else a_reparam(a)
        return cont_frac(a, b, sign=sign, division=division, backward='autograd')

    assert torch.autograd.gradcheck(f, (a, b))


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('division', DIVISIONS, ids=lambda d: type(d).__name__)
@pytest.mark.parametrize('generalized', [False, True])
@pytest.mark.parametrize('depth', [1, 2, 5])
def test_gradcheck_custom(sign, division, generalized, depth):
    a, b = well_conditioned(sign, depth, generalized)

    def f(a, b):
        return cont_frac(a, b, sign=sign, division=division, backward='custom')

    assert torch.autograd.gradcheck(f, (a, b))


def gradients(a, backward, division=Cap(EPS)):
    a = a.detach().requires_grad_()
    out = cont_frac(a, division=division, backward=backward)
    grad, = torch.autograd.grad(out.sum(), a)
    return grad


def head_continuants(a):
    """H[k] = continuant of a_1 .. a_{k-1}, the factor in dK[1]/da_k (H[0] = 0, H[1] = 1)."""
    depth = a.shape[-1]
    H = [torch.zeros_like(a[..., 0]), torch.ones_like(a[..., 0])]
    for k in range(2, depth):
        H.append(a[..., k - 1] * H[-1] + H[-2])
    return torch.stack(H[:depth], dim=-1)


@pytest.fixture
def gaussian_a():
    torch.manual_seed(0)
    return torch.randn(20000, 5, dtype=torch.float64)


def test_backwards_agree_where_not_capped(gaussian_a):
    K0 = continuants(gaussian_a)[..., 0]
    uncapped = K0.abs() >= EPS
    torch.testing.assert_close(gradients(gaussian_a, 'custom')[uncapped],
                               gradients(gaussian_a, 'autograd')[uncapped])


def test_capped_region_identities(gaussian_a):
    a = gaussian_a
    K = continuants(a)
    K0 = K[..., 0]
    capped = K0.abs() < EPS
    assert capped.any()
    depth = a.shape[-1]
    alternating = torch.tensor([(-1.0) ** (k + 1) for k in range(depth)], dtype=a.dtype)

    # Custom: the uncapped gradient (-1)^(k+1) (K[k+1]/K0)^2, scaled by (K0/eps)^2
    uncapped_gradient = alternating * (K[..., 1:] / K0.unsqueeze(-1)) ** 2
    surrogate = uncapped_gradient * (K0 / EPS).unsqueeze(-1) ** 2
    torch.testing.assert_close(gradients(a, 'custom')[capped], surrogate[capped])

    # Autograd: the exact gradient of the capped forward K[1] s / eps
    s = torch.where(K0 >= 0, 1.0, -1.0).to(a.dtype).unsqueeze(-1)
    exact = s / EPS * head_continuants(a) * K[..., 1:]
    torch.testing.assert_close(gradients(a, 'autograd')[capped], exact[capped])


def test_cap_and_logexp_custom_backward_agree(gaussian_a):
    torch.testing.assert_close(gradients(gaussian_a, 'custom', division=LogExp(EPS)),
                               gradients(gaussian_a, 'custom', division=Cap(EPS)))
