# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
import io

import pytest
import torch

from cofrnet import Cap, CoFrNet, GershgorinSPD, LogExp, cont_frac

# Without a reparameterization: division 'auto' resolves to LogExp, and generalized=True is
# allowed
NO_REPARAM = dict(sign=1, a_reparam=None)


def test_defaults():
    net = CoFrNet(4, 3, 2, 3)
    assert net.sign == -1 and net.a_reparam == GershgorinSPD(margin=1e-3)
    assert net.division is None and not net.clip and not net.generalized
    assert net.backward == 'autograd' and net.compute_dtype == torch.float32
    assert 'clipper.min' not in net.state_dict()
    # The defaults are the 'spectral' preset
    assert net.config() == CoFrNet.from_preset('spectral', 4, 3, 2, 3).config()


@pytest.mark.parametrize('shape', [(4,), (2, 4), (3, 2, 4)])
@pytest.mark.parametrize('backward', ['autograd', 'custom'])
@pytest.mark.parametrize('kwargs', [
    dict(), dict(NO_REPARAM, clip=True), dict(NO_REPARAM, generalized=True)])
def test_forward_backward_shapes(shape, backward, kwargs):
    net = CoFrNet(4, 3, width=5, depth=5, backward=backward, **kwargs)
    x = torch.randn(*shape, requires_grad=True)
    y = net(x)
    assert y.shape == shape[:-1] + (3,)
    y.sum().backward()
    assert x.grad.shape == x.shape


@pytest.mark.parametrize('width, depth', [(0, 3), (2, 0)])
def test_linear_only(width, depth):
    net = CoFrNet(4, 3, width, depth)
    assert {name for name, _ in net.named_parameters()} == {
        'linear_direct.weight', 'linear_direct.bias'}
    x = torch.randn(2, 4)
    torch.testing.assert_close(net(x), net.linear_direct(x))


def test_parameter_names():
    net = CoFrNet(4, 3, 2, 3, generalized=True, clip=True, **NO_REPARAM)
    assert set(net.state_dict()) == {
        'linear_direct.weight', 'linear_direct.bias', 'linear_den.weight', 'linear_den.bias',
        'linear_num.weight', 'linear_num.bias', 'clipper.min', 'clipper.max',
        'linear_output.weight'}


def test_linear_den_layout():
    # Row w * depth + k of linear_den produces a_k of continued fraction w
    width, depth = 3, 4
    with pytest.warns(UserWarning, match='unprotected'):
        net = CoFrNet(2, 1, width, depth, clip=False, division=None, **NO_REPARAM).double()
    a = torch.rand(width, depth, dtype=torch.float64) + 1
    with torch.no_grad():
        net.linear_den.weight.zero_()
        net.linear_den.bias.copy_(a.flatten())
        net.linear_direct.weight.zero_()
        net.linear_direct.bias.zero_()
        net.linear_output.weight.copy_(torch.eye(width)[1:2])   # select continued fraction 1
    y = net(torch.zeros(1, 2, dtype=torch.float64))
    torch.testing.assert_close(y[0, 0], cont_frac(a[1], division=None))


@pytest.mark.parametrize('kwargs', [
    dict(), NO_REPARAM, dict(NO_REPARAM, generalized=True), dict(a_reparam='gershgorin_pl')])
def test_partial_dens_nums_reproduce_forward(kwargs):
    net = CoFrNet(4, 3, 2, 3, clip=False, **kwargs)
    x = torch.randn(5, 4)
    a, b = net.partial_dens_nums(x)
    assert a.shape == (5, 2, 3)
    assert (b is None) == (not net.generalized)
    if net.a_reparam is not None:
        assert (a.abs() > 1).all()   # Gershgorin radii are at least 1 at depth 3
    cf = cont_frac(a, b, sign=net.sign, division=net.division)
    torch.testing.assert_close(net(x), net.linear_direct(x) + net.linear_output(cf))
    with pytest.raises(ValueError, match='no continued fractions'):
        CoFrNet(4, 3, 0, 3).partial_dens_nums(x)


def test_option_forms_build_the_same_module():
    forms = [Cap(epsilon=0.05), {'name': 'cap', 'epsilon': 0.05}]
    nets = []
    for division in forms:
        torch.manual_seed(0)
        nets.append(CoFrNet(4, 3, 2, 3, division=division))
    assert nets[0].division == nets[1].division == Cap(epsilon=0.05)
    assert CoFrNet(4, 3, 2, 3, division='cap').division == Cap()
    x = torch.randn(5, 4)
    torch.testing.assert_close(nets[0](x), nets[1](x))


@pytest.mark.parametrize('kwargs', [
    dict(),
    dict(NO_REPARAM, clip=True),
    dict(a_reparam=GershgorinSPD(margin=0.01), sign=-1, compute_dtype=None),
    dict(NO_REPARAM, generalized=True, backward='custom', compute_dtype=torch.float64),
])
def test_config_round_trip_and_checkpoint(kwargs):
    net = CoFrNet(4, 3, 2, 3, **kwargs)
    rebuilt = CoFrNet(**net.config())
    assert rebuilt.config() == net.config()

    buffer = io.BytesIO()
    torch.save({'model_args': net.config(), 'model': net.state_dict()}, buffer)
    buffer.seek(0)
    checkpoint = torch.load(buffer, weights_only=True)
    loaded = CoFrNet(**checkpoint['model_args'])
    loaded.load_state_dict(checkpoint['model'])
    x = torch.randn(2, 4)
    torch.testing.assert_close(loaded(x), net(x))


@pytest.mark.parametrize('kwargs', [dict(), dict(NO_REPARAM, clip=True)])
def test_bfloat16_module_and_autocast(kwargs):
    x = torch.randn(2, 4)
    net = CoFrNet(4, 3, 2, 3, **kwargs)
    if net.a_reparam is None:
        assert net.division == LogExp()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert torch.isfinite(net(x)).all()
    assert net.bfloat16()(x.bfloat16()).dtype == torch.bfloat16


def test_reset_clip_and_eval():
    net = CoFrNet(4, 3, 2, 3, clip=True)
    net.train()(torch.randn(10, 4))
    assert net.clipper.has_range()
    net.reset_clip()
    assert not net.clipper.has_range()
    net.eval()(torch.randn(10, 4))   # passes through without a recorded range


def test_presets_and_repr():
    net = CoFrNet.from_preset('spectral', 4, 3, 2, 3)
    assert net.sign == -1 and net.division is None and not net.clip
    assert CoFrNet.from_preset('logexp', 4, 3, 2, 3, clip=False).clip is False
    with pytest.raises(ValueError, match='preset'):
        CoFrNet.from_preset('tanh', 4, 3, 2, 3)
    assert 'width=2' in repr(net) and 'GershgorinSPD' in repr(net)
