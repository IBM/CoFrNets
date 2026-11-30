# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from cofrnet import MinMaxClipper


@pytest.mark.parametrize('shape', [(8, 3), (4, 8, 3), (2, 4, 8, 3)])
def test_records_true_range_over_all_leading_dims(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape)
    clipper = MinMaxClipper(3).train()
    assert clipper(x) is x
    flat = x.reshape(-1, 3)
    torch.testing.assert_close(clipper.min, flat.amin(dim=0))
    torch.testing.assert_close(clipper.max, flat.amax(dim=0))


def test_range_accumulates_across_batches():
    clipper = MinMaxClipper(1).train()
    clipper(torch.tensor([[1.0], [2.0]]))
    clipper(torch.tensor([[-3.0], [0.0]]))
    assert clipper.min.item() == -3.0 and clipper.max.item() == 2.0


def test_fresh_clipper_passes_through_in_eval():
    x = torch.randn(5, 2)
    clipper = MinMaxClipper(2).eval()
    assert not clipper.has_range()
    torch.testing.assert_close(clipper(x), x)


def test_eval_clips_out_of_place():
    clipper = MinMaxClipper(2).train()
    clipper(torch.tensor([[0.0, -1.0], [1.0, 1.0]]))
    clipper.eval()
    x = torch.tensor([[5.0, -5.0], [0.5, 0.5]])
    original = x.clone()
    torch.testing.assert_close(clipper(x), torch.tensor([[1.0, -1.0], [0.5, 0.5]]))
    torch.testing.assert_close(x, original)


def test_low_precision_input():
    clipper = MinMaxClipper(2).train()
    clipper(torch.tensor([[0.0, -1.0], [1.0, 1.0]], dtype=torch.bfloat16))
    assert clipper.min.dtype == torch.float32
    out = clipper.eval()(torch.tensor([[5.0, -5.0]], dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16 and out.tolist() == [[1.0, -1.0]]


def test_reset():
    clipper = MinMaxClipper(2).train()
    clipper(torch.randn(4, 2))
    clipper.reset()
    assert not clipper.has_range()
