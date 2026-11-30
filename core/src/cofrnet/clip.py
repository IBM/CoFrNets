# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Clipping of continued-fraction outputs at evaluation time."""

import torch
from torch import nn


class MinMaxClipper(nn.Module):
    """Clips values at evaluation time to the range seen during training.

    In training mode, records the running minimum and maximum of each feature (the last
    dimension) over all leading dimensions, and returns the input unchanged. In evaluation mode,
    clamps the input to that range, out of place. Until a training forward has recorded a finite
    range, evaluation passes the input through unchanged.

    The buffers are named `min` and `max`, matching existing checkpoints.

    Args:
        num_features: Size of the last dimension of the input.
    """

    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.register_buffer('min', torch.full((num_features,), torch.inf))
        self.register_buffer('max', torch.full((num_features,), -torch.inf))

    def forward(self, x):
        """Records the range (training) or clips to it (evaluation).

        Args:
            x: (..., num_features) values.

        Returns:
            (..., num_features) values, unchanged in training mode.
        """
        if self.training:
            with torch.no_grad():
                flat = x.detach().reshape(-1, self.num_features)
                torch.minimum(self.min, flat.amin(dim=0).to(self.min.dtype), out=self.min)
                torch.maximum(self.max, flat.amax(dim=0).to(self.max.dtype), out=self.max)
            return x
        if not self.has_range():
            # A fresh clipper holds min = +inf, max = -inf; clamping to that would give +/-inf
            return x
        return torch.clamp(x, min=self.min.to(x.dtype), max=self.max.to(x.dtype))

    def has_range(self):
        """Returns True once a training forward has recorded a finite range."""
        return bool(torch.isfinite(self.min).all() and torch.isfinite(self.max).all())

    def reset(self):
        """Forgets the recorded range."""
        self.min.fill_(torch.inf)
        self.max.fill_(-torch.inf)

    def extra_repr(self):
        return f'num_features={self.num_features}'
