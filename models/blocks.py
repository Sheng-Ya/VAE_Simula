"""Shared convolutional building blocks for point cloud models."""

from __future__ import annotations

import torch.nn as nn


class ConvBlock(nn.Module):
    """1D convolutional block: Conv1d -> BatchNorm1d -> ReLU.

    Used as the shared feature-extraction primitive in both the encoder
    and decoder.  Applies a kernel-1 convolution (i.e., independent MLP
    per point), batch normalisation, and a ReLU activation.

    Args:
        in_channels: Number of input feature channels.
        out_channels: Number of output feature channels.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """Apply Conv1d -> BatchNorm1d -> ReLU.

        Args:
            x: Float tensor of shape ``(B, in_channels, N)``.

        Returns:
            Float tensor of shape ``(B, out_channels, N)``.
        """
        return self.relu(self.bn(self.conv(x)))
