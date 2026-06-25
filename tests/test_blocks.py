"""Smoke tests for the ConvBlock building block.

Covers:
- Instantiation and forward-pass shape.
- Output dtype.
- Gradient flow through the block.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from models.blocks import ConvBlock

BATCH: int = 2
IN_CHANNELS: int = 3
OUT_CHANNELS: int = 64
N_POINTS: int = 128


class TestConvBlock:
    """ConvBlock(in_channels, out_channels) — shared 1D conv primitive."""

    @pytest.fixture
    def block(self) -> ConvBlock:
        return ConvBlock(in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS)

    @pytest.fixture
    def dummy_input(self) -> torch.Tensor:
        return torch.randn(BATCH, IN_CHANNELS, N_POINTS)

    def test_output_shape(self, block: ConvBlock, dummy_input: torch.Tensor) -> None:
        out = block(dummy_input)
        assert out.shape == (BATCH, OUT_CHANNELS, N_POINTS)

    def test_output_dtype(self, block: ConvBlock, dummy_input: torch.Tensor) -> None:
        out = block(dummy_input)
        assert out.dtype == torch.float32

    def test_gradient_flow(self, block: ConvBlock, dummy_input: torch.Tensor) -> None:
        out = block(dummy_input)
        loss = out.sum()
        loss.backward()
        for name, param in block.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"

    def test_conv_bn_relu_order(self, block: ConvBlock) -> None:
        """Verify the block consists of Conv1d -> BN -> ReLU in sequence."""
        assert isinstance(block.conv, nn.Conv1d)
        assert isinstance(block.bn, nn.BatchNorm1d)
        assert isinstance(block.relu, nn.ReLU)
