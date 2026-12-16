"""Trusted k=2 directional zero padding, without active model integration.

Four equal contiguous input-channel quarters receive different directional zero
padding. Concatenate in unchanged channel order, then convolve with padding=0.

The direction order below is the task's explicit checkpoint convention.
Only k=2, dilation=1 is implemented.
For H by W input, padding gives (H+1) by (W+1). A k=2 convolution with stride s
then gives ceil(H/s) by ceil(W/s): identity shape for s=1, downsampling for s=2.
Stride 2 is an explicit operator option.

Partitioning is always supplied by the caller. channel_partitions=(C,) quarters
the entire input; (C1, C2, ...) quarters each contiguous partition independently.
Every partition must be a positive multiple of four and together cover C exactly.
Partitions are not convolution groups. Their composition with grouped convolution
is not inferred; the builder must declare that separately.
No RGB/depthwise fallback, rounding, channel expansion, quantization, or cropping.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

# F.pad order: (left, right, top, bottom).
K2_QUARTER_PADDINGS = (
    (0, 1, 0, 1),
    (1, 0, 0, 1),
    (0, 1, 1, 0),
    (1, 0, 1, 0),
)


class PaddingError(ValueError):
    """Invalid geometry, tensor, or explicit channel-partition contract."""


def _partitions(value) -> tuple[int, ...]:
    if not isinstance(value, (tuple, list)) or not value:
        raise PaddingError("channel_partitions must be a nonempty list/tuple of channel counts")
    if any(type(count) is not int or count <= 0 or count % 4 for count in value):
        raise PaddingError("each channel partition must be a positive integer divisible by four")
    return tuple(value)


def _input(value: torch.Tensor) -> None:
    if (not isinstance(value, torch.Tensor) or value.ndim != 4
            or value.layout != torch.strided or not value.is_floating_point()):
        raise PaddingError("input must be a dense floating-point NCHW tensor")
    if any(size <= 0 for size in value.shape):
        raise PaddingError("input batch, channels, height and width must be positive")


def pad_k2_quarters(images: torch.Tensor, *, channel_partitions) -> torch.Tensor:
    """Return directionally zero-padded NCHW input, preserving channel order.

    (8,) assigns two consecutive channels to each direction; (4, 4) assigns one
    channel per direction twice. These are distinct operators, even though both
    return shape [N, 8, H+1, W+1]. No convolution connectivity is selected here.
    """
    _input(images)
    partitions = _partitions(channel_partitions)
    if sum(partitions) != images.shape[1]:
        raise PaddingError("channel_partitions must cover the input channels exactly")
    padded = []
    start = 0
    for count in partitions:
        quarter = count // 4
        for direction, padding in enumerate(K2_QUARTER_PADDINGS):
            offset = start + direction * quarter
            padded.append(F.pad(images[:, offset:offset + quarter], padding,
                                mode="constant", value=0.0))
        start += count
    return torch.cat(padded, dim=1)


class PaperK2Padding(nn.Module):
    """Parameter-free padding module with explicit, fixed channel partitioning.

    Apply before channel/crossbar slicing if whole-input quarters are intended.
    Downstream convolution must use k=2 and internal padding=0. The dense helper
    below demonstrates this composition without adding MNSIM/model integration.
    """
    def __init__(self, *, channel_partitions):
        super().__init__()
        self.channel_partitions = _partitions(channel_partitions)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return pad_k2_quarters(images, channel_partitions=self.channel_partitions)

    def extra_repr(self) -> str:
        return f"channel_partitions={self.channel_partitions}"


def k2_output_shape(height: int, width: int, *, stride: int) -> tuple[int, int]:
    """Spatial shape after directional k=2 padding and zero-internal-pad conv."""
    if any(type(size) is not int or size <= 0 for size in (height, width)):
        raise PaddingError("height and width must be positive integers")
    if type(stride) is not int or stride not in (1, 2):
        raise PaddingError("stride must explicitly be integer 1 or 2")
    return ((height + stride - 1) // stride, (width + stride - 1) // stride)


def k2_conv2d(images: torch.Tensor, weight: torch.Tensor, bias=None, *,
              channel_partitions, stride: int) -> torch.Tensor:
    """Dense k=2 reference composition: directional pad, then conv padding=0.

    Weight shape is [Cout, Cin, 2, 2]. Convolution groups and dilation are fixed
    to one; padding partitions never imply grouped convolution. Call the padding
    primitive separately when implementing an explicitly chosen grouping policy.
    This helper uses supplied tensors only: no parameter initialization or RNG.
    """
    _input(images)
    k2_output_shape(images.shape[2], images.shape[3], stride=stride)
    if (not isinstance(weight, torch.Tensor) or weight.layout != torch.strided
            or weight.ndim != 4 or weight.shape[0] <= 0
            or tuple(weight.shape[1:]) != (images.shape[1], 2, 2)
            or weight.dtype != images.dtype or weight.device != images.device):
        raise PaddingError("weight must have shape [Cout, Cin, 2, 2] and input dtype/device")
    if bias is not None and (
            not isinstance(bias, torch.Tensor) or bias.layout != torch.strided
            or bias.shape != (weight.shape[0],)
            or bias.dtype != images.dtype or bias.device != images.device):
        raise PaddingError("bias must have shape [Cout] and input dtype/device")
    padded = pad_k2_quarters(images, channel_partitions=channel_partitions)
    return F.conv2d(padded, weight, bias, stride=stride, padding=0, dilation=1, groups=1)
