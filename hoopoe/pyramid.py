"""
Spatial and temporal Laplacian pyramid decomposition implementation.

Both decompositions are linear, so the pyramid of a difference equals the difference of the pyramids.
Each returns a list of bands, highest frequency first.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from .config import SpatialLevel, TemporalLevel

MIN_SIZE = 4
"""
A spatial level exists only while its shorter side is at least this many pixels.
"""


@functools.lru_cache(maxsize=None)
@torch.inference_mode(False)
def _gaussian_kernel(
    sigma: float, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """
    Normalized 2D Gaussian of 2 * ceil(2 * sigma) + 1 taps, shaped (1, 1, K, K) for conv2d.
    """
    radius = math.ceil(2.0 * sigma)
    coords = torch.arange(2 * radius + 1, dtype=torch.float64) - radius
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    return (
        torch.outer(k1, k1)
        .view(1, 1, 2 * radius + 1, 2 * radius + 1)
        .to(device=device, dtype=dtype)
    )


def _integer_ratio(scale: float) -> int | None:
    """
    Returns n when 1 / scale is the integer n, otherwise None.
    """
    n = round(1.0 / scale)
    return n if math.isclose(1.0 / scale, n, rel_tol=1e-9) else None


def _num_spatial_levels(height: int, width: int, levels: Sequence[SpatialLevel]) -> int:
    """
    Counts the levels whose shorter side, min(H, W) times the scales so far, is at least MIN_SIZE.
    """
    size, count = float(min(height, width)), 1
    for level in levels[:-1]:
        size *= level.scale
        if size < MIN_SIZE:
            break
        count += 1
    return count


def _downsample(x: torch.Tensor, level: SpatialLevel) -> torch.Tensor:
    """
    Blurs (N, 1, H, W) with the level's Gaussian and reduces it by the level's scale.
    """
    sigma = level.sigma if level.sigma is not None else 0.5 / level.scale
    kernel = _gaussian_kernel(sigma, x.dtype, x.device)
    radius = kernel.shape[-1] // 2
    n = _integer_ratio(level.scale)
    if n is not None:
        # A strided convolution equals the full convolution followed by [::n, ::n].
        return F.conv2d(x, kernel, padding=radius, stride=n)
    blurred = F.conv2d(x, kernel, padding=radius)
    # The tolerance stops a product such as 10 * 0.7 = 7.000000000000001 from rounding up.
    size = tuple(math.ceil(s * level.scale - 1e-9) for s in x.shape[-2:])
    return F.interpolate(
        blurred, size=size, mode="bilinear", align_corners=False, antialias=False
    )


def spatial_laplacian(
    x: torch.Tensor, levels: Sequence[SpatialLevel]
) -> list[torch.Tensor]:
    """
    Laplacian pyramid over the last two dimensions of x (..., H, W).

    Level k + 1 exists while min(H, W) times the product of the first k + 1 scales is at least 4 pixels.
    At the default scale of 0.5 this caps the pyramid at int(log2(min(H, W) / 4)) + 1 levels.
    The returned list has one band per existing level, finest first; the last band is the low-pass residual.
    Each other band is its level minus the next coarser level, upsampled bilinearly with align_corners=False.

    Args:
        x: Tensor with any leading dimensions.
        levels: Spatial levels; only their scale and sigma are used here.

    Returns:
        Bands with the leading dimensions of x.
    """
    lead, (h, w) = x.shape[:-2], x.shape[-2:]
    n = _num_spatial_levels(h, w, levels)
    current = x.reshape(-1, 1, h, w)
    gaussian = [current]
    for level in levels[: n - 1]:
        current = _downsample(current, level)
        gaussian.append(current)
    bands = []
    for fine, coarse in zip(gaussian[:-1], gaussian[1:]):
        up = F.interpolate(
            coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False
        )
        bands.append(fine - up)
    bands.append(gaussian[-1])
    return [b.reshape(*lead, *b.shape[-2:]) for b in bands]


def _num_temporal_levels(frames: int, levels: Sequence[TemporalLevel]) -> int:
    """
    Counts the levels whose frame count, T times the scales so far, is at least one.

    At the default scale of 0.5 this caps the pyramid at floor(log2 T) + 1 levels.
    """
    size, count = float(frames), 1
    for level in levels[:-1]:
        size *= level.scale
        if size < 1.0:
            break
        count += 1
    return count


def _temporal_taps(level: TemporalLevel) -> tuple[float, ...]:
    """
    The blur of a temporal level: the binomial [1, 4, 6, 4, 1] / 16 at the default scale of 0.5 without a sigma, otherwise a normalized Gaussian of 2 * ceil(2 * sigma) + 1 taps with sigma defaulting to 0.5 / scale.
    """
    if level.sigma is None and _integer_ratio(level.scale) == 2:
        return (1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0)
    sigma = level.sigma if level.sigma is not None else 0.5 / level.scale
    radius = math.ceil(2.0 * sigma)
    taps = [math.exp(-0.5 * (k / sigma) ** 2) for k in range(-radius, radius + 1)]
    return tuple(t / sum(taps) for t in taps)


def _reduce_matrix(frames: int, level: TemporalLevel, circular: bool) -> torch.Tensor:
    """
    (T', T) float64: the level's blur, then its reduction.

    The blur wraps around the clip when circular is true and mirrors the clip at its ends otherwise.

    When 1 / scale is an integer n, every n-th frame is kept, giving ceil(T / n) frames.
    Otherwise the blurred frames are resampled linearly, with align_corners=True, to ceil(T * scale) frames.
    """
    taps = _temporal_taps(level)
    radius = len(taps) // 2
    blur = torch.zeros(frames, frames, dtype=torch.float64)
    for i in range(frames):
        for k, tap in enumerate(taps):
            j = i + k - radius
            if circular:
                j %= frames
            else:
                j %= 2 * frames
                j = min(j, 2 * frames - 1 - j)
            blur[i, j] += tap
    n = _integer_ratio(level.scale)
    if n is not None:
        return blur[::n]
    # The tolerance stops a product such as 10 * 0.7 = 7.000000000000001 from rounding up.
    return _upsample_matrix(frames, math.ceil(frames * level.scale - 1e-9)) @ blur


def _upsample_matrix(coarse: int, frames: int) -> torch.Tensor:
    """
    (frames, coarse) float64: linear interpolation with align_corners=True.
    """
    m = torch.zeros(frames, coarse, dtype=torch.float64)
    for i in range(frames):
        pos = i * (coarse - 1) / max(frames - 1, 1)
        lo = min(int(math.floor(pos)), coarse - 1)
        hi = min(lo + 1, coarse - 1)
        m[i, lo] += 1.0 - (pos - lo)
        m[i, hi] += pos - lo
    return m


@functools.lru_cache(maxsize=None)
@torch.inference_mode(False)
def _temporal_band_matrices(
    frames: int, levels: tuple[TemporalLevel, ...], circular: bool
) -> tuple[torch.Tensor, ...]:
    """
    The temporal pyramid as float64 matrices M_t, finest first, with band_t = M_t @ x along frames.

    There is one matrix per level that exists at T frames; band t has as many rows as level t has frames.
    """
    gaussian = [torch.eye(frames, dtype=torch.float64)]  # level k as a (T_k, T) matrix
    for level in levels[: _num_temporal_levels(frames, levels) - 1]:
        gaussian.append(_reduce_matrix(gaussian[-1].shape[0], level, circular) @ gaussian[-1])
    bands = [
        fine - _upsample_matrix(coarse.shape[0], fine.shape[0]) @ coarse
        for fine, coarse in zip(gaussian[:-1], gaussian[1:])
    ]
    return tuple(bands + [gaussian[-1]])


@functools.lru_cache(maxsize=None)
@torch.inference_mode(False)
def _stacked_band_matrices(
    frames: int,
    levels: tuple[TemporalLevel, ...],
    circular: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """
    All band matrices stacked along rows, cast once per dtype and device.
    """
    return torch.cat(_temporal_band_matrices(frames, levels, circular)).to(
        device=device, dtype=dtype
    )


def temporal_laplacian(
    x: torch.Tensor, levels: Sequence[TemporalLevel], circular: bool = False
) -> list[torch.Tensor]:
    """
    Laplacian pyramid over dimension -4 (frames) of x (..., T, C, H, W).

    Level k + 1 exists while T times the product of the first k + 1 scales is at least one frame.
    Each level blurs the previous one and reduces it by its scale; see `TemporalLevel`.
    Each band is its level minus the next coarser level, upsampled linearly with align_corners=True; the last band is the low-pass residual.
    Every band is a fixed linear map of the frames, so all bands come from one matrix product.

    Args:
        x: Tensor whose dimension -4 indexes frames.
        levels: Temporal levels; only their scale and sigma are used here.
        circular: Whether the blur wraps around the clip rather than mirroring it at its ends.

    Returns:
        Bands, finest first, each laid out like x with its own frame count.
    """
    frames, levels = x.shape[-4], tuple(levels)
    if _num_temporal_levels(frames, levels) == 1:
        return [x]
    sizes = [m.shape[0] for m in _temporal_band_matrices(frames, levels, circular)]
    stacked = _stacked_band_matrices(frames, levels, circular, x.dtype, x.device)
    return list(torch.einsum("ft,...tchw->...fchw", stacked, x).split(sizes, dim=-4))
