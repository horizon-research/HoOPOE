"""
The `Hoopoe` loss and the layout strings it accepts.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn

from .config import HoopoeConfig, TemporalLevel
from .pyramid import _num_temporal_levels, _temporal_band_matrices, spatial_laplacian


@functools.lru_cache(maxsize=None)
@torch.inference_mode(False)
def _temporal_factor64(
    frames: int, levels: tuple[TemporalLevel, ...], circular: bool
) -> torch.Tensor:
    """
    The (T, T) float64 matrix R with ||R x||^2 = sum_t (w_t / T_t) ||M_t x||^2.

    M_t maps a pixel's T frames to its T_t values in temporal band t, so the right side is the weighted mean squared value of every temporal band.
    R is the symmetric square root of Q = sum_t (w_t / T_t) M_t^T M_t.

    Args:
        frames: Number of frames T.
        levels: The temporal levels of the configuration.
        circular: Whether the temporal blur wraps around the clip.
    """
    mats = _temporal_band_matrices(frames, levels, circular)
    q = sum(level.weight / m.shape[0] * (m.T @ m) for level, m in zip(levels, mats))
    evals, evecs = torch.linalg.eigh(q)
    # Q is a sum of positive semidefinite terms; round-off can push eigenvalues slightly below zero.
    return (evals.clamp_min(0).sqrt()[:, None] * evecs.T).contiguous()


@functools.lru_cache(maxsize=None)
@torch.inference_mode(False)
def _temporal_factor(
    frames: int,
    levels: tuple[TemporalLevel, ...],
    circular: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """
    `_temporal_factor64`, cast once per dtype and device.
    """
    return _temporal_factor64(frames, levels, circular).to(device=device, dtype=dtype)


@functools.lru_cache(maxsize=None)
@torch.inference_mode(False)
def _band_coefficients(
    spatial_weights: tuple[tuple[float, ...], ...],
    pixels: tuple[int, ...],
    temporal_scale: float,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """
    (3, S) coefficients w[c][s] * temporal_scale / pixels[s], built in float64.

    Args:
        spatial_weights: Weights indexed [channel][level].
        pixels: H * W of every spatial band that exists; S = len(pixels).
        temporal_scale: Factor shared by every band.
        dtype: Output dtype.
        device: Output device.
    """
    weights = torch.tensor(spatial_weights, dtype=torch.float64)[:, : len(pixels)]
    per_pixel = temporal_scale / torch.tensor(pixels, dtype=torch.float64)
    return (weights * per_pixel).to(device=device, dtype=dtype)


@dataclass(frozen=True)
class Layout:
    """
    A parsed layout string such as "BTCHW" or "...CHW".

    Attributes:
        letters: The axis letters, without the leading "...".
        ellipsis: Whether a leading "..." accepts further batch axes.
    """

    letters: str
    ellipsis: bool

    @classmethod
    def parse(cls, layout: str) -> Layout:
        """
        Parses and validates a layout string.

        Args:
            layout: One letter per axis.
                Must contain C, H and W once each.
                T marks frames.
                Every other letter is a batch axis.
                An optional leading "..." stands for any number of further batch axes.

        Returns:
            The parsed layout.

        Raises:
            ValueError: If the layout has repeated letters, characters other than letters, a "..." anywhere but at the start, or lacks C, H or W.
        """
        ellipsis = layout.startswith("...")
        letters = layout[3:] if ellipsis else layout
        if not letters.isalpha() or not letters.isascii():
            raise ValueError(
                f"layout {layout!r} must be letters, optionally after a leading '...'"
            )
        if len(set(letters)) != len(letters):
            raise ValueError(f"layout {layout!r} repeats an axis")
        missing = [a for a in "CHW" if a not in letters]
        if missing:
            raise ValueError(f"layout {layout!r} lacks axes {missing}")
        return cls(letters, ellipsis)

    @property
    def has_frames(self) -> bool:
        """
        Whether the layout has a T axis.
        """
        return "T" in self.letters

    def to_canonical(self, x: torch.Tensor) -> torch.Tensor:
        """
        Permutes x to (*batch, T, C, H, W), inserting a singleton T if the layout has none.

        Batch axes keep their order: first the axes covered by "...", then the other batch letters in layout order.

        Args:
            x: Tensor laid out as this layout.

        Returns:
            A view of x in canonical order.
        """
        extra = x.ndim - len(self.letters) if self.ellipsis else 0
        position = {a: extra + i for i, a in enumerate(self.letters)}
        batch = list(range(extra)) + [
            position[a] for a in self.letters if a not in "TCHW"
        ]
        tail = [position[a] for a in ("T", "C", "H", "W") if a in position]
        out = x.permute(*batch, *tail)
        return out if self.has_frames else out.unsqueeze(-4)


class Hoopoe(nn.Module):
    """
    Our loss function, the Holography-Optimized Perceptual ObjectivE.

    First converts test and reference renders to the perceptual color space of choice.
    Then, takes their difference, decomposes the error map by spatial frequency, then by temporal frequency.
    Performs a weighted sum of the MSE of each band:

        loss = sum over c, s, t of w_spatial[s][c] * w_temporal[t]
               * mean over frames and pixels of band_{s, t, c}(P(test) - P(reference))^2

    The number and configuration of the spatial decomposition and temporal decomposition steps is configurable, as is the choice of perceptual color space.
    Both pyramids are linear, so the bands of the difference equal the difference of the bands.
    When an input is too small for every configured level, the loss drops the coarse levels that don't fit.

    The temporal pyramid is never built.
    Each pixel's weighted temporal band energy is a quadratic form in its T frame values, so it equals ||R x||^2 for one T x T matrix R, computed in float64 from the temporal weights and T.
    The loss multiplies the difference by R along the frame axis once and then builds only the spatial pyramid, which acts on other axes and so commutes with R.
    When a single temporal band exists, R reduces to a scalar.

    Args:
        config: Loss definition.
        layout: One letter per input axis.
            Must contain C, H and W; C has size 3.
            T marks frames and may be omitted for still images.
            Every other letter is a batch axis.
            A leading "..." accepts any further batch axes.
        reduction: "mean" or "sum" over the batch axes, or "none" to return them.

    Attributes:
        config: The configuration the loss was built from.
        layout: The layout string.
        reduction: The reduction over batch axes.

    Raises:
        ValueError: If the layout is malformed, the reduction unknown, or a level of the configuration has no weights.

    Example:
        >>> loss = Hoopoe(HoopoeConfig.load("hoopoe.json"), layout="BCHW")
        >>> value = loss(prediction, target)
    """

    def __init__(
        self,
        config: HoopoeConfig,
        layout: str = "...CHW",
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"reduction must be 'mean', 'sum' or 'none', not {reduction!r}"
            )
        if any(level.weights is None for level in config.spatial) or any(
            level.weight is None for level in config.temporal
        ):
            raise ValueError(
                "every spatial and temporal level needs weights; tune the configuration first"
            )
        self.config = config
        self.layout = layout
        self.reduction = reduction
        self._layout = Layout.parse(layout)
        self._spatial_weights = tuple(
            tuple(level.weights[c] for level in config.spatial) for c in range(3)
        )

    @classmethod
    def load(cls, path: str | os.PathLike, **kwargs: Any) -> Hoopoe:
        """Builds the loss from a saved HoopoeConfig.

        Args:
            path: A JSON file written by `HoopoeConfig.save`.
            **kwargs: Passed to `__init__`, for example layout and reduction.

        Returns:
            The loss.
        """
        return cls(HoopoeConfig.load(path), **kwargs)

    def extra_repr(self) -> str:
        """
        Summarizes the layout, reduction and level counts for print(loss).
        """
        return (
            f"layout={self.layout!r}, reduction={self.reduction!r}, "
            f"spatial_levels={len(self.config.spatial)}, temporal_levels={len(self.config.temporal)}"
        )

    def _perceptual(self, x: torch.Tensor) -> torch.Tensor:
        return self.config.perceptual_space.from_xyz(self.config.input_space.to_xyz(x))

    def forward(self, test: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """
        Computes the loss.

        The loss computes in float32, or in float64 for float64 inputs, with autocast turned off, so bfloat16 and float16 inputs and mixed-precision training get float32-accurate results.

        Args:
            test: Tensor laid out as `layout`, in the configuration's input space.
            reference: Same layout.
                Axes of size 1 broadcast against test, so a single still frame can serve as the reference for a video.

        Returns:
            A scalar, or the broadcast batch axes when reduction is "none".
        """
        dtype = torch.promote_types(
            torch.promote_types(test.dtype, reference.dtype), torch.float32
        )
        with torch.autocast(test.device.type, enabled=False):
            test, reference = test.to(dtype), reference.to(dtype)
            d = self._perceptual(self._layout.to_canonical(test)) - self._perceptual(
                self._layout.to_canonical(reference)
            )
            frames, temporal = d.shape[-4], self.config.temporal
            if _num_temporal_levels(frames, temporal) == 1:
                # The only temporal band is the clip itself, and its mean over frames is a sum over T.
                y, temporal_scale = d, (temporal[0].weight if temporal else 1.0) / frames
            else:
                r = _temporal_factor(
                    frames, temporal, self.config.circular_temporal_padding, d.dtype, d.device
                )
                y, temporal_scale = torch.matmul(r, d.flatten(-3)).view(d.shape), 1.0
            bands = spatial_laplacian(y, self.config.spatial)
            sums = torch.stack(
                [b.square().sum(dim=(-4, -2, -1)) for b in bands], dim=-1
            )  # (..., 3, S)
            pixels = tuple(b.shape[-2] * b.shape[-1] for b in bands)
            coefficients = _band_coefficients(
                self._spatial_weights, pixels, temporal_scale, d.dtype, d.device
            )
            loss = (sums * coefficients).sum(dim=(-2, -1))
            if self.reduction == "mean":
                return loss.mean()
            if self.reduction == "sum":
                return loss.sum()
            return loss
