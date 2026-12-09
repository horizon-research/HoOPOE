"""
The configuration that fully defines a HoOPOE loss.

A configuration lists the loss's stages in order: the input color space, the perceptual space, the spatial levels and the temporal levels.
You shouldn't manually define weights.
Use the tuning workflow.
USE THE TUNING WORKFLOW!
Refer to README.md and also look at tuning.py.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat

from .color import SRGB, AnyColorSpace, CIELab


class SpatialLevel(BaseModel):
    """
    One band of the spatial Laplacian pyramid.
    Levels are listed finest first.

    Attributes:
        weights: Weight of this band's error in each channel of the perceptual space, such as L*, a* and b*.
            None until tuned.
        scale: Size of the next coarser level relative to this one.
            When 1/scale is an integer n, the level is blurred and every n-th pixel kept; otherwise it is blurred and resampled bilinearly to ceil(size * scale).
            Ignored on the last level, which is the low-pass residual.
        sigma: Gaussian blur before downsampling, in pixels.
            None means 0.5 / scale, which is 1.0 at the default scale.
            The kernel spans 2 * ceil(2 * sigma) + 1 pixels with zero padding.
    """

    model_config = ConfigDict(frozen=True)
    weights: tuple[NonNegativeFloat, NonNegativeFloat, NonNegativeFloat] | None = None
    scale: float = Field(0.5, gt=0.0, lt=1.0)
    sigma: PositiveFloat | None = None


class TemporalLevel(BaseModel):
    """
    One band of the temporal Laplacian pyramid.
    Levels are listed highest frequency first.

    Attributes:
        weight: Weight of the error in this temporal band.
            None until tuned.
        scale: Frame count of the next coarser level relative to this one.
            When 1/scale is an integer n, the level is blurred and every n-th frame kept; otherwise it is blurred and resampled linearly to ceil(frames * scale).
            Ignored on the last level, which is the low-pass residual.
        sigma: Gaussian blur before downsampling, in frames.
            None means the binomial [1, 4, 6, 4, 1] / 16 at the default scale and 0.5 / scale otherwise.
            The kernel spans 2 * ceil(2 * sigma) + 1 frames.
    """

    model_config = ConfigDict(frozen=True)
    weight: NonNegativeFloat | None = None
    scale: float = Field(0.5, gt=0.0, lt=1.0)
    sigma: PositiveFloat | None = None


class HoopoeConfig(BaseModel):
    """Everything that defines a HoOPOE loss.
    Saved and loaded as JSON.

    A configuration whose levels have no weights serves as a template for `tune`.

    Attributes:
        version: Format version of the saved file.
        input_space: Color space of the tensors passed to the loss.
        perceptual_space: Space in which test and reference are compared.
        spatial: Spatial levels, finest first.
        temporal: Temporal levels, finest first.
            Empty means no temporal decomposition: frames are scored independently and averaged.
        circular_temporal_padding: Whether the temporal blur wraps around the clip, as suits video shown on loop.
            Otherwise the blur mirrors the clip at its ends.
        metadata: Free-form provenance, for example the tuning score and the values of extra hyperparameters.
    """

    model_config = ConfigDict(frozen=True)
    version: Literal[1] = 1
    input_space: AnyColorSpace = SRGB()
    perceptual_space: AnyColorSpace = CIELab()
    spatial: tuple[SpatialLevel, ...] = Field(min_length=1)
    temporal: tuple[TemporalLevel, ...] = ()
    circular_temporal_padding: bool = False
    metadata: dict[str, Any] = {}

    def save(self, path: str | os.PathLike) -> None:
        """
        Writes the configuration as indented JSON.

        Args:
            path: Output file, usually ending in .json.
        """
        Path(path).write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: str | os.PathLike) -> HoopoeConfig:
        """
        Reads a configuration written by `save`.

        Args:
            path: The JSON file.

        Returns:
            The configuration.

        Raises:
            pydantic.ValidationError: If the file does not describe a valid configuration.
        """
        return cls.model_validate_json(Path(path).read_text())
