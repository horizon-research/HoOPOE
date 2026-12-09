"""
Color space management module.
All color spaces are defined relative to CIE 1931 XYZ.
Both tristimulus and perceptually uniform color spaces are defined below.
The perceptually uniform color spaces assume a D65 white point by default.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from abc import abstractmethod
from typing import Annotated, Any, Literal

import colour
import numpy as np
import torch
from pydantic import BaseModel, BeforeValidator, ConfigDict, SerializeAsAny

D65_XY: tuple[float, float] = (0.3127, 0.3290)
"""
CIE 1931 xy chromaticity of D65.
"""

D65_XYZ: tuple[float, float, float] = (0.95047, 1.0, 1.08883)
"""
CIE 1931 XYZ of D65.
"""

Matrix = tuple[
    tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
]


@functools.lru_cache(maxsize=None)
@torch.inference_mode(False)
def _constant(values: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """
    Returns a constant tensor, built once per dtype and device from float64 values.
    """
    return torch.tensor(values, dtype=torch.float64).to(device=device, dtype=dtype)


def _apply_matrix(matrix: Matrix, x: torch.Tensor) -> torch.Tensor:
    """
    Multiplies every pixel's channel vector at dimension -3 by a 3x3 matrix.
    """
    return torch.einsum("ij,...jhw->...ihw", _constant(matrix, x.dtype, x.device), x)


def _as_matrix(m: np.ndarray) -> Matrix:
    return tuple(tuple(float(v) for v in row) for row in m)


def _xy_to_xyz(xy: Sequence[float]) -> np.ndarray:
    """
    XYZ with Y = 1 of a CIE 1931 xy chromaticity.
    """
    x, y = xy
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


_COLOR_SPACES: dict[str, type[ColorSpace]] = {}


class ColorSpace(BaseModel):
    """
    A color space that converts to and from CIE 1931 XYZ.

    Subclasses give `kind` a unique default and implement `to_xyz` and `from_xyz`, with channels at dimension -3.
    Defining a subclass registers it, so configurations that use it save to and load from JSON.

    Attributes:
        kind: Name that identifies the subclass in saved configurations.
    """

    model_config = ConfigDict(frozen=True)
    kind: str

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        _COLOR_SPACES[cls.model_fields["kind"].default] = cls

    @abstractmethod
    def to_xyz(self, x: torch.Tensor) -> torch.Tensor:
        """
        Converts values in this space (..., 3, H, W) to XYZ (..., 3, H, W).
        """

    @abstractmethod
    def from_xyz(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Converts XYZ (..., 3, H, W) to values in this space (..., 3, H, W).
        """


def _to_color_space(value: Any) -> Any:
    """
    Builds the registered color space named by a saved dict's `kind`.
    """
    if not isinstance(value, dict):
        return value
    if value["kind"] not in _COLOR_SPACES:
        raise ValueError(f"unknown color space {value['kind']!r}; import the class that defines it first")
    return _COLOR_SPACES[value["kind"]].model_validate(value)


AnyColorSpace = Annotated[SerializeAsAny[ColorSpace], BeforeValidator(_to_color_space)]
"""
A configuration field holding any registered `ColorSpace`, saved with all its fields.
"""


class LinearRGB(ColorSpace):
    """
    Linear tristimulus RGB defined by its primaries and white point.

    RGB (1, 1, 1) maps to the white point with luminance Y = 1.
    Use this class for linear-light values in a display's own primaries.

    Attributes:
        primaries: CIE 1931 xy chromaticities of R, G and B.
        white: CIE 1931 xy chromaticity of the white point.
    """

    kind: Literal["linear_rgb"] = "linear_rgb"
    primaries: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    white: tuple[float, float] = D65_XY

    @classmethod
    def srgb(cls) -> LinearRGB:
        """
        Linear light in the sRGB (Rec. 709) primaries.

        Returns:
            The linear sRGB space.
        """
        x, y, z = D65_XYZ
        return cls(
            primaries=((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)),
            white=(x / (x + y + z), y / (x + y + z)),
        )

    @classmethod
    def from_wavelengths(
        cls, wavelengths_nm: Sequence[float], white: tuple[float, float] = D65_XY
    ) -> LinearRGB:
        """
        Builds a space with spectral primaries.

        Args:
            wavelengths_nm: Wavelengths of R, G and B in nanometres.
            white: CIE 1931 xy chromaticity of the white point.

        Returns:
            The linear space of the three primaries.
        """
        primaries = tuple(
            tuple(float(v) for v in colour.XYZ_to_xy(colour.wavelength_to_XYZ(wl)))
            for wl in wavelengths_nm
        )
        return cls(primaries=primaries, white=white)

    @functools.cached_property
    def rgb_to_xyz(self) -> Matrix:
        """
        The normalized primary matrix in float64.
        xyz = rgb_to_xyz @ rgb.
        """
        primaries = np.stack([_xy_to_xyz(p) for p in self.primaries], axis=1)
        scale = np.linalg.solve(primaries, _xy_to_xyz(self.white))
        return _as_matrix(primaries * scale[None, :])

    @functools.cached_property
    def xyz_to_rgb(self) -> Matrix:
        """
        The inverse of `rgb_to_xyz` in float64.
        """
        return _as_matrix(np.linalg.inv(np.array(self.rgb_to_xyz)))

    def to_xyz(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Converts linear RGB (..., 3, H, W) to XYZ (..., 3, H, W).
        """
        return _apply_matrix(self.rgb_to_xyz, rgb)

    def from_xyz(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Converts XYZ (..., 3, H, W) to linear RGB (..., 3, H, W).
        """
        return _apply_matrix(self.xyz_to_rgb, xyz)


def _srgb_decode(encoded: torch.Tensor) -> torch.Tensor:
    """
    sRGB transfer function, from encoded values to linear light.
    """
    return torch.where(
        encoded <= 0.04045,
        encoded / 12.92,
        ((encoded.clamp_min(0.04045) + 0.055) / 1.055).pow(2.4),
    )


def _srgb_encode(linear: torch.Tensor) -> torch.Tensor:
    """
    Inverse sRGB transfer function, from linear light to encoded values.
    """
    return torch.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * linear.clamp_min(0.0031308).pow(1.0 / 2.4) - 0.055,
    )


class SRGB(ColorSpace):
    """
    IEC 61966-2-1 sRGB.

    Values are display-encoded [0, 1], as in 8-bit images divided by 255.
    `from_xyz` does not clip, so out-of-gamut colors leave [0, 1].
    """

    kind: Literal["srgb"] = "srgb"

    def to_xyz(self, rgb: torch.Tensor) -> torch.Tensor:
        """Converts encoded sRGB (..., 3, H, W) to XYZ (..., 3, H, W)."""
        return _LINEAR_SRGB.to_xyz(_srgb_decode(rgb))

    def from_xyz(self, xyz: torch.Tensor) -> torch.Tensor:
        """Converts XYZ (..., 3, H, W) to encoded sRGB (..., 3, H, W)."""
        return _srgb_encode(_LINEAR_SRGB.from_xyz(xyz))


_LINEAR_SRGB = LinearRGB.srgb()

_CIELAB_DELTA = 6.0 / 29.0
_CIELAB_EPS = _CIELAB_DELTA**3
_CIELAB_KAPPA = (29.0 / 3.0) ** 3


class CIELab(ColorSpace):
    """
    CIE 1976 L*a*b*.

    L* is 100 at the reference white of Y=1 in XYZ space.
    The cube-root branch is clamped where it is not selected, so the gradient stays finite for black colors.

    Attributes:
        white: XYZ of the reference white.
    """

    kind: Literal["cielab"] = "cielab"
    white: tuple[float, float, float] = D65_XYZ

    def from_xyz(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Converts XYZ (..., 3, H, W) to L*a*b* (..., 3, H, W).
        """
        white = _constant(self.white, xyz.dtype, xyz.device).view(3, 1, 1)
        t = xyz / white
        # clamp_min keeps the unselected cube-root branch finite, so its gradient is not NaN.
        f = torch.where(
            t > _CIELAB_EPS,
            t.clamp_min(_CIELAB_EPS).pow(1.0 / 3.0),
            (_CIELAB_KAPPA * t + 16.0) / 116.0,
        )
        fx, fy, fz = f.unbind(-3)
        return torch.stack(
            (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)), dim=-3
        )

    def to_xyz(self, lab: torch.Tensor) -> torch.Tensor:
        """
        Converts L*a*b* (..., 3, H, W) to XYZ (..., 3, H, W).
        """
        l, a, b = lab.unbind(-3)
        fy = (l + 16.0) / 116.0
        f = torch.stack((fy + a / 500.0, fy, fy - b / 200.0), dim=-3)
        t = torch.where(f > _CIELAB_DELTA, f.pow(3), (116.0 * f - 16.0) / _CIELAB_KAPPA)
        return t * _constant(self.white, lab.dtype, lab.device).view(3, 1, 1)


_OKLAB_M1 = (
    (0.8189330101, 0.3618667424, -0.1288597137),
    (0.0329845436, 0.9293118715, 0.0361456387),
    (0.0482003018, 0.2643662691, 0.6338517070),
)
_OKLAB_M2 = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)
_OKLAB_M1_INV = _as_matrix(np.linalg.inv(np.array(_OKLAB_M1)))
_OKLAB_M2_INV = _as_matrix(np.linalg.inv(np.array(_OKLAB_M2)))
_OKLAB_TOE = 1e-3


class OKLab(ColorSpace):
    """
    OKLab, with the cube root replaced by its tangent line below 1e-3 for gradient safety.

    The exact cube root has an unbounded derivative at zero.
    The linear segment bounds the gradient near black.
    Above the segment the result is exact OKLab.
    """

    kind: Literal["oklab"] = "oklab"

    def from_xyz(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Converts XYZ (..., 3, H, W) to OKLab (..., 3, H, W).
        """
        lms = _apply_matrix(_OKLAB_M1, xyz)
        t = _OKLAB_TOE
        root = torch.where(
            lms >= t,
            lms.clamp_min(t).pow(1.0 / 3.0),
            lms / (3.0 * t ** (2.0 / 3.0)) + (2.0 / 3.0) * t ** (1.0 / 3.0),
        )
        return _apply_matrix(_OKLAB_M2, root)

    def to_xyz(self, lab: torch.Tensor) -> torch.Tensor:
        """
        Converts OKLab (..., 3, H, W) to XYZ (..., 3, H, W).
        """
        root = _apply_matrix(_OKLAB_M2_INV, lab)
        t = _OKLAB_TOE
        lms = torch.where(
            root >= t ** (1.0 / 3.0),
            root.pow(3),
            (root - (2.0 / 3.0) * t ** (1.0 / 3.0)) * (3.0 * t ** (2.0 / 3.0)),
        )
        return _apply_matrix(_OKLAB_M1_INV, lms)
