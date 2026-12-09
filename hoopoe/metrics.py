"""
Perceptual metrics that score renders against their references during tuning.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import ClassVar, Protocol

import numpy as np
import pycvvdp
import torch

from .color import ColorSpace, Matrix, _apply_matrix, _as_matrix
from .loss import Layout


class Metric(Protocol):
    """
    A perceptual metric that scores renders against their references.

    Attributes:
        higher_is_better: Whether higher scores mean higher perceived quality.
    """

    higher_is_better: ClassVar[bool]

    def __call__(
        self,
        test: torch.Tensor,
        reference: torch.Tensor,
        color_space: ColorSpace,
        layout: str,
    ) -> torch.Tensor:
        """
        Scores test render against reference.

        Args:
            test: Renders laid out as `layout`, in `color_space`.
            reference: Same layout; axes of size 1 broadcast against test.
            color_space: Color space of both inputs.
            layout: Axis letters, as for `Hoopoe`.

        Returns:
            One score per batch item, shaped like the batch axes.
        """
        ...


@functools.lru_cache(maxsize=None)
def _pycvvdp(
    display: str, config_paths: tuple[str, ...], device: torch.device
) -> tuple[pycvvdp.cvvdp, Matrix]:
    """
    One pycvvdp metric per display, config paths and device, with the XYZ to linear BT.2020 matrix it expects.
    Its geometry and photometry come from the named display; the photometry takes absolute linear BT.2020 input.
    """
    paths = list(config_paths)
    base = pycvvdp.vvdp_display_photometry.load(display, config_paths=paths)
    photometry = pycvvdp.vvdp_display_photo_eotf(
        base.Y_peak,
        contrast=base.contrast,
        source_colorspace="BT.2020-linear",
        E_ambient=base.E_ambient,
        k_refl=base.k_refl,
        config_paths=paths,
    )
    metric = pycvvdp.cvvdp(
        display_name=display,
        display_photometry=photometry,
        config_paths=paths,
        device=device,
        quiet=True,
    )
    return metric, _as_matrix(np.linalg.inv(np.array(photometry.rgb2xyz_list)))


def _to_display(
    x: torch.Tensor,
    color_space: ColorSpace,
    xyz_to_bt2020: Matrix,
    photometry: pycvvdp.vvdp_display_photo_eotf,
) -> torch.Tensor:
    """
    Converts renders to the absolute linear BT.2020 light, in cd/m^2, that the display emits for them: white at peak luminance and black at the display's black level.
    """
    black = photometry.Y_peak / photometry.contrast
    rgb = _apply_matrix(xyz_to_bt2020, color_space.to_xyz(x))
    return (photometry.Y_peak - black) * rgb + black


@dataclass(frozen=True)
class CVVDP:
    """
    ColorVideoVDP (Mantiuk et al. 2024).

    Renders are scored as the light the display emits for them, per batch item and on the device of the renders.
    Video inputs (with multiple frames) need a frame rate.
    See "Display Setup" in README.md for the fields of a display model.

    Attributes:
        display: Name of a pycvvdp display model.
        config_paths: Extra places pycvvdp searches for display models: files named display_models*.json, or folders holding a display_models.json.
        fps: Frame rate of video inputs.
    """

    higher_is_better: ClassVar[bool] = True
    display: str = "standard_fhd"
    config_paths: tuple[str, ...] = ()
    fps: float | None = None

    @torch.no_grad()
    def __call__(
        self,
        test: torch.Tensor,
        reference: torch.Tensor,
        color_space: ColorSpace,
        layout: str,
    ) -> torch.Tensor:
        """
        Scores test against reference.

        Returns:
            One JOD score per batch item, shaped like the batch axes, in float32 on the CPU.

        Raises:
            ValueError: If the layout is malformed, or if the input has several frames and fps is None.
        """
        parsed = Layout.parse(layout)
        test, reference = torch.broadcast_tensors(
            parsed.to_canonical(test), parsed.to_canonical(reference)
        )
        batch, frames = test.shape[:-4], test.shape[-4]
        if frames > 1 and self.fps is None:
            raise ValueError("scoring video needs fps")
        metric, xyz_to_bt2020 = _pycvvdp(self.display, self.config_paths, test.device)
        photometry = metric.display_photometry
        # pycvvdp accepts float32 but not float64 or bfloat16.
        test = _to_display(test.float(), color_space, xyz_to_bt2020, photometry)
        reference = _to_display(reference.float(), color_space, xyz_to_bt2020, photometry)
        test = test.reshape(-1, *test.shape[-4:])
        reference = reference.reshape(-1, *reference.shape[-4:])
        scores = torch.empty(test.shape[0], dtype=torch.float32)
        for i in range(test.shape[0]):
            if frames == 1:
                jod, _ = metric.predict(test[i, 0], reference[i, 0], dim_order="CHW")
            else:
                # pycvvdp sizes its frame blocks from the free memory NVML reports, which
                # excludes memory PyTorch has cached but not released.
                if test.device.type == "cuda":
                    torch.cuda.empty_cache()
                jod, _ = metric.predict(
                    test[i], reference[i], dim_order="FCHW", frames_per_second=self.fps
                )
            scores[i] = float(jod)
        return scores.reshape(batch)
