"""
Tool for writing lossless video to disk.
"""

from __future__ import annotations

import os
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch

from .color import SRGB, ColorSpace
from .loss import Layout


def write_video(
    frames: torch.Tensor,
    path: str | os.PathLike,
    fps: float,
    *,
    color_space: ColorSpace = SRGB(),
    layout: str = "TCHW",
) -> None:
    """
    Writes frames as lossless 8-bit RGB H.264 (libx264rgb, -qp 0).
    Frames are converted to sRGB, clipped to [0, 1] and quantized to 8 bits.

    Args:
        frames: Video laid out as `layout`, in `color_space`.
        path: Output file, usually .mp4.
            Missing parent folders are created.
        fps: Playback rate in frames per second.
        color_space: Color space of `frames`.
        layout: Axis letters, as for Hoopoe; must be T, C, H and W in some order.

    Raises:
        ValueError: If the layout is not a permutation of "TCHW".
    """
    if sorted(layout) != sorted("TCHW"):
        raise ValueError(f"layout {layout!r} must be T, C, H and W in some order")
    video = Layout.parse(layout).to_canonical(frames.detach().float())
    encoded = SRGB().from_xyz(color_space.to_xyz(video)).clamp(0.0, 1.0)
    pixels = (encoded * 255.0).round().to(torch.uint8).movedim(-3, -1).cpu().numpy()
    _, h, w, _ = pixels.shape
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (w, h),
        fps=fps,
        codec="libx264rgb",
        pix_fmt_in="rgb24",
        pix_fmt_out="rgb24",
        quality=None,
        output_params=["-qp", "0"],
        macro_block_size=1,
        ffmpeg_log_level="error",
    )
    writer.send(None)
    for frame in pixels:
        writer.send(np.ascontiguousarray(frame))
    writer.close()
