"""Thin wrapper around ``torchcodec`` for decoding a fixed set of frames.

Isolated here so the smoke test can attribute decode failures to a single stage
and so later phases can reuse the same decode path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from asl_translation.video.sampling import sample_frame_indices


@dataclass
class DecodedClip:
    """Decoded frames plus the metadata recorded in the smoke-test artifact."""

    frames: object  # torch.Tensor of shape [num_frames, H, W, C] (uint8)
    indices: np.ndarray
    total_frames: int | None
    num_frames: int


def _frame_count(decoder) -> int | None:
    """Best-effort total frame count across torchcodec versions; ``None`` if unknown."""
    meta = getattr(decoder, "metadata", None)
    if meta is not None:
        count = getattr(meta, "num_frames", None)
        if count:
            return int(count)
    try:
        return len(decoder)
    except (TypeError, ValueError):
        return None


def decode_clip(video_path_or_url: str, num_frames: int = 64) -> DecodedClip:
    """Decode ``num_frames`` uniformly-sampled frames from a video path or URL.

    Raises a ``RuntimeError`` with a clear message on decoder construction or
    frame-fetch failure so the caller can mark the ``decode`` failure stage.
    """
    try:
        from torchcodec.decoders import VideoDecoder
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            "torchcodec is not installed; install it to decode video for V-JEPA 2"
        ) from exc

    try:
        decoder = VideoDecoder(video_path_or_url)
    except Exception as exc:
        raise RuntimeError(f"failed to open video {video_path_or_url!r}: {exc}") from exc

    total_frames = _frame_count(decoder)
    indices = sample_frame_indices(num_frames, total_frames)

    try:
        frames = decoder.get_frames_at(indices=indices.tolist()).data
    except Exception as exc:
        raise RuntimeError(
            f"failed to decode {num_frames} frames from {video_path_or_url!r}: {exc}"
        ) from exc

    return DecodedClip(
        frames=frames,
        indices=indices,
        total_frames=total_frames,
        num_frames=num_frames,
    )
