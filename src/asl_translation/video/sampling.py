"""Deterministic frame-index sampling for the Phase 1 smoke test.

Phase 1 deliberately keeps sampling simple: uniform coverage across the clip when
the frame count is known, and a plain ``arange`` fallback when it is not. Any
ASL-specific sampling logic belongs in later preprocessing phases.
"""

from __future__ import annotations

import numpy as np


def sample_frame_indices(num_frames: int, total_frames: int | None) -> np.ndarray:
    """Return exactly ``num_frames`` integer frame indices.

    - When ``total_frames`` is known and >= ``num_frames``: uniformly sample
      ``num_frames`` indices spanning the whole clip.
    - When ``total_frames`` is known and < ``num_frames``: uniformly sample with
      repetition (nearest-neighbour) so short clips still yield a full window.
    - When ``total_frames`` is unknown (``None``): fall back to ``arange(num_frames)``.

    The result is deterministic and sorted (non-decreasing).
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")

    if total_frames is None:
        return np.arange(0, num_frames)

    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive when known, got {total_frames}")

    if total_frames == num_frames:
        return np.arange(0, num_frames)

    # linspace over [0, total_frames - 1] gives uniform coverage for long clips and
    # nearest-neighbour repetition for short clips once rounded to integers.
    indices = np.linspace(0, total_frames - 1, num=num_frames)
    return np.clip(np.round(indices).astype(np.int64), 0, total_frames - 1)
