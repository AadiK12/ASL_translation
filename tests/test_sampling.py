"""Tests for deterministic frame sampling (pure, no model or video required)."""

import numpy as np
import pytest

from asl_translation.video.sampling import sample_frame_indices


def test_exact_count_returns_arange():
    assert np.array_equal(sample_frame_indices(64, 64), np.arange(64))


def test_unknown_total_falls_back_to_arange():
    assert np.array_equal(sample_frame_indices(64, None), np.arange(64))


def test_long_clip_spans_full_range():
    idx = sample_frame_indices(64, 300)
    assert len(idx) == 64
    assert idx[0] == 0
    assert idx[-1] == 299
    assert np.all(np.diff(idx) >= 0)  # non-decreasing


def test_short_clip_repeats_to_fill_window():
    idx = sample_frame_indices(64, 10)
    assert len(idx) == 64
    assert idx.min() >= 0
    assert idx.max() <= 9
    assert np.all(np.diff(idx) >= 0)


def test_invalid_args_raise():
    with pytest.raises(ValueError):
        sample_frame_indices(0, 64)
    with pytest.raises(ValueError):
        sample_frame_indices(64, 0)
