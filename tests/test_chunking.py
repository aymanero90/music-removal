"""Unit tests for streamed macro-block planning and seamless crossfade stitching."""

import numpy as np

from musicremoval.separation.chunking import (
    crossfade_pair,
    extract_core_with_crossfade,
    plan_macro_blocks,
)


def test_plan_macro_blocks_covers_exact_length() -> None:
    total = 1000
    blocks = plan_macro_blocks(total_samples=total, block_samples=300, overlap_samples=50)
    assert len(blocks) == 4
    assert blocks[0].core_start == 0
    assert blocks[-1].core_end == total
    assert sum(b.core_len for b in blocks) == total
    assert blocks[0].left_pad == 0
    assert blocks[-1].right_pad == 0
    assert blocks[1].left_pad == 50
    assert blocks[1].right_pad == 50


def test_crossfade_preserves_constant_amplitude() -> None:
    a = np.ones((2, 128), dtype=np.float32) * 0.75
    b = np.ones((2, 128), dtype=np.float32) * 0.75
    blended = crossfade_pair(a, b)
    assert blended.shape == a.shape
    assert np.allclose(blended, 0.75, atol=1e-6)


def test_streamed_stitch_matches_original_sine_without_seams() -> None:
    sr = 48000
    total = sr * 10
    t = np.arange(total, dtype=np.float32) / sr
    signal = np.vstack([np.sin(2 * np.pi * 440.0 * t), np.cos(2 * np.pi * 220.0 * t)]).astype(np.float32)

    blocks = plan_macro_blocks(total, block_samples=sr * 3, overlap_samples=sr // 2)
    pieces = []
    tail = None
    for block in blocks:
        seg = signal[:, block.read_start : block.read_end]
        core, tail = extract_core_with_crossfade(seg, block, crossfade_samples=sr // 2, prev_overlap_tail=tail)
        pieces.append(core)

    reconstructed = np.concatenate(pieces, axis=1)
    assert reconstructed.shape == signal.shape
    assert np.allclose(reconstructed, signal, atol=1e-6)
