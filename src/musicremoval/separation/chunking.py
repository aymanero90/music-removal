"""Streamed macro-block windowing and seamless linear/Hann crossfade helpers.

Allows 10-60+ minute stereo 48 kHz tracks to be separated with bounded RAM and zero seams.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator
import numpy as np


@dataclass(frozen=True)
class MacroBlock:
    """Sample range for one disk-backed macro-block.

    Read `[read_start:read_end]` from the source WAV (includes overlap padding),
    then keep the core `[core_start:core_end]` after crossfading the overlap region
    with the previous block's tail.
    """

    index: int
    total_blocks: int
    core_start: int
    core_end: int
    read_start: int
    read_end: int

    @property
    def left_pad(self) -> int:
        return self.core_start - self.read_start

    @property
    def right_pad(self) -> int:
        return self.read_end - self.core_end

    @property
    def core_len(self) -> int:
        return self.core_end - self.core_start


def plan_macro_blocks(
    total_samples: int,
    block_samples: int,
    overlap_samples: int,
) -> list[MacroBlock]:
    """Partition `total_samples` into consecutive core segments with symmetric read context."""
    if total_samples <= 0:
        return []
    if block_samples <= 0:
        raise ValueError("block_samples must be positive")
    if overlap_samples < 0:
        raise ValueError("overlap_samples must be non-negative")

    core_ranges: list[tuple[int, int]] = []
    start = 0
    while start < total_samples:
        end = min(start + block_samples, total_samples)
        core_ranges.append((start, end))
        start = end

    total_blocks = len(core_ranges)
    blocks: list[MacroBlock] = []
    for idx, (c_start, c_end) in enumerate(core_ranges):
        r_start = max(0, c_start - overlap_samples)
        r_end = min(total_samples, c_end + overlap_samples)
        blocks.append(
            MacroBlock(
                index=idx,
                total_blocks=total_blocks,
                core_start=c_start,
                core_end=c_end,
                read_start=r_start,
                read_end=r_end,
            )
        )
    return blocks


def iter_macro_blocks(
    total_samples: int,
    block_samples: int,
    overlap_samples: int,
) -> Iterator[MacroBlock]:
    """Iterate over `plan_macro_blocks` results."""
    yield from plan_macro_blocks(total_samples, block_samples, overlap_samples)


def crossfade_pair(prev_tail: np.ndarray, next_head: np.ndarray) -> np.ndarray:
    """Smoothly crossfade two matching `(channels, overlap)` float32 arrays using raised cosine."""
    if prev_tail.shape != next_head.shape:
        raise ValueError(f"Crossfade shape mismatch: {prev_tail.shape} vs {next_head.shape}")
    n = prev_tail.shape[-1]
    if n == 0:
        return prev_tail.copy()
    # Equal-sum raised-cosine fade: fade_out + fade_in == 1 everywhere (preserves constant amplitude).
    t = np.linspace(0.0, np.pi, n, endpoint=True, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = 1.0 - fade_in
    return (prev_tail * fade_out + next_head * fade_in).astype(np.float32, copy=False)


def extract_core_with_crossfade(
    block_audio: np.ndarray,
    block: MacroBlock,
    crossfade_samples: int,
    prev_overlap_tail: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Trim padding from a separated macro-block and crossfade smoothly with `prev_overlap_tail`.

    Args:
        block_audio: Separated audio for `[read_start:read_end]`, shape `(channels, read_len)`.
        block: MacroBlock descriptor corresponding to `block_audio`.
        crossfade_samples: Number of samples across which adjacent blocks crossfade.
        prev_overlap_tail: Tail saved from the previous block (or None for block 0).

    Returns:
        `(core_out, next_overlap_tail)` where `core_out` has exact length `block.core_len`.
    """
    left = block.left_pad
    core_end_local = left + block.core_len
    core = block_audio[:, left:core_end_local].copy()

    if prev_overlap_tail is not None and prev_overlap_tail.shape[-1] > 0:
        ov = min(prev_overlap_tail.shape[-1], core.shape[-1])
        core[:, :ov] = crossfade_pair(prev_overlap_tail[:, :ov], core[:, :ov])

    next_tail: np.ndarray | None = None
    if block.right_pad > 0 and crossfade_samples > 0:
        ov = min(crossfade_samples, block.right_pad)
        # Keep the region immediately after core_end_local so the next block fades smoothly from it.
        next_tail = block_audio[:, core_end_local : core_end_local + ov].copy()

    return core, next_tail
