"""Remix 3-stem separation outputs to keep speech + sound effects while removing music."""

from __future__ import annotations

from typing import Literal
import numpy as np

from musicremoval.separation import Stems


RemixMode = Literal["additive", "subtractive"]


def apply_peak_safety(audio: np.ndarray, peak_ceiling: float = 0.98) -> np.ndarray:
    """Scale down only if peak exceeds `peak_ceiling` to prevent clipping on AAC encode."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak > peak_ceiling and peak > 0.0:
        arr = arr * (peak_ceiling / peak)
    return np.ascontiguousarray(arr, dtype=np.float32)


def remix_stems(
    mixture: np.ndarray,
    stems: Stems,
    mode: RemixMode = "additive",
    peak_ceiling: float = 0.98,
) -> np.ndarray:
    """Combine separated stems into the final music-free audio array `(channels, samples)`.

    - `"additive"` (default): `speech + effects` — cleanest music and singing removal.
    - `"subtractive"`: `mixture - music` — retains ambiguous ambience with slight risk of bleed.
    """
    if mode == "additive":
        kept = np.asarray(stems.speech, dtype=np.float32) + np.asarray(stems.effects, dtype=np.float32)
    elif mode == "subtractive":
        kept = np.asarray(mixture, dtype=np.float32) - np.asarray(stems.music, dtype=np.float32)
    else:
        raise ValueError(f"Unknown remix mode: {mode!r} (expected 'additive' or 'subtractive')")

    # Guarantee exact frame alignment with the input mixture slice.
    target_channels, target_samples = mixture.shape
    if kept.shape[0] != target_channels:
        if kept.shape[0] == 1 and target_channels == 2:
            kept = np.repeat(kept, 2, axis=0)
        else:
            kept = kept[:target_channels]
    if kept.shape[1] > target_samples:
        kept = kept[:, :target_samples]
    elif kept.shape[1] < target_samples:
        padded = np.zeros((target_channels, target_samples), dtype=np.float32)
        padded[:, : kept.shape[1]] = kept
        kept = padded

    return apply_peak_safety(kept, peak_ceiling=peak_ceiling)
