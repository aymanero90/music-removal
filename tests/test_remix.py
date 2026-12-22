"""Unit tests for additive and subtractive stem remixing."""

import numpy as np

from musicremoval.remix import apply_peak_safety, remix_stems
from musicremoval.separation import Stems


def test_additive_remix_drops_music_and_keeps_speech_plus_effects() -> None:
    speech = np.full((2, 100), 0.25, dtype=np.float32)
    music = np.full((2, 100), 0.40, dtype=np.float32)
    effects = np.full((2, 100), 0.15, dtype=np.float32)
    mix = speech + music + effects
    stems = Stems(speech=speech, music=music, effects=effects, sample_rate=48000)

    out_add = remix_stems(mix, stems, mode="additive")
    assert np.allclose(out_add, 0.40, atol=1e-6)

    out_sub = remix_stems(mix, stems, mode="subtractive")
    assert np.allclose(out_sub, 0.40, atol=1e-6)


def test_peak_safety_limits_clipping() -> None:
    loud = np.full((2, 64), 1.5, dtype=np.float32)
    safe = apply_peak_safety(loud, peak_ceiling=0.98)
    assert float(np.max(np.abs(safe))) <= 0.980001
