"""Core separation protocol and 3-stem container (Dialogue / Music / Effects)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol
import numpy as np


ProgressCallback = Callable[[float, str], None]


@dataclass(frozen=True)
class Stems:
    """3-stem Cinematic Audio Source Separation output.

    Arrays have shape (channels, samples) in float32 within [-1.0, 1.0].
    Note: singing/songs belong to `music` and are discarded during remix.
    """

    speech: np.ndarray
    music: np.ndarray
    effects: np.ndarray
    sample_rate: int


class Separator(Protocol):
    """Uniform interface hiding the concrete DnR separation checkpoint."""

    sample_rate: int

    def separate(
        self,
        audio: np.ndarray,
        on_progress: ProgressCallback | None = None,
    ) -> Stems:
        """Split a (channels, samples) mixture into speech, music, and effects stems."""
        ...
