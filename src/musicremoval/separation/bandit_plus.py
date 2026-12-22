"""Concrete BandIt Plus (DnR v2, 44.1 kHz) Separator backed by MSST."""

from __future__ import annotations

import gc
import sys
from typing import Any

import numpy as np

from musicremoval.config import detect_runtime
from musicremoval.models import BanditPlusAssets, ensure_bandit_plus_assets
from musicremoval.separation import ProgressCallback, Stems


BANDIT_PLUS_SAMPLE_RATE = 44100


def _pick_stem(result: dict[str, np.ndarray], keywords: tuple[str, ...], fallback_shape: tuple[int, int]) -> np.ndarray:
    for name, arr in result.items():
        low = name.lower()
        if any(k in low for k in keywords):
            return np.asarray(arr, dtype=np.float32)
    return np.zeros(fallback_shape, dtype=np.float32)


class BanditPlusSeparator:
    """Separates 44.1 kHz stereo audio into (speech, music, effects) using BandIt Plus."""

    sample_rate: int = BANDIT_PLUS_SAMPLE_RATE

    def __init__(
        self,
        assets: BanditPlusAssets | None = None,
        device: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        import torch  # type: ignore

        self._torch = torch
        self._assets = assets or ensure_bandit_plus_assets(on_progress=on_progress)
        runtime = detect_runtime()
        self.device_str = device or runtime.device
        self.device = torch.device(self.device_str)

        msst_str = str(self._assets.msst_dir)
        if msst_str not in sys.path:
            sys.path.insert(0, msst_str)

        from utils.model_utils import demix, strip_compile_prefix  # type: ignore
        from utils.settings import get_model_from_config  # type: ignore

        self._demix = demix
        if on_progress:
            on_progress(0.92, f"Loading BandIt Plus on {self.device_str.upper()}…")

        model, config = get_model_from_config("bandit", str(self._assets.config_path))
        checkpoint = torch.load(
            str(self._assets.checkpoint_path),
            map_location="cpu",
            weights_only=False,
        )
        if isinstance(checkpoint, dict) and "state" in checkpoint:
            checkpoint = checkpoint["state"]
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

        state_dict: dict[str, Any] = strip_compile_prefix(checkpoint)
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()
        self._model = model
        self._config = config

    def separate(
        self,
        audio: np.ndarray,
        on_progress: ProgressCallback | None = None,
    ) -> Stems:
        """Separate a `(channels, samples)` float32 array into speech, music, and effects."""
        if audio.ndim != 2:
            raise ValueError(f"Expected audio shape (channels, samples), got {audio.shape}")
        mix = np.asarray(audio, dtype=np.float32)

        try:
            with self._torch.no_grad():
                raw_stems = self._demix(
                    self._config,
                    self._model,
                    mix,
                    self.device,
                    model_type="bandit",
                )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device.type == "cuda":
                self._torch.cuda.empty_cache()
                cpu_device = self._torch.device("cpu")
                self._model.to(cpu_device)
                try:
                    with self._torch.no_grad():
                        raw_stems = self._demix(
                            self._config,
                            self._model,
                            mix,
                            cpu_device,
                            model_type="bandit",
                        )
                finally:
                    self._model.to(self.device)
            else:
                raise

        shape = (mix.shape[0], mix.shape[1])
        speech = _pick_stem(raw_stems, ("speech", "dialog", "dialogue", "vocal"), shape)
        music = _pick_stem(raw_stems, ("music",), shape)
        effects = _pick_stem(raw_stems, ("sfx", "effect", "noise", "other"), shape)
        if on_progress:
            on_progress(1.0, "Block separated.")
        return Stems(
            speech=speech,
            music=music,
            effects=effects,
            sample_rate=self.sample_rate,
        )

    def close(self) -> None:
        """Release model weights and clear GPU memory."""
        if hasattr(self, "_model"):
            del self._model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
