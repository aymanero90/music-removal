"""Concrete BandIt v2 (Multilingual DnR v3, 48 kHz) Separator backed by MSST."""

from __future__ import annotations

import gc
import sys
from typing import Any

import numpy as np

from musicremoval.config import detect_runtime
from musicremoval.models import BanditV2Assets, ensure_bandit_v2_assets
from musicremoval.separation import ProgressCallback, Stems


BANDIT_V2_SAMPLE_RATE = 48000


def _pick_stem(result: dict[str, np.ndarray], keywords: tuple[str, ...], fallback_shape: tuple[int, int]) -> np.ndarray:
    for name, arr in result.items():
        low = name.lower()
        if any(k in low for k in keywords):
            return np.asarray(arr, dtype=np.float32)
    return np.zeros(fallback_shape, dtype=np.float32)


class BanditV2Separator:
    """Separates 48 kHz stereo audio into (speech, music, effects) using BandIt v2."""

    sample_rate: int = BANDIT_V2_SAMPLE_RATE

    def __init__(
        self,
        assets: BanditV2Assets | None = None,
        device: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        import torch  # type: ignore

        self._torch = torch
        self._assets = assets or ensure_bandit_v2_assets(on_progress=on_progress)
        runtime = detect_runtime()
        self.device_str = device or runtime.device
        self.device = torch.device(self.device_str)
        self.amp_dtype = runtime.amp_dtype

        msst_str = str(self._assets.msst_dir)
        if msst_str not in sys.path:
            sys.path.insert(0, msst_str)

        from utils.model_utils import demix, strip_compile_prefix  # type: ignore
        from utils.settings import get_model_from_config  # type: ignore

        self._demix = demix
        if on_progress:
            on_progress(0.92, f"Loading BandIt v2 on {self.device_str.upper()}…")

        model, config = get_model_from_config("bandit_v2", str(self._assets.config_path))
        state_dict = torch.load(
            str(self._assets.state_dict_path),
            map_location="cpu",
            weights_only=False,
        )
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        cleaned: dict[str, Any] = {}
        for key, val in strip_compile_prefix(state_dict).items():
            for prefix in ("model.", "net."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
            if key.startswith("loss_handler."):
                continue
            cleaned[key] = val

        model.load_state_dict(cleaned, strict=True)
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
                    model_type="bandit_v2",
                )
        except RuntimeError as exc:
            # Handle rare GPU OOM by retrying cleanly on CPU for this block.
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
                            model_type="bandit_v2",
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
