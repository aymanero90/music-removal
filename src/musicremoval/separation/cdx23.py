"""Concrete CDX'23 Cinematic Demucs4HT (DnR, 44.1 kHz) Separator backed by demucs-infer."""

from __future__ import annotations

import gc

import numpy as np

from musicremoval.config import detect_runtime
from musicremoval.models import ensure_cdx23_assets
from musicremoval.separation import ProgressCallback, Stems


CDX23_SAMPLE_RATE = 44100


class Cdx23DemucsSeparator:
    """Separates 44.1 kHz stereo audio into (speech, music, effects) using CDX'23 Demucs4HT."""

    sample_rate: int = CDX23_SAMPLE_RATE

    def __init__(
        self,
        device: str | None = None,
        overlap: float = 0.25,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        import torch  # type: ignore
        import torchaudio  # type: ignore
        from demucs_infer.apply import apply_model  # type: ignore
        from demucs_infer.pretrained import get_model  # type: ignore

        self._torch = torch
        self._torchaudio = torchaudio
        self._apply_model = apply_model
        self._overlap = overlap

        ensure_cdx23_assets(on_progress=on_progress)
        runtime = detect_runtime()
        self.device_str = device or runtime.device
        self.device = torch.device(self.device_str)

        if on_progress:
            on_progress(0.92, f"Loading CDX'23 Demucs4HT on {self.device_str.upper()}…")

        model = get_model("cdx23_dnr")
        model.to(self.device)
        model.eval()
        self._model = model
        self.sample_rate = int(model.samplerate)

    def separate(
        self,
        audio: np.ndarray,
        on_progress: ProgressCallback | None = None,
    ) -> Stems:
        """Separate a `(channels, samples)` float32 array into speech, music, and effects."""
        if audio.ndim != 2:
            raise ValueError(f"Expected audio shape (channels, samples), got {audio.shape}")
        mix = np.asarray(audio, dtype=np.float32)
        wav_t = self._torch.from_numpy(mix)

        def _run(dev):
            with self._torch.no_grad():
                return self._apply_model(
                    self._model,
                    wav_t[None],
                    device=dev,
                    split=True,
                    overlap=self._overlap,
                )[0].cpu()

        try:
            sources = _run(self.device)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device.type == "cuda":
                self._torch.cuda.empty_cache()
                cpu_device = self._torch.device("cpu")
                self._model.to(cpu_device)
                try:
                    sources = _run(cpu_device)
                finally:
                    self._model.to(self.device)
            else:
                raise

        by_name = {
            name.lower(): sources[idx].numpy().astype(np.float32, copy=False)
            for idx, name in enumerate(self._model.sources)
        }
        shape = (mix.shape[0], mix.shape[1])

        def _pick(keys: tuple[str, ...]) -> np.ndarray:
            for k in by_name:
                if any(tok in k for tok in keys):
                    return by_name[k]
            return np.zeros(shape, dtype=np.float32)

        if on_progress:
            on_progress(1.0, "Block separated.")
        return Stems(
            speech=_pick(("speech", "dialog", "dialogue", "vocal")),
            music=_pick(("music",)),
            effects=_pick(("sfx", "effect", "noise", "other")),
            sample_rate=self.sample_rate,
        )

    def close(self) -> None:
        """Release model weights and clear GPU memory."""
        if hasattr(self, "_model"):
            del self._model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
