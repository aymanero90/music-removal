"""Registry mapping model IDs to metadata, sample rates, and concrete Separators."""

from __future__ import annotations

from dataclasses import dataclass

from musicremoval.separation import ProgressCallback, Separator


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata for a supported 3-stem DnR separation model."""

    id: str
    label: str
    sample_rate: int
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "bandit_v2": ModelSpec(
        id="bandit_v2",
        label="BandIt v2 (Multilingual DnR v3, 48 kHz)",
        sample_rate=48000,
        description="Cleanest music isolation and SFX retention (default winner from Task 1).",
    ),
    "bandit_plus": ModelSpec(
        id="bandit_plus",
        label="BandIt Plus (DnR v2, 44.1 kHz)",
        sample_rate=44100,
        description="Cinematic BandIt Plus SDR 11.47 (requires `asteroid` extra).",
    ),
    "cdx23_demucs": ModelSpec(
        id="cdx23_demucs",
        label="CDX'23 Demucs4HT (DnR, 44.1 kHz)",
        sample_rate=44100,
        description="Fast 3-stem Hybrid Demucs ensemble via `demucs-infer`.",
    ),
}


def get_model_spec(model_id: str) -> ModelSpec:
    """Look up a ModelSpec by ID or raise a clear ValueError."""
    if model_id not in MODEL_SPECS:
        valid = ", ".join(MODEL_SPECS.keys())
        raise ValueError(f"Unknown model {model_id!r}. Valid choices: {valid}")
    return MODEL_SPECS[model_id]


def create_separator(
    model_id: str,
    on_progress: ProgressCallback | None = None,
) -> Separator:
    """Instantiate the concrete Separator for `model_id` (lazy-imports heavy ML deps)."""
    spec = get_model_spec(model_id)
    if spec.id == "bandit_v2":
        from musicremoval.separation.bandit_v2 import BanditV2Separator

        return BanditV2Separator(on_progress=on_progress)
    if spec.id == "bandit_plus":
        from musicremoval.separation.bandit_plus import BanditPlusSeparator

        return BanditPlusSeparator(on_progress=on_progress)
    if spec.id == "cdx23_demucs":
        from musicremoval.separation.cdx23 import Cdx23DemucsSeparator

        return Cdx23DemucsSeparator(on_progress=on_progress)
    raise ValueError(f"Unhandled model ID: {spec.id!r}")
