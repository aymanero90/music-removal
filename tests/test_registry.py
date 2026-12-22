"""Unit tests for the multi-model separation registry."""

import pytest

from musicremoval.separation.registry import MODEL_SPECS, get_model_spec


def test_registry_contains_all_three_models() -> None:
    assert set(MODEL_SPECS.keys()) == {"bandit_v2", "bandit_plus", "cdx23_demucs"}
    assert get_model_spec("bandit_v2").sample_rate == 48000
    assert get_model_spec("bandit_plus").sample_rate == 44100
    assert get_model_spec("cdx23_demucs").sample_rate == 44100


def test_registry_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        get_model_spec("does_not_exist")
