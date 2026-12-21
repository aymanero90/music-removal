"""Unit tests for runtime hardware detection and Google Drive path resolution."""

from pathlib import Path

from musicremoval.config import recommend_settings_for_gpu, resolve_paths


def test_resolve_paths_prefers_mounted_drive(tmp_path: Path) -> None:
    fake_drive = tmp_path / "MyDrive"
    fake_drive.mkdir()

    paths = resolve_paths(drive_mount=fake_drive).ensure_dirs()

    assert paths.on_drive is True
    assert paths.root == fake_drive / "MusicRemoval"
    assert paths.models.is_dir()
    assert paths.cache.is_dir()
    assert paths.work.is_dir()
    assert paths.outputs.is_dir()


def test_resolve_paths_explicit_base_dir(tmp_path: Path) -> None:
    custom = tmp_path / "custom_storage"
    paths = resolve_paths(base_dir=custom).ensure_dirs()

    assert paths.on_drive is False
    assert paths.root == custom.resolve()
    assert (custom / "outputs").is_dir()


def test_recommend_settings_tiers() -> None:
    # Colab A100 40GB -> bf16, large window, 10-min macro block
    dtype, chunk, block = recommend_settings_for_gpu("NVIDIA A100-SXM4-40GB", 40.0)
    assert dtype == "bfloat16"
    assert chunk == 30.0
    assert block == 10.0

    # Colab L4 24GB -> bf16, 20s window
    dtype, chunk, block = recommend_settings_for_gpu("NVIDIA L4", 22.5)
    assert dtype == "bfloat16"
    assert chunk == 20.0
    assert block == 6.0

    # Colab T4 16GB -> fp16 (no bf16), 12s window
    dtype, chunk, block = recommend_settings_for_gpu("Tesla T4", 15.0)
    assert dtype == "float16"
    assert chunk == 12.0
    assert block == 5.0

    # CPU fallback -> fp32
    dtype, chunk, block = recommend_settings_for_gpu(None, 0.0)
    assert dtype == "float32"
    assert chunk == 8.0
