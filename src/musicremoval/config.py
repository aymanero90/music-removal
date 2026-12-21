"""Runtime configuration, Google Drive path resolution, and GPU capability detection."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil


DEFAULT_DRIVE_MOUNT = Path("/content/drive/MyDrive")
APP_DIR_NAME = "MusicRemoval"


@dataclass(frozen=True)
class AppPaths:
    """Resolved persistent directories (Google Drive on Colab, local folder otherwise)."""

    root: Path
    models: Path
    cache: Path
    work: Path
    outputs: Path
    on_drive: bool

    def ensure_dirs(self) -> "AppPaths":
        for folder in (self.root, self.models, self.cache, self.work, self.outputs):
            folder.mkdir(parents=True, exist_ok=True)
        return self


@dataclass(frozen=True)
class RuntimeProfile:
    """Detected hardware profile and recommended chunking/precision parameters."""

    in_colab: bool
    device: str            # "cuda" or "cpu"
    gpu_name: str | None
    vram_gb: float
    amp_dtype: str         # "bfloat16", "float16", or "float32"
    chunk_seconds: float   # inference window length
    macro_block_minutes: float  # streamed disk macro-block for 10-60 min videos
    ffmpeg_path: str | None


def is_colab() -> bool:
    """Return True when running inside a Google Colab runtime."""
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ or Path("/content").exists()


def resolve_paths(
    base_dir: Path | str | None = None,
    drive_mount: Path | str = DEFAULT_DRIVE_MOUNT,
) -> AppPaths:
    """Resolve storage directories, preferring mounted Google Drive when available."""
    if base_dir is not None:
        root = Path(base_dir).expanduser().resolve()
        on_drive = str(root).startswith(str(Path(drive_mount)))
    else:
        drive_path = Path(drive_mount)
        if drive_path.exists():
            root = drive_path / APP_DIR_NAME
            on_drive = True
        elif is_colab():
            root = Path("/content") / APP_DIR_NAME
            on_drive = False
        else:
            root = Path.cwd() / ".musicremoval_data"
            on_drive = False

    return AppPaths(
        root=root,
        models=root / "models",
        cache=root / "cache",
        work=root / "work",
        outputs=root / "outputs",
        on_drive=on_drive,
    )


def recommend_settings_for_gpu(gpu_name: str | None, vram_gb: float) -> tuple[str, float, float]:
    """Choose (amp_dtype, chunk_seconds, macro_block_minutes) from GPU name and VRAM.

    Tuned for 10-60 minute videos so peak RAM stays bounded while maximizing GPU throughput.
    """
    if not gpu_name or vram_gb <= 0:
        return ("float32", 8.0, 3.0)

    upper = gpu_name.upper()
    supports_bf16 = any(tag in upper for tag in ("A100", "L4", "H100", "A10", "RTX 30", "RTX 40", "A6000"))
    amp_dtype = "bfloat16" if supports_bf16 else "float16"

    if vram_gb >= 35.0:        # A100 40GB / 80GB
        chunk_seconds = 30.0
        macro_block_minutes = 10.0
    elif vram_gb >= 20.0:      # L4 24GB
        chunk_seconds = 20.0
        macro_block_minutes = 6.0
    elif vram_gb >= 14.0:      # T4 16GB
        chunk_seconds = 12.0
        macro_block_minutes = 5.0
    else:                      # Small laptop GPUs (e.g. 4-8 GB)
        chunk_seconds = 6.0
        macro_block_minutes = 3.0

    return (amp_dtype, chunk_seconds, macro_block_minutes)


def detect_runtime() -> RuntimeProfile:
    """Inspect PyTorch CUDA availability, GPU model/VRAM, and ffmpeg binary."""
    device = "cpu"
    gpu_name: str | None = None
    vram_gb = 0.0

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            device = "cuda"
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024**3), 2)
    except ImportError:
        pass

    amp_dtype, chunk_seconds, macro_block_minutes = recommend_settings_for_gpu(gpu_name, vram_gb)
    return RuntimeProfile(
        in_colab=is_colab(),
        device=device,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        amp_dtype=amp_dtype,
        chunk_seconds=chunk_seconds,
        macro_block_minutes=macro_block_minutes,
        ffmpeg_path=shutil.which("ffmpeg"),
    )


def format_environment_report(
    paths: AppPaths | None = None,
    profile: RuntimeProfile | None = None,
) -> str:
    """Return a human-readable readiness report for Colab / CLI diagnostics."""
    resolved_paths = (paths or resolve_paths()).ensure_dirs()
    resolved_profile = profile or detect_runtime()

    lines = [
        "=== MusicRemoval Environment Check ===",
        f"In Google Colab     : {resolved_profile.in_colab}",
        f"Compute device      : {resolved_profile.device}",
        f"GPU                 : {resolved_profile.gpu_name or 'None (CPU fallback)'}"
        + (f" ({resolved_profile.vram_gb:.1f} GB VRAM)" if resolved_profile.gpu_name else ""),
        f"Precision (AMP)     : {resolved_profile.amp_dtype}",
        f"Inference window    : {resolved_profile.chunk_seconds:.0f}s (streamed {resolved_profile.macro_block_minutes:.0f}-min blocks)",
        f"ffmpeg binary       : {resolved_profile.ffmpeg_path or 'MISSING (install ffmpeg)'}",
        f"Google Drive mounted: {resolved_paths.on_drive}",
        f"Storage root        : {resolved_paths.root}",
        f"Outputs folder      : {resolved_paths.outputs}",
    ]
    return "\n".join(lines)
