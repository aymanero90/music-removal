"""Download and cache the winning BandIt v2 (DnR v3) checkpoint, config, and MSST code."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Callable
import urllib.request

from musicremoval.config import AppPaths, is_colab, resolve_paths


MSST_REPO_URL = "https://github.com/ZFTurbo/Music-Source-Separation-Training.git"
BANDIT_V2_CONFIG_URL = (
    "https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/"
    "main/configs/config_dnr_bandit_v2_mus64.yaml"
)
BANDIT_V2_WEIGHTS_URL = "https://zenodo.org/api/records/12701995/files/checkpoint-multi.ckpt/content"
BANDIT_PLUS_CONFIG_URL = (
    "https://github.com/ZFTurbo/Music-Source-Separation-Training/"
    "releases/download/v.1.0.3/config_dnr_bandit_bsrnn_multi_mus64.yaml"
)
BANDIT_PLUS_WEIGHTS_URL = (
    "https://github.com/ZFTurbo/Music-Source-Separation-Training/"
    "releases/download/v.1.0.3/model_bandit_plus_dnr_sdr_11.47.chpt"
)
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
DOWNLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks


@dataclass(frozen=True)
class BanditV2Assets:
    """Paths to all cached files needed to instantiate BandIt v2."""

    msst_dir: Path
    config_path: Path
    state_dict_path: Path


@dataclass(frozen=True)
class BanditPlusAssets:
    """Paths to all cached files needed to instantiate BandIt Plus."""

    msst_dir: Path
    config_path: Path
    checkpoint_path: Path


def download_once(
    url: str,
    dest: Path | str,
    min_bytes: int = 1024,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Stream-download `url` to `dest` with a User-Agent header unless already cached."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size >= min_bytes:
        if on_progress:
            on_progress(1.0, f"Using cached {target.name}")
        return target

    tmp = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as response, open(tmp, "wb") as out_file:
        total = int(response.headers.get("Content-Length") or 0)
        written = 0
        while True:
            chunk = response.read(DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            out_file.write(chunk)
            written += len(chunk)
            if on_progress and total > 0:
                frac = min(0.99, written / total)
                on_progress(frac, f"Downloading {target.name}… {frac * 100:.0f}%")
    tmp.replace(target)
    if target.stat().st_size < min_bytes:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {target.name} is unexpectedly small.")
    if on_progress:
        on_progress(1.0, f"Downloaded {target.name}")
    return target


def ensure_msst_repo(paths: AppPaths | None = None) -> Path:
    """Ensure ZFTurbo's MSST repo is cloned locally (keeps Colab fast under /content/msst)."""
    if is_colab():
        msst_dir = Path("/content/msst")
    else:
        resolved = (paths or resolve_paths()).ensure_dirs()
        msst_dir = resolved.root / "vendor" / "msst"

    if not (msst_dir / "utils" / "settings.py").exists():
        msst_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", MSST_REPO_URL, str(msst_dir)],
            check=True,
        )
    return msst_dir


def _clean_bandit_v2_state_dict(raw_obj: object) -> dict:
    """Strip Lightning/wrapper prefixes and drop training-only `loss_handler.*` keys."""
    if isinstance(raw_obj, dict) and "state_dict" in raw_obj:
        sd = raw_obj["state_dict"]
    elif isinstance(raw_obj, dict):
        sd = raw_obj
    else:
        raise RuntimeError(f"Unexpected checkpoint format: {type(raw_obj).__name__}")

    clean: dict = {}
    for key, val in sd.items():
        new_key = key
        for prefix in ("model.", "net."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        if new_key.startswith("loss_handler."):
            continue
        clean[new_key] = val
    return clean


def _has_loss_handler_keys(sd_path: Path) -> bool:
    import torch  # type: ignore

    sd = torch.load(sd_path, map_location="cpu", weights_only=False)
    return isinstance(sd, dict) and any(k.startswith("loss_handler.") for k in sd)


def ensure_bandit_v2_assets(
    paths: AppPaths | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> BanditV2Assets:
    """Download/cache MSST code, config, and clean BandIt v2 state_dict on Drive."""
    resolved = (paths or resolve_paths()).ensure_dirs()
    model_dir = resolved.models / "bandit_v2"
    model_dir.mkdir(parents=True, exist_ok=True)

    if on_progress:
        on_progress(0.05, "Preparing BandIt v2 model code…")
    msst_dir = ensure_msst_repo(resolved)

    cfg_path = download_once(
        BANDIT_V2_CONFIG_URL,
        model_dir / "config_dnr_bandit_v2_mus64.yaml",
        min_bytes=256,
        on_progress=lambda f, m: on_progress(0.10 + 0.05 * f, m) if on_progress else None,
    )

    raw_ckpt = model_dir / "checkpoint-multi.ckpt"
    sd_ckpt = model_dir / "checkpoint-multi_state_dict.ckpt"

    needs_extract = not sd_ckpt.exists() or sd_ckpt.stat().st_size < 1024
    if not needs_extract:
        try:
            needs_extract = _has_loss_handler_keys(sd_ckpt)
        except RuntimeError:
            needs_extract = True

    if needs_extract:
        import torch  # type: ignore

        download_once(
            BANDIT_V2_WEIGHTS_URL,
            raw_ckpt,
            min_bytes=10 * 1024 * 1024,
            on_progress=lambda f, m: on_progress(0.15 + 0.70 * f, m) if on_progress else None,
        )
        if on_progress:
            on_progress(0.88, "Preparing clean BandIt v2 weights…")
        try:
            raw_obj = torch.load(raw_ckpt, map_location="cpu", weights_only=False)
        except RuntimeError:
            raw_ckpt.unlink(missing_ok=True)
            download_once(
                BANDIT_V2_WEIGHTS_URL,
                raw_ckpt,
                min_bytes=10 * 1024 * 1024,
                on_progress=lambda f, m: on_progress(0.15 + 0.70 * f, m) if on_progress else None,
            )
            raw_obj = torch.load(raw_ckpt, map_location="cpu", weights_only=False)

        clean_sd = _clean_bandit_v2_state_dict(raw_obj)
        tmp_sd = sd_ckpt.with_suffix(".ckpt.part")
        torch.save(clean_sd, tmp_sd)
        tmp_sd.replace(sd_ckpt)

    if on_progress:
        on_progress(1.0, "BandIt v2 model ready.")
    return BanditV2Assets(
        msst_dir=msst_dir,
        config_path=cfg_path,
        state_dict_path=sd_ckpt,
    )


def ensure_bandit_plus_assets(
    paths: AppPaths | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> BanditPlusAssets:
    """Download/cache MSST code, config, and BandIt Plus checkpoint on Drive."""
    resolved = (paths or resolve_paths()).ensure_dirs()
    model_dir = resolved.models / "bandit_plus"
    model_dir.mkdir(parents=True, exist_ok=True)

    if on_progress:
        on_progress(0.05, "Preparing BandIt Plus model code…")
    msst_dir = ensure_msst_repo(resolved)

    cfg_path = download_once(
        BANDIT_PLUS_CONFIG_URL,
        model_dir / "config_dnr_bandit_bsrnn_multi_mus64.yaml",
        min_bytes=256,
        on_progress=lambda f, m: on_progress(0.10 + 0.10 * f, m) if on_progress else None,
    )
    ckpt_path = download_once(
        BANDIT_PLUS_WEIGHTS_URL,
        model_dir / "model_bandit_plus_dnr_sdr_11.47.chpt",
        min_bytes=10 * 1024 * 1024,
        on_progress=lambda f, m: on_progress(0.20 + 0.78 * f, m) if on_progress else None,
    )
    if on_progress:
        on_progress(1.0, "BandIt Plus model ready.")
    return BanditPlusAssets(
        msst_dir=msst_dir,
        config_path=cfg_path,
        checkpoint_path=ckpt_path,
    )


def ensure_cdx23_assets(
    paths: AppPaths | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Configure TORCH_HOME on Drive and pre-warm the CDX'23 Demucs4HT cache."""
    import os

    resolved = (paths or resolve_paths()).ensure_dirs()
    torch_cache = resolved.models / "torch_cache"
    torch_cache.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(torch_cache)

    if on_progress:
        on_progress(0.2, "Checking/downloading CDX'23 Demucs4HT weights on Drive…")
    from demucs_infer.pretrained import get_model  # type: ignore

    get_model("cdx23_dnr")
    if on_progress:
        on_progress(1.0, "CDX'23 Demucs4HT model ready.")
    return torch_cache


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and cache DnR separation model weights on Drive.")
    parser.add_argument("--download", action="store_true", help="Ensure selected model assets are cached.")
    parser.add_argument(
        "--model",
        choices=("bandit_v2", "bandit_plus", "cdx23_demucs"),
        default="bandit_v2",
        help="Which model to download/cache (default: bandit_v2).",
    )
    args = parser.parse_args()

    if args.download:
        cb = lambda f, m: print(f"[{f * 100:5.1f}%] {m}")  # noqa: E731
        if args.model == "bandit_v2":
            assets = ensure_bandit_v2_assets(on_progress=cb)
            print(f"Cached BandIt v2:\n  config : {assets.config_path}\n  weights: {assets.state_dict_path}")
        elif args.model == "bandit_plus":
            assets = ensure_bandit_plus_assets(on_progress=cb)
            print(f"Cached BandIt Plus:\n  config : {assets.config_path}\n  weights: {assets.checkpoint_path}")
        else:
            cache_dir = ensure_cdx23_assets(on_progress=cb)
            print(f"Cached CDX'23 Demucs4HT under: {cache_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
