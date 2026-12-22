"""End-to-end resumable pipeline for removing music from 10-60+ minute videos."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import time
from typing import Callable

import numpy as np
import soundfile as sf

from musicremoval.config import AppPaths, detect_runtime, resolve_paths
from musicremoval.download import (
    download_youtube_video,
    is_youtube_url,
    sanitize_filename,
)
from musicremoval.media import extract_audio_wav, format_duration, mux_video_with_audio, probe_media
from musicremoval.remix import RemixMode, remix_stems
from musicremoval.separation import ProgressCallback, Separator
from musicremoval.separation.chunking import extract_core_with_crossfade, plan_macro_blocks
from musicremoval.separation.registry import create_separator, get_model_spec


CHANNELS = 2
DEFAULT_OVERLAP_SECONDS = 4.0
SeparatorFactory = Callable[[ProgressCallback | None], Separator]


@dataclass(frozen=True)
class JobConfig:
    """Options controlling one music-removal job."""

    source: str
    output_path: Path | None = None
    model: str = "bandit_v2"
    mode: RemixMode = "additive"
    max_height: int = 1080
    cookies_path: Path | None = None
    keep_work: bool = False
    macro_block_minutes: float | None = None
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS
    paths: AppPaths | None = None


@dataclass(frozen=True)
class JobResult:
    """Summary returned when a job completes."""

    output_mp4: Path
    title: str
    duration_seconds: float
    device: str
    elapsed_seconds: float
    resumed_blocks: int
    total_blocks: int


def _emit(cb: ProgressCallback | None, frac: float, message: str) -> None:
    if cb is not None:
        cb(max(0.0, min(1.0, float(frac))), message)


def _make_job_id(source_key: str, model_id: str, mode: RemixMode) -> str:
    digest = hashlib.sha1(source_key.encode("utf-8")).hexdigest()[:12]
    return f"{digest}_{model_id}_{mode}"


def _block_is_complete(block_wav: Path, tail_npy: Path | None, expected_frames: int) -> bool:
    if not block_wav.exists():
        return False
    if tail_npy is not None and not tail_npy.exists():
        return False
    try:
        info = sf.info(str(block_wav))
        return info.frames == expected_frames and info.channels == CHANNELS
    except Exception:
        return False


def _write_wav_atomic(path: Path, data_ct: np.ndarray, sample_rate: int) -> None:
    tmp = path.with_suffix(".wav.part")
    # soundfile expects (frames, channels)
    sf.write(str(tmp), data_ct.T, sample_rate, subtype="FLOAT", format="WAV")
    tmp.replace(path)


def _concat_wav_blocks(block_paths: list[Path], out_wav: Path, sample_rate: int, channels: int) -> int:
    """Stream-concatenate block WAVs directly to disk without holding the full track in RAM."""
    tmp = out_wav.with_suffix(".wav.part")
    total_frames = 0
    with sf.SoundFile(
        str(tmp),
        mode="w",
        samplerate=sample_rate,
        channels=channels,
        subtype="FLOAT",
        format="WAV",
    ) as writer:
        for bp in block_paths:
            with sf.SoundFile(str(bp), mode="r") as reader:
                while True:
                    chunk = reader.read(sample_rate * 10, dtype="float32", always_2d=True)
                    if chunk.shape[0] == 0:
                        break
                    writer.write(chunk)
                    total_frames += chunk.shape[0]
    tmp.replace(out_wav)
    return total_frames


def process_video(
    config: JobConfig,
    on_progress: ProgressCallback | None = None,
    separator_factory: SeparatorFactory | None = None,
) -> JobResult:
    """Run the full download -> extract -> streamed separation -> mux pipeline."""
    t_start = time.perf_counter()
    spec = get_model_spec(config.model)
    sample_rate = spec.sample_rate
    paths = (config.paths or resolve_paths()).ensure_dirs()
    runtime = detect_runtime()
    macro_minutes = (
        config.macro_block_minutes if config.macro_block_minutes is not None else runtime.macro_block_minutes
    )

    # 1. Resolve input video (YouTube URL or local/uploaded file).
    raw_source = config.source.strip()
    if is_youtube_url(raw_source):
        _emit(on_progress, 0.02, "Preparing YouTube download…")
        downloaded = download_youtube_video(
            raw_source,
            cache_dir=paths.cache,
            max_height=config.max_height,
            cookies_path=config.cookies_path,
            on_progress=lambda f, m: _emit(on_progress, 0.02 + 0.16 * f, m),
        )
        video_path = downloaded.path
        title = downloaded.title
        source_key = f"yt:{downloaded.video_id}"
    else:
        video_path = Path(raw_source).expanduser().resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        title = video_path.stem
        stat = video_path.stat()
        source_key = f"file:{video_path}:{stat.st_size}:{int(stat.st_mtime)}"
        _emit(on_progress, 0.18, f"Loaded video: {video_path.name}")

    media_info = probe_media(video_path)
    if not media_info.has_video:
        raise ValueError(f"Input file has no video stream: {video_path}")
    if not media_info.has_audio:
        raise ValueError(f"Input file has no audio stream: {video_path}")

    job_id = _make_job_id(source_key, spec.id, config.mode)
    job_dir = paths.work / job_id
    blocks_dir = job_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)

    # 2. Extract stereo float WAV at the selected model's native sample rate.
    input_wav = job_dir / f"input_{sample_rate}.wav"
    if not input_wav.exists() or input_wav.stat().st_size < 1024:
        _emit(
            on_progress,
            0.20,
            f"Extracting {sample_rate / 1000:.1f} kHz audio ({format_duration(media_info.duration_seconds)})…",
        )
        extract_audio_wav(video_path, input_wav, sample_rate=sample_rate, channels=CHANNELS)

    wav_info = sf.info(str(input_wav))
    total_samples = wav_info.frames
    block_samples = max(sample_rate * 5, int(macro_minutes * 60 * sample_rate))
    overlap_samples = max(0, int(config.overlap_seconds * sample_rate))
    blocks = plan_macro_blocks(total_samples, block_samples=block_samples, overlap_samples=overlap_samples)

    # 3. Streamed separation across disk-backed macro-blocks (resumable on Drive).
    block_paths: list[Path] = []
    resumed_blocks = 0
    prev_tail: np.ndarray | None = None
    separator: Separator | None = None
    factory: SeparatorFactory = separator_factory or (lambda cb: create_separator(spec.id, on_progress=cb))

    try:
        with sf.SoundFile(str(input_wav), mode="r") as reader:
            for block in blocks:
                block_wav = blocks_dir / f"block_{block.index:04d}.wav"
                tail_npy = blocks_dir / f"tail_{block.index:04d}.npy" if block.right_pad > 0 else None
                block_paths.append(block_wav)

                if _block_is_complete(block_wav, tail_npy, block.core_len):
                    resumed_blocks += 1
                    prev_tail = np.load(str(tail_npy)) if tail_npy is not None else None
                    frac = 0.25 + 0.65 * ((block.index + 1) / len(blocks))
                    _emit(on_progress, frac, f"Resumed completed block {block.index + 1}/{len(blocks)}")
                    continue

                if separator is None:
                    _emit(on_progress, 0.23, f"Loading {spec.label}…")
                    separator = factory(lambda f, m: _emit(on_progress, 0.23 + 0.04 * f, m))

                base_frac = 0.27 + 0.63 * (block.index / len(blocks))
                _emit(
                    on_progress,
                    base_frac,
                    f"Removing music (block {block.index + 1}/{len(blocks)}, "
                    f"{format_duration(block.core_start / sample_rate)}–{format_duration(block.core_end / sample_rate)})…",
                )

                reader.seek(block.read_start)
                read_len = block.read_end - block.read_start
                seg_fc = reader.read(read_len, dtype="float32", always_2d=True)
                seg_ct = np.ascontiguousarray(seg_fc.T, dtype=np.float32)

                stems = separator.separate(seg_ct)
                remixed_full = remix_stems(seg_ct, stems, mode=config.mode)
                core_out, next_tail = extract_core_with_crossfade(
                    remixed_full,
                    block,
                    crossfade_samples=overlap_samples,
                    prev_overlap_tail=prev_tail,
                )

                _write_wav_atomic(block_wav, core_out, sample_rate)
                if tail_npy is not None and next_tail is not None:
                    tmp_tail = tail_npy.with_suffix(".npy.part")
                    with open(tmp_tail, "wb") as tf:
                        np.save(tf, next_tail)
                    tmp_tail.replace(tail_npy)
                prev_tail = next_tail

                done_frac = 0.27 + 0.63 * ((block.index + 1) / len(blocks))
                _emit(on_progress, done_frac, f"Finished block {block.index + 1}/{len(blocks)}")
    finally:
        if separator is not None and hasattr(separator, "close"):
            separator.close()  # type: ignore[attr-defined]

    # 4. Stream-concatenate finished blocks into final audio WAV.
    _emit(on_progress, 0.92, "Joining processed audio blocks…")
    output_wav = job_dir / f"output_{sample_rate}.wav"
    written_frames = _concat_wav_blocks(block_paths, output_wav, sample_rate, CHANNELS)
    if written_frames != total_samples:
        raise RuntimeError(f"Audio length mismatch: expected {total_samples} frames, got {written_frames}")

    # 5. Mux back onto original video stream without re-encoding video.
    suffix = "" if spec.id == "bandit_v2" else f"_{spec.id}"
    output_mp4 = (
        Path(config.output_path).expanduser().resolve()
        if config.output_path is not None
        else paths.outputs / f"{sanitize_filename(title)}_no_music{suffix}.mp4"
    )
    _emit(on_progress, 0.96, "Rebuilding MP4 (keeping original video quality)…")
    mux_video_with_audio(video_path, output_wav, output_mp4, require_video=True)

    if not config.keep_work:
        shutil.rmtree(job_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t_start
    _emit(on_progress, 1.0, f"Done in {format_duration(elapsed)} → {output_mp4.name}")
    return JobResult(
        output_mp4=output_mp4,
        title=title,
        duration_seconds=media_info.duration_seconds,
        device=runtime.device,
        elapsed_seconds=elapsed,
        resumed_blocks=resumed_blocks,
        total_blocks=len(blocks),
    )
