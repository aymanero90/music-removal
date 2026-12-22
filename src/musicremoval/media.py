"""ffprobe/ffmpeg helpers for probing, extracting 48 kHz float WAV, and lossless-video muxing."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess


class MediaError(RuntimeError):
    """Raised when ffmpeg or ffprobe fails or a required stream is missing."""


@dataclass(frozen=True)
class MediaInfo:
    """Basic container and stream metadata returned by ffprobe."""

    path: Path
    duration_seconds: float
    has_video: bool
    has_audio: bool
    video_codec: str | None
    audio_codec: str | None
    sample_rate: int | None
    channels: int | None


def _require_binary(name: str) -> str:
    binary = shutil.which(name)
    if not binary:
        raise MediaError(f"`{name}` is not installed or not on PATH.")
    return binary


def format_duration(seconds: float) -> str:
    """Format seconds as HH:MM:SS (or MM:SS for < 1 hour)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def probe_media(path: Path | str) -> MediaInfo:
    """Inspect a media file using ffprobe and return stream metadata."""
    media_path = Path(path)
    if not media_path.exists():
        raise MediaError(f"Media file not found: {media_path}")

    ffprobe = _require_binary("ffprobe")
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise MediaError(f"ffprobe failed for {media_path}: {res.stderr.strip()}")

    data = json.loads(res.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = 0.0
    if fmt.get("duration") is not None:
        duration = float(fmt["duration"])
    elif video_stream and video_stream.get("duration") is not None:
        duration = float(video_stream["duration"])
    elif audio_stream and audio_stream.get("duration") is not None:
        duration = float(audio_stream["duration"])

    sample_rate = None
    channels = None
    if audio_stream:
        sr_raw = audio_stream.get("sample_rate")
        if sr_raw is not None:
            sample_rate = int(sr_raw)
        ch_raw = audio_stream.get("channels")
        if ch_raw is not None:
            channels = int(ch_raw)

    return MediaInfo(
        path=media_path,
        duration_seconds=duration,
        has_video=video_stream is not None,
        has_audio=audio_stream is not None,
        video_codec=video_stream.get("codec_name") if video_stream else None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        sample_rate=sample_rate,
        channels=channels,
    )


def extract_audio_wav(
    video_path: Path | str,
    wav_path: Path | str,
    sample_rate: int = 48000,
    channels: int = 2,
) -> Path:
    """Extract the audio track as float32 WAV (`pcm_f32le`) at BandIt v2's native rate."""
    ffmpeg = _require_binary("ffmpeg")
    src = Path(video_path)
    dst = Path(wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    info = probe_media(src)
    if not info.has_audio:
        raise MediaError(f"Input file has no audio stream: {src}")

    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_f32le",
            str(dst),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise MediaError(f"ffmpeg audio extraction failed: {res.stderr.strip()[-1500:]}")
    return dst


def mux_video_with_audio(
    video_path: Path | str,
    audio_path: Path | str,
    output_path: Path | str,
    audio_bitrate: str = "192k",
    require_video: bool = True,
) -> Path:
    """Combine the original video stream (stream-copied, no re-encode) with new audio as MP4."""
    ffmpeg = _require_binary("ffmpeg")
    vid = Path(video_path)
    aud = Path(audio_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    src_info = probe_media(vid)
    if require_video and not src_info.has_video:
        raise MediaError(f"Input file has no video stream: {vid}")

    map_video = "0:v:0" if src_info.has_video else "0:v?"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(vid),
        "-i",
        str(aud),
        "-map",
        map_video,
        "-map",
        "1:a:0",
    ]
    if src_info.has_video:
        cmd += ["-c:v", "copy"]
    cmd += [
        "-c:a",
        "aac",
        "-b:a",
        audio_bitrate,
        "-movflags",
        "+faststart",
        str(out),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise MediaError(f"ffmpeg mux failed: {res.stderr.strip()[-1500:]}")

    out_info = probe_media(out)
    if require_video and not out_info.has_video:
        raise MediaError(f"Muxed output is missing its video stream: {out}")
    return out
