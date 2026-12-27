"""Tests for download URL parsing/sanitization and ffmpeg media round-trip."""

from pathlib import Path
import shutil
import subprocess

import pytest

from musicremoval.download import (
    _friendly_ytdlp_error,
    extract_video_id,
    is_youtube_url,
    sanitize_filename,
)
from musicremoval.media import extract_audio_wav, format_duration, mux_video_with_audio, probe_media


def test_youtube_url_helpers() -> None:
    assert is_youtube_url("https://www.youtube.com/watch?v=FUc3eVoHrWg")
    assert is_youtube_url("https://youtu.be/FUc3eVoHrWg")
    assert not is_youtube_url("https://example.com/video.mp4")
    assert not is_youtube_url("")

    assert extract_video_id("https://www.youtube.com/watch?v=FUc3eVoHrWg") == "FUc3eVoHrWg"
    assert extract_video_id("https://youtu.be/FUc3eVoHrWg?t=30") == "FUc3eVoHrWg"
    assert extract_video_id("https://www.youtube.com/shorts/abc123XYZ00") == "abc123XYZ00"
    assert extract_video_id("https://example.com/foo") is None


def test_sanitize_filename() -> None:
    assert sanitize_filename('My Video: "Walk / Talk"?') == "My Video_ _Walk _ Talk"
    assert sanitize_filename("   ") == "video"
    assert len(sanitize_filename("a" * 200, max_length=40)) == 40


def test_friendly_ytdlp_error_messages() -> None:
    assert "bot check" in _friendly_ytdlp_error("Sign in to confirm you're not a bot").lower()
    assert "deno" in _friendly_ytdlp_error("ERROR: Requested format is not available.").lower()


def test_format_duration() -> None:
    assert format_duration(65) == "1:05"
    assert format_duration(3661) == "1:01:01"


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed")
def test_media_extract_and_mux_round_trip(tmp_path: Path) -> None:
    src = tmp_path / "fixture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:d=2:r=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(src),
        ],
        check=True,
        capture_output=True,
    )

    info = probe_media(src)
    assert info.has_video is True
    assert info.has_audio is True
    assert abs(info.duration_seconds - 2.0) < 0.15

    wav = extract_audio_wav(src, tmp_path / "extracted.wav", sample_rate=48000, channels=2)
    wav_info = probe_media(wav)
    assert wav_info.sample_rate == 48000
    assert wav_info.channels == 2

    out = mux_video_with_audio(src, wav, tmp_path / "remuxed.mp4")
    out_info = probe_media(out)
    assert out_info.has_video is True
    assert out_info.has_audio is True
    assert abs(out_info.duration_seconds - info.duration_seconds) < 0.08
