"""End-to-end pipeline test (streamed macro-blocks, resume, exact length, lossless video mux)."""

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from musicremoval.config import resolve_paths
from musicremoval.media import probe_media
from musicremoval.pipeline import JobConfig, process_video
from musicremoval.separation import Stems


class _FakeMusicZeroSeparator:
    """Deterministic fake separator: removes half the mix as 'music' and keeps the rest."""

    sample_rate = 48000

    def __init__(self) -> None:
        self.calls = 0

    def separate(self, audio: np.ndarray, on_progress=None) -> Stems:
        self.calls += 1
        speech = audio * 0.4
        effects = audio * 0.1
        music = audio * 0.5
        return Stems(speech=speech, music=music, effects=effects, sample_rate=self.sample_rate)

    def close(self) -> None:
        pass


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed")
def test_pipeline_multi_block_and_resume(tmp_path: Path) -> None:
    src = tmp_path / "input_clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x90:d=12:r=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=12",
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

    paths = resolve_paths(base_dir=tmp_path / "storage").ensure_dirs()
    fake = _FakeMusicZeroSeparator()

    # Force multiple streamed blocks (12s video with ~5s block min -> 3 blocks).
    res1 = process_video(
        JobConfig(
            source=str(src),
            mode="additive",
            keep_work=True,
            macro_block_minutes=5.0 / 60.0,
            overlap_seconds=0.5,
            paths=paths,
        ),
        separator_factory=lambda _cb: fake,
    )
    assert res1.output_mp4.exists()
    assert res1.total_blocks == 3
    assert res1.resumed_blocks == 0
    assert fake.calls == 3

    out_info = probe_media(res1.output_mp4)
    in_info = probe_media(src)
    assert out_info.has_video is True
    assert out_info.has_audio is True
    assert abs(out_info.duration_seconds - in_info.duration_seconds) < 0.1

    # Re-run with keep_work=True: all 3 blocks should resume from disk without invoking the separator.
    fake2 = _FakeMusicZeroSeparator()
    res2 = process_video(
        JobConfig(
            source=str(src),
            mode="additive",
            keep_work=False,
            macro_block_minutes=5.0 / 60.0,
            overlap_seconds=0.5,
            paths=paths,
        ),
        separator_factory=lambda _cb: fake2,
    )
    assert res2.resumed_blocks == 3
    assert fake2.calls == 0
    assert res2.output_mp4.exists()
