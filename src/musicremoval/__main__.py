"""CLI entry point (`python -m musicremoval`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from musicremoval.config import format_environment_report
from musicremoval.media import format_duration
from musicremoval.pipeline import JobConfig, process_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="musicremoval",
        description=(
            "Remove background music and singing from YouTube or local videos "
            "while keeping speech and sound effects (BandIt v2, DnR v3)."
        ),
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Print detected GPU, ffmpeg, and Google Drive storage paths, then exit.",
    )
    parser.add_argument(
        "source",
        nargs="?",
        help="YouTube URL or path to an input video file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Destination MP4 file path (defaults to Drive MusicRemoval/outputs/).",
    )
    parser.add_argument(
        "--model",
        choices=("bandit_v2", "bandit_plus", "cdx23_demucs"),
        default="bandit_v2",
        help="Separation model to use (default: bandit_v2).",
    )
    parser.add_argument(
        "--mode",
        choices=("additive", "subtractive"),
        default="additive",
        help="additive = speech + effects (cleanest, default); subtractive = mix - music.",
    )
    parser.add_argument(
        "--cookies",
        type=Path,
        default=None,
        help="Optional Netscape cookies.txt for age-restricted or bot-checked YouTube videos.",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=1080,
        help="Maximum YouTube video height to download (default: 1080).",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep intermediate WAV blocks in the work folder after completion.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check_env or args.source is None:
        print(format_environment_report())
        if args.source is None and not args.check_env:
            print("\nUsage: python -m musicremoval <youtube_url_or_video_path> [-o output.mp4]")
        return 0

    try:
        result = process_video(
            JobConfig(
                source=args.source,
                output_path=args.output,
                model=args.model,
                mode=args.mode,
                max_height=args.max_height,
                cookies_path=args.cookies,
                keep_work=args.keep_work,
            ),
            on_progress=lambda frac, msg: print(f"[{frac * 100:5.1f}%] {msg}"),
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"\nSaved MP4: {result.output_mp4}\n"
        f"Duration : {format_duration(result.duration_seconds)} | "
        f"Blocks: {result.total_blocks} (resumed {result.resumed_blocks}) | "
        f"Elapsed: {format_duration(result.elapsed_seconds)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
