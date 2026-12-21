"""CLI entry point (`python -m musicremoval`)."""

from __future__ import annotations

import argparse
import sys

from musicremoval.config import format_environment_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="musicremoval",
        description="Remove background music and singing from videos while keeping speech and sound effects.",
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Print detected GPU, ffmpeg, and Google Drive storage paths, then exit.",
    )
    parser.add_argument(
        "source",
        nargs="?",
        help="YouTube URL or path to an input video file (implemented in Phase 1 / Task 4).",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Destination MP4 file path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check_env or args.source is None:
        print(format_environment_report())
        if args.source is None and not args.check_env:
            print("\n(Task 0 skeleton active — run `notebooks/spike_compare_models.ipynb` on Colab next for Task 1.)")
        return 0

    print(
        "Pipeline execution will be enabled in Phase 1 after selecting the DnR model in Task 1.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
