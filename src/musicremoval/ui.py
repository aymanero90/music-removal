"""Minimal one-page Gradio web UI for MusicRemoval."""

from __future__ import annotations

from pathlib import Path

from musicremoval.config import resolve_paths
from musicremoval.media import format_duration
from musicremoval.pipeline import JobConfig, process_video


def _run_job(
    youtube_url: str,
    uploaded_video: str | None,
    mode: str,
    max_height: int,
    cookies_file: str | None,
    progress=None,
):
    """Gradio callback wrapping `process_video` with friendly status messages."""
    import gradio as gr  # type: ignore

    url = (youtube_url or "").strip()
    source = url or (uploaded_video or "")
    if not source:
        raise gr.Error("Paste a YouTube URL or upload a video file first.")

    def on_progress(frac: float, message: str) -> None:
        if progress is not None:
            progress(frac, desc=message)

    try:
        result = process_video(
            JobConfig(
                source=source,
                mode=mode,  # type: ignore[arg-type]
                max_height=int(max_height),
                cookies_path=Path(cookies_file) if cookies_file else None,
            ),
            on_progress=on_progress,
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    mp4_str = str(result.output_mp4)
    paths = resolve_paths()
    saved_note = f"Also saved to Google Drive: {mp4_str}" if paths.on_drive else f"Saved to: {mp4_str}"
    summary = (
        f"Done in {format_duration(result.elapsed_seconds)} • "
        f"Video duration: {format_duration(result.duration_seconds)} • "
        f"{saved_note}"
    )
    return summary, mp4_str, mp4_str


def build_app():
    """Construct the single-page Gradio Blocks app."""
    import gradio as gr  # type: ignore

    with gr.Blocks(title="Music Remover") as demo:
        gr.Markdown(
            "# 🎬 Music Remover\n"
            "Removes background music and singing while keeping **speech** and **sound effects** "
            "(BandIt v2, 48 kHz). Outputs the original video quality as MP4."
        )

        youtube_url = gr.Textbox(
            label="YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            lines=1,
        )
        uploaded_video = gr.File(
            label="Or upload a video file (fallback if YouTube blocks a link)",
            file_types=["video"],
            type="filepath",
        )

        run_btn = gr.Button("Remove music", variant="primary", size="lg")

        status = gr.Textbox(label="Status", interactive=False)
        preview = gr.Video(label="Preview (no music)", interactive=False)
        download = gr.File(label="Download MP4", interactive=False)

        with gr.Accordion("Advanced", open=False):
            mode = gr.Radio(
                choices=[
                    ("Additive: speech + effects (cleanest, default)", "additive"),
                    ("Subtractive: mix − music (keeps more ambience)", "subtractive"),
                ],
                value="additive",
                label="Remix mode",
            )
            max_height = gr.Dropdown(
                choices=[1080, 720, 480],
                value=1080,
                label="Max YouTube resolution",
            )
            cookies_file = gr.File(
                label="Optional cookies.txt (Netscape format, for age-restricted or bot-checked videos)",
                file_types=[".txt"],
                type="filepath",
            )

        run_btn.click(
            fn=_run_job,
            inputs=[youtube_url, uploaded_video, mode, max_height, cookies_file],
            outputs=[status, preview, download],
        )

    return demo


def launch(share: bool = True, server_name: str = "0.0.0.0", server_port: int | None = None) -> None:
    """Launch the Gradio app (enabled queue so progress bar updates live)."""
    demo = build_app()
    demo.queue()
    demo.launch(
        share=share,
        server_name=server_name,
        server_port=server_port,
        show_error=True,
    )
