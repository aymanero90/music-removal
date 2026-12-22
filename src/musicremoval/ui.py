"""Minimal one-page Gradio web UI for MusicRemoval."""

from __future__ import annotations

from pathlib import Path

from musicremoval.config import resolve_paths
from musicremoval.media import format_duration
from musicremoval.pipeline import JobConfig, process_video
from musicremoval.separation.registry import get_model_spec


def _make_job_runner(model_id: str):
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
                    model=model_id,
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

    return _run_job


def build_app(model: str = "bandit_v2"):
    """Construct the single-page Gradio Blocks app for the chosen separation model."""
    import gradio as gr  # type: ignore

    spec = get_model_spec(model)
    with gr.Blocks(title=f"Music Remover — {spec.label}") as demo:
        gr.Markdown(
            f"# 🎬 Music Remover — {spec.label}\n"
            "Removes background music and singing while keeping **speech** and **sound effects**. "
            "Outputs the original video quality as MP4."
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
            fn=_make_job_runner(spec.id),
            inputs=[youtube_url, uploaded_video, mode, max_height, cookies_file],
            outputs=[status, preview, download],
        )

    return demo


def _normalize_domain(raw: str) -> str:
    clean = raw.strip()
    for prefix in ("https://", "http://"):
        if clean.lower().startswith(prefix):
            clean = clean[len(prefix) :]
    return clean.strip("/ ")


def _open_ngrok_tunnel(port: int, authtoken: str, domain: str | None) -> str:
    """Open an ngrok HTTPS tunnel to `127.0.0.1:<port>` without logging the token."""
    try:
        from pyngrok import ngrok  # type: ignore
    except ImportError as exc:
        raise RuntimeError("`pyngrok` is not installed. Run `pip install pyngrok`.") from exc

    ngrok.kill()
    ngrok.set_auth_token(authtoken.strip())
    if domain:
        clean_domain = _normalize_domain(domain)
        tunnel = ngrok.connect(addr=str(port), url=f"https://{clean_domain}")
    else:
        tunnel = ngrok.connect(addr=str(port))
    return str(tunnel.public_url)


def launch(
    share: bool = True,
    model: str = "bandit_v2",
    server_name: str = "0.0.0.0",
    server_port: int | None = None,
    ngrok_domain: str | None = None,
    ngrok_authtoken: str | None = None,
    auth: tuple[str, str] | None = None,
) -> None:
    """Launch the Gradio app (queue enabled so progress bar updates live).

    If `ngrok_authtoken` is provided, opens an ngrok tunnel (optionally bound to
    your reserved static `ngrok_domain`) and disables Gradio's random share link.
    """
    demo = build_app(model=model)
    demo.queue()

    if ngrok_authtoken:
        port = server_port or 7860
        public_url = _open_ngrok_tunnel(port=port, authtoken=ngrok_authtoken, domain=ngrok_domain)
        print(f"\n🔗 Open Music Remover UI: {public_url}\n")
        demo.launch(
            share=False,
            server_name="127.0.0.1",
            server_port=port,
            auth=auth,
            show_error=True,
        )
        return

    demo.launch(
        share=share,
        server_name=server_name,
        server_port=server_port,
        auth=auth,
        show_error=True,
    )
