"""YouTube video downloader using yt-dlp with Google Drive caching and video-stream verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import re
import shutil
from typing import Callable
from urllib.parse import parse_qs, urlparse

from musicremoval.media import MediaError, probe_media


class DownloadError(RuntimeError):
    """Raised when downloading from YouTube fails with a user-friendly explanation."""


@dataclass(frozen=True)
class DownloadedVideo:
    """Result returned by `download_youtube_video`."""

    video_id: str
    title: str
    path: Path
    from_cache: bool


_YT_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

# Prefer H.264/avc1 MP4 so `-c:v copy` muxing is universally playable in browsers and Colab,
# while falling back broadly so cookies.txt / SABR responses don't fail format matching.
DEFAULT_FORMAT_SELECTOR = (
    "bestvideo[vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]/"
    "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/"
    "best[ext=mp4][height<=1080]/"
    "bv*[height<=1080]+ba/"
    "bv*+ba/"
    "b"
)


def _detect_js_runtimes() -> dict[str, dict[str, str]]:
    """Detect available JS runtimes for yt-dlp's YouTube challenge solver."""
    runtimes: dict[str, dict[str, str]] = {}
    deno_path = shutil.which("deno")
    if not deno_path:
        colab_deno = Path("/root/.deno/bin/deno")
        if colab_deno.exists():
            deno_path = str(colab_deno)
    if deno_path:
        runtimes["deno"] = {"path": deno_path}

    node_path = shutil.which("node")
    if node_path:
        runtimes["node"] = {"path": node_path}
    return runtimes


def is_youtube_url(text: str) -> bool:
    """Return True if text looks like a YouTube URL."""
    raw = (text or "").strip()
    if not raw:
        return False
    try:
        parsed = urlparse(raw)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and parsed.hostname in _YT_HOSTS


def extract_video_id(url: str) -> str | None:
    """Extract the 11-character YouTube video ID from common URL forms."""
    raw = (url or "").strip()
    if not raw:
        return None
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host not in _YT_HOSTS:
        return None
    if host.endswith("youtu.be"):
        candidate = parsed.path.lstrip("/").split("/")[0]
        return candidate or None
    if parsed.path == "/watch":
        qs = parse_qs(parsed.query)
        return (qs.get("v") or [None])[0]
    match = re.match(r"^/(?:shorts|embed|live)/([^/?#]+)", parsed.path)
    return match.group(1) if match else None


def sanitize_filename(name: str, max_length: int = 80) -> str:
    """Convert an arbitrary video title into a safe MP4 filename stem."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" ._")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = "video"
    return cleaned[:max_length].rstrip(" ._")


def _friendly_ytdlp_error(raw_msg: str) -> str:
    low = raw_msg.lower()
    if "not a bot" in low or "sign in to confirm" in low:
        return (
            "YouTube blocked this cloud download with a bot check. "
            "Please upload the video file directly, or provide a cookies.txt file under Advanced."
        )
    if "private video" in low or "video unavailable" in low:
        return "This YouTube video is private or unavailable."
    if "age" in low and "sign in" in low:
        return "This YouTube video is age-restricted. Please upload the video file or provide cookies.txt under Advanced."
    if "requested format is not available" in low:
        return (
            "YouTube did not return any downloadable video/audio formats for this request "
            "(common on Colab cloud IPs, even with cookies.txt, or if yt-dlp lacks a JS runtime like Deno/Node). "
            "Restart Cell 1 to update yt-dlp + Deno, export fresh Netscape cookies from an active YouTube tab, "
            "or upload the video file directly."
        )
    return f"YouTube download failed: {raw_msg}"


def _find_cached_mp4(cache_dir: Path, video_id: str) -> Path | None:
    candidate = cache_dir / f"{video_id}.mp4"
    if not candidate.exists() or candidate.stat().st_size < 1024:
        return None
    try:
        info = probe_media(candidate)
    except MediaError:
        return None
    if info.has_video and info.has_audio:
        return candidate
    return None


def download_youtube_video(
    url: str,
    cache_dir: Path | str,
    max_height: int = 1080,
    cookies_path: Path | str | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    force: bool = False,
) -> DownloadedVideo:
    """Download a YouTube video (up to `max_height`) into `cache_dir` as MP4 with video + audio."""
    clean_url = (url or "").strip()
    if not is_youtube_url(clean_url):
        raise DownloadError("Please paste a valid YouTube URL (e.g. https://www.youtube.com/watch?v=...).")

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    video_id = extract_video_id(clean_url)

    if video_id and not force:
        cached = _find_cached_mp4(cache_path, video_id)
        if cached is not None:
            meta_title_file = cache_path / f"{video_id}.title.txt"
            title = meta_title_file.read_text(encoding="utf-8").strip() if meta_title_file.exists() else video_id
            if on_progress:
                on_progress(1.0, f"Using cached download: {title}")
            return DownloadedVideo(video_id=video_id, title=title, path=cached, from_cache=True)

    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:
        raise DownloadError("`yt-dlp` is not installed. Run `pip install yt-dlp`.") from exc

    fmt = DEFAULT_FORMAT_SELECTOR.replace("1080", str(int(max_height)))

    def progress_hook(data: dict) -> None:
        if not on_progress:
            return
        if data.get("status") == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
            done = data.get("downloaded_bytes") or 0
            if total > 0:
                frac = min(0.99, max(0.0, done / total))
                speed = data.get("speed")
                speed_txt = f" ({speed / (1024**2):.1f} MB/s)" if speed else ""
                on_progress(frac, f"Downloading from YouTube… {frac * 100:.0f}%{speed_txt}")
        elif data.get("status") == "finished":
            on_progress(0.99, "Merging video & audio streams…")

    js_runtimes = _detect_js_runtimes()
    if "deno" in js_runtimes:
        deno_bin = str(Path(js_runtimes["deno"]["path"]).parent)
        if deno_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{deno_bin}{os.pathsep}{os.environ.get('PATH', '')}"

    ydl_opts: dict = {
        "format": fmt,
        "merge_output_format": "mp4",
        "outtmpl": str(cache_path / "%(id)s.%(ext)s"),
        "concurrent_fragment_downloads": 8,
        "retries": 5,
        "fragment_retries": 5,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "overwrites": True,
        "progress_hooks": [progress_hook],
    }
    if js_runtimes:
        ydl_opts["js_runtimes"] = js_runtimes
    if cookies_path:
        cookie_file = Path(cookies_path)
        if cookie_file.exists():
            ydl_opts["cookiefile"] = str(cookie_file)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(clean_url, download=True)
    except Exception as exc:
        if "requested format is not available" in str(exc).lower():
            # Fallback once to the broadest selector in case only non-mp4/non-1080p streams were returned.
            fallback_opts = {**ydl_opts, "format": "bv*+ba/b"}
            try:
                with yt_dlp.YoutubeDL(fallback_opts) as ydl:
                    info = ydl.extract_info(clean_url, download=True)
            except Exception as retry_exc:
                raise DownloadError(_friendly_ytdlp_error(str(retry_exc))) from retry_exc
        else:
            raise DownloadError(_friendly_ytdlp_error(str(exc))) from exc

    resolved_id = str(info.get("id") or video_id or "video")
    title = str(info.get("title") or resolved_id)
    out_file = cache_path / f"{resolved_id}.mp4"

    if not out_file.exists():
        # Fall back to whatever extension yt-dlp produced (if mp4 merge wasn't chosen).
        matches = [p for p in cache_path.glob(f"{resolved_id}.*") if p.suffix.lower() in {".mp4", ".mkv", ".webm"}]
        if not matches:
            raise DownloadError("Download finished but no video file was found.")
        out_file = matches[0]

    media_info = probe_media(out_file)
    if not media_info.has_video:
        out_file.unlink(missing_ok=True)
        raise DownloadError("Downloaded file is missing a video stream. Try uploading the video file directly.")
    if not media_info.has_audio:
        out_file.unlink(missing_ok=True)
        raise DownloadError("Downloaded file is missing an audio stream.")

    (cache_path / f"{resolved_id}.title.txt").write_text(title, encoding="utf-8")
    if on_progress:
        on_progress(1.0, f"Downloaded: {title}")
    return DownloadedVideo(video_id=resolved_id, title=title, path=out_file, from_cache=False)
