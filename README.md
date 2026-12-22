# 🎬 MusicRemoval

Remove **background music and singing** from YouTube or uploaded videos (**10 minutes to 1+ hour, up to 1080p**) while preserving **speech** and **sound effects / motion sounds** (footsteps, knocking, doors, ambience).

Powered by **BandIt v2 (Multilingual DnR v3, 48 kHz)** running on **Google Colab** (`L4` or `A100` GPU), with persistent model caching and MP4 outputs saved to **Google Drive**.

## Open in Google Colab

Each model has its own ready-to-run 3-cell Colab notebook (all share the same Google Drive cache & resumable pipeline):

| Model | Sample Rate | Notes | Colab Link |
|-------|-------------|-------|------------|
| **BandIt v2** *(recommended)* | 48 kHz | Cleanest music/singing removal & SFX retention (DnR v3) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aymanero90/music-removal/blob/main/notebooks/MusicRemoval.ipynb) |
| **BandIt Plus** | 44.1 kHz | Cinematic BandIt Plus SDR 11.47 (DnR v2) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aymanero90/music-removal/blob/main/notebooks/MusicRemoval_BandItPlus.ipynb) |
| **CDX'23 Demucs4HT** | 44.1 kHz | Fastest 3-stem Hybrid Demucs ensemble | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aymanero90/music-removal/blob/main/notebooks/MusicRemoval_CDX23.ipynb) |
| *Model Comparison Spike* | — | Phase 0 side-by-side comparison notebook | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aymanero90/music-removal/blob/main/notebooks/spike_compare_models.ipynb) |

### Quick Start
1. Open the **Main App** link above in Google Colab.
2. Select **`Runtime → Change runtime type → L4 GPU`** (or `A100 GPU` for 45–60 min videos).
3. Click **`Runtime → Run all`**.
4. Open the printed **`https://xxxx.gradio.live`** link, paste a YouTube URL (or upload a video), and click **Remove music**.
5. Preview and download your MP4 (it is also automatically saved to `MyDrive/MusicRemoval/outputs/`).

### Optional: Fixed URL with ngrok (Free Static Domain)
1. Create a free account at https://dashboard.ngrok.com/signup and copy your authtoken from **Your Authtoken**.
2. Go to **Cloud Edge → Domains** and claim your free static domain (e.g. `something-like-this.ngrok-free.app`).
3. In Google Colab, click the **🔑 Secrets** icon in the left sidebar, add a secret named **`NGROK_AUTHTOKEN`**, paste your token, and turn **Notebook access** ON.
4. In Cell 3 of any notebook, check **`USE_NGROK`**, paste your static domain into **`NGROK_DOMAIN`**, and run Cell 3.

## How It Works

Unlike song vocal-removers (which discard sound effects along with music), **MusicRemoval** uses **Cinematic Audio Source Separation (BandIt v2, DnR v3)** to split 48 kHz stereo audio into:

1. **Speech / Dialogue** — kept
2. **Sound Effects / Foley** — kept
3. **Music (including singing & songs)** — removed

Long videos (10–60+ min) are processed in **streamed disk-backed macro-blocks** with raised-cosine crossfading, so RAM stays low and interrupted Colab runs **resume from the last completed block**. The original video stream is copied untouched (`ffmpeg -c:v copy`) for zero quality loss and tight audio/video sync.

## CLI Usage (in a Colab cell or local machine)

```bash
python -m musicremoval "https://www.youtube.com/watch?v=..."
python -m musicremoval "/path/to/video.mp4" --model bandit_plus -o out.mp4
python -m musicremoval "/path/to/video.mp4" --model cdx23_demucs --mode additive
python -m musicremoval --check-env
```

## Tests

```bash
pytest
```

## Repository Layout

- [PLAN.md](PLAN.md) — Analysis, model selection decision, and specification
- [tasks/todo.md](tasks/todo.md) — Task checklist
- `notebooks/MusicRemoval.ipynb` — 3-cell Colab launcher (**BandIt v2**, recommended)
- `notebooks/MusicRemoval_BandItPlus.ipynb` — 3-cell Colab launcher (**BandIt Plus**)
- `notebooks/MusicRemoval_CDX23.ipynb` — 3-cell Colab launcher (**CDX'23 Demucs4HT**)
- `notebooks/spike_compare_models.ipynb` — Phase 0 model comparison spike (`bandit_v2` selected)
- `src/musicremoval/` — Core package (`download.py`, `media.py`, `models.py`, `separation/`, `remix.py`, `pipeline.py`, `ui.py`, `__main__.py`)
- `tests/` — Unit and end-to-end tests
