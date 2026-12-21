# 🎬 MusicRemoval

Remove **background music and singing** from YouTube or uploaded videos (10 minutes to 1+ hour, up to 1080p) while preserving **speech** and **sound effects / motion sounds** (footsteps, knocking, doors, ambience).

Designed to run on **Google Colab** (`L4` or `A100` GPU) with persistent model caching and MP4 output on **Google Drive**.

## Open in Google Colab

After pushing this repository to GitHub (`https://github.com/<YOUR_GITHUB_USERNAME>/MusicRemoval`), you can open either notebook directly in Colab:

- **Main App Launcher:** `https://colab.research.google.com/github/<YOUR_GITHUB_USERNAME>/MusicRemoval/blob/main/notebooks/MusicRemoval.ipynb`
- **Task 1 Model Spike & YouTube Check:** `https://colab.research.google.com/github/<YOUR_GITHUB_USERNAME>/MusicRemoval/blob/main/notebooks/spike_compare_models.ipynb`

## How It Works

Unlike standard song vocal-removers (which discard sound effects along with instruments), **MusicRemoval** uses **Cinematic Audio Source Separation (Divide & Remaster / DnR 3-stem)** to split audio into:

1. **Speech / Dialogue** — kept
2. **Sound Effects / Foley** — kept
3. **Music (including singing/songs)** — removed

The remixed `speech + effects` track is muxed back onto the original video stream (`ffmpeg -c:v copy`) so video quality is untouched and audio stays in sync even on 1-hour videos.

## Repository Layout

- [PLAN.md](PLAN.md) — Architecture analysis and specification
- [tasks/todo.md](tasks/todo.md) — Step-by-step task tracker
- `notebooks/MusicRemoval.ipynb` — 3-cell Colab launcher
- `notebooks/spike_compare_models.ipynb` — Phase 0 model comparison & YouTube download test
- `src/musicremoval/` — Core Python package
- `tests/` — Pytest test suite
