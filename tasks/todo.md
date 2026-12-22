# MusicRemoval — Task Checklist

Canonical plan: [PLAN.md](../PLAN.md)

## Phase 0: Setup & Spike

- [x] **Task 0: Repo + Colab skeleton** (XS)
  - Acceptance:
    - [x] `pyproject.toml`, `.gitignore`, `README.md`, and `src/musicremoval/` package skeleton created
    - [x] `config.py` detects Colab / Google Drive paths and GPU tier (A100 / L4 / T4 / CPU) without overwriting Colab's preinstalled `torch`
    - [x] `notebooks/MusicRemoval.ipynb` and `notebooks/spike_compare_models.ipynb` ready to open in Colab
    - [x] Basic unit tests in `tests/test_config.py`
  - Verify:
    - [x] Push to public GitHub repo (`aymanero90/music-removal`) and run Cell 1 & Cell 2 of `notebooks/spike_compare_models.ipynb` in Colab

- [x] **Task 1: Model spike — pick the DnR separation model** (M)
  - Acceptance:
    - [x] Compare DnR 3-stem candidates (`BandIt Plus DnR`, `BandIt v2 Multilang DnR v3`, `CDX23 Cinematic Demucs4HT`) in `notebooks/spike_compare_models.ipynb` on Colab
    - [x] Record listening quality (`bandit_v2` cleanly isolated music & singing while preserving speech and SFX), checkpoint URL, and license in `PLAN.md`
  - Verify:
    - [x] Chosen model (`bandit_v2`) approved by user at Checkpoint A

- [x] **Task 1b: YouTube-from-Colab download check** (XS)
  - Acceptance:
    - [x] Test `yt-dlp` on YouTube link from Colab (`Exit code: 0` verified; noted HLS throttling fix `--concurrent-fragments 8` for 10–60 min videos)
  - Verify:
    - [x] Finding recorded in `PLAN.md`

### Checkpoint A — ✅ PASSED: `bandit_v2` selected, YouTube download verified

---

## Phase 1: Core Pipeline (CLI, 10–60 min video ready)

- [x] **Task 2: Download + media I/O + Drive paths** (S)
  - Acceptance:
    - [x] `download.py` downloads ≤1080p H.264/MP4 via `yt-dlp` (`concurrent_fragment_downloads=8`), caches by video ID on Drive, supports optional `cookies.txt`, verifies video stream with `ffprobe`, and raises clear bot-check errors
    - [x] `media.py` extracts 48 kHz stereo float WAV and muxes processed audio back with `-c:v copy` (no video re-encode)
  - Verify:
    - [ ] Run `pytest tests/test_media.py` on Colab

- [x] **Task 3: Separator wrapper + streamed chunked inference + Drive model cache** (M)
  - Acceptance:
    - [x] `Separator` protocol, `chunking.py` streamed macro-blocks with raised-cosine crossfading, `bandit_v2.py` MSST wrapper (with CPU OOM retry)
    - [x] `models.py` stream-caches weights on Google Drive (`MyDrive/MusicRemoval/models/bandit_v2/`), strips `loss_handler.*` keys, and auto-recovers corrupt downloads
  - Verify:
    - [ ] Run `pytest tests/test_chunking.py` on Colab; second session loads cached weights without re-downloading

- [x] **Task 4: Remix + resumable pipeline + CLI** (M)
  - Acceptance:
    - [x] Additive (`speech + effects`) and subtractive (`mixture - music`) remix + peak safety
    - [x] Resumable per-job block folder on Drive + `python -m musicremoval <url_or_file> -o out.mp4`
  - Verify:
    - [ ] Run `pytest tests/test_remix.py tests/test_pipeline_e2e.py` on Colab; CLI produces synced MP4 on Drive

### Checkpoint B — End-to-end CLI verification on Colab

---

## Phase 2: Simple UI

- [x] **Task 5: One-page Gradio UI + 3-cell launcher notebook** (S)
  - Acceptance:
    - [x] Single page (`ui.py`): YouTube URL input OR video upload, **Remove music** button, live progress bar, MP4 preview + download (MP4 only), collapsed Advanced options
    - [x] `notebooks/MusicRemoval.ipynb` launches UI with `share=True` in 3 cells
  - Verify:
    - [ ] Fresh Colab session → "Run all" → working `gradio.live` link and real 10–60 min video test

---

## Phase 3: Quality & Polish

- [ ] **Task 6: Residual music suppression & synthetic SI-SDR benchmark** (M)
  - Acceptance:
    - [ ] Optional Wiener-style residual music cleanup + `scripts/eval_synthetic.py`
  - Verify:
    - [ ] Synthetic mix SI-SDR ≥ 10 dB or gap documented

- [ ] **Task 7: 1-hour video stress test, disconnect resume & docs** (S)
  - Acceptance:
    - [ ] 60-minute video completes cleanly on L4/A100; Drive cache cleanup helper; `README.md` finalized
  - Verify:
    - [ ] All success criteria S1–S8 verified
