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

- [ ] **Task 1: Model spike — pick the DnR separation model** (M)
  - Acceptance:
    - [ ] Compare 3 DnR 3-stem candidates (`BandIt Plus DnR`, `BandIt v2 Multilang DnR v3`, `CDX23 Cinematic Demucs4HT`) + 2-model ensemble in `notebooks/spike_compare_models.ipynb` on A100/L4
    - [ ] Record listening quality (music/singing gone, speech clear, footsteps/knocks preserved), runtime, VRAM peak, and checkpoint URL in `PLAN.md`
  - Verify:
    - [ ] Chosen model documented and approved at Checkpoint A

- [x] **Task 1b: YouTube-from-Colab download check** (XS)
  - Acceptance:
    - [x] Test `yt-dlp` on YouTube link from Colab (`Exit code: 0` verified; noted HLS throttling fix `--concurrent-fragments 8` for 10–60 min videos)
  - Verify:
    - [x] Finding recorded in `PLAN.md`

### Checkpoint A — Review model choice & YouTube download behavior before Phase 1

---

## Phase 1: Core Pipeline (CLI, 10–60 min video ready)

- [ ] **Task 2: Download + media I/O + Drive paths** (S)
  - Acceptance:
    - [ ] `download.py` downloads ≤1080p video+audio via `yt-dlp`, caches by video ID on Drive, supports optional `cookies.txt`, and raises clear bot-check errors
    - [ ] `media.py` extracts 44.1 kHz stereo WAV and muxes processed audio back with `-c:v copy` (no video re-encode)
  - Verify:
    - [ ] `pytest tests/test_media.py` passes; extract → mux round-trip keeps exact duration (< 40 ms drift)

- [ ] **Task 3: Separator wrapper + streamed chunked inference + Drive model cache** (M)
  - Acceptance:
    - [ ] `Separator` protocol, overlap-add chunking, and streamed macro-blocks so 60-minute videos stay under ~2 GB RAM
    - [ ] `models.py` caches weights on Google Drive (`MyDrive/MusicRemoval/models/`)
  - Verify:
    - [ ] `pytest tests/test_chunking.py` passes (no boundary clicks/seams); second Colab session loads cached weights without re-downloading

- [ ] **Task 4: Remix + resumable pipeline + CLI** (M)
  - Acceptance:
    - [ ] Additive (`speech + effects`) and subtractive (`mixture - music`) remix + loudness safety
    - [ ] Resumable per-job folder on Drive + `python -m musicremoval <url_or_file> -o out.mp4`
  - Verify:
    - [ ] `pytest tests/test_remix.py tests/test_pipeline_e2e.py` pass; CLI produces synced MP4 on Colab

### Checkpoint B — End-to-end CLI verified on reference clips (10–60 min)

---

## Phase 2: Simple UI

- [ ] **Task 5: One-page Gradio UI + 3-cell launcher notebook** (S)
  - Acceptance:
    - [ ] Single page: YouTube URL input OR video upload, **Remove music** button, progress bar, MP4 preview + download (MP4 only)
    - [ ] `notebooks/MusicRemoval.ipynb` launches UI with `share=True` in 3 cells
  - Verify:
    - [ ] Fresh Colab session → "Run all" → working Gradio link in ≤ 3 min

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
