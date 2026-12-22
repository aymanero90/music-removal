# MusicRemoval — Analysis & Implementation Plan (Google Colab edition)

> Status: **APPROVED v2.3 — Checkpoint A passed (`bandit_v2` selected). Implementing Phase 1 & Phase 2.**
> Date: 2026-12-22
> Model decision: **`bandit_v2` (BandIt v2 Multilingual, DnR v3, 48 kHz)** chosen after Task 1 listening test.

---

## 1. Objective

Paste a YouTube URL (or upload a video) → get back the **same video** with **all music removed** (background score, songs, jingles, stings), while **keeping**:

- **Voice**: speech, narration, dialogue, shouting, laughing
- **Motion / Foley / ambient sounds**: footsteps, knocking, doors, cars, wind, crowd, impacts, etc.

### User story
> As a user, I open the Colab notebook, press **Run all**, open the link it prints, paste a YouTube link (or upload a file), click **Remove music**, wait for a progress bar, then preview and download an MP4 that has no music but keeps voices and sound effects.

### Success criteria (testable)
| # | Criterion | How we check |
|---|-----------|--------------|
| S1 | Given a valid public YouTube URL **or an uploaded video file**, the app produces an MP4 with the original video stream (no re-encode) and new audio | Automated end-to-end test on a short clip |
| S2 | Music is no longer perceptible in typical vlog / documentary / short-film content | Listening test on a fixed set of 5 reference clips |
| S3 | Speech remains intelligible and Foley (footsteps, knocks) remains audible | Same listening test + objective metric on synthetic mix (S5) |
| S4 | Audio stays in sync with video (drift < 40 ms over a 10-min clip) | Compare durations/timestamps with `ffprobe` |
| S5 | On a synthetic mix (known speech + SFX + music), SI-SDR of the "speech+SFX" output vs. ground truth is ≥ 10 dB | Automated metric script |
| S6 | A 10-minute video is processed in ≤ ~3 min on a Colab **L4** (and still completes on a T4) | Timed run in Colab |
| S7 | From a fresh Colab session, "Run all" → working UI link in ≤ ~3 min (with models cached on Drive) | Timed run |
| S8 | UI is one page: URL field / upload, one button, progress, video preview, download | Manual check |

---

## 2. Runtime: Google Colab

### 2.1 Why Colab
| Local laptop (v1) | Colab (v2) |
|-------------------|------------|
| RTX A1000, **4 GB VRAM**: needs small chunks, slow | T4 **16 GB** / L4 **24 GB** / A100 **40 GB** |
| Python + ffmpeg not installed | Python, PyTorch + CUDA, ffmpeg **preinstalled** |
| Setup on Windows | Zero local setup, runs in the browser |

### 2.2 Plan / cost
- **Google AI Pro** subscription appears to include Colab compute units (verify on https://colab.research.google.com/signup). Fallback: **Colab Pro** (≈ \$9.99 / 100 compute units / month) or pay-as-you-go units. Units expire after 90 days.
- Approximate burn rates: **T4 ≈ 1.1–1.6 CU/h**, L4 ≈ 3–5 CU/h, A100 ≈ 10–15 CU/h.
- ✅ **Confirmed:** the user's account has **L4 and A100** available.
- **Default GPU: L4** (24 GB, bf16, good speed per compute unit). **A100** for the model spike (running several large models back-to-back) and very long videos. **T4** remains a cheap fallback; code must still work on it.
- Paid tiers allow running a web UI (Gradio) from the notebook; the free tier restricts this.

### 2.3 Colab constraints that shape the design
| Constraint | Design response |
|-----------|-----------------|
| VM is **wiped** when the session ends | Models, download cache and outputs stored on **Google Drive** (`/content/drive/MyDrive/MusicRemoval/`) |
| Idle timeout (~30–60 min), max session ~12–24 h | Notebook is fast to restart (S7); jobs are resumable from the per-job folder on Drive |
| UI only lives while the notebook runs | Gradio `share=True` public link printed in the notebook; not an always-on site (acceptable) |
| **YouTube often blocks cloud/datacenter IPs** ("Sign in to confirm you're not a bot") | ✅ **Task 1b verified (2026-12-21):** direct `yt-dlp` download from Colab succeeded (`Exit code: 0`, formats `616+140`). Note: YouTube throttled HLS fragment download to ~9 KiB/s on default client (`--concurrent-fragments 8` and `mp4` progressive/DASH format priority will be enabled in `download.py`). Upload file + optional `cookies.txt` remain as built-in fallbacks |
| GPU type not guaranteed | Code auto-detects GPU/VRAM and picks chunk size; CPU fallback with a warning |
| Preinstalled package versions drift | Pin only what we add; **don't reinstall torch** (use Colab's CUDA build) |

---

## 3. Core analysis: how to remove music but keep voice + sound effects

### 3.1 Why this is harder than "vocal removal"

Most "music removal" tools are built for **songs**: they split a track into
`vocals / drums / bass / other` (e.g. Demucs, Spleeter, UVR vocal models). That is the **wrong problem** here:

| Approach | What it keeps | Problem for us |
|----------|---------------|----------------|
| Vocal isolation (keep "vocals" stem only) | Speech + singing | **Throws away all footsteps, knocks, ambience** |
| Demucs 4-stem, drop bass+other | vocals + drums | Knocks partly land in "drums", but drum beats of the music are kept; Foley in "other" is lost |
| Spectral filtering / EQ / noise gate | n/a | Music and SFX overlap completely in frequency; destroys sound quality |
| Center-channel / phase cancellation | n/a | Only works on certain stereo mixes, very artifact-prone |
| **Cinematic Audio Source Separation (CASS)** | **Speech, Music, Effects as 3 separate stems** | ✅ Exactly our problem |

### 3.2 The right technique: Cinematic Audio Source Separation (DME split)

Film/TV post-production calls this a **DME split: Dialogue / Music / Effects**. Research has produced neural models trained specifically on it, mostly using the **Divide and Remaster (DnR)** dataset (v2, and the multilingual **v3**), and the **Sound Demixing Challenge 2023 (Cinematic track)**.

```
mixture ──► [DnR-trained separation model] ──► speech.wav
                                            ├─► music.wav     (discarded)
                                            └─► effects.wav
output audio = speech + effects   (optionally: mixture − music)
```

#### Candidate models (compared in the spike, Task 1)

| Model | Notes | Pros | Cons |
|-------|-------|------|------|
| **BandIt v2** (Watcharasupat et al., DnR v3) | Purpose-built for cinematic separation, multilingual speech | State-of-the-art on DnR | Research codebase, heavier setup |
| **Mel-Band RoFormer / BS-RoFormer DnR checkpoints** (ZFTurbo *Music-Source-Separation-Training* ecosystem, MVSep "DnR v3") | Same family as top music separators | Excellent quality, chunked inference built in | Large; fine on a 16 GB T4 |
| **MDX23C / SCNet DnR checkpoints** | Alternatives benchmarked on DnR v3 | Lighter / faster | Slightly lower quality |
| *Fallback:* `python-audio-separator` | Easiest pip install | Simple API | Only useful if a DnR model is in its registry |

> [!IMPORTANT]
> **✅ Checkpoint A Decision (2026-12-22):** **`bandit_v2` (BandIt v2 Multilingual, DnR v3, 48 kHz)** was selected as the winning model based on listening comparison on Colab. It cleanly isolated music & singing while keeping speech and sound effects/Foley.
> - **Weights:** Zenodo record `12701995` (`checkpoint-multi.ckpt`, CC BY-SA 4.0) → clean `state_dict` extracted (strips `model.`/`net.` prefixes and training-only `loss_handler.*` keys).
> - **Config:** `ZFTurbo/Music-Source-Separation-Training` `configs/config_dnr_bandit_v2_mus64.yaml` (Apache-2.0 / MIT).
> - **Runner:** wrapped behind the `Separator` interface using MSST's `bandit_v2` model definition + streamed disk-backed overlap-add chunking (48 kHz stereo).
> - Other tested candidate: `cdx23_demucs` succeeded in 4.4s / 60s clip (~2.2 min / 30 min) but was less clean than `bandit_v2`. `bandit_plus` required `asteroid`.

### 3.3 Reconstruction strategy

1. **Additive:** `out = speech + effects` gives the cleanest music removal.
2. **Subtractive:** `out = mixture − music` preserves everything the model was unsure about, but may leave faint music.

Default = **additive**, plus an optional **residual music suppression** pass (Wiener-style soft mask using the music estimate).

### 3.4 Known hard cases (honest limitations)

| Case | Expected behaviour |
|------|--------------------|
| **Singing** | ✅ **Confirmed requirement:** singing is treated as **music** and removed, which matches standard DnR model behaviour natively |
| Diegetic music (radio in scene, street musician) | Removed as music (matches "remove any music") |
| Rhythmic SFX (table drumming, rhythmic clapping) | May be partially classified as music |
| Music much louder than speech | Speech recovered with some artifacts |
| Music-like SFX (whooshes, risers, sci-fi tones) | Ambiguous |
| Low-bitrate YouTube audio | Quality capped by the source |

### 3.5 Processing details

- **Sample rate:** **48 kHz** stereo float WAV (native rate of `bandit_v2`, avoiding unnecessary resampling).
- **Streamed chunking (for 10–60 min videos):** a 60-minute stereo float32 WAV is ~1.27 GB per stem (~5 GB across mixture + 3 stems in RAM). To keep RAM low and support up to 1-hour videos cleanly on Colab, audio is read and written in **streamed disk-backed macro-blocks** (e.g. 5-minute blocks) with overlap-add inference windows inside each block.
- **Precision:** fp16 autocast on T4 (no bf16 on T4); bf16 allowed on L4/A100.
- **Loudness:** peak-safe gain / optional EBU R128 `loudnorm`.
- **Sync:** `-c:v copy`, output sample count = original, explicit `-map` when muxing.

---

## 4. End-to-end pipeline

```mermaid
flowchart LR
    A1["YouTube URL"] --> B["yt-dlp download (cached on Drive)"]
    A2["Uploaded video file"] --> C
    B --> C["ffmpeg: extract 44.1kHz WAV"]
    C --> D["Separator (DnR model on Colab GPU, chunked)"]
    D --> E1["speech"]
    D --> E2["music (discarded / cleanup)"]
    D --> E3["effects"]
    E1 --> F["Remix + loudness"]
    E3 --> F
    F --> G["ffmpeg mux (video copied)"]
    G --> H["output.mp4 on Drive + preview/download in UI"]
```

Per-job folder: `MyDrive/MusicRemoval/work/<job_id>/` (input, stems, output) so jobs survive disconnects and stems can be inspected.

---

## 5. Technology decisions

### 5.1 Language: **Python 3** (Colab's preinstalled version)

| Reason | Detail |
|--------|--------|
| ML ecosystem | All separation models are PyTorch/Python; Colab ships PyTorch + CUDA |
| YouTube download | `yt-dlp` (Python) |
| Audio/video | `ffmpeg` (preinstalled on Colab), `soundfile`, `numpy`, `torchaudio` |
| UI | **Gradio** works natively in Colab with a public share link |

### 5.2 Stack

| Concern | Choice |
|---------|--------|
| Code hosting | This repo on **GitHub** (notebook clones / pip-installs it) |
| Runtime | Google Colab, GPU = **L4** default, A100 for spike / long videos, T4 fallback |
| Packaging | `pyproject.toml`; notebook runs `pip install -q git+https://github.com/aymanero90/music-removal.git` |
| Persistent storage | Google Drive mount |
| Download | `yt-dlp` |
| Media I/O | `ffmpeg` / `ffprobe` |
| Separation | PyTorch + chosen DnR checkpoint behind `Separator` |
| UI | `gradio` (one page, `share=True`) |
| CLI | `python -m musicremoval <url_or_file>` (used by tests and power users in a cell) |
| Tests | `pytest` (run inside Colab for GPU tests; CPU-only unit tests runnable anywhere) |

### 5.3 Developer workflow

```mermaid
flowchart LR
    L["Edit code locally (this repo)"] --> P["git push to GitHub"]
    P --> N["Colab notebook: pip install from GitHub"]
    N --> R["Run on T4, test, listen"]
    R --> L
```

Alternative: connect the editor directly to a Colab runtime with Google's **Colab VS Code extension** and edit in place. Either way the notebook itself stays thin: it only calls the package.

### 5.4 UI (as simple as possible)

The notebook has **3 cells**, then everything happens in the web page:

```python
# Cell 1: Setup (mount Drive, install package, cache models on Drive)
# Cell 2: (optional) settings: model, keep stems, cookies.txt path
# Cell 3: Launch → prints https://xxxx.gradio.live
```

```
┌──────────────────────────────────────────────┐
│  🎬 Music Remover                            │
│                                              │
│  YouTube URL: [_____________________________]│
│  ── or ──   [ Upload video ]                 │
│                                              │
│  [ Remove music ]                            │
│                                              │
│  ▓▓▓▓▓▓▓▓░░░░░░  Separating audio… 55 %      │
│                                              │
│  ┌────────── video preview ──────────┐       │
│  └───────────────────────────────────┘       │
│  [ Download MP4 ]   (also saved to Drive)    │
│                                              │
│  ▸ Advanced (collapsed): additive/subtractive│
│    keep stems                                │
└──────────────────────────────────────────────┘
```

---

## 6. Project structure

```
MusicRemoval/
├── PLAN.md                    ← this document
├── README.md                  ← "Open in Colab" badge + usage
├── pyproject.toml
├── notebooks/
│   └── MusicRemoval.ipynb     ← thin launcher: setup → launch UI
├── src/musicremoval/
│   ├── __init__.py
│   ├── __main__.py            ← CLI entry (python -m musicremoval)
│   ├── config.py              ← paths (Drive vs local), GPU detection, chunk sizing
│   ├── download.py            ← yt-dlp wrapper (URL → video, cache, cookies, clear errors)
│   ├── media.py               ← ffmpeg/ffprobe: extract audio, mux output
│   ├── models.py              ← download/cache checkpoints to Drive
│   ├── separation/
│   │   ├── base.py            ← Separator interface → Stems(speech, music, effects)
│   │   ├── chunking.py        ← overlap-add chunked inference, OOM fallback
│   │   └── dnr_model.py       ← concrete DnR model wrapper (chosen in spike)
│   ├── remix.py               ← additive / subtractive remix, loudness, cleanup
│   ├── pipeline.py            ← stages, progress callbacks, resumable job folders
│   └── ui.py                  ← Gradio one-page app (URL or upload)
├── tests/
│   ├── test_media.py
│   ├── test_chunking.py
│   ├── test_remix.py
│   ├── test_pipeline_e2e.py   ← short fixture video, no network
│   └── fixtures/
└── scripts/
    ├── spike_compare_models.ipynb   ← model comparison on Colab GPU
    └── eval_synthetic.py            ← speech+sfx+music mixes → SI-SDR
```

On Drive (created automatically):
```
MyDrive/MusicRemoval/
├── models/     ← checkpoints (downloaded once)
├── cache/      ← downloaded YouTube videos by video ID
├── work/       ← per-job intermediates
└── outputs/    ← final MP4s
```

### Interface sketch (code style reference)

```python
from dataclasses import dataclass
from typing import Callable, Protocol
import numpy as np

@dataclass(frozen=True)
class Stems:
    speech: np.ndarray   # (channels, samples), float32
    music: np.ndarray
    effects: np.ndarray
    sample_rate: int

class Separator(Protocol):
    sample_rate: int
    def separate(
        self, audio: np.ndarray, on_progress: Callable[[float], None] | None = None
    ) -> Stems: ...
```

---

## 7. Commands (target)

In Colab (notebook cells):
```python
from google.colab import drive; drive.mount('/content/drive')
!pip install -q git+https://github.com/aymanero90/music-removal.git
!python -m musicremoval.models --download            # once; cached on Drive
from musicremoval.ui import launch; launch(share=True)
# CLI alternative:
!python -m musicremoval "https://youtu.be/XXXX" -o /content/drive/MyDrive/MusicRemoval/outputs/out.mp4
!python -m pytest -q /content/MusicRemoval/tests
```

Local (optional, CPU-only unit tests / editing): no GPU needed; `pip install -e .[dev]` then `pytest -m "not gpu"`.

---

## 8. Implementation plan (tasks)

Vertical slices, highest-risk first.

### Phase 0: Setup & spike (fail fast)

**Task 0: Repo + Colab skeleton** (XS)
- Create GitHub repo, `pyproject.toml`, empty package, notebook with Drive mount + `pip install` from GitHub + GPU check.
- *Verify:* in Colab, `import musicremoval` works; `torch.cuda.get_device_name()` shows L4/A100; `ffmpeg -version` works.

**Task 1: Model spike: pick the separation model** (M, most important)
- In `spike_compare_models.ipynb`, run 2–3 DnR candidates (BandIt v2, Mel-RoFormer DnR, MDX23C/SCNet DnR) on 5 reference clips (uploaded to Drive).
- Run on **A100** for speed; also record runtime + VRAM peak on **L4** (and T4 if time allows) for the chosen model.
- Record: listening notes, SI-SDR on synthetic mixes, VRAM peak, runtime, license, checkpoint URL.
- With 24–40 GB VRAM, also evaluate an **ensemble** (average of 2 models' stems), which often reduces music leakage.
- *Acceptance:* one model chosen and documented here with reasons.

**Task 1b: YouTube-from-Colab check** (XS) — ✅ **DONE**
- Direct `yt-dlp` download from Colab verified working (`Exit code: 0`). Format selector and `--concurrent-fragments 8` noted to avoid slow `m3u8` throttling on 10–60 min videos; upload fallback retained.

### Checkpoint A: review model choice + download feasibility with you

### Phase 1: Core pipeline (CLI)

**Task 2: Download + media I/O + Drive paths** (S)
- `config.py` (Drive vs local paths), `download.py` (cache by video ID, friendly bot-check error), `media.py`.
- *Verify:* `pytest tests/test_media.py`; extract→mux round-trip keeps duration.

**Task 3: Separator wrapper + chunked inference + model cache** (M)
- `Separator`, overlap-add chunking, VRAM-based chunk sizing, OOM fallback, `models.py` caches checkpoints on Drive.
- *Verify:* `pytest tests/test_chunking.py` (chunked ≈ unchunked, no seams); second session loads model from Drive without re-download.

**Task 4: Remix + pipeline + CLI** (M)
- Additive/subtractive remix, loudness, resumable job folder, progress callbacks, `__main__.py`.
- *Verify:* `!python -m musicremoval <url_or_file>` gives a playable MP4 on Drive; `pytest tests/test_pipeline_e2e.py` passes.

### Checkpoint B: CLI works on all 5 reference clips in Colab; sync check (S4), timing (S6)

### Phase 2: UI

**Task 5: Gradio one-page UI + final notebook** (S)
- URL **or upload**, button, progress, preview, download, collapsed Advanced; notebook reduced to 3 cells; "Open in Colab" badge in README.
- *Verify:* fresh session "Run all" gives a working link (S7); bad URL / bot-check / private video show friendly messages.

### Phase 3: Quality & polish

**Task 6: Residual music suppression + evaluation** (M)
- Optional cleanup pass; `eval_synthetic.py` compares additive vs subtractive vs cleanup.
- *Verify:* S5 (≥ 10 dB) met or gap documented.

**Task 7: Robustness & docs** (S)
- Long videos (stream segments from disk), resume after disconnect, Drive cleanup helper, README.
- *Verify:* 30-min video completes; killing the runtime mid-job and re-running resumes.

### Checkpoint C: all success criteria S1–S8 checked

---

## 9. Risks & mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| DnR model leaks music into effects (or swallows SFX) | High | Spike compares models; subtractive mode + cleanup; swappable `Separator` |
| **YouTube blocks Colab IPs** | **High** | Upload path is first-class; optional user-supplied cookies; local download then upload as a workaround |
| Colab session disconnects mid-job | Med | Resumable per-job folders on Drive |
| Compute units run out / GPU unavailable | Low–Med | T4 is cheap; CPU fallback (slow) with warning |
| Colab preinstalled package versions change | Med | Don't reinstall torch; pin our own deps; Task 0 notebook prints versions |
| Singing gets removed | Med | Open question 1; optional "keep singing" mode later |
| Model license is non-commercial | Low (personal use) | Recorded in spike |
| Gradio share link is public | Low | Link is random and temporary; optional `auth=(user, pass)` in `launch()` |
| Legal: downloading YouTube content | n/a | Personal use on content you have rights to; noted in README |

---

## 10. Boundaries

- **Always:** keep video stream untouched (`-c:v copy`), keep audio length identical, keep the notebook thin (logic lives in the package), store persistent data on Drive, run tests before pushing.
- **Ask first:** switching to a paid hosted API, moving to an always-on host (HF Spaces / Cloud Run GPU), changing the model after Checkpoint A, adding heavy dependencies.
- **Never:** commit model weights, videos, or `cookies.txt` to git; put credentials in the notebook; run keep-alive tricks to evade Colab idle limits.

---

## 11. Resolved decisions

1. **Singing:** ✅ **Remove singing** (treat songs + singing as music). Matches DnR 3-stem training directly.
2. **Colab GPUs:** ✅ **L4 and A100 available.** L4 default for daily runs, A100 for model comparison spike and 30–60 min videos.
3. **GitHub hosting:** ✅ **Public GitHub repository** — Colab installs directly via `pip install git+https://github.com/<owner>/MusicRemoval.git` with no secret tokens required.
4. **Output format:** ✅ **MP4 only** (original video stream copied + remixed speech+effects audio).
5. **Typical video length & resolution:** ✅ **10 minutes to 1 hour**, up to **1080p**. Because 1-hour videos are common, streamed disk-backed audio processing and resumable Drive work folders are built into Phase 1 from the start rather than deferred.
6. **Reference YouTube links:** can be pasted directly into `notebooks/spike_compare_models.ipynb` during Task 1.
