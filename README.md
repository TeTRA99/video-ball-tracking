# Video ball tracking

Highlights the ball in a soccer match video so people with low vision can follow the play. Real-time live overlay on a consumer GPU.

![Live tracking on a Barcelona–Celta broadcast clip — yellow ring follows the ball during a high midfield pass](screenshots/live_tracking_demo.png)

**v1 status (2026-05-26):** working end-to-end on RTX 4070 Laptop at ~45 FPS. Live broadcast input via a USB 3.0 HDMI capture card. Offline file → annotated file works too.

**Dependency refresh (2026-12-10):** moved to Ultralytics 8.4.233, PyTorch 2.15 (CUDA 13.2 wheels), OpenCV 5.1, NumPy 2.5 and Python 3.14. Verified on the Mac with the stock model and `smoke_test.py`. Not yet re-run on the RTX 4070 with the fine-tuned weights or the capture card — see [After the December 2026 refresh](#after-the-december-2026-refresh).

## Pipeline

```
HDMI source (set-top box, streaming stick)
  ↓
USB 3.0 HDMI capture card (UVC / plug-and-play, shows up as a webcam)
  ↓
track_live.py  →  YOLO26s (fine-tuned on soccer)
              →  ByteTrack id association (tuned bytetrack_ball.yaml)
              →  Kinematic smoothing + 3-frame extrapolation
              →  Ring overlay with 15-frame fade after teleport-sized jumps
              →  cv2.imshow window  (and/or  --record out.mp4)
```

## Hardware

- **Compute:** Windows 11 + RTX 4070 Laptop (8 GB VRAM dedicated, 8 GB shared). Native Windows Python preferred over WSL2 — WSL's OpenCV doesn't ship a GUI backend and screen-capture can't see Windows desktop pixels.
- **Live input:** any USB 3.0 + UVC HDMI capture card (search "HDMI USB 3.0 1080p60 UVC plug and play", ~$25-40). Avoid USB 2.0 devices — meaningfully higher latency.

The Mac is for code editing only.

## Setup (Windows native, not WSL)

```powershell
# 1. Install Python 3.14 from python.org, check "Add to PATH" during install.
#    Every dependency also ships wheels for 3.12 and 3.13 (the old "not
#    3.13" warning was about torch 2.11+cu128). Not 3.15 yet: the PyTorch
#    CUDA index has no Python 3.15 wheel for markupsafe, a torch
#    dependency, so step 4 fails.

# 2. Clone
cd $HOME\dev
git clone https://github.com/TeTRA99/video-ball-tracking.git
cd video-ball-tracking

# 3. Venv (uses the venv's python directly to sidestep PowerShell
#    execution-policy and Microsoft Store alias issues)
python -m venv .venv

# 4. PyTorch 2.15 with the CUDA 13.2 runtime bundled. Install it BEFORE the
#    project: the torch wheel on PyPI is CPU-only on Windows, and pip keeps
#    whichever torch is already there. Needs an NVIDIA driver that supports
#    CUDA 13.2 or newer — the header of `nvidia-smi` shows the version.
#    (cu134 also exists for the newest drivers; cu128 stops at torch 2.11.)
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

# 5. Project deps
.venv\Scripts\python.exe -m pip install -e .

# 6. Verify: GPU visible, then the tracking regression check (about 45 s
#    on the Mac's CPU; it downloads yolo26n-seg.pt, 7 MB, if missing)
.venv\Scripts\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.venv\Scripts\python.exe smoke_test.py
```

Updating an install made before December 2026 (the existing Python 3.12 venv can stay):

```powershell
git pull
.venv\Scripts\python.exe -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python.exe -m pip install --upgrade -e .
.venv\Scripts\python.exe smoke_test.py
```

On the Mac:

```bash
cd "Documents/Claude Work/Video ball tracking test"
uv venv --python 3.14
uv pip install -e .
.venv/bin/python smoke_test.py
```

## Usage

**Live mode (the main MVP):**

```powershell
# Once your HDMI capture card is connected and showing the broadcast:
.venv\Scripts\python.exe track_live.py --source 1 `
  --model runs\detect\runs\ball_finetune_v2_1280\weights\best.pt `
  --ball-class 0 --overlay ring --conf 0.30 --imgsz 640 `
  --tracker trackers/bytetrack_ball.yaml
```

`--source` is the camera index — try 0, 1, 2 until you see the broadcast feed. Press `q` in the preview window to quit. Add `--record out\live.mp4` to also save.

**Other live sources:**
- `--source 0` — built-in webcam (Mac/laptop)
- `--source rtsp://...` — IP camera / network stream
- `--screen` — capture the primary monitor (Windows native only; doesn't work in WSL because WSL can't see the Windows compositor)
- `--source clips/test.mp4` — a video file (useful for testing the live loop without hardware)

**Offline file → annotated file:**

```powershell
.venv\Scripts\python.exe track_ball.py --input clips/game.mp4 --output out/game.mp4 `
  --overlay ring `
  --model runs\detect\runs\ball_finetune_v2_1280\weights\best.pt `
  --ball-class 0 --conf 0.30 --imgsz 1280 `
  --tracker trackers/bytetrack_ball.yaml
```

**Overlay styles** — `ring` (default, recommended), `halo`, `arrow`, `recolor`, `pulse`, `chevron`. See [overlays.py](overlays.py).

**Detection head** — `--head e2e` (default) or `--head nms`. Every YOLO26 checkpoint carries two heads, and Ultralytics switched which one runs by default in 8.4.142:

- `e2e` — one-to-one, NMS-free. What v1 ran on, so the `--conf 0.30` and tracker thresholds above are calibrated for it. This project pins it as the default so an upgrade doesn't silently change behaviour.
- `nms` — one-to-many + NMS, Ultralytics' current default. On the synthetic smoke clip it found the ball on 89 of 150 frames against 67 for `e2e`, but its scores run higher (median 0.46 against 0.31 on that clip), so a head or a shadow that used to sit below `--conf` may now clear it. Worth an A/B on a real clip; expect to raise `--conf` and `new_track_thresh`.

**Trackers** — swap via `--tracker`. All are Ultralytics built-ins; the three `_ball` files are our tuned configs:

- `trackers/bytetrack_ball.yaml` — ByteTrack (Kalman + two-stage association). Fast, our default, the only one validated on match footage.
- `trackers/botsort_ball.yaml` — BoT-SORT. Adds global motion compensation; ~15% slower. Try this if broadcast camera pans/zooms confuse ByteTrack.
- `trackers/ocsort_ball.yaml` — OC-SORT, built for non-linear motion (bounces, deflections, passes played back). Runs, but not yet compared on match footage.
- Built-in names also accepted as-is: `ocsort.yaml`, `deepocsort.yaml`, `fasttrack.yaml`, `tracktrack.yaml` (all since Ultralytics 8.4.63) and `ultralytics-tracker.yaml` (8.4.231, now Ultralytics' default when no tracker is named). Their stock thresholds are general-purpose, not set for one small ball — copy the threshold overrides from `bytetrack_ball.yaml` before judging them. FastTracker's occlusion logic looks at overlaps between tracked objects, so with only the ball class tracked it has nothing to work with.

The [`boxmot`](https://github.com/mikel-brostrom/boxmot) library is no longer needed for OC-SORT, and it would not install alongside this project anyway: boxmot 26.0.0 pins `opencv-python==4.11.0.86` and Python < 3.14.

## Fine-tuning your own weights

If the bundled fine-tuned weights aren't included (they're gitignored):

```bash
# On the Windows machine inside WSL or native, with CUDA available:
python datasets/download.py        # pulls Roboflow football-players-detection
python train.py                    # ~30-45 min on RTX 4070 Laptop at imgsz=1280
# Resulting best.pt is at runs/detect/runs/ball_finetune_v2_1280/weights/best.pt
```

Weights trained before the refresh should not need retraining: a YOLO26 checkpoint stores both detection heads, and the stock `yolo26n-seg.pt` downloaded in May 2026 loads and runs unchanged on 8.4.233. The fine-tuned `best.pt` itself has not been loaded on 8.4.233 yet.

## After the December 2026 refresh

What changed in the code, and why:

- **Untracked detections are used again.** Ultralytics 8.4.89 handed back the raw detections on frames where the tracker reported no track; 8.4.233 returns an empty result while a track is still unconfirmed (ByteTrack-style trackers confirm on the second matched frame). The ball is detected in short bursts, so this dropped the first frame of every burst: on the smoke clip, real hits fell from 67 to 44 of 150. `untracked_fallback` in [track_ball.py](track_ball.py) restores the old behaviour, and the count is back to 67.
- **The detection head is pinned** to the one v1 used (`--head e2e`), see Usage.
- **`lap` and `pyyaml` are declared dependencies.** Ultralytics only installs `lap` on the first `track()` call (needs internet at match time), and it no longer installs PyYAML at all, which broke `import yaml` in `train.py` on a fresh environment.
- **[smoke_test.py](smoke_test.py)** renders a synthetic clip with known ball positions and fails if the tracking path finds the ball on fewer frames than the reference. Run it after any library upgrade. It checks for breakage, not match-day quality: with one synthetic ball and no players, every tracker config scores the same.

Still to do on the RTX 4070, because none of it can be checked from the Mac:

1. Update the environment (Setup, "Updating an install") and run `smoke_test.py`.
2. Re-run a clip you already know with the v1 command. It should look like v1.
3. Same clip with `--head nms`, then with `--tracker trackers/ocsort_ball.yaml`. Compare the `hits / predicted / drawn` line that `track_ball.py` prints, and watch for the ring jumping to heads.
4. Confirm live FPS is still ~45 with the capture card.

## What we learned, what we tried, what we ruled out

Statuses re-checked on 2026-12-10.

- **SAM 3 / 3.1 for live: still ruled out.** Architecturally batch-only (needs entire video upfront, bidirectional context), ~3 FPS on L40S even after fixing the mask-selection bugs. Cloud-only economics ($600-2400/month per user) don't fit accessibility distribution. The SAM 3.1 multiplex loading problem (facebookresearch/sam3 [issue #526](https://github.com/facebookresearch/sam3/issues/526)) is still open with no activity since April, and the kwargs fix (PR #543) is still unmerged. track_ball_sam3.py preserved for future use if a streaming SAM variant ships.
- **YOLO27: announced, not released.** Ultralytics' preview page says the weights are not available and puts the launch in early 2027. The n/s models are described as widening the early high-resolution stage and predicting at two scales, which should help small objects like a distant ball. When it ships, the test is cheap: change `yolo26s.pt` to `yolo27s.pt` in [train.py](train.py), retrain, compare on the same clips.
- **Larger YOLO variants (-l, -x): tested, diminishing returns** vs fine-tuned -s.
- **More fine-tuning data: not pursued, and now the most promising thing to try.** 372 images was thin. Public ball-labelled sets are far larger now: [Soccana player/ball detection](https://huggingface.co/datasets/Adit-jain/Soccana_player_ball_detection_v1) (10k–100k images; no licence tag, check before use), [martinjolif/football-ball-detection](https://huggingface.co/datasets/martinjolif/football-ball-detection) and [box2boxcam football-ball-detection](https://huggingface.co/datasets/Totorotibo84/box2boxcam-football-ball-detection-dataset) (1k–10k each, CC-BY-4.0), plus the SoccerNet tracking set (ball tracklets; video access is gated). None evaluated here yet.
- **RF-DETR: still not tested.** Now at 1.13.1 with segmentation checkpoints. Its N/S/M/L detectors are Apache-2.0, where Ultralytics is AGPL-3.0 — that matters only if this is ever distributed as a closed app. Their stock input sizes are 384–704 px, small for a 20 px ball in a 1080p frame, so it would need fine-tuning at a higher resolution to be a fair comparison. D-FINE and LW-DETR are the other Apache-2.0 real-time detectors.
- **Tiled inference: not adopted.** Ultralytics has a built-in `tile=` argument since 8.4.204 (replacing SAHI), documented to work in track mode, but a 1920×1080 frame at `tile=640` is 8 windows per frame, and Ultralytics' own benchmark found a single pass at `imgsz=1920` matched or beat every tiled setting. Raising `--imgsz` remains the lever for a tiny ball.

## When to revisit SAM 3.x for live

Any of these would unlock revisiting (statuses as of 2026-12-10):

1. **Streaming / causal video predictor** — SAM 3.x currently uses bidirectional context; a frame-by-frame causal variant would unlock live. No public roadmap. Upstream commits since September mention evicting streamed frame outputs, but neither the repo README nor Ultralytics' docs describe a live-source mode.
2. **[EfficientSAM3 Stage 2 weights](https://github.com/SimonZeng7108/efficientsam3)** — distilled video tracker. Stage 1 encoders and the Stage 3 fine-tuned image models (June 2026) shipped; the Stage 2 memory-bank weights that video tracking needs are still an unchecked item on their list.
3. **Ultralytics integration with real-time wrappers** — partly there. `ultralytics` now wraps SAM 3's video predictors, yields results with `stream=True` and accepts a list of in-memory frames, but documents no live-source mode, does not support SAM 3.1 multiplex video tracking, and needs the 3.45 GB `sam3.pt`.

Concrete trigger to act: a SAM 3.x variant running streaming, at 15+ FPS sustained, on <16 GB VRAM consumer hardware.

## Project layout

- [track_ball.py](track_ball.py) — offline file → annotated file
- [track_live.py](track_live.py) — live webcam / RTSP / screen → annotated stream
- [track_ball_sam3.py](track_ball_sam3.py) — SAM 3 video predictor (for cloud H100/L40S use; preserved)
- [overlays.py](overlays.py) — pluggable overlay functions
- [tracker.py](tracker.py) — kinematic ball tracker (smoothing + extrapolation)
- [train.py](train.py) — fine-tuning loop (Ultralytics YOLO26 on Roboflow football-players-detection)
- [smoke_test.py](smoke_test.py) — regression check for the tracking path; run after library upgrades
- [trackers/bytetrack_ball.yaml](trackers/bytetrack_ball.yaml), [botsort_ball.yaml](trackers/botsort_ball.yaml), [ocsort_ball.yaml](trackers/ocsort_ball.yaml) — tuned tracker configs for soccer ball tracking
- [runpod_setup.sh](runpod_setup.sh) — cloud GPU bootstrap for SAM 3 evaluation
- [pyproject.toml](pyproject.toml) — Python deps; [uv.lock](uv.lock) pins the exact versions verified on 2026-12-10 (PyTorch from PyPI, so on Windows follow Setup for the CUDA build)
- `clips/`, `out/`, `weights/`, `runs/` — gitignored data dirs
