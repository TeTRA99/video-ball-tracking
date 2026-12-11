"""Regression check for the tracking path — run after upgrading libraries.

Renders a short synthetic clip (a soccer-ball sprite crossing a pitch, with
a bounce, a sharp reversal and a partial occlusion), pushes it through the
same code the real pipeline uses (iter_predictions -> _select_best_mask ->
BallTracker) with the stock yolo26n-seg weights, and scores the positions
the overlay would be drawn at against the known ball positions.

What it can and cannot tell you:
- It CAN tell you that an Ultralytics / PyTorch / OpenCV upgrade broke or
  degraded the detection -> tracking hand-off. That is how the regression
  between Ultralytics 8.4.89 and 8.4.233 was caught (see untracked_fallback
  in track_ball.py): real hits on this clip fell from 67 to 44.
- It CANNOT tell you how well tracking works on a real match. The ball is
  synthetic and nothing else on the pitch competes for the detector's
  attention, so every tracker config scores the same here. Compare
  trackers and heads on real footage.

    python smoke_test.py

Reference result (2026-12-10; Ultralytics 8.4.233, torch 2.15.0, OpenCV
5.1.0, CPU on Apple Silicon), 150 frames:
    e2e head: 67 real hits, 93 drawn, 92 within 20 px of the ball
    nms head: 89 real hits, 109 drawn, 109 within 20 px of the ball
A GPU run can differ by a few frames; the pass thresholds leave room.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import click
import cv2
import numpy as np

from track_ball import HEAD_KWARGS, _select_best_mask, build_predictor, iter_predictions
from tracker import BallTracker

W, H, FPS, N_FRAMES, BALL_RADIUS = 1280, 720, 30, 150, 14
TOLERANCE_PX = 20
# Fail below these. The 8.4.233 regression scored 44 (e2e) and 39 (nms).
MIN_REAL_HITS = {"e2e": 50, "nms": 70}
MAX_WRONG_FRACTION = 0.05


def _pitch() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    for i in range(0, W, 160):
        img[:, i:i + 160] = (40, 140, 50) if (i // 160) % 2 == 0 else (45, 155, 58)
    cv2.line(img, (W // 2, 0), (W // 2, H), (235, 235, 235), 3)
    cv2.circle(img, (W // 2, H // 2), 110, (235, 235, 235), 3)
    return img


def _ball_sprite(r: int) -> np.ndarray:
    """BGRA soccer-ball sprite, drawn 8x oversized then downsampled."""
    s = r * 8
    spr = np.zeros((2 * s, 2 * s, 4), np.uint8)
    cv2.circle(spr, (s, s), s - 2, (245, 245, 245, 255), -1)
    for ang, rad in [(0, 0.0)] + [(a, 0.62) for a in range(0, 360, 72)]:
        cx = s + rad * s * np.cos(np.deg2rad(ang + 18))
        cy = s + rad * s * np.sin(np.deg2rad(ang + 18))
        pts = np.array(
            [[cx + 0.27 * s * np.cos(np.deg2rad(a + ang)),
              cy + 0.27 * s * np.sin(np.deg2rad(a + ang))] for a in range(0, 360, 72)],
            np.int32,
        )
        cv2.fillPoly(spr, [pts], (25, 25, 25, 255))
    alpha = np.zeros((2 * s, 2 * s), np.uint8)
    cv2.circle(alpha, (s, s), s - 2, 255, -1)
    spr[..., 3] = alpha
    yy, xx = np.mgrid[0:2 * s, 0:2 * s]
    shade = 1.0 - 0.35 * np.clip(np.hypot(xx - 0.7 * s, yy - 0.7 * s) / (1.6 * s), 0, 1)
    spr[..., :3] = (spr[..., :3] * shade[..., None]).astype(np.uint8)
    return cv2.resize(spr, (2 * r, 2 * r), interpolation=cv2.INTER_AREA)


def render_clip(path: Path) -> np.ndarray:
    """Write the synthetic clip to `path`; return the (N, 2) ball centres."""
    rng = np.random.default_rng(7)
    bg, spr, r = _pitch(), _ball_sprite(BALL_RADIUS), BALL_RADIUS
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        raise click.ClickException(f"Could not open a video writer for {path}")
    x, y, vx, vy = 80.0, 520.0, 9.0, -7.0
    truth = []
    for f in range(N_FRAMES):
        frame = bg.copy()
        x += vx
        y += vy
        vy += 0.22
        if y > 600:  # bounce
            y, vy = 600.0, -abs(vy) * 0.8
        if f == 80:  # sharp reversal, like a pass played back
            vx = -vx
        x0, y0 = int(x) - r, int(y) - r
        a = spr[..., 3:4] / 255.0
        roi = frame[y0:y0 + 2 * r, x0:x0 + 2 * r]
        roi[:] = (roi * (1 - a) + spr[..., :3] * a).astype(np.uint8)
        cv2.rectangle(frame, (430, 150), (500, 420), (120, 40, 30), -1)  # "player" the ball passes behind
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        noise = rng.integers(-6, 7, frame.shape, dtype=np.int16)
        writer.write(np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8))
        truth.append((int(x), int(y)))
    writer.release()
    return np.array(truth)


def score(clip: Path, truth: np.ndarray, tracker_yaml: str, head: str, imgsz: int) -> dict:
    model = build_predictor("n")
    ball = BallTracker(max_jump_per_frame=150, max_extrapolate_frames=3)
    sticky_id = None
    real = extrapolated = correct = 0
    for i, (frame, result) in enumerate(
        iter_predictions(model, clip, conf=0.25, imgsz=imgsz, ball_class=32,
                         tracker=tracker_yaml, head=head)
    ):
        mask, picked_id, _ = _select_best_mask(
            result, frame.shape[:2], max_ball_px=40,
            prev_centroid=ball.last_centroid, sticky_id=sticky_id,
        )
        if sticky_id is None and picked_id is not None:
            sticky_id = picked_id
        detection = None
        if mask is not None and mask.any():
            ys, xs = np.where(mask > 0)
            detection = (int(xs.mean()), int(ys.mean()))
        tracked = ball.feed(detection)
        if tracked is None:
            continue
        (cx, cy), is_real = tracked
        real += is_real
        extrapolated += not is_real
        correct += np.hypot(cx - truth[i][0], cy - truth[i][1]) <= TOLERANCE_PX
    drawn = real + extrapolated
    return {"real": real, "drawn": drawn, "correct": int(correct), "wrong": drawn - int(correct)}


@click.command()
@click.option(
    "--tracker", "tracker_yaml",
    default=str(Path(__file__).parent / "trackers" / "bytetrack_ball.yaml"),
    show_default=True,
    help="Tracker config to exercise.",
)
@click.option("--imgsz", type=int, default=1280, show_default=True)
@click.option(
    "--keep",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory to keep the rendered clip in (default: a temp dir, deleted afterwards).",
)
def main(tracker_yaml: str, imgsz: int, keep: Path | None) -> None:
    """Render a synthetic clip, track it with both YOLO26 heads, check the result."""
    import torch
    import ultralytics

    click.echo(
        f"ultralytics {ultralytics.__version__} | torch {torch.__version__} | "
        f"opencv {cv2.__version__} | cuda={torch.cuda.is_available()}"
    )
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        folder = keep or Path(tmp)
        folder.mkdir(parents=True, exist_ok=True)
        clip = folder / "smoke_clip.mp4"
        truth = render_clip(clip)
        click.echo(f"tracker={Path(tracker_yaml).name}  imgsz={imgsz}  frames={len(truth)}")
        click.echo("head | real hits | drawn | within 20px | wrong | verdict")
        for head in HEAD_KWARGS:
            s = score(clip, truth, tracker_yaml, head, imgsz)
            ok = (
                s["real"] >= MIN_REAL_HITS[head]
                and s["wrong"] <= MAX_WRONG_FRACTION * max(s["drawn"], 1)
            )
            failed |= not ok
            click.echo(
                f"{head:4s} | {s['real']:9d} | {s['drawn']:5d} | {s['correct']:11d} | "
                f"{s['wrong']:5d} | {'ok' if ok else 'FAIL'}"
            )
    if failed:
        click.echo(
            "FAIL: fewer real hits (or more misplaced overlays) than the reference in "
            "this file's docstring. Check what changed in the tracking path before "
            "trusting this environment for a live match.",
            err=True,
        )
        sys.exit(1)
    click.echo("PASS")


if __name__ == "__main__":
    main()
