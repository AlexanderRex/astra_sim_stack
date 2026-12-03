"""Render episodes with the vision classifier's stage / phase predictions over the original video.

    python3 scripts/render_vision_overlay.py --cache CACHE --dataset LEROBOT_DIR --labels LABEL_DIR \\
        --checkpoint RUN/export [--sequences NAME ...] [--out DIR]

The exported checkpoint runs through ``VisionEventClassifier`` on the cached 5 Hz frames (as in
scripts/eval_vision_classifier.py). Each 50 fps video frame shows the newest prediction made at or before
it (causal, as the orchestrator sees it) next to the label of that HDF5 step: green = match, red =
mismatch. Timelines under the video show labels (top) and predictions (bottom) for the whole episode.

Without --sequences, three validation episodes are picked from RUN/export/eval_val.json (run the
evaluation with --per-sequence first): highest, median and lowest stage accuracy.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from astra.orchestrator.vision_event_classifier import VisionEventClassifier  # noqa: E402
from astra.types import Phase, Stage  # noqa: E402
from astra.vision.dataset import FrameCache, episode_jobs, frame_steps  # noqa: E402
from astra.vision.evaluate import evaluate_runtime  # noqa: E402

HEAD_W, HEAD_H, WRIST = 640, 480, 240
PANEL_H = 190
W, H = HEAD_W + WRIST, HEAD_H + PANEL_H
STAGES = [s.name for s in Stage]
PHASES = [p.name for p in Phase]
# BGR, one colour per class (colour-blind friendly qualitative palette)
STAGE_COLORS = [(178, 114, 0), (0, 159, 230), (115, 158, 0), (66, 228, 240), (167, 121, 204), (0, 94, 213),
                (160, 160, 160)]
PHASE_COLORS = [(178, 114, 0), (66, 228, 240), (115, 158, 0), (0, 94, 213), (167, 121, 204)]
OK, BAD, TEXT, DIM = (90, 200, 90), (70, 70, 230), (235, 235, 235), (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def pick_sequences(eval_json: Path) -> list[str]:
    rows = json.loads(eval_json.read_text(encoding="utf-8")).get("per_sequence")
    if not rows:
        raise SystemExit(f"{eval_json} has no per_sequence results (run the evaluation with --per-sequence)")
    rows = sorted(rows, key=lambda r: r["stage_acc"])
    return [rows[-1]["sequence"], rows[len(rows) // 2]["sequence"], rows[0]["sequence"]]


def ribbon(classes: np.ndarray, colors: list[tuple[int, int, int]], width: int, height: int) -> np.ndarray:
    """(height, width, 3) strip, one column per resampled frame; -1 = no value (dark)."""
    idx = np.clip((np.arange(width) * len(classes) / width).astype(int), 0, len(classes) - 1)
    lut = np.array([*colors, (40, 40, 40)], dtype=np.uint8)
    return np.repeat(lut[classes[idx]][None], height, axis=0)


def text(img: np.ndarray, s: str, xy: tuple[int, int], color=TEXT, scale: float = 0.55, thick: int = 1) -> None:
    cv2.putText(img, s, xy, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, xy, FONT, scale, color, thick, cv2.LINE_AA)


def render(seq, job: dict, labels: dict, probs: dict, out_path: Path, fps: float) -> dict:
    steps, _ = frame_steps(job)
    n = len(steps)
    # newest prediction at or before each video frame (causal)
    k_of = np.searchsorted(seq.steps, steps, side="right") - 1
    has = k_of >= 0
    k_of = np.clip(k_of, 0, None)
    p_stage, p_phase = probs["stage"][k_of], probs["phase"][k_of]
    pred_s = np.where(has, p_stage.argmax(1), -1)
    pred_p = np.where(has, p_phase.argmax(1), -1)
    true_s, true_p = labels["stage"][steps].astype(int), labels["phase"][steps].astype(int)
    rib_w = W - 150
    ribs = {
        "stage true": ribbon(true_s, STAGE_COLORS, rib_w, 12), "stage pred": ribbon(pred_s, STAGE_COLORS, rib_w, 12),
        "phase true": ribbon(true_p, PHASE_COLORS, rib_w, 12), "phase pred": ribbon(pred_p, PHASE_COLORS, rib_w, 12),
    }
    caps = {cam: cv2.VideoCapture(job["videos"][cam]) for cam in ("head", "left_wrist", "right_wrist")}
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)],
                          stdin=subprocess.PIPE)
    try:
        for f in range(n):
            imgs = {}
            for cam, cap in caps.items():
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"{cam}: video ended at frame {f} of {n}")
                imgs[cam] = bgr
            canvas = np.zeros((H, W, 3), np.uint8)
            canvas[:HEAD_H, :HEAD_W] = cv2.resize(imgs["head"], (HEAD_W, HEAD_H), interpolation=cv2.INTER_AREA)
            canvas[:WRIST, HEAD_W:] = cv2.resize(imgs["left_wrist"], (WRIST, WRIST))
            canvas[WRIST:2 * WRIST, HEAD_W:] = cv2.resize(imgs["right_wrist"], (WRIST, WRIST))
            text(canvas, f"{seq.case}   t = {f / fps:6.2f} s", (10, 24), scale=0.5)
            text(canvas, "left wrist", (HEAD_W + 6, 18), scale=0.45)
            text(canvas, "right wrist", (HEAD_W + 6, WRIST + 18), scale=0.45)

            y0 = HEAD_H
            for row, (name, names, pred, prob, true) in enumerate((
                    ("STAGE", STAGES, pred_s[f], p_stage[f], true_s[f]),
                    ("PHASE", PHASES, pred_p[f], p_phase[f], true_p[f]))):
                y = y0 + 30 + row * 34
                text(canvas, name, (10, y), DIM, 0.6, 1)
                if pred < 0:
                    text(canvas, "pred  -", (90, y), DIM, 0.6)
                else:
                    color = OK if pred == true else BAD
                    text(canvas, f"pred  {names[pred]}  {prob[pred]:.2f}", (90, y), color, 0.62, 2)
                text(canvas, f"true  {names[true]}", (520, y), TEXT, 0.6)
            x0 = 140
            for i, (name, strip) in enumerate(ribs.items()):
                y = y0 + 92 + i * 22
                text(canvas, name, (10, y + 11), DIM, 0.45)
                canvas[y:y + 12, x0:x0 + rib_w] = strip
            cx = x0 + int(f * rib_w / n)
            cv2.line(canvas, (cx, y0 + 86), (cx, y0 + 86 + 4 * 22), (255, 255, 255), 2)
            ff.stdin.write(canvas.tobytes())
    finally:
        for cap in caps.values():
            cap.release()
        ff.stdin.close()
        ff.wait()
    if ff.returncode:
        raise RuntimeError(f"ffmpeg failed for {out_path}")
    return {"video": str(out_path), "frames": n, "seconds": round(n / fps, 1),
            "stage_acc_50fps": float(np.mean(pred_s == true_s)), "phase_acc_50fps": float(np.mean(pred_p == true_p))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--sequences", nargs="*", help="cache sequence names (default: picked from eval_val.json)")
    ap.add_argument("--out", type=Path, help="default: CHECKPOINT/videos")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch

    names = args.sequences or pick_sequences(args.checkpoint / "eval_val.json")
    cache = FrameCache(args.cache)
    by_name = {s.name: s for s in cache.load(sorted({n.split("__")[0] + "/" + n.split("__")[1] for n in names}))}
    seqs = [by_name[n] for n in names]
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    clf = VisionEventClassifier(str(args.checkpoint), device=device, control_hz=cache.fps)
    clf.load()
    out_dir = args.out or args.checkpoint / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, _, _ = episode_jobs(args.dataset, args.labels, episodes=[s.episode for s in seqs])
    job_of = {j["episode"]: j for j in jobs}
    report = []
    for s in seqs:
        res = evaluate_runtime(clf, [s])
        job = job_of[s.episode]
        with np.load(job["labels"]) as z:
            labels = {"stage": z["stage"], "phase": z["phase"]}
        r = render(s, job, labels, res.probs, out_dir / f"{s.name}.mp4", cache.fps)
        r["sequence"] = s.name
        report.append(r)
        print(f"{r['video']}: {r['seconds']} s, stage acc {r['stage_acc_50fps']:.3f}, "
              f"phase acc {r['phase_acc_50fps']:.3f}", flush=True)
    index = out_dir / "videos.json"                    # keep earlier renders listed
    old = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else []
    done = {r["sequence"] for r in report}
    index.write_text(json.dumps([r for r in old if r["sequence"] not in done] + report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
