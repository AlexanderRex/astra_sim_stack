# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pyarrow", "opencv-python", "av"]
# ///
"""Play a LeRobot v2.1 Galbot episode with real-time stage/sub-step label overlay.

Shows head (640x480) + stacked left/right wrist (240x240) cameras side-by-side with:
  * Top banner: color-coded task_index + instruction, frame/time, gripper states, playback speed
  * Bottom timeline bar: color-coded label segments across the full episode (click to seek)

Interactive controls (live window):
  Space        Play / Pause
  .  /  ,      Step +1 / -1 frame (pauses)
  d  /  a      Jump +1 s / -1 s (also Right / Left arrows)
  w  /  s      Jump +5 s / -5 s
  n  /  p      Jump to NEXT / PREVIOUS label transition
  1 / 2 / 3 / 4  Playback speed: 0.5x / 1x / 2x / 4x
  h            Toggle wrist cameras (head-only vs head+wrists)
  q / Esc      Quit

Usage:
    uv run scripts/play_episode_labels.py data/galbot_gr00t_v21 0
    uv run scripts/play_episode_labels.py data/galbot_gr00t_v21 582 --start-task 4 --speed 2
    uv run scripts/play_episode_labels.py data/galbot_gr00t_v21 0 --out /tmp/ep0_labels.mp4 --stride 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# NOTE: Do NOT import `av` at top level! PyAV's bundled libs conflict with OpenCV's Qt5 backend
# and cause cv2.namedWindow() to deadlock. `av` is imported lazily only in export_video(--out).
import cv2
import numpy as np
import pyarrow.parquet as pq

HEAD_KEY = "observation.images.first_person_camera_rgb"
LEFT_KEY = "observation.images.left_hand_camera_rgb"
RIGHT_KEY = "observation.images.right_hand_camera_rgb"
ANNOTATION = "annotation.human.task_description"

# Distinct BGR colors per task_index (0..13); label 9 ("Pick up the sponge in chamber") pops in bright red-orange.
TASK_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (180, 120, 60),    # Lift chamber top (steel blue)
    1: (200, 160, 40),    # Extract old part (cyan-blue)
    2: (160, 180, 50),    # Pack old part (teal)
    3: (60, 180, 75),     # Pick up sponge on table (green)
    4: (210, 110, 190),   # Wipe left wall (violet)
    5: (220, 140, 40),    # Wipe right wall (azure)
    6: (50, 190, 210),    # Wipe floor (gold)
    7: (140, 200, 90),    # Wipe near wall (mint)
    8: (190, 90, 120),    # Wipe far wall (purple)
    9: (30, 70, 245),     # Pick up sponge in chamber (bright red-orange)
    10: (40, 150, 240),   # Put sponge down (orange)
    11: (180, 180, 40),   # Unbox & place new part (cyan)
    12: (90, 140, 210),   # Close and lock (amber)
    13: (110, 190, 110),  # Done (soft green)
}


class VideoStream:
    """Low-memory random-access video reader over cv2.VideoCapture."""

    def __init__(self, path: Path, resize_wh: tuple[int, int] | None = None):
        self.path = path
        self.resize_wh = resize_wh
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")
        self.n_frames = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._pos = 0
        self._cached_idx = -1
        self._cached_frame: np.ndarray | None = None

    def get(self, idx: int) -> np.ndarray:
        idx = max(0, min(self.n_frames - 1, idx))
        if idx == self._cached_idx and self._cached_frame is not None:
            return self._cached_frame
        if idx < self._pos or idx - self._pos > 12:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self._pos = idx
        while self._pos < idx:
            if not self.cap.grab():
                break
            self._pos += 1
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self._pos += 1
            if self.resize_wh is not None and (frame.shape[1], frame.shape[0]) != self.resize_wh:
                frame = cv2.resize(frame, self.resize_wh, interpolation=cv2.INTER_AREA)
            self._cached_idx = idx
            self._cached_frame = frame
            return frame
        if self._cached_frame is not None:
            return self._cached_frame
        w, h = self.resize_wh if self.resize_wh else (self.width, self.height)
        return np.zeros((h, w, 3), dtype=np.uint8)

    def release(self) -> None:
        self.cap.release()


def color_for_task(task_id: int) -> tuple[int, int, int]:
    return TASK_COLORS_BGR.get(task_id, (140, 140, 140))


def load_episode_meta(root: Path, episode: int) -> dict:
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text())
    n_eps = int(info["total_episodes"])
    if not (0 <= episode < n_eps):
        raise SystemExit(f"Episode {episode} out of range [0, {n_eps - 1}]")
    tasks = {}
    for line in (meta / "tasks.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            tasks[int(row["task_index"])] = str(row["task"])
    chunk = episode // int(info["chunks_size"])
    pq_path = root / info["data_path"].format(episode_chunk=chunk, episode_index=episode)
    videos = {}
    for vk in (HEAD_KEY, LEFT_KEY, RIGHT_KEY):
        if vk in info["features"]:
            vp = root / info["video_path"].format(episode_chunk=chunk, video_key=vk, episode_index=episode)
            if vp.exists():
                videos[vk] = vp
    return {"info": info, "tasks": tasks, "pq_path": pq_path, "videos": videos, "fps": float(info["fps"])}


def load_labels_and_state(pq_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cols = ["task_index", "observation.state", "action"]
    schema_names = pq.read_schema(pq_path).names
    if ANNOTATION in schema_names:
        cols.append(ANNOTATION)
    table = pq.read_table(pq_path, columns=cols)
    label_col = ANNOTATION if ANNOTATION in table.column_names else "task_index"
    labels = table[label_col].to_numpy(zero_copy_only=False).astype(np.int64)
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    lg_pos, rg_pos = state[:, 14], state[:, 15]
    lg_cmd, rg_cmd = action[:, 18], action[:, 19]
    return labels, lg_pos, rg_pos, lg_cmd, rg_cmd


def compute_segments(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Return list of (start_frame, end_frame_inclusive, task_id) runs."""
    segs: list[tuple[int, int, int]] = []
    n = len(labels)
    s = 0
    for i in range(1, n + 1):
        if i == n or labels[i] != labels[s]:
            segs.append((s, i - 1, int(labels[s])))
            s = i
    return segs


def build_timeline_strip(labels: np.ndarray, width: int, height: int = 28) -> np.ndarray:
    """Pre-render the episode's color-coded stage bar once."""
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    n = len(labels)
    if n == 0:
        return strip
    xs = np.linspace(0, n - 1, width).round().astype(int)
    sampled = labels[xs]
    for x in range(width):
        strip[:, x] = color_for_task(int(sampled[x]))
    for x in np.flatnonzero(np.diff(sampled) != 0):
        strip[:, x] = (20, 20, 20)
    return strip


def render_frame(
    idx: int,
    head_stream: VideoStream,
    left_stream: VideoStream | None,
    right_stream: VideoStream | None,
    labels: np.ndarray,
    tasks: dict[int, str],
    segs: list[tuple[int, int, int]],
    seg_of_frame: np.ndarray,
    lg_pos: np.ndarray,
    rg_pos: np.ndarray,
    lg_cmd: np.ndarray,
    rg_cmd: np.ndarray,
    timeline_strip: np.ndarray,
    episode: int,
    fps: float,
    speed: float,
    paused: bool,
    show_wrists: bool,
) -> np.ndarray:
    n = len(labels)
    head = head_stream.get(idx)
    h_head = head.shape[0]

    if show_wrists and left_stream is not None and right_stream is not None:
        lf = left_stream.get(idx)
        rf = right_stream.get(idx)
        side = np.vstack([lf, rf])
        cv2.putText(side, "LEFT WRIST", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            side, "RIGHT WRIST", (8, lf.shape[0] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )
        body = np.hstack([head, side])
    else:
        body = head.copy()

    w_tot = body.shape[1]
    banner_h = 74
    bar_h = timeline_strip.shape[0]
    footer_h = 24
    canvas = np.zeros((banner_h + h_head + bar_h + footer_h, w_tot, 3), dtype=np.uint8)

    task_id = int(labels[idx])
    task_name = tasks.get(task_id, f"task_{task_id}")
    col = color_for_task(task_id)
    canvas[:banner_h] = (28, 28, 32)
    cv2.rectangle(canvas, (0, 0), (14, banner_h), col, -1)
    cv2.rectangle(canvas, (22, 8), (74, 42), col, -1)
    cv2.putText(canvas, f"{task_id:2d}", (29, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, task_name, (86, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)

    seg_i = int(seg_of_frame[idx])
    seg_s, seg_e, _ = segs[seg_i]
    l_state = "C" if lg_cmd[idx] > 0.5 else "O"
    r_state = "C" if rg_cmd[idx] > 0.5 else "O"
    status = "PAUSED" if paused else f"{speed:.1f}x"
    info_line = (
        f"ep {episode} | frame {idx}/{n - 1} ({idx / fps:6.2f}s / {n / fps:.1f}s) | "
        f"seg {seg_i + 1}/{len(segs)} [{seg_s}..{seg_e}] | "
        f"L:{lg_pos[idx]:.2f}({l_state}) R:{rg_pos[idx]:.2f}({r_state}) | {status}"
    )
    cv2.putText(canvas, info_line, (24, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 205, 210), 1, cv2.LINE_AA)

    canvas[banner_h : banner_h + h_head] = body

    y_bar = banner_h + h_head
    strip = timeline_strip if timeline_strip.shape[1] == w_tot else cv2.resize(timeline_strip, (w_tot, bar_h))
    canvas[y_bar : y_bar + bar_h] = strip
    px = int(round(idx / max(1, n - 1) * (w_tot - 1)))
    cv2.line(canvas, (px, y_bar), (px, y_bar + bar_h - 1), (255, 255, 255), 2)

    y_foot = y_bar + bar_h
    canvas[y_foot:] = (20, 20, 24)
    cv2.putText(
        canvas,
        "Space:Play/Pause  ,/.:+-1f  a/d:+-1s  w/s:+-5s  n/p:Next/Prev label  1-4:Speed  h:Wrists  Click bar:Seek  q:Quit",
        (10, y_foot + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (170, 170, 175),
        1,
        cv2.LINE_AA,
    )
    return canvas


def export_video(
    out_path: Path,
    head_stream: VideoStream,
    left_stream: VideoStream | None,
    right_stream: VideoStream | None,
    labels: np.ndarray,
    tasks: dict[int, str],
    segs: list[tuple[int, int, int]],
    seg_of_frame: np.ndarray,
    lg_pos: np.ndarray,
    rg_pos: np.ndarray,
    lg_cmd: np.ndarray,
    rg_cmd: np.ndarray,
    episode: int,
    fps: float,
    start_frame: int,
    end_frame: int,
    stride: int,
    show_wrists: bool,
) -> None:
    import av  # Lazy import so live OpenCV Qt5 playback never loads PyAV's conflicting shared libs

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w_tot = head_stream.width + (240 if (show_wrists and left_stream and right_stream) else 0)
    timeline_strip = build_timeline_strip(labels, w_tot)
    sample = render_frame(
        start_frame, head_stream, left_stream, right_stream, labels, tasks, segs, seg_of_frame,
        lg_pos, rg_pos, lg_cmd, rg_cmd, timeline_strip, episode, fps, 1.0, False, show_wrists,
    )
    out_h, out_w = sample.shape[:2]
    out_fps = max(1, int(round(fps / stride)))

    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=out_fps)
        stream.width = out_w
        stream.height = out_h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "fast"}

        indices = range(start_frame, end_frame, stride)
        for idx in indices:
            bgr = render_frame(
                idx, head_stream, left_stream, right_stream, labels, tasks, segs, seg_of_frame,
                lg_pos, rg_pos, lg_cmd, rg_cmd, timeline_strip, episode, fps, 1.0, False, show_wrists,
            )
            vf = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    print(f"Saved {out_path} ({len(range(start_frame, end_frame, stride))} frames @ {out_fps} fps, {out_w}x{out_h})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="LeRobot v2.1 dataset folder (e.g. data/galbot_gr00t_v21)")
    ap.add_argument("episode", type=int, help="Episode index to play (0..N-1)")
    ap.add_argument("--speed", type=float, default=1.0, help="Initial playback speed multiplier [1.0]")
    ap.add_argument("--start-frame", type=int, default=0, help="Start frame index [0]")
    ap.add_argument("--end-frame", type=int, default=None, help="End frame index (exclusive, for --out)")
    ap.add_argument("--start-task", type=int, default=None, help="Jump initial frame to first frame of this task_index")
    ap.add_argument("--head-only", action="store_true", help="Show only the head camera")
    ap.add_argument("--out", type=Path, default=None, help="Export overlaid video to MP4 instead of opening a window")
    ap.add_argument("--stride", type=int, default=1, help="Frame stride when exporting with --out [1]")
    args = ap.parse_args()

    meta = load_episode_meta(args.dataset.resolve(), args.episode)
    tasks, fps = meta["tasks"], meta["fps"]
    labels, lg_pos, rg_pos, lg_cmd, rg_cmd = load_labels_and_state(meta["pq_path"])
    n = len(labels)
    segs = compute_segments(labels)
    seg_of_frame = np.empty(n, dtype=np.int32)
    for si, (s0, s1, _) in enumerate(segs):
        seg_of_frame[s0 : s1 + 1] = si
    transitions = [s0 for s0, _, _ in segs]

    print(f"Episode {args.episode}: {n} frames ({n / fps:.1f}s @ {fps:.0f} fps), {len(segs)} label segments")
    for s0, s1, k in segs:
        print(f"  {s0:5d}..{s1:5d} ({(s1 - s0 + 1) / fps:5.2f}s): [{k:2d}] {tasks.get(k, '?')}")

    start_idx = max(0, min(n - 1, args.start_frame))
    if args.start_task is not None:
        hits = np.flatnonzero(labels == args.start_task)
        if len(hits):
            start_idx = int(hits[0])
        else:
            print(f"Warning: task {args.start_task} not present in episode {args.episode}; starting at {start_idx}")
    end_idx = n if args.end_frame is None else max(start_idx + 1, min(n, args.end_frame))

    if HEAD_KEY not in meta["videos"]:
        raise SystemExit(f"Missing head video for episode {args.episode}")

    head_stream = VideoStream(meta["videos"][HEAD_KEY])
    show_wrists = not args.head_only and LEFT_KEY in meta["videos"] and RIGHT_KEY in meta["videos"]
    wrist_wh = (240, head_stream.height // 2)
    left_stream = VideoStream(meta["videos"][LEFT_KEY], resize_wh=wrist_wh) if show_wrists else None
    right_stream = VideoStream(meta["videos"][RIGHT_KEY], resize_wh=wrist_wh) if show_wrists else None

    try:
        if args.out is not None:
            export_video(
                args.out, head_stream, left_stream, right_stream, labels, tasks, segs, seg_of_frame,
                lg_pos, rg_pos, lg_cmd, rg_cmd, args.episode, fps, start_idx, end_idx, max(1, args.stride), show_wrists,
            )
            return 0

        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise SystemExit("No DISPLAY/WAYLAND_DISPLAY set. Pass --out video.mp4 to export headless.")

        win = f"Episode {args.episode} - {args.dataset.name}"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

        idx = start_idx
        speed = max(0.25, args.speed)
        paused = False
        timeline_full = build_timeline_strip(labels, head_stream.width + 240)
        timeline_head = build_timeline_strip(labels, head_stream.width)

        seek_state = {
            "dragging": False,
            "w": head_stream.width + (240 if show_wrists else 0),
            "y0": 74 + head_stream.height,
        }

        def on_mouse(event, x, y, _flags, _param):
            nonlocal idx
            if event == cv2.EVENT_LBUTTONDOWN and y >= seek_state["y0"]:
                seek_state["dragging"] = True
            elif event == cv2.EVENT_LBUTTONUP:
                seek_state["dragging"] = False
            if seek_state["dragging"]:
                idx = int(np.clip(round(x / max(1, seek_state["w"] - 1) * (n - 1)), 0, n - 1))

        cv2.setMouseCallback(win, on_mouse)

        last_t = time.perf_counter()
        accum = 0.0
        last_render_key: tuple | None = None

        while True:
            strip = timeline_full if (show_wrists and left_stream and right_stream) else timeline_head
            seek_state["w"] = strip.shape[1]
            render_key = (idx, speed, paused, show_wrists)
            if render_key != last_render_key:
                canvas = render_frame(
                    idx, head_stream, left_stream, right_stream, labels, tasks, segs, seg_of_frame,
                    lg_pos, rg_pos, lg_cmd, rg_cmd, strip, args.episode, fps, speed, paused, show_wrists,
                )
                cv2.imshow(win, canvas)
                last_render_key = render_key

            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
                last_t = time.perf_counter()
                accum = 0.0
            elif key == ord("."):
                paused = True
                idx = min(n - 1, idx + 1)
            elif key == ord(","):
                paused = True
                idx = max(0, idx - 1)
            elif key in (ord("d"), 83):
                idx = min(n - 1, idx + int(fps))
            elif key in (ord("a"), 81):
                idx = max(0, idx - int(fps))
            elif key == ord("w"):
                idx = min(n - 1, idx + int(5 * fps))
            elif key == ord("s"):
                idx = max(0, idx - int(5 * fps))
            elif key == ord("n"):
                nxt = [t for t in transitions if t > idx]
                if nxt:
                    idx = nxt[0]
            elif key == ord("p"):
                prv = [t for t in transitions if t < idx]
                if prv:
                    idx = prv[-1]
            elif key == ord("1"):
                speed = 0.5
            elif key == ord("2"):
                speed = 1.0
            elif key == ord("3"):
                speed = 2.0
            elif key == ord("4"):
                speed = 4.0
            elif key == ord("h") and left_stream and right_stream:
                show_wrists = not show_wrists

            now = time.perf_counter()
            if not paused and not seek_state["dragging"]:
                accum += (now - last_t) * fps * speed
                step = int(accum)
                if step > 0:
                    accum -= step
                    idx = min(n - 1, idx + step)
                    if idx >= n - 1:
                        paused = True
            last_t = now

            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyAllWindows()
    finally:
        head_stream.release()
        if left_stream is not None:
            left_stream.release()
        if right_stream is not None:
            right_stream.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
