"""Training data of the vision event classifier: the frame cache, the train / val split and the windows.

Pipeline (scripts under ``scripts/``)::

    LeRobot dataset (convert_dataset.py) ──┐
    labels (build_vision_labels.py) ───────┴→ prepare_vision_dataset.py → frame cache
    frame cache → train_vision_classifier.py → run directory → exported runtime checkpoint
    frame cache + run directory or checkpoint → eval_vision_classifier.py → report

The videos are decoded once, here: random access into H.264 is slow, and the classifier sees only every
10th frame (5 Hz). The cache holds, per sequence, the camera frames already resized the way the runtime
resizes them (``resize_image``, area, RGB) and the label rows of those frames.

Frame cache (CACHE/)::

    meta.json                          format, fps, stride, rate_hz, image_hw, vocabularies, sequences
    prepare_report.json                the last prepare run: one record per episode (ok / exists / failed)
    seq/<batch>__<case>__o<offset>/    one 5 Hz sequence of one episode
        <camera>.jpgs + <camera>.off.npy   JPEG blob (uint8) and N + 1 byte offsets  (image_format "jpg")
        <camera>.npy                       (N, H, W, 3) uint8 RGB                     (image_format "raw")
        labels.npz                         label rows of build_vision_labels.py at the kept frames, with
                                           proprio (N, 39), step (N,) HDF5 step and frame (N,) LeRobot frame
        seq.json                           the sequence's entry in meta.json

Alignment: LeRobot frame i of an episode is HDF5 step ``source_steps[i]`` (the converter's
``WORK_DIR/cases/<batch>/<case>/source_steps.npy``). Without that file the episode must cover a contiguous
step range (``first_hdf5_step`` … ``last_hdf5_step`` of ``meta/conversion.json``), else it is skipped.
The label files have one row per HDF5 step. A sequence keeps the frames whose HDF5 step ≡ offset
(mod stride), stride = fps / rate_hz (offset 0: steps 0, 10, 20, …). More offsets give more sequences of
the same episode, at other phases; they share the case, so they always fall in the same split. Where a
step is missing (a zip-sourced case with dropped rows) the sequence has a gap: frame ages come from the
steps, as the runtime's come from the ticks.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
import traceback
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from astra.adapter.views import VISION_IMAGE_HW, resize_image
from astra.types import (
    CONTACT_NAMES,
    OBJECT_STATE_CLASSES,
    OUTCOME_CHECKS,
    VISION_OBJECTS,
    VISION_PROPRIO_DIM,
    WIPE_STEPS,
    Phase,
    Stage,
)

log = logging.getLogger(__name__)

CACHE_FORMAT = "astra-vision-cache/1"
CAMERAS: tuple[str, ...] = tuple(VISION_IMAGE_HW)
# Label keys of build_vision_labels.py kept in the cache: the ones the losses use (visible / visible_mask once
# the labels have them) and wipe_done, which only the evaluation uses (the WipeTracker reference).
LABEL_KEYS: tuple[str, ...] = ("stage", "phase", "progress", "outcome_ok", "lid_angle", "lid_shut", "object_state",
                               "grasped", "contact", "wipe_step", "wipe_done", "object_xyz", "xyz_mask", "visible",
                               "visible_mask", "aux_valid")
# LeRobot video key of each camera when meta/modality.json lacks it (convert_dataset.py CAMERAS).
DEFAULT_VIDEO_KEYS: dict[str, str] = {
    "head": "observation.images.first_person_camera_rgb",
    "left_wrist": "observation.images.left_hand_camera_rgb",
    "right_wrist": "observation.images.right_hand_camera_rgb",
}
# Cache options that must not change between prepare runs into the same directory.
FIXED_OPTIONS = ("fps", "stride", "rate_hz", "image_format", "interpolation")


# ====================================================================== vocabularies
def runtime_vocab() -> dict[str, Any]:
    """Label vocabularies of this runtime, as build_vision_labels.py writes them into its meta.json."""
    return {
        "objects": list(VISION_OBJECTS),
        "object_state_classes": {k: list(v) for k, v in OBJECT_STATE_CLASSES.items()},
        "outcome_checks": list(OUTCOME_CHECKS),
        "contacts": list(CONTACT_NAMES),
        "wipe_steps": list(WIPE_STEPS),
        "phases": [p.name for p in Phase],
        "stages": [s.name for s in Stage],
    }


def check_vocab(meta: dict[str, Any], source: str) -> None:
    """Raise ValueError when ``meta`` (labels or cache) has other vocabularies than the runtime."""
    for key, want in runtime_vocab().items():
        if key == "stages":       # names may differ (labels spell them out); only the count matters
            got = meta.get(key)
            if got is not None and len(got) != len(want):
                raise ValueError(f"{source}: {len(got)} stages, the runtime has {len(want)}")
            continue
        if meta.get(key) != want:
            raise ValueError(f"{source}: {key} = {meta.get(key)!r}, the runtime has {want!r}")


# ====================================================================== image storage
def encode_image(rgb: np.ndarray, image_format: str, quality: int) -> np.ndarray:
    """RGB HWC uint8 → what the cache stores: the array itself (raw) or JPEG bytes (jpg)."""
    if image_format == "raw":
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    import cv2

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.reshape(-1)


def write_images(seq_dir: Path, cam: str, frames: list[np.ndarray], image_format: str) -> None:
    if image_format == "raw":
        np.save(seq_dir / f"{cam}.npy", np.stack(frames))
        return
    off = np.zeros(len(frames) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(f) for f in frames])
    np.concatenate(frames).astype(np.uint8).tofile(seq_dir / f"{cam}.jpgs")
    np.save(seq_dir / f"{cam}.off.npy", off)


class FrameStore:
    """Camera frames of one cached sequence. Files open lazily, so each DataLoader worker maps its own.

    Attributes:
        root: sequence directory.
        image_format: "jpg" or "raw".
    """

    def __init__(self, root: Path, image_format: str) -> None:
        if image_format not in ("jpg", "raw"):
            raise ValueError(f"unknown image format {image_format!r}")
        self.root = Path(root)
        self.image_format = image_format
        self._maps: dict[str, Any] = {}

    def __getstate__(self) -> dict[str, Any]:      # memory maps stay in the process that opened them
        return {"root": self.root, "image_format": self.image_format, "_maps": {}}

    def _open(self, cam: str) -> Any:
        m = self._maps.get(cam)
        if m is None:
            if self.image_format == "raw":
                m = np.load(self.root / f"{cam}.npy", mmap_mode="r")
            else:
                m = (np.memmap(self.root / f"{cam}.jpgs", dtype=np.uint8, mode="r"), np.load(self.root / f"{cam}.off.npy"))
            self._maps[cam] = m
        return m

    def get(self, cam: str, idx: Iterable[int]) -> np.ndarray:
        """Frames ``idx`` of camera ``cam`` → (len, H, W, 3) uint8 RGB."""
        idx = np.asarray(list(idx) if not isinstance(idx, np.ndarray) else idx, dtype=np.int64)
        m = self._open(cam)
        if self.image_format == "raw":
            return np.asarray(m[idx])
        import cv2

        blob, off = m
        h, w = VISION_IMAGE_HW[cam]
        out = np.empty((len(idx), h, w, 3), dtype=np.uint8)
        for j, i in enumerate(idx):
            bgr = cv2.imdecode(np.asarray(blob[off[i]:off[i + 1]]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"{self.root}: frame {i} of {cam} does not decode")
            out[j] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return out


# ====================================================================== cached sequences
@dataclass
class CachedSequence:
    """One cached 5 Hz sequence.

    Attributes:
        name: directory name under ``seq/``.
        batch / case: source case; ``key`` = "batch/case" (the unit of the split).
        episode: LeRobot episode index when the cache was built.
        offset: phase of the kept HDF5 steps (step ≡ offset mod stride).
        steps: (N,) HDF5 step of each frame (frame ages come from these).
        proprio: (N, 39) raw proprio input of each frame.
        labels: label arrays, (N, ...) each, keys of ``LABEL_KEYS``.
        store: the camera frames.
    """

    name: str
    batch: str
    case: str
    episode: int
    offset: int
    steps: np.ndarray
    proprio: np.ndarray
    labels: dict[str, np.ndarray]
    store: FrameStore

    @property
    def key(self) -> str:
        return case_key(self.batch, self.case)

    def __len__(self) -> int:
        return len(self.steps)


def case_key(batch: str, case: str) -> str:
    return f"{batch}/{case}"


def seq_name(batch: str, case: str, offset: int) -> str:
    return f"{batch}__{case}__o{offset}"


class FrameCache:
    """Reader of a frame cache directory (see the module docstring).

    Attributes:
        root: cache directory.
        meta: parsed meta.json.
        fps: rate of the source dataset (control ticks per second, 50).
        stride: source frames between two cached frames (fps / rate_hz).
        rate_hz: classifier rate (5).
        image_format: "jpg" or "raw".
        entries: meta.json ``sequences``: one dict per sequence.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        path = self.root / "meta.json"
        if not path.is_file():
            raise FileNotFoundError(f"no frame cache at {self.root} (run scripts/prepare_vision_dataset.py)")
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("format") != CACHE_FORMAT:
            raise ValueError(f"frame cache {self.root}: format {meta.get('format')!r}, expected {CACHE_FORMAT!r}")
        try:
            check_vocab(meta, f"frame cache {self.root}")
        except ValueError as exc:
            raise ValueError(f"{exc} (labels changed: rebuild the label rows with "
                             "scripts/prepare_vision_dataset.py --refresh-labels)") from exc
        hw = {k: list(v) for k, v in VISION_IMAGE_HW.items()}
        if meta.get("image_hw") != hw:
            raise ValueError(f"frame cache {self.root}: image_hw {meta.get('image_hw')}, the runtime uses {hw}")
        self.meta = meta
        self.fps = float(meta["fps"])
        self.stride = int(meta["stride"])
        self.rate_hz = float(meta["rate_hz"])
        self.image_format = str(meta["image_format"])
        self.entries: list[dict[str, Any]] = list(meta.get("sequences", []))

    def cases(self) -> list[str]:
        return sorted({case_key(e["batch"], e["case"]) for e in self.entries})

    def load(self, cases: Iterable[str] | None = None, max_sequences: int | None = None) -> list[CachedSequence]:
        """Sequences of ``cases`` ("batch/case"; None = all), labels in memory, frames on disk."""
        wanted = None if cases is None else set(cases)
        out = []
        for e in self.entries:
            if wanted is not None and case_key(e["batch"], e["case"]) not in wanted:
                continue
            d = self.root / "seq" / e["name"]
            with np.load(d / "labels.npz") as z:
                labels = {k: z[k] for k in LABEL_KEYS if k in z.files}
                steps, proprio = z["step"].astype(np.int64), z["proprio"].astype(np.float32)
            out.append(CachedSequence(e["name"], e["batch"], e["case"], int(e["episode"]), int(e["offset"]),
                                      steps, proprio, labels, FrameStore(d, self.image_format)))
            if max_sequences and len(out) >= max_sequences:
                break
        return out


# ====================================================================== split
def split_cases(keys: Iterable[str], val_frac: float, seed: int = 0,
                val_batches: Iterable[str] = ()) -> dict[str, list[str]]:
    """Train / val cases ("batch/case"). A case is in val when its batch is in ``val_batches`` or the hash
    of (seed, case) falls below ``val_frac``. Depends only on the case itself, so the split of a case does
    not change when more cases arrive."""
    held = set(val_batches)
    out: dict[str, list[str]] = {"train": [], "val": []}
    for k in sorted(set(keys)):
        h = int(hashlib.sha1(f"{seed}:{k}".encode()).hexdigest()[:12], 16) / float(16 ** 12)
        out["val" if k.split("/", 1)[0] in held or h < val_frac else "train"].append(k)
    return out


def proprio_stats(sequences: list[CachedSequence]) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of the raw proprio over all frames (the frame encoder's input statistics)."""
    p = np.concatenate([s.proprio for s in sequences]).astype(np.float64)
    return p.mean(0).astype(np.float32), p.std(0).astype(np.float32)


# ====================================================================== training windows
def window_sample(seq: CachedSequence, end: int, window: int, fps: float) -> dict[str, Any]:
    """Frames ``end - window + 1 … end`` of ``seq`` (oldest first), front-padded before the sequence start.

    Returns tensors: images {camera: (T, H, W, 3) uint8}, proprio (T, 39), ages (T,) seconds before frame
    ``end`` (0 where padded, as the runtime's feature cache), valid (T,) bool, labels {key: (T, ...)}."""
    import torch

    idx = np.arange(end - window + 1, end + 1)
    valid = idx >= 0
    idxc = np.maximum(idx, 0)
    images = {}
    for cam, (h, w) in VISION_IMAGE_HW.items():
        x = np.zeros((window, h, w, 3), dtype=np.uint8)
        x[valid] = seq.store.get(cam, idxc[valid])
        images[cam] = torch.from_numpy(x)

    def rows(a: np.ndarray) -> Any:
        r = a[idxc].copy()
        r[~valid] = 0
        return torch.from_numpy(r)

    ages = np.where(valid, (seq.steps[end] - seq.steps[idxc]) / fps, 0.0).astype(np.float32)
    return {"images": images, "proprio": rows(seq.proprio), "ages": torch.from_numpy(ages),
            "valid": torch.from_numpy(valid), "labels": {k: rows(v) for k, v in seq.labels.items()}}


class WindowDataset:
    """Training windows of T cached frames (a torch ``Dataset``: ``__len__`` / ``__getitem__``).

    Each epoch (``set_epoch``, before the DataLoader iterator is made) tiles every sequence with
    non-overlapping windows from a random shift and shuffles them, so every frame is encoded about once per
    epoch. With dense supervision each frame then gives one supervised output, computed from the frames
    before it in the window, as the runtime computes it.

    Attributes:
        sequences: the cached sequences.
        window: frames per window (T).
        fps: source rate, for the ages.
        items: (n, 2) int64 (sequence index, last frame) of the current epoch.
    """

    def __init__(self, sequences: list[CachedSequence], window: int, fps: float, seed: int = 0) -> None:
        self.sequences = sequences
        self.window = int(window)
        self.fps = float(fps)
        self.seed = int(seed)
        self.items = np.zeros((0, 2), dtype=np.int64)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng([self.seed, int(epoch)])
        parts = []
        for si, s in enumerate(self.sequences):
            n = len(s)
            ends = np.arange(min(int(rng.integers(0, self.window)), n - 1), n, self.window)
            parts.append(np.stack([np.full(len(ends), si), ends], 1))
        self.items = rng.permutation(np.concatenate(parts)) if parts else np.zeros((0, 2), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        si, end = self.items[i]
        return window_sample(self.sequences[int(si)], int(end), self.window, self.fps)


def worker_init(_: int) -> None:
    """DataLoader worker: one OpenCV thread (the workers already run in parallel)."""
    import cv2

    cv2.setNumThreads(1)


# ====================================================================== building the cache
@dataclass
class PrepareOptions:
    """Options of a prepare run. ``fps`` comes from the dataset's meta/info.json."""

    fps: float = 50.0
    rate_hz: float = 5.0
    offsets: tuple[int, ...] = (0,)
    image_format: str = "jpg"
    jpeg_quality: int = 95
    interpolation: str = "area"
    overwrite: bool = False

    @property
    def stride(self) -> int:
        return stride_of(self.fps, self.rate_hz)


def stride_of(fps: float, rate_hz: float) -> int:
    stride = round(fps / rate_hz)
    if stride < 1 or abs(stride * rate_hz - fps) > 1e-6:
        raise ValueError(f"rate {rate_hz} Hz does not divide the dataset's {fps} fps")
    return stride


def decode_video(path: Path, keep: set[int], on_frame: Callable[[int, np.ndarray], None]) -> int:
    """Decode every frame of ``path`` in order, call ``on_frame(index, rgb HWC uint8)`` for the indices in
    ``keep``; returns the number of frames. PyAV (as the converter) when installed, else OpenCV."""
    try:
        import av
    except ImportError:
        av = None
    n = 0
    if av is not None:
        with av.open(str(path)) as c:
            stream = c.streams.video[0]
            stream.thread_type = "AUTO"
            for frame in c.decode(stream):
                if n in keep:
                    on_frame(n, frame.to_ndarray(format="rgb24"))
                n += 1
        return n
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    try:
        while True:
            if n in keep:
                ok, bgr = cap.read()
                if not ok:
                    break
                on_frame(n, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            elif not cap.grab():
                break
            n += 1
    finally:
        cap.release()
    return n


def camera_video_keys(dataset: Path) -> dict[str, str]:
    """Camera name (``VISION_IMAGE_HW``) → LeRobot video key, from meta/modality.json when present."""
    keys = dict(DEFAULT_VIDEO_KEYS)
    path = dataset / "meta" / "modality.json"
    if path.is_file():
        video = json.loads(path.read_text(encoding="utf-8")).get("video", {})
        keys.update({cam: v["original_key"] for cam, v in video.items() if cam in keys and "original_key" in v})
    return keys


def episode_jobs(dataset: Path, labels: Path, work_dir: Path | None = None,
                 episodes: Iterable[int] | None = None,
                 batch_override: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict]:
    """One job per converted episode that has labels → (jobs, skipped episodes, meta/info.json)."""
    info = json.loads((dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    conv = json.loads((dataset / "meta" / "conversion.json").read_text(encoding="utf-8"))
    video_keys = camera_video_keys(dataset)
    work = Path(work_dir) if work_dir else dataset.with_name(dataset.name + ".work")
    only = None if episodes is None else {int(e) for e in episodes}
    chunks = int(info.get("chunks_size", 1000))
    jobs, skipped = [], []
    for m in conv["episodes_map"]:
        ep, src_batch, case = int(m["episode_index"]), str(m["batch"]), str(m["case"])
        batch = batch_override or src_batch
        if only is not None and ep not in only:
            continue
        lab = labels / batch / f"{case}.npz"
        if not lab.is_file() and batch_override:
            lab = labels / src_batch / f"{case}.npz"
        if not lab.is_file():
            skipped.append({"episode": ep, "batch": batch, "case": case, "reason": "no label file"})
            continue
        cj = lab.with_suffix(".json")
        xyz_frame = json.loads(cj.read_text(encoding="utf-8")).get("xyz_frame", "unknown") if cj.is_file() else "unknown"
        steps_file = work / "cases" / src_batch / case / "source_steps.npy"
        videos = {cam: str(dataset / info["video_path"].format(episode_chunk=ep // chunks, video_key=lk,
                                                              episode_index=ep))
                  for cam, lk in video_keys.items()}
        jobs.append({"episode": ep, "batch": batch, "case": case, "frames": int(m["frames"]),
                     "first": m.get("first_hdf5_step"), "last": m.get("last_hdf5_step"),
                     "hdf5_steps": m.get("hdf5_steps"), "labels": str(lab), "xyz_frame": xyz_frame,
                     "steps_file": str(steps_file) if steps_file.is_file() else None, "videos": videos})
    return jobs, skipped, info


def frame_steps(job: dict[str, Any]) -> tuple[np.ndarray, str]:
    """(LeRobot frame → HDF5 step, where it came from) for one episode job."""
    if job.get("steps_file"):
        steps, source = np.load(job["steps_file"]).astype(np.int64).reshape(-1), "source_steps"
    else:
        first, last = job.get("first"), job.get("last")
        if first is None or last is None or int(last) - int(first) + 1 != job["frames"]:
            raise ValueError("no source_steps.npy and the episode is not a contiguous HDF5 step range "
                             "(pass the converter's work directory with --work-dir)")
        steps, source = np.arange(int(first), int(last) + 1, dtype=np.int64), "contiguous"
    if len(steps) != job["frames"]:
        raise ValueError(f"{len(steps)} source steps for {job['frames']} frames")
    if len(steps) > 1 and np.any(np.diff(steps) <= 0):
        raise ValueError("source steps are not increasing")
    return steps, source


def label_rows(lab: dict[str, np.ndarray], rows: np.ndarray, xyz_frame: str) -> dict[str, np.ndarray]:
    """The cached label arrays of the HDF5 steps ``rows``. Env-frame object positions are masked: they are
    not in the frame the head camera moves with."""
    arrays = {k: lab[k][rows] for k in (*LABEL_KEYS, "proprio") if k in lab}
    if xyz_frame != "base" and "xyz_mask" in arrays:
        arrays["xyz_mask"] = np.zeros_like(arrays["xyz_mask"])
    return arrays


def prepare_episode(job: dict[str, Any], out_root: str, opts_d: dict[str, Any]) -> dict[str, Any]:
    """Decode one episode and write its sequences (one per offset). Runs in a worker process."""
    opts = PrepareOptions(**opts_d)
    root = Path(out_root)
    t0 = time.time()
    rec: dict[str, Any] = {"episode": job["episode"], "batch": job["batch"], "case": job["case"], "status": "failed"}
    try:
        names = {o: seq_name(job["batch"], job["case"], o) for o in opts.offsets}
        done = [root / "seq" / n / "seq.json" for n in names.values()]
        if not opts.overwrite and all(p.is_file() for p in done):
            rec.update(status="exists", sequences=[json.loads(p.read_text(encoding="utf-8")) for p in done])
            return rec
        with np.load(job["labels"]) as z:
            lab = {k: z[k] for k in z.files}
        n_rows = len(lab["stage"])
        if "proprio" not in lab or lab["proprio"].shape[1:] != (VISION_PROPRIO_DIM,):
            raise ValueError(f"label file has no ({VISION_PROPRIO_DIM},) proprio rows")
        if job.get("hdf5_steps") is not None and int(job["hdf5_steps"]) != n_rows and job["frames"] != n_rows:
            raise ValueError(f"labels have {n_rows} rows, the converter read {job['hdf5_steps']} HDF5 steps "
                             "(labels and dataset from different recordings?)")
        if job["frames"] == n_rows and not job.get("steps_file") and (
            job.get("first") is None or job.get("last") is None
            or int(job["last"]) - int(job["first"]) + 1 != job["frames"]
        ):
            steps, source = np.arange(job["frames"], dtype=np.int64), "dataset_frames"
        else:
            steps, source = frame_steps(job)
        if steps[0] < 0 or steps[-1] >= n_rows:
            raise ValueError(f"source steps {steps[0]}..{steps[-1]} outside the {n_rows} label rows")
        keep = {o: np.flatnonzero(steps % opts.stride == o % opts.stride) for o in opts.offsets}
        wanted = set(np.concatenate(list(keep.values())).tolist())
        frames: dict[str, dict[int, np.ndarray]] = {cam: {} for cam in CAMERAS}
        for cam in CAMERAS:
            hw = VISION_IMAGE_HW[cam]

            def on_frame(i: int, rgb: np.ndarray, cam: str = cam, hw: tuple[int, int] = hw) -> None:
                frames[cam][i] = encode_image(resize_image(rgb, hw, opts.interpolation), opts.image_format,
                                              opts.jpeg_quality)

            n = decode_video(Path(job["videos"][cam]), wanted, on_frame)
            if n != job["frames"]:
                raise ValueError(f"{cam}: the video has {n} frames, conversion.json says {job['frames']}")
        seqs = []
        for o, idx in keep.items():
            if idx.size == 0:
                continue
            name = names[o]
            final, tmp = root / "seq" / name, root / "seq" / f".{name}.tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            for cam in CAMERAS:
                write_images(tmp, cam, [frames[cam][i] for i in idx], opts.image_format)
            rows = steps[idx]
            np.savez(tmp / "labels.npz", step=rows.astype(np.int64), frame=idx.astype(np.int64),
                     **label_rows(lab, rows, job["xyz_frame"]))
            entry = {"name": name, "batch": job["batch"], "case": job["case"], "episode": job["episode"],
                     "offset": int(o), "frames": int(idx.size), "first_step": int(rows[0]),
                     "last_step": int(rows[-1]), "gaps": int(np.sum(np.diff(rows) != opts.stride)),
                     "xyz_frame": job["xyz_frame"], "steps_source": source}
            (tmp / "seq.json").write_text(json.dumps(entry), encoding="utf-8")
            shutil.rmtree(final, ignore_errors=True)
            tmp.rename(final)
            seqs.append(entry)
        rec.update(status="ok", sequences=seqs)
    except Exception as exc:  # noqa: BLE001 - reported per episode, the run goes on
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc(limit=3)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def prepare_cache(dataset: str | Path, labels: str | Path, out: str | Path, opts: PrepareOptions | None = None,
                  work_dir: str | Path | None = None, workers: int = 4, episodes: Iterable[int] | None = None,
                  progress: Callable[[str], None] = print, batch_override: str | None = None) -> dict[str, Any]:
    """Build or extend a frame cache; returns the run summary (also in ``prepare_report.json``).

    Incremental: sequences already in ``out`` are kept (``opts.overwrite`` rebuilds them), so the cache can
    grow while the dataset is still arriving.
    """
    dataset, labels, out = Path(dataset), Path(labels), Path(out)
    label_meta = json.loads((labels / "meta.json").read_text(encoding="utf-8"))
    check_vocab(label_meta, f"labels {labels}")
    jobs, skipped, info = episode_jobs(dataset, labels, Path(work_dir) if work_dir else None, episodes,
                                       batch_override=batch_override)
    opts = PrepareOptions(**{**asdict(opts or PrepareOptions()), "fps": float(info["fps"])})
    if float(label_meta.get("fps", opts.fps)) != opts.fps:
        raise ValueError(f"labels at {label_meta.get('fps')} fps, dataset at {opts.fps} fps")
    stride = opts.stride
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    new_fixed = {"fps": opts.fps, "stride": stride, "rate_hz": opts.rate_hz, "image_format": opts.image_format,
                 "interpolation": opts.interpolation}
    if old is not None:
        diff = {k: (old.get(k), v) for k, v in new_fixed.items() if old.get(k) != v}
        if diff:
            raise ValueError(f"cache {out} was built with other options {diff}; use a new output directory")

    progress(f"{len(jobs)} episodes with labels, {len(skipped)} without; stride {stride} "
             f"({opts.rate_hz} Hz of {opts.fps} fps), offsets {list(opts.offsets)}, {opts.image_format}")
    opts_d = asdict(opts)
    recs: list[dict[str, Any]] = []

    def report(r: dict[str, Any]) -> None:
        recs.append(r)
        msg = (f"{len(r.get('sequences', []))} sequence(s), {sum(s['frames'] for s in r.get('sequences', []))} frames"
               if r["status"] != "failed" else r["error"])
        progress(f"[{len(recs)}/{len(jobs)}] ep {r['episode']} {r['batch']}/{r['case']}: {r['status']} {msg}")

    if workers <= 1:
        for j in jobs:
            report(prepare_episode(j, str(out), opts_d))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(prepare_episode, j, str(out), opts_d) for j in jobs]
            for fut in as_completed(futs):
                report(fut.result())

    seqs = {e["name"]: e for e in (old or {}).get("sequences", []) if (out / "seq" / e["name"] / "seq.json").is_file()}
    for r in recs:
        for e in r.get("sequences", []):
            seqs[e["name"]] = e
    meta = {
        "format": CACHE_FORMAT, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), **new_fixed,
        "jpeg_quality": opts.jpeg_quality, "offsets": sorted({*(old or {}).get("offsets", []), *opts.offsets}),
        "image_hw": {k: list(v) for k, v in VISION_IMAGE_HW.items()}, "proprio_dim": VISION_PROPRIO_DIM,
        "label_version": label_meta.get("label_version"), **runtime_vocab(),
        "source": {"dataset": str(dataset.resolve()), "labels": str(labels.resolve()),
                   "work_dir": str(work_dir) if work_dir else None},
        "sequences": sorted(seqs.values(), key=lambda e: e["name"]),
    }
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    failed = [r for r in recs if r["status"] == "failed"]
    summary = {
        "episodes": len(jobs), "ok": sum(r["status"] == "ok" for r in recs),
        "exists": sum(r["status"] == "exists" for r in recs), "failed": len(failed), "skipped": skipped,
        "sequences_in_cache": len(seqs), "frames_in_cache": int(sum(e["frames"] for e in seqs.values())),
        "env_frame_xyz_masked": sum(e["xyz_frame"] != "base" for e in seqs.values()),
        "records": sorted(recs, key=lambda r: r["episode"]),
    }
    (out / "prepare_report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def refresh_labels(out: str | Path, labels: str | Path, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Rewrite the label rows of every cached sequence from ``labels`` (same HDF5 steps), frames untouched.

    For a new label version (build_vision_labels.py --upgrade or a rebuild): no video is decoded."""
    out, labels = Path(out), Path(labels)
    label_meta = json.loads((labels / "meta.json").read_text(encoding="utf-8"))
    check_vocab(label_meta, f"labels {labels}")
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != CACHE_FORMAT:
        raise ValueError(f"frame cache {out}: format {meta.get('format')!r}, expected {CACHE_FORMAT!r}")
    done = 0
    for e in meta.get("sequences", []):
        d = out / "seq" / e["name"]
        with np.load(labels / e["batch"] / f"{e['case']}.npz") as z:
            lab = {k: z[k] for k in z.files}
        with np.load(d / "labels.npz") as z:
            rows, frames = z["step"].astype(np.int64), z["frame"].astype(np.int64)
        if rows.size and rows[-1] >= len(lab["stage"]):
            raise ValueError(f"{e['name']}: cached steps reach {rows[-1]}, the labels have {len(lab['stage'])} rows")
        tmp = d / ".labels.tmp.npz"
        np.savez(tmp, step=rows, frame=frames, **label_rows(lab, rows, e.get("xyz_frame", "base")))
        tmp.replace(d / "labels.npz")
        done += 1
        if done % 50 == 0:
            progress(f"[{done}/{len(meta['sequences'])}] label rows rewritten")
    meta.update(updated=time.strftime("%Y-%m-%dT%H:%M:%S"), label_version=label_meta.get("label_version"),
                **runtime_vocab())
    meta.setdefault("source", {})["labels"] = str(labels.resolve())
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return {"sequences": done, "label_version": meta["label_version"]}
