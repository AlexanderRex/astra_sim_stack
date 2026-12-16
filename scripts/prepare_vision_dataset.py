"""Build the frame cache of the vision event classifier: 5 Hz camera frames + label rows per episode.

    python3 scripts/prepare_vision_dataset.py --dataset DATASET --labels LABELS --out CACHE [--workers 8]
    python3 scripts/prepare_vision_dataset.py --refresh-labels --labels LABELS --out CACHE

DATASET   the LeRobot v2.1 dataset of convert_dataset.py (meta/info.json, meta/conversion.json, videos/)
LABELS    the output of build_vision_labels.py (<batch>/<case>.npz + .json, meta.json)
CACHE     the frame cache to write or extend (layout: src/astra/vision/dataset.py)

Each episode's three videos are decoded once; the frames on the classifier's 5 Hz ticks are resized as the
runtime resizes them (VISION_IMAGE_HW, OpenCV area) and stored with the label rows of the same HDF5 steps.
Frames are matched to HDF5 steps with the converter's WORK_DIR/cases/<batch>/<case>/source_steps.npy
(--work-dir, default DATASET.work next to the dataset); without it only episodes that cover a contiguous
step range are used. Episodes already in the cache are skipped (--overwrite rebuilds them), so the script
can be rerun as more data arrives. Results per episode: CACHE/prepare_report.json.

Size: about 0.5 MB per frame raw, 60-100 KB as JPEG (default, quality 95), i.e. ~30-60 MB per minute of
demonstration per offset. --offsets 0 5 caches a second 5 Hz phase of every episode (2× the frames).

--refresh-labels rewrites only the label rows of the cached sequences (after a new label version), without
decoding any video.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "third_party" / "task_repo"):   # astra.schema imports robofinals
    sys.path.insert(0, str(_p))

from astra.vision.dataset import PrepareOptions, prepare_cache, refresh_labels  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, help="required unless --refresh-labels")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=None, help="converter work directory [DATASET.work]")
    ap.add_argument("--rate-hz", type=float, default=5.0, help="classifier rate (must divide the dataset fps)")
    ap.add_argument("--offsets", type=int, nargs="+", default=[0], help="phases of the kept steps, in steps")
    ap.add_argument("--image-format", choices=("jpg", "raw"), default="jpg")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--episodes", type=int, nargs="*", default=None, help="only these episode indices")
    ap.add_argument("--batch-override", default=None, help="store sequences under this batch name (e.g. val_batch4)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true", help="rebuild sequences already in the cache")
    ap.add_argument("--refresh-labels", action="store_true", help="only rewrite the label rows of the cache")
    a = ap.parse_args()
    if a.refresh_labels:
        r = refresh_labels(a.out, a.labels)
        print(f"label rows of {r['sequences']} sequences rewritten (label version {r['label_version']})")
        return
    if a.dataset is None:
        ap.error("--dataset is required (unless --refresh-labels)")
    opts = PrepareOptions(rate_hz=a.rate_hz, offsets=tuple(a.offsets), image_format=a.image_format,
                          jpeg_quality=a.jpeg_quality, overwrite=a.overwrite)
    s = prepare_cache(a.dataset, a.labels, a.out, opts, work_dir=a.work_dir, workers=a.workers, episodes=a.episodes,
                      batch_override=a.batch_override)
    print(f"{s['ok']} episodes written, {s['exists']} already cached, {s['failed']} failed, "
          f"{len(s['skipped'])} without labels; cache: {s['sequences_in_cache']} sequences, "
          f"{s['frames_in_cache']} frames ({s['env_frame_xyz_masked']} with object positions masked: not in the "
          f"base frame). Report: {a.out / 'prepare_report.json'}")
    if s["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
