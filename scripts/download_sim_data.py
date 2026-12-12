# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.30"]
# ///
"""Download selected batches of the raw ChamberService demonstrations from a Hugging Face dataset.

    uv run scripts/download_sim_data.py --repo OWNER/NAME                     # batch2 (default)
    uv run scripts/download_sim_data.py --repo OWNER/NAME --dry-run           # sizes only
    uv run scripts/download_sim_data.py --repo OWNER/NAME --batches batch4 --sample 5

The dataset id is not stored in this repo: pass --repo or set SIM_DATA_REPO. Log in first if the
dataset needs it (hf auth login).

Each episode is one archive, Roco_ChamberTask/<batch>/ChamberServiceTask_<id>.tar.gz. They land in
OUT/Roco_ChamberTask/<batch>/ (OUT default: data/sim_raw, gitignored) and stay packed:
scripts/convert_dataset.py and scripts/compute_stage_flags.py read the archives directly, with
INPUT_DIR = OUT/Roco_ChamberTask.

Which batches (measured from the dataset listing):
  batch2  227 episodes, 17 GB    HDF5 with per-step sim states (robot, lid hinge, parts, sponge) and
                                 no camera frames; galbot.zip holds the videos. Enough for the RL
                                 work: stage start states, reward calibration, stage timing.
  batch1  173 episodes, 490 GB   camera frames inside the HDF5. Only needed to re-convert imitation
  batch3  200 episodes, 517 GB   training data; GR00T training uses the already-converted dataset
  batch4  300 episodes, 606 GB   (docs/training.md). --sample N takes a few to compare formats.

--sample N takes the N smallest archives of each batch (deterministic, cheapest). Downloads resume:
files already complete are skipped. Before downloading it checks that OUT's disk has room.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = "Roco_ChamberTask"


def main(argv: list[str]) -> int:
    repo_dir = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=os.environ.get("SIM_DATA_REPO"),
                    help="Hugging Face dataset id (or set SIM_DATA_REPO)")
    ap.add_argument("--batches", nargs="+", default=["batch2"], help="default: batch2")
    ap.add_argument("--sample", type=int, default=0, help="only the N smallest archives per batch")
    ap.add_argument("--out", type=Path, default=repo_dir / "data" / "sim_raw")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded and stop")
    args = ap.parse_args(argv[1:])
    if not args.repo:
        ap.error("pass --repo OWNER/NAME or set SIM_DATA_REPO")

    api = HfApi()
    wanted: list[tuple[str, int]] = []
    for batch in args.batches:
        files = [(e.path, int(e.size or 0))
                 for e in api.list_repo_tree(args.repo, path_in_repo=f"{ROOT}/{batch}", repo_type="dataset")
                 if getattr(e, "size", None) is not None and e.path.endswith((".tar.gz", ".tgz", ".tar"))]
        if not files:
            print(f"{batch}: no archives found under {ROOT}/{batch}", file=sys.stderr)
            return 1
        files.sort(key=lambda f: (f[1], f[0]) if args.sample else f[0])
        chosen = files[: args.sample] if args.sample else files
        size = sum(s for _, s in chosen)
        print(f"{batch}: {len(chosen)} of {len(files)} archives, {size / 1e9:.1f} GB")
        wanted += chosen

    out = args.out.resolve()
    todo = [(p, s) for p, s in wanted if not ((out / p).is_file() and (out / p).stat().st_size == s)]
    need = sum(s for _, s in todo)
    print(f"total {len(wanted)} archives, {sum(s for _, s in wanted) / 1e9:.1f} GB; "
          f"to download {len(todo)} ({need / 1e9:.1f} GB) into {out / ROOT}")
    if args.dry_run or not todo:
        return 0

    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    if need * 1.05 > free:
        print(f"not enough space: need {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free on {out}", file=sys.stderr)
        return 1

    snapshot_download(args.repo, repo_type="dataset", local_dir=out,
                      allow_patterns=[p for p, _ in todo], max_workers=args.workers)
    bad = [p for p, s in wanted if not ((out / p).is_file() and (out / p).stat().st_size == s)]
    if bad:
        print(f"{len(bad)} archives incomplete, run again to resume: {bad[:3]}", file=sys.stderr)
        return 1
    print(f"done: INPUT_DIR for the converter and compute_stage_flags.py is {out / ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
