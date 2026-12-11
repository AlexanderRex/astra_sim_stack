"""Compute GR00T's meta/relative_stats.json in parallel.

GR00T's own generate_rel_stats() (gr00t/data/stats.py) runs one Python loop on one core over every
frame of every episode (~1 min per episode here, about 13 h per relative action key). This script
calls the same per-episode code, RelativeActionLoader.load_relative_actions, in a process pool, and
writes the file with GR00T's own fingerprints, so launch_finetune.py finds the stats up to date and
skips the step. The numbers are the ones GR00T computes (same function, same frames).

Run from the Isaac-GR00T checkout, with its environment, before launch_finetune.py:

    uv run python /path/to/gr00t_relative_stats.py \
        --dataset-path /workspace/data/galbot_gr00t_v21 \
        --modality-config-path /workspace/data/galbot_gr00t_v21/galbot_config.py \
        --workers 16
"""
import argparse
import importlib
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

_LOADER = None


def _init(dataset_path: str, tag_value: str, key: str, config_path: str) -> None:
    global _LOADER
    _register(config_path)
    from gr00t.data.stats import RelativeActionLoader
    from gr00t.data.types import EmbodimentTag

    _LOADER = RelativeActionLoader(dataset_path, EmbodimentTag(tag_value), key)


def _episode(i: int) -> np.ndarray:
    t = _LOADER.load_relative_actions(i)
    return np.stack(t).astype(np.float32) if t else None


def _register(config_path: str) -> None:
    """Register the modality config the way launch_finetune.py does."""
    p = Path(config_path).resolve()
    if str(p.parent) not in sys.path:
        sys.path.append(str(p.parent))
    importlib.import_module(p.stem)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-path", required=True, type=Path)
    ap.add_argument("--modality-config-path", required=True, type=Path)
    ap.add_argument("--embodiment-tag", default="new_embodiment", help="tag value [new_embodiment]")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--force", action="store_true", help="recompute keys whose fingerprint already matches")
    args = ap.parse_args()

    _register(str(args.modality_config_path))
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.stats import (
        LE_ROBOT_REL_STATS_FILENAME,
        STATS_FINGERPRINTS_KEY,
        _compute_relative_action_fingerprint,
        _dump_stats_cache_atomic,
        _load_stats_cache,
    )
    from gr00t.data.types import ActionRepresentation, EmbodimentTag
    from gr00t.data.utils import to_json_serializable

    tag = EmbodimentTag(args.embodiment_tag)
    act = MODALITY_CONFIGS[tag.value]["action"]
    keys = sorted(k for k, c in zip(act.modality_keys, act.action_configs or [])
                  if c.rep == ActionRepresentation.RELATIVE)
    if not keys:
        print("no RELATIVE action keys in this config; nothing to do")
        return 0
    path = args.dataset_path / LE_ROBOT_REL_STATS_FILENAME
    stats = _load_stats_cache(path)
    fps = stats.setdefault(STATS_FINGERPRINTS_KEY, {})
    ctx = get_context("fork")

    for key in keys:
        fp = _compute_relative_action_fingerprint(tag, key)
        if key in stats and fps.get(key) == fp and not args.force:
            print(f"{key}: up to date, skipped")
            continue
        t0 = time.time()
        with ctx.Pool(args.workers, initializer=_init,
                      initargs=(str(args.dataset_path), tag.value, key, str(args.modality_config_path))) as pool:
            n = len(_LOADER_LEN(args.dataset_path, tag, key))
            parts = []
            for done, a in enumerate(pool.imap(_episode, range(n), chunksize=1), 1):
                if a is not None:
                    parts.append(a)
                if done % 20 == 0 or done == n:
                    el = time.time() - t0
                    print(f"\r{key}: {done}/{n} episodes, {el / 60:.1f} min, "
                          f"eta {el / done * (n - done) / 60:.1f} min", end="", flush=True)
        print()
        x = np.concatenate(parts, axis=0)   # (chunks, horizon, dim), as GR00T stacks them
        del parts
        stats[key] = {
            "max": np.max(x, axis=0), "min": np.min(x, axis=0),
            "q01": np.quantile(x, 0.01, axis=0), "q99": np.quantile(x, 0.99, axis=0),
            "mean": np.mean(x, axis=0), "std": np.std(x, axis=0),
        }
        fps[key] = fp
        print(f"{key}: {x.shape[0]} chunks of shape {x.shape[1:]}, {(time.time() - t0) / 60:.1f} min")
        del x
        _dump_stats_cache_atomic(path, to_json_serializable(dict(stats)))   # save after each key
    print(f"written: {path}")
    return 0


def _LOADER_LEN(dataset_path, tag, key):
    from gr00t.data.stats import RelativeActionLoader

    return range(len(RelativeActionLoader(dataset_path, tag, key)))


if __name__ == "__main__":
    sys.exit(main())
