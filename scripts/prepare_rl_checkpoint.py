#!/usr/bin/env python3
"""Make a copy of a GR00T N1.7 checkpoint that RLinf's Isaac-GR00T pin can load.

    python3 scripts/prepare_rl_checkpoint.py [SRC] [DST]

SRC defaults to src/astra/checkpoints/checkpoint-30000, DST to SRC + "-rlinf". Isaac-GR00T at
RL_GR00T_COMMIT (docker/versions.env) rejects processor_kwargs.strict_action_padding_mask in
processor_config.json, which the checkpoint got from the newer ISAAC_GR00T_COMMIT. Dropping it changes
nothing as long as it is false: the older code then runs the same path, and the weights and actions
match the eval server's exactly. A true value is refused, because the older code cannot honour it.

Every other file is hard-linked (copied when DST is on another file system), so DST costs no space
and SRC stays untouched. Rerunning replaces DST's processor_config.json and adds missing links.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

DROP = "strict_action_padding_mask"


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(argv: list[str]) -> int:
    repo = Path(__file__).resolve().parents[1]
    src = Path(argv[1]) if len(argv) > 1 else repo / "src/astra/checkpoints/checkpoint-30000"
    dst = Path(argv[2]) if len(argv) > 2 else src.with_name(src.name + "-rlinf")
    src, dst = src.resolve(), dst.resolve()
    config = src / "processor_config.json"
    if not (src / "model.safetensors.index.json").is_file() or not config.is_file():
        print(f"not a GR00T N1.7 checkpoint (index or processor_config.json missing): {src}", file=sys.stderr)
        return 2
    if dst == src:
        print("DST must differ from SRC", file=sys.stderr)
        return 2

    processor = json.loads(config.read_text())
    kwargs = processor.get("processor_kwargs", {})
    if kwargs.get(DROP):
        print(f"{DROP} is true in {config}; Isaac-GR00T at RL_GR00T_COMMIT cannot run it", file=sys.stderr)
        return 1
    dropped = kwargs.pop(DROP, None) is not None

    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if path.is_file() and rel != Path("processor_config.json"):
            link_or_copy(path, dst / rel)
    out = dst / "processor_config.json"
    if out.exists():
        out.unlink()  # may be a hard link to SRC's file from an older run
    out.write_text(json.dumps(processor, indent=2) + "\n")
    print(f"{dst}: {'dropped ' + DROP if dropped else 'nothing to drop'}; other files linked from {src}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
