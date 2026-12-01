#!/usr/bin/env python3
"""Per-stage results across the evaluation service's runs, from its own records.

Usage: scripts/summarize_episodes.py [RUNS_DIR ...] [--since YYYYMMDDTHHMMSSZ] [--markdown]

RUNS_DIR holds run folders (default: third_party/task_repo/eval_result/episodes/oracle). For every
episode it reads score.json (or, without one, the score_point and stage_completed events in
events.jsonl) and, if present, astra_episode.json, the policy's own summary that
scripts/run_headless.sh copies into the episode folder (clamped ticks, retries). Prints one row per
episode and then, for each of the six stages, how many episodes completed it and the median time.
--since keeps runs whose folder name (the service's UTC start time) is at or after the given one.
Standard library only, so it runs on the host.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

STAGES = ("1 lid", "2 extract", "3 pack", "4 wipe", "5 replace", "6 close")


def load_episode(episode: Path) -> dict | None:
    events = episode / "events.jsonl"
    if not events.exists():
        return None
    stage_t: dict[int, float] = {}
    points: list[str] = []
    last_t = 0.0
    with events.open("rb") as f:
        for line in f:
            if b'"action"' in line[:40]:
                if b'"sim_time_s"' in line:
                    try:
                        last_t = float(json.loads(line).get("sim_time_s", last_t))
                    except ValueError:
                        pass
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "stage_completed":
                stage_t[int(str(e.get("stage", "0")).split(".", 1)[0]) - 1] = float(e.get("sim_time_s", 0.0))
            elif e.get("type") == "score_point":
                points.append(str(e.get("point")))
    score_file = episode / "score.json"
    score = None
    length = last_t
    if score_file.exists():
        data = json.loads(score_file.read_text(encoding="utf-8"))
        score = int(data.get("process_score", 0))
        length = float(data.get("episode_sim_time_s", length))
    policy = {}
    if (episode / "astra_episode.json").exists():
        policy = json.loads((episode / "astra_episode.json").read_text(encoding="utf-8"))
    return {
        "run": episode.parts[-3],
        "score": score if score is not None else len(points),
        "scored_from": "score.json" if score is not None else "events",
        "length_s": length,
        "stage_t": stage_t,
        "points": points,
        "clamped_ticks": policy.get("clamped_ticks"),
        "ticks": policy.get("ticks"),
        "retries": policy.get("retries"),
    }


def main(argv: list[str]) -> int:
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="*", type=Path,
                    default=[repo / "third_party/task_repo/eval_result/episodes/oracle"])
    ap.add_argument("--since", default="")
    ap.add_argument("--markdown", action="store_true", help="print GitHub-flavoured tables")
    args = ap.parse_args(argv[1:])

    episodes = []
    for d in args.dirs:
        for run in sorted(p for p in d.iterdir() if p.is_dir() and p.name >= args.since):
            for ep in sorted(run.glob("env_*/episode_*")):
                row = load_episode(ep)
                if row:
                    episodes.append(row)
    if not episodes:
        print("no episodes found", file=sys.stderr)
        return 1

    sep = " | " if args.markdown else "  "
    head = ["run", "score", "length s", *[f"S{i + 1} s" for i in range(6)], "clamped %", "retries"]
    rows = []
    for e in episodes:
        clamp = (f"{100.0 * e['clamped_ticks'] / e['ticks']:.1f}"
                 if e["clamped_ticks"] is not None and e["ticks"] else "-")
        retries = ",".join(str(v) for v in e["retries"].values()) if e["retries"] else "-"
        rows.append([e["run"], str(e["score"]), f"{e['length_s']:.0f}",
                     *[f"{e['stage_t'][i]:.1f}" if i in e["stage_t"] else "-" for i in range(6)], clamp, retries])
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(head)]

    def line(cells: list[str]) -> str:
        text = sep.join(c.ljust(w) for c, w in zip(cells, widths))
        return f"| {text} |" if args.markdown else text

    print(line(head))
    if args.markdown:
        print(line(["-" * w for w in widths]))
    for r in rows:
        print(line(r))

    n = len(episodes)
    scores = [e["score"] for e in episodes]
    print()
    print(f"{n} episodes  score mean {statistics.mean(scores):.2f}  median {statistics.median(scores):g}  "
          f"min {min(scores)}  max {max(scores)}")
    print()
    head2 = ["stage", "completed", "rate", "median s", "min s", "max s", "rate given previous"]
    rows2 = []
    prev_done = n
    for i, name in enumerate(STAGES):
        times = [e["stage_t"][i] for e in episodes if i in e["stage_t"]]
        done = len(times)
        cond = f"{done}/{prev_done}" if prev_done else "-"
        rows2.append([name, f"{done}/{n}", f"{100.0 * done / n:.0f}%",
                      f"{statistics.median(times):.1f}" if times else "-",
                      f"{min(times):.1f}" if times else "-", f"{max(times):.1f}" if times else "-", cond])
        prev_done = done
    widths[:] = [max(len(h), *(len(r[i]) for r in rows2)) for i, h in enumerate(head2)]
    print(line(head2))
    if args.markdown:
        print(line(["-" * w for w in widths]))
    for r in rows2:
        print(line(r))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
