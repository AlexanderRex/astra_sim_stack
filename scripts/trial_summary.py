"""Summarize the scored episodes under a directory: python scripts/trial_summary.py DIR"""

import json
import sys
from collections import Counter
from pathlib import Path


def summarize(directory):
    rows = []
    for path in sorted(Path(directory).rglob("score.json")):
        score = json.loads(path.read_text())
        points = score["points"]
        missed = next((name for name, earned in points.items() if not earned), None)
        rows.append((path.parent.relative_to(directory), sum(points.values()), len(points),
                     score["episode_sim_time_s"], score.get("end_reason"), missed))
    lines = [f"{str(where):48} {got:>2}/{of}  {seconds:7.1f} s  {reason or '-':20} {missed or ''}"
             for where, got, of, seconds, reason, missed in rows]
    full = [seconds for _, got, of, seconds, _, _ in rows if got == of]
    lines.append(f"Full score: {len(full)} of {len(rows)}"
                 + (f", mean time {sum(full) / len(full):.1f} s" if full else ""))
    if rows:
        lines.append(f"Points: {sum(row[1] for row in rows)} of {sum(row[2] for row in rows)}")
    for missed, count in Counter(row[5] for row in rows if row[5]).most_common():
        lines.append(f"First point missed: {missed} x{count}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(summarize(sys.argv[1]))
