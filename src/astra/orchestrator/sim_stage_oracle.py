"""TEMPORARY test aid: read the simulator's own stage flags from the evaluation service's episode log.

Not for submissions. A submitted policy only sees observations; this reads the service's record of
the live episode (``eval_result/episodes/<run>/env_0000/episode_<n>/events.jsonl``, written and
flushed after every step) to learn which stages the sim has scored. It exists to see how the
policies perform when the orchestrator advances exactly when the sim's success conditions are met,
before the vision-based stage detection exists.

The policy container mounts the task repo at ``/workspace/task``, so the default directory is
``/workspace/task/eval_result/episodes``.

Episode matching: at ``reset()`` the oracle forgets its file. On each poll until it has one, it takes
the most recently modified ``events.jsonl`` that starts with ``episode_started`` and was modified
within ``fresh_s`` seconds. The service starts recording an episode when it hands out its first
observation, so the live episode's file is the newest one. It then reads only the new lines, and
leaves ``astra_oracle.json`` in that episode's directory so ``scripts/sort_episodes.py`` files the
run under ``episodes/oracle/``. Only runs directly under ``episodes/`` are live, so runs already
sorted into subfolders are never matched.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_EPISODES_DIR = "/workspace/task/eval_result/episodes"
# Written into the episode directory once the oracle reads it; scripts/sort_episodes.py uses it.
MARKER = "astra_oracle.json"


class SimStageOracle:
    """Completed sim stages of the live episode, from the evaluation service's events.jsonl.

    Attributes:
        episodes_dir: root of the service's episode records.
        fresh_s: a candidate file must have been written within this many seconds.
        path: events.jsonl of the live episode, None until found.
        completed: 0-based indices of the stages the sim has completed (``Stage`` order).
        points: score points the sim has awarded.
    """

    def __init__(self, episodes_dir: str | Path = DEFAULT_EPISODES_DIR, fresh_s: float = 30.0) -> None:
        self.episodes_dir = Path(episodes_dir)
        self.fresh_s = float(fresh_s)
        self.path: Path | None = None
        self.completed: set[int] = set()
        self.points: list[str] = []
        self._offset = 0
        self._previous: Path | None = None
        self._warned = False

    def reset(self) -> None:
        """New episode: forget the file (it is found again on the next poll) and the flags."""
        self._previous = self.path
        self.path = None
        self.completed = set()
        self.points = []
        self._offset = 0

    @staticmethod
    def _mark(episode_dir: Path) -> None:
        """Leave a marker so scripts/sort_episodes.py files this run under episodes/oracle/."""
        try:
            (episode_dir / MARKER).write_text(
                json.dumps({"sim_stage_oracle": True, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n",
                encoding="utf-8",
            )
        except OSError as error:
            log.warning("sim stage oracle: cannot write %s in %s: %s", MARKER, episode_dir, error)

    def _find(self) -> Path | None:
        now = time.time()
        best: tuple[float, Path] | None = None
        for p in self.episodes_dir.glob("*/env_*/episode_*/events.jsonl"):
            try:
                mtime = p.stat().st_mtime
            except OSError:
                continue
            if now - mtime > self.fresh_s or p == self._previous:
                continue
            if best is None or mtime > best[0]:
                best = (mtime, p)
        if best is None:
            return None
        try:
            with best[1].open("rb") as f:
                first = json.loads(f.readline() or b"{}")
        except (OSError, json.JSONDecodeError):
            return None
        return best[1] if first.get("type") == "episode_started" else None

    def poll(self) -> set[int]:
        """Read new events; return the completed stage indices so far."""
        if self.path is None:
            self.path = self._find()
            if self.path is None:
                if not self._warned:
                    log.warning("sim stage oracle: no live events.jsonl under %s yet", self.episodes_dir)
                    self._warned = True
                return self.completed
            log.warning("sim stage oracle (TEST ONLY, not for submission): reading %s", self.path)
            self._mark(self.path.parent)
        try:
            with self.path.open("rb") as f:
                f.seek(self._offset)
                while True:
                    line = f.readline()
                    if not line.endswith(b"\n"):  # partial line: read it again next time
                        break
                    self._offset += len(line)
                    if b'"stage_completed"' not in line and b'"score_point"' not in line:
                        continue
                    event = json.loads(line)
                    if event.get("type") == "stage_completed":
                        # names are "1. Lift off chamber top" ... "6. ..."
                        index = int(str(event.get("stage", "0")).split(".", 1)[0]) - 1
                        if 0 <= index < 6:
                            self.completed.add(index)
                    elif event.get("type") == "score_point":
                        self.points.append(str(event.get("point")))
        except (OSError, ValueError) as error:
            log.warning("sim stage oracle: cannot read %s: %s", self.path, error)
        return self.completed
