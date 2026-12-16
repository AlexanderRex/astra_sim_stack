"""Evaluate the vision event classifier on the frame cache, frame by frame as the runtime runs it.

    python3 scripts/eval_vision_classifier.py --cache CACHE --run runs/vision/v1            # training weights
    python3 scripts/eval_vision_classifier.py --cache CACHE --checkpoint runs/vision/v1/export   # runtime path

--checkpoint goes through astra.orchestrator.vision_event_classifier.VisionEventClassifier: the exported
TorchScript modules, temperatures and check debouncing that the orchestrator uses. Prints a report and
writes it as JSON (--out). All options: --help. Metrics: src/astra/vision/evaluate.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "third_party" / "task_repo"):   # astra.schema imports robofinals
    sys.path.insert(0, str(_p))

from astra.vision.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()
