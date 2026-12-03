"""Train the vision event classifier, calibrate it on the validation cases and export the runtime checkpoint.

    python3 scripts/train_vision_classifier.py --cache CACHE --run runs/vision/v1
    python3 scripts/train_vision_classifier.py --run runs/vision/v1 --resume [--epochs 30]
    python3 scripts/train_vision_classifier.py --run runs/vision/v1 --export-only

The exported checkpoint (RUN/export/) is what runtime.yaml checkpoints.vision_classifier points to. All
options: --help. Details: src/astra/vision/train.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from astra.vision.train import main  # noqa: E402

if __name__ == "__main__":
    main()
