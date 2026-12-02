"""Vision event classifier network (training and export side).

The runtime loads only the exported checkpoint (``astra.orchestrator.vision_event_classifier``); this
package builds, trains and exports it.

Modules:
    backbone  DINOv2-compatible frozen ViT that loads the official weight files
    model     FrameEncoder (per frame) and TemporalHeads (over the cached window), VisionModelConfig
    losses    one masked loss per head, on the labels of scripts/build_vision_labels.py
    export    trace both modules and write the runtime checkpoint directory
"""
