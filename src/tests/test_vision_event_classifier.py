"""Vision event classifier wrapper: checkpoint contract, feature cache, decision layer, orchestrator use."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch import nn

from astra.adapter.views import VISION_IMAGE_HW, VisionFrameBuilder, vision_proprio
from astra.orchestrator.stage_classifier import StageClassifier
from astra.orchestrator.vision_event_classifier import (
    FORMAT,
    OUTPUT_SHAPES,
    CheckDebouncer,
    VisionEventClassifier,
    check_meta,
    decode_outputs,
    three_way,
)
from astra.types import (
    CONTACT_NAMES,
    OBJECT_STATE_CLASSES,
    OUTCOME_CHECKS,
    VISION_OBJECTS,
    VISION_PROPRIO_DIM,
    WIPE_STEPS,
    CanonicalObs,
    CheckResult,
    Stage,
    StagePrediction,
)

D = 8
WINDOW = 4


class FakeEncoder(nn.Module):
    """Frame token = proprio[0] (the test puts a marker there) repeated D times."""

    def forward(self, images: dict[str, torch.Tensor], proprio: torch.Tensor) -> dict[str, torch.Tensor]:
        marker = proprio[:, :1] + 0.0 * images["head"].mean()
        return {"frame_token": marker.repeat(1, 8), "object_tokens": marker[:, None, :].repeat(1, 8, 8)}   # D = 8


class FakeTemporal(nn.Module):
    """Outputs that expose the window: lid_angle = share of valid frames, progress = oldest age / 10,
    outcome logits = mean marker of the valid frames, stage logits favour the newest marker."""

    def forward(self, frame_tokens: torch.Tensor, object_tokens: torch.Tensor, ages: torch.Tensor,
                valid: torch.Tensor) -> dict[str, torch.Tensor]:
        v = valid.float()
        n = v.sum(dim=1).clamp(min=1.0)
        mean_marker = (frame_tokens[:, :, 0] * v).sum(dim=1) / n
        newest = frame_tokens[:, -1, 0]
        b = frame_tokens.shape[0]
        stage = torch.zeros(b, 7)
        stage[:, 2] = newest
        return {
            "stage_logits": stage,
            "phase_logits": torch.zeros(b, 5),
            "progress": ages.max(dim=1).values / 10.0,
            "outcome_logits": mean_marker[:, None].repeat(1, 6),
            "lid_angle": v.mean(dim=1),
            "lid_log_var": torch.zeros(b),
            "lid_shut_logit": torch.zeros(b),
            "object_state_logits": torch.zeros(b, 3, 4),
            "object_xyz": torch.zeros(b, 8, 3) + object_tokens[:, -1, :, :1].mean(),
            "visible_logits": torch.zeros(b, 8),
            "grasped_logits": torch.zeros(b, 2, 9),
            "contact_logits": torch.zeros(b, 3),
            "wipe_step_logits": torch.zeros(b, 9) + newest[:, None] * torch.arange(9.0)[None],
        }


def meta(**over):
    m = {
        "format": FORMAT, "window": WINDOW, "rate_hz": 5.0, "d_model": D,
        "image_hw": {k: list(v) for k, v in VISION_IMAGE_HW.items()}, "proprio_dim": VISION_PROPRIO_DIM,
        "objects": list(VISION_OBJECTS), "outcome_checks": list(OUTCOME_CHECKS),
        "object_state_classes": {k: list(v) for k, v in OBJECT_STATE_CLASSES.items()},
        "contacts": list(CONTACT_NAMES), "wipe_steps": list(WIPE_STEPS),
    }
    m.update(over)
    return m


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    root = tmp_path_factory.mktemp("vision_ckpt")    # module scope: TorchScript compiles a class once
    torch.jit.script(FakeEncoder()).save(str(root / "frame_encoder.pt"))
    torch.jit.script(FakeTemporal()).save(str(root / "temporal_heads.pt"))
    (root / "meta.json").write_text(json.dumps(meta()))
    return root


def frame(marker: float, tick: int) -> dict:
    out = {f"images.{cam}": np.zeros((3, *hw), np.float32) for cam, hw in VISION_IMAGE_HW.items()}
    p = np.zeros(VISION_PROPRIO_DIM, np.float32)
    p[0] = marker
    out["proprio"], out["tick"] = p, np.asarray(tick)
    return out


def loaded(ckpt, **cfg) -> VisionEventClassifier:
    clf = VisionEventClassifier(str(ckpt), cfg, device="cpu", control_hz=50.0)
    clf.load()
    return clf


# ------------------------------------------------------------------ inputs
def test_vision_proprio_layouts():
    state = np.arange(34, dtype=np.float32)
    a19 = np.zeros(19)
    a19[14], a19[15], a19[16:19] = -1.0, 1.0, [0.1, 0.2, 0.3]
    p = vision_proprio(state, a19)
    assert p.shape == (39,) and np.array_equal(p[:34], state)
    np.testing.assert_allclose(p[34:], [1, 0, 0.1, 0.2, 0.3], atol=1e-6)
    a20 = np.zeros(20)
    a20[15], a20[16:20] = -1.0, [0.4, 0.4, 0.4, 0.4]       # equal wheels → pure vx
    np.testing.assert_allclose(vision_proprio(state, a20)[34:], [0, 1, 0.4, 0, 0], atol=1e-6)
    assert not vision_proprio(state, np.zeros(0))[34:].any()          # no action yet (first tick)


def test_frame_builder_shapes():
    rng = np.random.default_rng(0)
    obs = CanonicalObs(
        tick=7, t=0.14, images={"head": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8),
                                "left_wrist": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
                                "right_wrist": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)},
        state=np.zeros(34, np.float32), joint_pos=np.zeros(77), joint_vel=np.zeros(77), gripper_raw=np.zeros(2),
        eef_base_pos=np.zeros((2, 3)), eef_base_rotmat=np.tile(np.eye(3), (2, 1, 1)), last_action=np.zeros(19))
    out = VisionFrameBuilder().build(obs)
    assert out["images.head"].shape == (3, 224, 308) and out["images.left_wrist"].shape == (3, 224, 224)
    assert out["images.head"].dtype == np.float32 and 0.0 <= out["images.head"].min() <= out["images.head"].max() <= 1.0
    assert out["proprio"].shape == (VISION_PROPRIO_DIM,) and int(out["tick"]) == 7


# ------------------------------------------------------------------ decision layer
def test_three_way_and_debounce():
    assert three_way(0.9, 0.2, 0.8) is CheckResult.SUCCESS
    assert three_way(0.1, 0.2, 0.8) is CheckResult.FAILURE
    assert three_way(0.5, 0.2, 0.8) is CheckResult.UNKNOWN
    d = CheckDebouncer(1, 3)
    S, F, U = CheckResult.SUCCESS, CheckResult.FAILURE, CheckResult.UNKNOWN
    assert [d.update([r])[0] for r in (S, S, F, S, S, S)] == [U, U, U, U, U, S]
    assert [d.update([r])[0] for r in (F, F, S, F, F, F)] == [S, S, S, S, S, F]


def test_decode_applies_temperatures():
    out = {k: np.zeros(s, np.float32) for k, s in OUTPUT_SHAPES.items()}
    out["outcome_logits"][:] = 2.0
    out["lid_log_var"] = np.asarray(np.log(0.04), np.float32)
    pred, fields = decode_outputs(out, {"outcome_logits": 2.0})
    np.testing.assert_allclose(pred.outcome_ok, 1 / (1 + np.exp(-1.0)), rtol=1e-5)
    assert pred.lid_open_sigma == pytest.approx(0.2) and pred.scene_ok == 0.5
    assert set(fields["object_state_probs"]) == set(OBJECT_STATE_CLASSES)
    assert fields["grasped_probs"].shape == (2, 9) and np.allclose(fields["grasped_probs"].sum(1), 1)
    out["wipe_step_logits"][WIPE_STEPS.index("floor")] = 4.0
    _, fields = decode_outputs(out, {"wipe_step_logits": 2.0})
    z = np.zeros(len(WIPE_STEPS))
    z[WIPE_STEPS.index("floor")] = 2.0
    want = np.exp(z) / np.exp(z).sum()
    np.testing.assert_allclose(fields["wipe_step_probs"], want, rtol=1e-5)


@pytest.mark.parametrize("key,value", [("objects", ["chamber"]), ("format", "other"), ("window", 0),
                                       ("format", "astra-vision-events/2"), ("wipe_steps", ["none", "floor"]),
                                       ("image_hw", {"head": [224, 224]}), ("temperatures", {"nope": 1.0})])
def test_meta_mismatch_is_rejected(key, value):
    with pytest.raises(ValueError, match="vision classifier"):
        check_meta(meta(**{key: value}))


def test_missing_files_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="frame_encoder.pt"):
        VisionEventClassifier(str(tmp_path), device="cpu").load()


# ------------------------------------------------------------------ wrapper
def test_disabled_is_uninformative():
    clf = VisionEventClassifier(None, device="cpu")
    clf.load()
    pred = clf.predict(0, lambda: pytest.fail("inputs built without a checkpoint"))
    assert not clf.ready and pred.outcome_ok is None and clf.last_events is None


def test_cache_reuse_window_and_ages(ckpt):
    clf = loaded(ckpt)
    assert clf.every_n_ticks == 10 and clf.window == WINDOW
    calls = []

    def inputs(tick):
        def build():
            calls.append(tick)
            return frame(float(tick), tick)
        return build

    first = clf.predict(0, inputs(0))
    for t in range(1, 10):
        assert clf.predict(t, inputs(t)) is first
    assert calls == [0] and first.lid_open == pytest.approx(1 / WINDOW)
    for t in range(10, 60, 10):
        pred = clf.predict(t, inputs(t))
    assert calls == [0, 10, 20, 30, 40, 50] and len(clf.cache) == WINDOW
    assert pred.lid_open == pytest.approx(1.0)
    assert pred.progress == pytest.approx((WINDOW - 1) * 10 / 50.0 / 10.0)   # oldest frame 0.6 s old
    np.testing.assert_allclose(pred.outcome_ok, 1 / (1 + np.exp(-np.mean([20, 30, 40, 50]))), rtol=1e-5)
    assert clf.last_events is not None and clf.last_events.tick == 50
    clf.reset()
    assert len(clf.cache) == 0 and clf.last_prediction is None and clf.last_events is None


def test_checks_debounce_through_wrapper(ckpt):
    clf = loaded(ckpt, check_debounce=2)
    clf.predict(0, frame(5.0, 0))                 # sigmoid(5) ≈ 0.99 → success, seen once
    assert clf.last_events.checks[0] is CheckResult.UNKNOWN
    clf.predict(10, frame(5.0, 10))
    assert clf.last_events.checks == (CheckResult.SUCCESS,) * 6
    for t in (20, 30, 40, 50):
        clf.predict(t, frame(-50.0, t))           # window mean drops below the failure threshold
    assert clf.last_events.checks == (CheckResult.FAILURE,) * 6


def test_bad_thresholds_rejected():
    with pytest.raises(ValueError, match="check_low"):
        VisionEventClassifier(None, {"check_low": 0.9, "check_high": 0.8})


def test_input_kinds():
    assert StageClassifier(None).input_kind == "window"
    assert VisionEventClassifier(None).input_kind == "frame"


# ------------------------------------------------------------------ orchestrator
def test_orchestrator_uses_outcome_of_current_stage(ckpt):
    from astra.orchestrator.event_detectors import EventDetectors
    from astra.orchestrator.stage_specs import build_stage_specs
    from astra.orchestrator.task_orchestrator import TaskOrchestrator

    orch = TaskOrchestrator({}, build_stage_specs({}), EventDetectors({}, 50.0), loaded(ckpt))
    assert orch.vision
    pred = StagePrediction(stage_probs=np.full(7, 1 / 7), phase_probs=np.full(5, 0.2), progress=0.0,
                           scene_ok=0.5, outcome_ok=np.array([0.1, 0.9, 0.2, 0.3, 0.4, 0.5], np.float32))
    orch.stage = Stage.EXTRACT_COMPONENT
    assert orch._stage_view(pred).scene_ok == pytest.approx(0.9)
    orch.stage = Stage.CLOSE_LID
    assert orch._stage_view(pred).scene_ok == pytest.approx(0.5)
    old = StagePrediction(stage_probs=np.full(7, 1 / 7), phase_probs=np.full(5, 0.2), progress=0.0, scene_ok=0.3)
    assert orch._stage_view(old) is old
