"""Vision event classifier training pipeline: frame cache, windows, split, calibration, metrics, and
prepare → train → export → evaluate on a small synthetic LeRobot dataset (tiny backbone, CPU)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from astra.orchestrator.vision_event_classifier import OUTPUT_SHAPES, decode_outputs
from astra.types import OBJECT_STATE_CLASSES, VISION_PROPRIO_DIM
from astra.vision.dataset import (
    DEFAULT_VIDEO_KEYS,
    FrameCache,
    PrepareOptions,
    WindowDataset,
    prepare_cache,
    runtime_vocab,
    split_cases,
    window_sample,
)
from astra.vision.evaluate import (
    EvalResult,
    compute_metrics,
    debounced_checks,
    fit_temperature,
    format_report,
    outputs_to_probs,
)

cv2 = pytest.importorskip("cv2")

FPS = 50
VIDEO_HW = {"head": (96, 128), "left_wrist": (64, 64), "right_wrist": (64, 64)}
# (batch, case, HDF5 steps, frame → step map or None (contiguous), xyz frame)
CASES = [
    ("b1", "ChamberServiceTask_1", 300, None, "base"),
    ("b1", "ChamberServiceTask_2", 260, None, "env"),
    ("b2", "ChamberServiceTask_3", 300, np.delete(np.arange(300), [13, 40, 41]), "base"),   # zip-like: rows dropped
]


def gray(frame: int) -> int:
    """Pixel value of LeRobot frame ``frame`` in every camera: the cache must keep the matching frame."""
    return 20 + (2 * frame) % 200


def make_labels(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    step = np.arange(n)
    prop = rng.standard_normal((n, VISION_PROPRIO_DIM)).astype(np.float32)
    prop[:, 0] = step                                                    # marks the HDF5 step of each row
    return {
        "stage": np.minimum(step * 7 // n, 6).astype(np.int8), "progress": (step % 50 / 49).astype(np.float32),
        "phase": (step // 30 % 5).astype(np.int8),
        "outcome_ok": np.stack([step > n * (c + 1) / 8 for c in range(6)], 1),
        "lid_angle": np.clip(np.sin(step / n * np.pi), 0, 1).astype(np.float32), "lid_shut": step < n // 5,
        "object_state": np.stack([step // 80 % 4] * 3, 1).astype(np.int8),
        "grasped": np.stack([step // 60 % 9, step // 45 % 9], 1).astype(np.int8),
        "contact": np.stack([step % 7 == 0, step % 11 == 0, step % 13 == 0], 1),
        "wipe_step": np.where(step * 7 // n == 3, 1 + step // 9 % 6, 0).astype(np.int8),
        "wipe_done": np.stack([step > n * (3.2 + 0.1 * k) / 7 for k in range(6)], 1),
        "object_xyz": rng.standard_normal((n, 8, 3)).astype(np.float32), "xyz_mask": np.ones((n, 8), bool),
        "proprio": prop, "task_flags": np.zeros((n, 6), bool),
    }


def write_video(path, n: int, hw: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (hw[1], hw[0]))
    assert w.isOpened()
    for i in range(n):
        w.write(np.full((*hw, 3), gray(i), np.uint8))
    w.release()


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """LeRobot dataset (videos + meta), labels and converter work directory for CASES."""
    root = tmp_path_factory.mktemp("vision_src")
    ds, labels = root / "ds", root / "labels"
    rng = np.random.default_rng(0)
    info = {"fps": FPS, "chunks_size": 1000,
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}
    episodes = []
    for ep, (batch, case, n, steps, xyz) in enumerate(CASES):
        frames = n if steps is None else len(steps)
        for cam, hw in VIDEO_HW.items():
            write_video(ds / info["video_path"].format(episode_chunk=0, video_key=DEFAULT_VIDEO_KEYS[cam],
                                                       episode_index=ep), frames, hw)
        (labels / batch).mkdir(parents=True, exist_ok=True)
        np.savez(labels / batch / f"{case}.npz", **make_labels(n, rng))
        (labels / batch / f"{case}.json").write_text(json.dumps({"status": "ok", "xyz_frame": xyz}))
        if steps is not None:
            d = root / "ds.work" / "cases" / batch / case
            d.mkdir(parents=True)
            np.save(d / "source_steps.npy", steps)
        episodes.append({"episode_index": ep, "batch": batch, "case": case, "frames": frames, "first_hdf5_step": 0,
                         "last_hdf5_step": n - 1, "hdf5_steps": n})
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text(json.dumps(info))
    (ds / "meta" / "conversion.json").write_text(json.dumps({"episodes_map": episodes}))
    (labels / "meta.json").write_text(json.dumps({"label_version": "1", "fps": FPS, **runtime_vocab()}))
    return root


@pytest.fixture(scope="module")
def cache_dir(source):
    out = source / "cache"
    s = prepare_cache(source / "ds", source / "labels", out, PrepareOptions(offsets=(0, 5)), workers=1,
                      progress=lambda _: None)
    assert s["failed"] == 0 and s["ok"] == 3, s
    return out


# ------------------------------------------------------------------ frame cache
def test_cache_frames_and_labels_are_aligned(cache_dir):
    cache = FrameCache(cache_dir)
    assert cache.stride == 10 and cache.rate_hz == 5.0 and len(cache.entries) == 6
    for seq in cache.load():
        assert np.all(seq.steps % 10 == seq.offset)
        np.testing.assert_array_equal(seq.proprio[:, 0], seq.steps)              # label row = HDF5 step
        frame = np.load(cache_dir / "seq" / seq.name / "labels.npz")["frame"]
        steps_of_frame = frame if seq.case != "ChamberServiceTask_3" else CASES[2][3][frame]
        np.testing.assert_array_equal(steps_of_frame, seq.steps)
        for cam in ("head", "right_wrist"):
            img = seq.store.get(cam, np.arange(len(seq)))
            assert img.shape[1:3] == {"head": (224, 308), "right_wrist": (224, 224)}[cam]
            np.testing.assert_allclose(img.reshape(len(seq), -1).mean(1), [gray(f) for f in frame], atol=4)
    e = {x["name"]: x for x in cache.entries}
    assert e["b2__ChamberServiceTask_3__o0"]["gaps"] == 1                        # step 40 was dropped
    assert e["b2__ChamberServiceTask_3__o0"]["steps_source"] == "source_steps"
    env = cache.load(["b1/ChamberServiceTask_2"])
    assert env and all(not s.labels["xyz_mask"].any() for s in env)              # env-frame xyz: masked


def test_prepare_is_incremental(source, cache_dir):
    s = prepare_cache(source / "ds", source / "labels", cache_dir, PrepareOptions(offsets=(0, 5)), workers=1,
                      progress=lambda _: None)
    assert s["exists"] == 3 and s["ok"] == 0 and s["sequences_in_cache"] == 6
    with pytest.raises(ValueError, match="other options"):
        prepare_cache(source / "ds", source / "labels", cache_dir, PrepareOptions(image_format="raw"), workers=1,
                      progress=lambda _: None)


def test_non_contiguous_episode_needs_source_steps(source, tmp_path):
    s = prepare_cache(source / "ds", source / "labels", tmp_path / "c", PrepareOptions(), workers=1,
                      work_dir=tmp_path / "no_work", episodes=[2], progress=lambda _: None)
    assert s["failed"] == 1 and "source_steps" in s["records"][0]["error"]


def test_raw_format_matches_jpg(source, tmp_path):
    prepare_cache(source / "ds", source / "labels", tmp_path / "raw", PrepareOptions(image_format="raw"), workers=1,
                  episodes=[0], progress=lambda _: None)
    raw = FrameCache(tmp_path / "raw").load()[0]
    jpg = FrameCache(source / "cache").load(["b1/ChamberServiceTask_1"])[0]
    a, b = raw.store.get("head", [0, 5]), jpg.store.get("head", [0, 5])
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 3


# ------------------------------------------------------------------ windows and split
def test_window_padding_and_ages(cache_dir):
    seq = FrameCache(cache_dir).load(["b2/ChamberServiceTask_3"])[0]     # offset 0, gap at step 40
    w = window_sample(seq, 1, 4, FPS)
    assert w["valid"].tolist() == [False, False, True, True]
    np.testing.assert_allclose(w["ages"].numpy(), [0, 0, 0.2, 0])
    assert w["images"]["head"][:2].sum() == 0 and w["images"]["head"][2:].float().mean() > 10
    assert not w["labels"]["outcome_ok"][:2].any()
    w = window_sample(seq, 5, 4, FPS)                                    # steps 20, 30, 50, 60
    np.testing.assert_allclose(w["ages"].numpy(), [0.8, 0.6, 0.2, 0.0])
    ds = WindowDataset(FrameCache(cache_dir).load(), 4, FPS, seed=1)
    for epoch in (0, 1):
        ds.set_epoch(epoch)
        covered = {}
        for si, end in ds.items:                                         # every frame in exactly one window
            for f in range(max(0, end - 3), end + 1):
                covered[(si, f)] = covered.get((si, f), 0) + 1
        assert max(covered.values()) == 1


def test_split_is_stable_and_holds_batches():
    keys = [f"b{i % 3}/ChamberServiceTask_{i}" for i in range(200)]
    s1 = split_cases(keys[:120], 0.2, seed=3)
    s2 = split_cases(keys, 0.2, seed=3)
    assert set(s1["val"]) <= set(s2["val"]) and set(s1["train"]) <= set(s2["train"])
    assert 0.1 < len(s2["val"]) / len(keys) < 0.3
    s3 = split_cases(keys, 0.0, val_batches=["b1"])
    assert all(k.startswith("b1/") for k in s3["val"]) and not any(k.startswith("b1/") for k in s3["train"])


# ------------------------------------------------------------------ decoding, calibration, metrics
def test_outputs_to_probs_matches_runtime_decode():
    rng = np.random.default_rng(0)
    out = {k: rng.standard_normal((5, *s)).astype(np.float32) for k, s in OUTPUT_SHAPES.items()}
    out["progress"], out["lid_angle"] = rng.random(5).astype(np.float32), rng.random(5).astype(np.float32)
    temps = {"stage_logits": 1.7, "outcome_logits": 0.6, "grasped_logits": 2.0}
    probs = outputs_to_probs(out, temps)
    for i in range(5):
        pred, fields = decode_outputs({k: v[i] for k, v in out.items()}, temps)
        np.testing.assert_allclose(probs["stage"][i], pred.stage_probs, rtol=1e-6)
        np.testing.assert_allclose(probs["outcome"][i], pred.outcome_ok, rtol=1e-6)
        assert probs["lid_sigma"][i] == pytest.approx(pred.lid_open_sigma, rel=1e-6)
        np.testing.assert_allclose(probs["grasped"][i], fields["grasped_probs"], rtol=1e-6)
        for j, name in enumerate(OBJECT_STATE_CLASSES):
            np.testing.assert_allclose(probs["object_state"][i, j], fields["object_state_probs"][name], rtol=1e-6)


def test_temperature_fit_recovers_scale():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((20000, 5)) * 2
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = (p.cumsum(1) > rng.random((len(z), 1))).argmax(1)                # labels drawn from softmax(z)
    t, before, after = fit_temperature(z * 3.0, y, "ce")                 # an overconfident model
    assert t == pytest.approx(3.0, rel=0.05) and after < before
    zb = rng.standard_normal(20000) * 2
    yb = rng.random(20000) < 1 / (1 + np.exp(-zb))
    assert fit_temperature(zb * 0.5, yb, "bce")[0] == pytest.approx(0.5, rel=0.05)


def test_metrics_on_known_values():
    n = 10
    y_ok = np.zeros((n, 6), bool)
    y_ok[4:, 0] = True                                                   # check 0: rising edge at frame 4
    outcome = np.full((n, 6), 0.1, np.float32)
    outcome[2, 0] = 0.95                                                 # one false spike (debounced away)
    outcome[5:, 0] = 0.95                                                # success seen from 5, debounced at 7
    checks = debounced_checks(outcome, 0.2, 0.8, 3)
    assert checks[:, 0].tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]      # never 3 failures in a row
    assert checks[:, 1].tolist() == [0, 0, -1, -1, -1, -1, -1, -1, -1, -1]
    stage = np.array([0, 0, 1, 1, 2, 2, 3, 3, 6, 6])
    stage_p = np.eye(7)[np.array([0, 1, 1, 1, 2, 2, 3, 3, 6, 6])] * 0.9 + 0.1 / 7
    probs = {"stage": stage_p.astype(np.float32), "outcome": outcome}
    res = EvalResult(["s"], ["b/c"], [(0, n)], {"stage": stage, "outcome_ok": y_ok}, probs, checks)
    m = compute_metrics(res, rate_hz=5.0)
    assert m["stage"]["acc"] == pytest.approx(0.9)
    o = m["outcome"]["lid_open"]
    assert o["latency"] == {"edges": 1, "missed": 0, "median_s": pytest.approx(0.6), "mean_s": pytest.approx(0.6),
                            "max_s": pytest.approx(0.6)}
    assert o["false_success_rate"] == 0.0 and o["success_precision"] == 1.0
    assert o["auroc"] == pytest.approx(19 / 24)                          # ties count one half
    assert m["outcome"]["part_out"]["latency"]["edges"] == 0
    assert "stage" in format_report(m)


# ------------------------------------------------------------------ end to end
TINY = ["--backbone", "tiny", "--backbone-weights", "none", "--window", "4", "--d-model", "32",
        "--model-json", json.dumps({"n_heads": 4, "ffn": 64, "head_hidden": 16, "n_fusion_layers": 1,
                                    "n_object_layers": 1, "n_temporal_layers": 1}),
        "--batch-size", "4", "--workers", "0", "--device", "cpu", "--val-frac", "0", "--val-batches", "b2",
        "--warmup-steps", "2", "--log-every", "2", "--lr", "1e-3"]


def test_train_export_and_evaluate(cache_dir, tmp_path):
    from astra.vision import evaluate, train

    run = tmp_path / "run"
    state = train.main(["--cache", str(cache_dir), "--run", str(run), "--epochs", "1", *TINY])
    assert state["epoch"] == 1 and state["best_val"] is not None
    for f in ("best.pt", "last.pt", "split.json", "log.jsonl", "val_best.json", "calibration.json",
              "export/meta.json", "export/frame_encoder.pt", "export/temporal_heads.pt"):
        assert (run / f).is_file(), f
    split = json.loads((run / "split.json").read_text())
    assert split["val"] == ["b2/ChamberServiceTask_3"] and len(split["train"]) == 2
    recs = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert {r["kind"] for r in recs} == {"train", "val"} and all(np.isfinite(r["loss"]) for r in recs)
    calib = json.loads((run / "calibration.json").read_text())
    assert "stage_logits" in calib["temperatures"]                    # 59 val frames ≥ 50: fitted
    meta = json.loads((run / "export" / "meta.json").read_text())
    assert meta["temperatures"] == calib["temperatures"] and meta["training"]["val_cases"] == split["val"]
    # the proprio statistics of the training frames went into the exported encoder
    enc, _, _ = train.load_trained(run / "best.pt", "cpu")
    p = np.concatenate([s.proprio for s in FrameCache(cache_dir).load(split["train"])])
    np.testing.assert_allclose(enc.proprio_mean.numpy(), p.mean(0), rtol=1e-4, atol=1e-3)

    # resume one more epoch; a second start without --resume refuses to overwrite
    state = train.main(["--run", str(run), "--resume", "--epochs", "2", "--no-export", *TINY])
    assert state["epoch"] == 2 and state["step"] > recs[-1]["step"]
    with pytest.raises(SystemExit):
        train.main(["--cache", str(cache_dir), "--run", str(run), "--epochs", "1", *TINY])
    train.main(["--run", str(run), "--export-only", "--device", "cpu"])

    # the exported checkpoint through the runtime wrapper = the eager modules with the same temperatures
    eager = evaluate.main(["--cache", str(cache_dir), "--run", str(run), "--device", "cpu", "--out",
                           str(tmp_path / "eager.json")])
    rt = evaluate.main(["--cache", str(cache_dir), "--checkpoint", str(run / "export"), "--device", "cpu",
                        "--per-sequence", "--out", str(tmp_path / "rt.json")])
    assert eager["mode"] == "eager" and rt["mode"] == "runtime" and rt["metrics"]["frames"] == 29 + 30
    for k, v in eager["summary"].items():
        assert v == pytest.approx(rt["summary"][k], abs=1e-3), k
    assert len(rt["per_sequence"]) == 2 and (tmp_path / "rt.json").is_file()

    seqs = FrameCache(cache_dir).load(split["val"])
    enc, tmp, _ = train.load_trained(run / "best.pt", "cpu")
    temps = json.loads((run / "calibration.json").read_text())["temperatures"]
    a = evaluate.evaluate_eager(enc, tmp, seqs, 4, FPS, "cpu", temperatures=temps)
    from astra.orchestrator.vision_event_classifier import VisionEventClassifier

    clf = VisionEventClassifier(str(run / "export"), device="cpu", control_hz=FPS)
    clf.load()
    b = evaluate.evaluate_runtime(clf, seqs)
    for k in ("stage", "outcome", "lid_angle", "object_xyz", "grasped", "contact", "wipe_step"):
        np.testing.assert_allclose(a.probs[k], b.probs[k], atol=1e-4, err_msg=k)
    np.testing.assert_array_equal(a.checks, b.checks)
    assert "wipe_step_logits" in calib["temperatures"]
    assert rt["metrics"]["wipe_tracker"]["sequences"] == 2 and "wipe_step_acc" in rt["summary"]


def test_refresh_labels_rewrites_rows_only(source, cache_dir, tmp_path):
    import shutil

    from astra.vision.dataset import refresh_labels

    labels, cache = tmp_path / "labels", tmp_path / "cache"
    shutil.copytree(source / "labels", labels)
    shutil.copytree(cache_dir, cache)
    for f in labels.glob("*/*.npz"):                      # a new label version: wipe_step changed
        with np.load(f) as z:
            lab = {k: z[k] for k in z.files}
        lab["wipe_step"] = np.full_like(lab["wipe_step"], 6)
        np.savez(f, **lab)
    before = {s.name: s.store.get("head", [0])[0].copy() for s in FrameCache(cache).load()}
    r = refresh_labels(cache, labels, progress=lambda _: None)
    assert r["sequences"] == 6
    for s in FrameCache(cache).load():
        assert (s.labels["wipe_step"] == 6).all() and s.proprio[:, 0].tolist() == s.steps.tolist()
        np.testing.assert_array_equal(s.store.get("head", [0])[0], before[s.name])
    # a cache whose vocabularies are older than the runtime's says how to fix it
    meta = json.loads((cache / "meta.json").read_text())
    del meta["wipe_steps"]
    (cache / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="refresh-labels"):
        FrameCache(cache)


def test_forward_batch_matches_streaming(cache_dir):
    """Dense training outputs at a window's last step = the runtime-faithful streaming output."""
    from astra.vision import evaluate, train
    from astra.vision.model import VisionModelConfig

    cfg = VisionModelConfig(backbone="tiny", d_model=32, n_heads=4, ffn=64, head_hidden=16, window=4,
                            n_fusion_layers=1, n_object_layers=1, n_temporal_layers=1)
    torch.manual_seed(0)
    enc, tmp = train.build_model(cfg, None, "cpu")
    enc.eval()
    tmp.eval()
    seq = FrameCache(cache_dir).load(["b2/ChamberServiceTask_3"])[0]
    stream = evaluate.stream_eager(enc, tmp, seq, 4, FPS, "cpu")
    batch = torch.utils.data.default_collate([window_sample(seq, e, 4, FPS) for e in (1, 5, 9)])
    with torch.no_grad():
        out, _ = train.forward_batch(enc, tmp, batch, "cpu")
    for k in ("stage_logits", "object_xyz", "lid_angle"):
        np.testing.assert_allclose(out[k][:, -1].numpy(), stream[k][[1, 5, 9]], atol=1e-5, err_msg=k)
