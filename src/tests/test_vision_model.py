"""Vision event classifier network: backbone parity, temporal causality, losses, export into the runtime."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from astra.adapter.views import VISION_IMAGE_HW
from astra.orchestrator.vision_event_classifier import OUTPUT_SHAPES, VisionEventClassifier
from astra.types import VISION_PROPRIO_DIM
from astra.vision.backbone import ViT, load_backbone
from astra.vision.export import export_checkpoint
from astra.vision.losses import vision_losses
from astra.vision.model import N_OBJ, FrameEncoder, TemporalHeads, VisionModelConfig

HUB = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
T = 6


@pytest.fixture(scope="module")
def cfg():
    return VisionModelConfig(backbone="tiny", d_model=32, n_heads=4, ffn=64, head_hidden=16, window=T,
                             n_fusion_layers=2, n_object_layers=1)


@pytest.fixture(scope="module")
def nets(cfg):
    torch.manual_seed(0)
    return FrameEncoder(cfg, load_backbone("tiny", None)).eval(), TemporalHeads(cfg).eval()


def frames(cfg, b=1, t=T, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(b, t, cfg.d_model, generator=g), torch.randn(b, t, N_OBJ, cfg.d_model, generator=g),
            torch.arange(t - 1, -1, -1, dtype=torch.float32)[None].repeat(b, 1) / cfg.rate_hz,
            torch.ones(b, t, dtype=torch.bool))


# ------------------------------------------------------------------ backbone
@pytest.mark.skipif(not HUB.is_dir(), reason="official DINOv2 hub code not cached")
def test_vit_matches_official_dinov2():
    sys.path.insert(0, str(HUB))
    try:
        from dinov2.models.vision_transformer import vit_small
    finally:
        sys.path.remove(str(HUB))
    torch.manual_seed(0)
    ref = vit_small(patch_size=14, img_size=518, init_values=1.0, block_chunks=0).eval()
    with torch.no_grad():
        for p in ref.parameters():                     # non-trivial weights everywhere
            p.add_(torch.randn_like(p) * 0.02)
    ours = ViT("dinov2_vits14").eval()
    ours.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(2, 3, 224, 308)
    with torch.no_grad():
        want = ref.forward_features(x)
        cls, patches = ours(x)
    assert patches.shape == (2, 16 * 22, 384)
    torch.testing.assert_close(cls, want["x_norm_clstoken"], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(patches, want["x_norm_patchtokens"], atol=1e-5, rtol=1e-4)


def test_missing_backbone_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_backbone("tiny", tmp_path / "nope.pth")


def test_backbone_stays_frozen(cfg):
    enc = FrameEncoder(cfg, load_backbone("tiny", None))
    enc.train()
    assert not enc.backbone.vit.training
    images = {cam: torch.rand(2, 3, *hw) for cam, hw in VISION_IMAGE_HW.items()}
    out = enc(images, torch.randn(2, VISION_PROPRIO_DIM))
    assert out["frame_token"].shape == (2, cfg.d_model) and out["object_tokens"].shape == (2, N_OBJ, cfg.d_model)
    (out["frame_token"].sum() + out["object_tokens"].sum()).backward()
    assert all(p.grad is None for p in enc.backbone.parameters())
    assert enc.patch_proj[0].weight.grad is not None and enc.obj_queries.grad is not None


# ------------------------------------------------------------------ temporal
def test_dense_outputs_are_causal(cfg, nets):
    _, tmp = nets
    f, o, a, v = frames(cfg)
    base = tmp.forward_dense(f, o, a, v)
    f2, o2 = f.clone(), o.clone()
    f2[:, 4:] += torch.randn_like(f2[:, 4:])          # random: a uniform shift would vanish in LayerNorm
    o2[:, 4:] += torch.randn_like(o2[:, 4:])
    moved = tmp.forward_dense(f2, o2, a, v)
    for k in OUTPUT_SHAPES:
        torch.testing.assert_close(base[k][:, :4], moved[k][:, :4])
    assert not torch.allclose(base["stage_logits"][:, 4:], moved["stage_logits"][:, 4:])
    assert not torch.allclose(base["object_xyz"][:, 4:], moved["object_xyz"][:, 4:])


def test_dense_step_equals_runtime_window(cfg, nets):
    """Step i of a training window = the runtime output when frame i is the newest (rotary time)."""
    _, tmp = nets
    f, o, a, v = frames(cfg)
    dense = tmp.forward_dense(f, o, a, v)
    i = 3
    pad = T - (i + 1)
    f_rt = torch.cat([torch.zeros(1, pad, cfg.d_model), f[:, : i + 1]], 1)
    o_rt = torch.cat([torch.zeros(1, pad, N_OBJ, cfg.d_model), o[:, : i + 1]], 1)
    a_rt = torch.cat([torch.zeros(1, pad), a[:, : i + 1] - a[:, i : i + 1]], 1)     # ages from frame i
    v_rt = torch.arange(T)[None] >= pad
    rt = tmp(f_rt, o_rt, a_rt, v_rt)
    for k in OUTPUT_SHAPES:
        torch.testing.assert_close(rt[k], dense[k][:, i], atol=1e-5, rtol=1e-4)


def test_padding_is_ignored(cfg, nets):
    _, tmp = nets
    f, o, a, v = frames(cfg)
    v[:, :3] = False
    out = tmp(f, o, a, v)
    f2, o2 = f.clone(), o.clone()
    f2[:, :3] = 1e3
    o2[:, :3] = float("nan")
    out2 = tmp(f2, o2, a, v)
    for k in OUTPUT_SHAPES:
        assert torch.isfinite(out2[k]).all(), k
        torch.testing.assert_close(out[k], out2[k])
        assert tuple(out[k].shape[1:]) == OUTPUT_SHAPES[k], k


# ------------------------------------------------------------------ losses
def labels(b=2, t=T):
    g = torch.Generator().manual_seed(1)
    return {
        "stage": torch.randint(0, 7, (b, t), generator=g), "phase": torch.randint(0, 5, (b, t), generator=g),
        "progress": torch.rand(b, t, generator=g), "outcome_ok": torch.rand(b, t, 6, generator=g) > 0.5,
        "lid_angle": torch.rand(b, t, generator=g), "lid_shut": torch.rand(b, t, generator=g) > 0.5,
        "object_state": torch.randint(0, 4, (b, t, 3), generator=g),
        "grasped": torch.randint(0, 9, (b, t, 2), generator=g), "contact": torch.rand(b, t, 3, generator=g) > 0.5,
        "object_xyz": torch.randn(b, t, 8, 3, generator=g), "xyz_mask": torch.rand(b, t, 8, generator=g) > 0.3,
        "wipe_step": torch.randint(0, 7, (b, t), generator=g),
    }


def test_losses_masks_and_backward(cfg):
    torch.manual_seed(0)
    tmp = TemporalHeads(cfg)
    f, o, a, v = frames(cfg, b=2)
    v[0, :2] = False
    out = tmp.forward_dense(f, o, a, v)
    lab = labels()
    total, terms = vision_losses(out, lab, v)
    assert torch.isfinite(total) and set(terms) >= {"stage", "xyz", "grasped", "lid_angle", "wipe_step"}
    total.backward()
    assert tmp.stage[0].weight.grad is not None
    # labels under a mask (masked objects, padded frames) do not change the loss
    lab2 = {k: x.clone() for k, x in lab.items()}
    lab2["object_xyz"][~lab["xyz_mask"]] += 100.0
    lab2["stage"][0, :2] = (lab["stage"][0, :2] + 1) % 7
    out = {k: x.detach() for k, x in out.items()}
    t1, d1 = vision_losses(out, lab, v)
    t2, d2 = vision_losses(out, lab2, v)
    torch.testing.assert_close(t1, t2)
    # missing labels skip their heads
    _, d3 = vision_losses(out, {"stage": lab["stage"]}, v)
    assert set(d3) == {"stage"}
    with pytest.raises(ValueError):
        vision_losses(out, {}, v)


# ------------------------------------------------------------------ export into the runtime
def test_export_loads_in_runtime_wrapper_and_matches_eager(cfg, nets, tmp_path):
    enc, tmp = nets
    out_dir = export_checkpoint(enc, tmp, tmp_path / "ckpt", temperatures={"stage_logits": 1.5})
    clf = VisionEventClassifier(str(out_dir), device="cpu", control_hz=50.0)
    clf.load()
    assert clf.window == T and clf.every_n_ticks == 10 and clf.temperatures == {"stage_logits": 1.5}
    rng = np.random.default_rng(0)
    feats = []
    ticks = list(range(0, 10 * (T + 3), 10))           # more frames than the window
    for tick in ticks:
        fr = {f"images.{c}": rng.random((3, *hw), dtype=np.float32) for c, hw in VISION_IMAGE_HW.items()}
        fr["proprio"] = rng.standard_normal(VISION_PROPRIO_DIM).astype(np.float32)
        fr["tick"] = np.asarray(tick)
        pred = clf.predict(tick, fr)
        with torch.no_grad():
            e = enc({c: torch.from_numpy(fr[f"images.{c}"])[None] for c in VISION_IMAGE_HW},
                    torch.from_numpy(fr["proprio"])[None])
        feats.append(e)
    win = feats[-T:]
    f = torch.stack([x["frame_token"][0] for x in win])[None]
    o = torch.stack([x["object_tokens"][0] for x in win])[None]
    ages = torch.tensor([(ticks[-1] - t) / 50.0 for t in ticks[-T:]])[None]
    with torch.no_grad():
        eager = tmp(f, o, ages, torch.ones(1, T, dtype=torch.bool))
    want = torch.softmax(eager["stage_logits"][0] / 1.5, -1).numpy()
    np.testing.assert_allclose(pred.stage_probs, want, atol=1e-5)
    assert pred.lid_open == pytest.approx(float(eager["lid_angle"][0]), abs=1e-5)
    np.testing.assert_allclose(clf.last_events.object_xyz, eager["object_xyz"][0].numpy(), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("trace_dev,run_dev", [("cpu", "cuda"), ("cuda", "cpu"), ("cuda", "cuda")])
def test_export_runs_on_any_device(cfg, tmp_path, trace_dev, run_dev):
    """A trace records device arguments and index tensors as constants: the modules must avoid them, or a
    checkpoint only runs on the device it was exported on (the runtime loads it on runtime.yaml's device)."""
    torch.manual_seed(0)
    enc, tmp = FrameEncoder(cfg, load_backbone("tiny", None)).eval(), TemporalHeads(cfg).eval()
    f, o, a, v = frames(cfg)
    v[:, :2] = False
    images = {cam: torch.rand(1, 3, *hw) for cam, hw in VISION_IMAGE_HW.items()}
    proprio = torch.randn(1, VISION_PROPRIO_DIM)
    with torch.no_grad():
        want_t, want_e = tmp(f, o, a, v), enc(images, proprio)
    out = export_checkpoint(enc.to(trace_dev), tmp.to(trace_dev), tmp_path / "ckpt")
    t_mod = torch.jit.load(str(out / "temporal_heads.pt"), map_location=run_dev)
    e_mod = torch.jit.load(str(out / "frame_encoder.pt"), map_location=run_dev)
    with torch.no_grad():
        got_t = t_mod(f.to(run_dev), o.to(run_dev), a.to(run_dev), v.to(run_dev))
        got_e = e_mod({k: x.to(run_dev) for k, x in images.items()}, proprio.to(run_dev))
    for k in OUTPUT_SHAPES:
        torch.testing.assert_close(got_t[k].cpu(), want_t[k], atol=1e-5, rtol=1e-4)
    for k in want_e:
        torch.testing.assert_close(got_e[k].cpu(), want_e[k], atol=1e-5, rtol=1e-4)
