"""Train the vision event classifier on a frame cache, calibrate it and export the runtime checkpoint.

    python3 scripts/train_vision_classifier.py --cache CACHE --run RUN [options]
    python3 scripts/train_vision_classifier.py --run RUN --resume [--epochs N]
    python3 scripts/train_vision_classifier.py --run RUN --export-only [--export-dir DIR]

Run directory::

    args.json         options of this run
    split.json        train / val cases ("batch/case"), from a hash of each case: stable as data arrives
    log.jsonl         one record per log interval ("train") and per validation ("val")
    last.pt, best.pt  trainable weights (the backbone is reloaded from its weight file), optimizer,
                      schedule, step, split. best = lowest validation loss
    val_best.json     validation metrics of best.pt
    calibration.json  temperatures fitted on the validation cases, NLL before / after
    export/           the runtime checkpoint of best.pt (meta.json, frame_encoder.pt, temporal_heads.pt)

Training: a batch holds B windows of T frames at 5 Hz (front-padded at an episode start). Every real frame
goes through the frame encoder once, the temporal heads run causally over the window, and every step is
supervised (``forward_dense``). Step i equals the runtime output when that frame is the newest, given the
frames before it. The backbone stays frozen; bf16 autocast on CUDA. Photometric jitter (brightness,
contrast, saturation) is drawn per window and camera, so it does not flicker over time.

Validation runs the runtime computation itself (``evaluate.evaluate_eager``): every frame is the newest
frame of the window of the T frames before it. Its loss (the training loss weights) selects best.pt.

Export traces the modules on ``--export-device`` (default: the training device). The modules avoid
traced device constants, so the checkpoint runs on any device (``test_export_runs_on_any_device``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from .backbone import load_backbone
from .dataset import (
    CAMERAS,
    FrameCache,
    WindowDataset,
    proprio_stats,
    split_cases,
    worker_init,
)
from .evaluate import (
    CHECK_DEBOUNCE,
    CHECK_HIGH,
    CHECK_LOW,
    compute_metrics,
    evaluate_eager,
    fit_temperatures,
    format_report,
    summarize,
)
from .export import export_checkpoint
from .losses import DEFAULT_WEIGHTS, vision_losses
from .model import (
    N_OBJ,
    FrameEncoder,
    TemporalHeads,
    VisionModelConfig,
    count_parameters,
)

log = logging.getLogger(__name__)

TRAIN_FORMAT = "astra-vision-train/1"
WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "checkpoints" / "dinov2"
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dinov2/{name}/{name}_pretrain.pth"


# ====================================================================== model
def default_backbone_weights(name: str) -> Path | None:
    """src/astra/checkpoints/dinov2/<name>_pretrain.pth for the DINOv2 backbones; None for "tiny" (tests)."""
    return None if name == "tiny" else WEIGHTS_DIR / f"{name}_pretrain.pth"


def resolve_weights(name: str, arg: str | None) -> Path | None:
    if arg is not None:
        return None if arg.lower() == "none" else Path(arg)
    return default_backbone_weights(name)


def build_model(cfg: VisionModelConfig, weights: Path | None, device: Any) -> tuple[FrameEncoder, TemporalHeads]:
    if weights is not None and not Path(weights).is_file():
        raise FileNotFoundError(f"backbone weights not found: {weights}\n  download: "
                                f"{WEIGHTS_URL.format(name=cfg.backbone)}")
    encoder = FrameEncoder(cfg, load_backbone(cfg.backbone, weights)).to(device)
    return encoder, TemporalHeads(cfg).to(device)


def trainable_state(encoder: FrameEncoder, include_backbone: bool) -> dict[str, torch.Tensor]:
    return {k: v for k, v in encoder.state_dict().items() if include_backbone or not k.startswith("backbone.")}


def load_trained(path: str | Path, device: Any, backbone_weights: str | None = None
                 ) -> tuple[FrameEncoder, TemporalHeads, dict[str, Any]]:
    """Modules of a training checkpoint (last.pt / best.pt), in eval mode → (encoder, temporal, checkpoint)."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if ckpt.get("format") != TRAIN_FORMAT:
        raise ValueError(f"{path}: format {ckpt.get('format')!r}, expected {TRAIN_FORMAT!r}")
    cfg = VisionModelConfig.from_dict(ckpt["model"])
    embedded = ckpt.get("backbone_embedded", False)
    weights = None if embedded else resolve_weights(cfg.backbone, backbone_weights or ckpt.get("backbone_weights"))
    encoder, temporal = build_model(cfg, weights, "cpu")
    missing, unexpected = encoder.load_state_dict(ckpt["encoder"], strict=False)
    bad = [k for k in missing if embedded or not k.startswith("backbone.")]
    if bad or unexpected:
        raise RuntimeError(f"{path}: encoder weights do not match (missing {bad}, unexpected {unexpected})")
    temporal.load_state_dict(ckpt["temporal"], strict=True)
    return encoder.to(device).eval(), temporal.to(device).eval(), ckpt


def param_groups(modules: list[torch.nn.Module], weight_decay: float) -> list[dict[str, Any]]:
    """Weight decay on matrices only: not on biases, norms, embeddings, queries or the CLS token."""
    decay, no_decay = [], []
    for mod in modules:
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            leaf = name.rsplit(".", 1)[-1]
            if p.ndim < 2 or leaf in ("cls", "cam_emb", "type_emb", "hand_emb") or "queries" in leaf:
                no_decay.append(p)
            else:
                decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_lambda(warmup: int, total: int, min_frac: float) -> Any:
    """Linear warmup, then cosine decay to ``min_frac`` of the peak at ``total`` steps."""
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        t = min(1.0, (step - warmup) / max(total - warmup, 1))
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * t))
    return f


# ====================================================================== one training step
def color_jitter(images: dict[str, torch.Tensor], window_of: torch.Tensor, n_windows: int, strength: float,
                 gen: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    """Brightness, contrast and saturation factors in [1 - s, 1 + s], one draw per (window, camera)."""
    out = {}
    for cam, x in images.items():
        u = torch.rand(n_windows, 3, device=x.device, generator=gen) * 2 - 1
        p = (1 + strength * u)[window_of][:, :, None, None, None]          # (M, 3, 1, 1, 1)
        x = x * p[:, 0]
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * p[:, 1] + mean
        gray = (x * x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
        out[cam] = ((x - gray) * p[:, 2] + gray).clamp_(0.0, 1.0)
    return out


def forward_batch(encoder: FrameEncoder, temporal: TemporalHeads, batch: dict[str, Any], device: Any,
                  amp_dtype: Any = None, jitter: float = 0.0, gen: torch.Generator | None = None
                  ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Dense outputs (B, T, ...) float32 of a batch of windows and its valid mask (B, T).

    Only the real frames are encoded; padded steps get zero tokens (the temporal heads mask them)."""
    valid = batch["valid"].to(device, non_blocking=True)
    b, t = valid.shape
    flat = valid.reshape(-1).nonzero(as_tuple=True)[0]
    images = {}
    for cam in CAMERAS:
        x = batch["images"][cam].to(device, non_blocking=True)
        images[cam] = x.reshape(b * t, *x.shape[2:])[flat].permute(0, 3, 1, 2).float().div_(255.0)
    if jitter > 0:
        images = color_jitter(images, flat // t, b, jitter, gen)
    proprio = batch["proprio"].to(device, non_blocking=True).reshape(b * t, -1)[flat]
    ages = batch["ages"].to(device, non_blocking=True)
    use_amp = amp_dtype is not None and torch.device(device).type == "cuda"
    with torch.autocast(device_type="cuda", dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
        enc = encoder(images, proprio)
        ft, ot = enc["frame_token"], enc["object_tokens"]
        d = ft.shape[-1]
        frames = ft.new_zeros(b * t, d).index_copy(0, flat, ft).reshape(b, t, d)
        objects = ot.new_zeros(b * t, N_OBJ, d).index_copy(0, flat, ot).reshape(b, t, N_OBJ, d)
        out = temporal.forward_dense(frames, objects, ages, valid)
    return {k: v.float() for k, v in out.items()}, valid


# ====================================================================== validation
def validate(encoder: FrameEncoder, temporal: TemporalHeads, seqs: list, cache: FrameCache, device: Any,
             amp_dtype: Any, weights: dict[str, float], args: argparse.Namespace) -> dict[str, Any]:
    """Runtime-faithful validation → {"loss", "terms", "summary", "metrics"}."""
    res = evaluate_eager(encoder, temporal, seqs, encoder.cfg.window, cache.fps, device, amp_dtype, None,
                         args.check_low, args.check_high, args.check_debounce)
    out = {k: torch.from_numpy(v)[None] for k, v in res.outputs.items()}
    labels = {k: torch.from_numpy(v)[None] for k, v in res.labels.items()}
    valid = torch.ones(1, len(res.checks), dtype=torch.bool)
    with torch.no_grad():
        total, terms = vision_losses(out, labels, valid, weights)
    metrics = compute_metrics(res, cache.rate_hz)
    return {"loss": float(total), "terms": {k: float(v) for k, v in terms.items()},
            "summary": summarize(metrics), "metrics": metrics}


# ====================================================================== checkpoints
def save_checkpoint(path: Path, encoder: FrameEncoder, temporal: TemporalHeads, info: dict[str, Any],
                    optimizer: Any = None, scheduler: Any = None, scaler: Any = None) -> None:
    """Atomic write (temporary file, then rename): an interrupted save leaves the old file."""
    embedded = info["backbone_weights"] is None          # random backbone (tests): stored with the heads
    ckpt = {"format": TRAIN_FORMAT, "model": encoder.cfg.to_dict(), "backbone_embedded": embedded,
            "encoder": trainable_state(encoder, embedded), "temporal": temporal.state_dict(), **info}
    if optimizer is not None:
        ckpt.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    scaler=scaler.state_dict() if scaler is not None else None)
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, str(tmp))
    os.replace(tmp, path)


@contextlib.contextmanager
def full_precision() -> Any:
    """float32 matmuls and convolutions without TF32, as the runtime runs (PyTorch defaults for matmul).
    Training turns TF32 on; under it eager and traced modules may pick different kernels and differ by
    more than the export check allows."""
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def export_run(run: Path, which: str = "best", device: str | None = None, out_dir: Path | None = None,
               cache_dir: Path | None = None, calibrate: bool = True) -> Path:
    """Fit the temperatures on the run's validation cases and export ``which``.pt as a runtime checkpoint."""
    with full_precision():
        return _export_run(run, which, device, out_dir, cache_dir, calibrate)


def _export_run(run: Path, which: str, device: str | None, out_dir: Path | None, cache_dir: Path | None,
                calibrate: bool) -> Path:
    path = run / f"{which}.pt"
    if not path.is_file():
        path = run / "last.pt"
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder, temporal, ckpt = load_trained(path, device)
    cache = FrameCache(cache_dir or ckpt["args"]["cache"])
    val_cases = ckpt["split"]["val"]
    temps: dict[str, float] = {}
    calib: dict[str, Any] = {"checkpoint": str(path), "val_cases": len(val_cases)}
    seqs = cache.load(val_cases) if calibrate else []
    if seqs:
        res = evaluate_eager(encoder, temporal, seqs, encoder.cfg.window, cache.fps, device)
        temps, calib["heads"] = fit_temperatures(res.outputs, res.labels)
        calib["frames"] = len(res.checks)
        log.info("temperatures: %s", temps)
    else:
        log.warning("no validation sequences: exporting without temperatures (all 1.0)")
    calib["temperatures"] = temps
    (run / "calibration.json").write_text(json.dumps(calib, indent=1), encoding="utf-8")
    st = ckpt["state"]
    extra = {"training": {
        "run": str(run.resolve()), "checkpoint": path.name, "epoch": st.get("epoch"), "step": st.get("step"),
        "val_loss": st.get("best_val") if path.name == "best.pt" else st.get("last_val"),
        "cache": str(cache.root.resolve()), "label_version": cache.meta.get("label_version"),
        "backbone_weights": ckpt.get("backbone_weights"), "export_device": str(device),
        "exported": time.strftime("%Y-%m-%dT%H:%M:%S"), "train_cases": len(ckpt["split"]["train"]),
        "val_cases": val_cases,
    }}
    out = export_checkpoint(encoder, temporal, out_dir or run / "export", temps, extra)
    log.info("exported %s → %s", path.name, out)
    return out


# ====================================================================== training
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, help="frame cache (prepare_vision_dataset.py); stored in the run")
    ap.add_argument("--run", type=Path, required=True, help="run directory")
    g = ap.add_argument_group("model")
    g.add_argument("--backbone", default="dinov2_vitb14", choices=("dinov2_vitb14", "dinov2_vits14", "tiny"))
    g.add_argument("--backbone-weights", default=None,
                   help="official DINOv2 weight file [src/astra/checkpoints/dinov2/<backbone>_pretrain.pth]; "
                        "'none' = random (tests)")
    g.add_argument("--window", type=int, default=16, help="frames per window (T)")
    g.add_argument("--d-model", type=int, default=256)
    g.add_argument("--dropout", type=float, default=0.1)
    g.add_argument("--model-json", default=None, help='other VisionModelConfig fields, e.g. \'{"n_fusion_layers": 2}\'')
    g = ap.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=20)
    g.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = run all epochs)")
    g.add_argument("--batch-size", type=int, default=8, help="windows per step (B × T frames are encoded)")
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--min-lr-frac", type=float, default=0.05)
    g.add_argument("--warmup-steps", type=int, default=500)
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--grad-clip", type=float, default=1.0)
    g.add_argument("--color-jitter", type=float, default=0.2, help="photometric jitter strength (0 = off)")
    g.add_argument("--loss-weights", default=None, help=f"JSON overrides of {DEFAULT_WEIGHTS}")
    g.add_argument("--workers", type=int, default=8, help="DataLoader workers")
    g.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group("split and validation")
    g.add_argument("--val-frac", type=float, default=0.1, help="share of cases held out (hash of the case)")
    g.add_argument("--val-batches", nargs="*", default=[], help="hold out these whole batches as well")
    g.add_argument("--val-every", type=int, default=1, help="validate every N epochs (and after the last)")
    g.add_argument("--patience", type=int, default=0,
                   help="stop early after N consecutive val checks without improving best metric (0 = off)")
    g.add_argument("--select-metric", default="loss", choices=("loss", "task14_acc"),
                   help="validation metric for best.pt selection and --patience [loss]")
    g.add_argument("--val-max-sequences", type=int, default=0, help="validate on at most N sequences (0 = all)")
    g.add_argument("--check-low", type=float, default=CHECK_LOW)
    g.add_argument("--check-high", type=float, default=CHECK_HIGH)
    g.add_argument("--check-debounce", type=int, default=CHECK_DEBOUNCE)
    g = ap.add_argument_group("system")
    g.add_argument("--device", default=None, help="[cuda:0 if available, else cpu]")
    g.add_argument("--amp", default=None, choices=("bf16", "fp16", "off"), help="[bf16 on CUDA, off on CPU]")
    g.add_argument("--log-every", type=int, default=20, help="steps between train log records")
    g = ap.add_argument_group("resume and export")
    g.add_argument("--resume", action="store_true", help="continue from RUN/last.pt (model and split from it)")
    g.add_argument("--init-from", type=Path, default=None,
                   help="initialize trainable weights from a checkpoint (e.g. best.pt) with a fresh optimizer/LR schedule")
    g.add_argument("--export-only", action="store_true", help="only calibrate and export (RUN/best.pt)")
    g.add_argument("--no-export", action="store_true", help="do not export after training")
    g.add_argument("--export-dir", type=Path, default=None, help="[RUN/export]")
    g.add_argument("--export-device", default=None, help="device to trace and calibrate on [--device]")
    return ap


def model_config(args: argparse.Namespace, cache: FrameCache) -> VisionModelConfig:
    over = json.loads(args.model_json) if args.model_json else {}
    cfg = VisionModelConfig(backbone=args.backbone, d_model=args.d_model, dropout=args.dropout, window=args.window,
                            rate_hz=cache.rate_hz)
    return VisionModelConfig.from_dict({**cfg.to_dict(), **over})


class JsonLog:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, rec: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def train(args: argparse.Namespace) -> dict[str, Any]:
    run: Path = args.run
    run.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    on_cuda = torch.device(device).type == "cuda"
    amp = args.amp or ("bf16" if on_cuda else "off")
    if amp == "bf16" and on_cuda and not torch.cuda.is_bf16_supported():
        amp = "fp16"
    amp_dtype = {"off": None, "bf16": torch.bfloat16, "fp16": torch.float16}[amp]
    if on_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    resume = None
    if (run / "last.pt").is_file():
        if not args.resume:
            raise SystemExit(f"{run} already has last.pt: pass --resume, or use a new --run")
        resume = torch.load(str(run / "last.pt"), map_location="cpu", weights_only=False)
        args.cache = args.cache or Path(resume["args"]["cache"])
    elif args.resume:
        raise SystemExit(f"--resume: no {run / 'last.pt'}")
    if args.cache is None:
        raise SystemExit("--cache is required")
    cache = FrameCache(args.cache)

    split = resume["split"] if resume else split_cases(cache.cases(), args.val_frac, args.seed, args.val_batches)
    (run / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    train_seqs = cache.load(split["train"])
    val_seqs = cache.load(split["val"], args.val_max_sequences or None)
    if not train_seqs:
        raise SystemExit(f"no training sequences in {cache.root} (cases: {len(split['train'])} train, "
                         f"{len(split['val'])} val)")
    new_cases = sorted(set(cache.cases()) - set(split["train"]) - set(split["val"]))
    if new_cases:
        log.warning("%d cases in the cache are not in this run's split (added after it started); not used",
                    len(new_cases))

    if resume:
        cfg = VisionModelConfig.from_dict(resume["model"])
        weights_arg = resume.get("backbone_weights")
        weights = None if resume.get("backbone_embedded") else resolve_weights(cfg.backbone, weights_arg)
    else:
        cfg = model_config(args, cache)
        weights = resolve_weights(cfg.backbone, args.backbone_weights)
    if abs(cfg.rate_hz - cache.rate_hz) > 1e-9:
        raise SystemExit(f"model at {cfg.rate_hz} Hz, cache at {cache.rate_hz} Hz")
    encoder, temporal = build_model(cfg, weights, device)
    if resume:
        encoder.load_state_dict(resume["encoder"], strict=False)
        temporal.load_state_dict(resume["temporal"])
    elif args.init_from is not None:
        init_ckpt = torch.load(str(args.init_from), map_location="cpu", weights_only=False)
        encoder.load_state_dict(init_ckpt["encoder"], strict=False)
        temporal.load_state_dict(init_ckpt["temporal"])
        log.info("initialized weights from %s (fresh optimizer & LR schedule)", args.init_from)
    else:
        mean, std = proprio_stats(train_seqs)
        encoder.set_proprio_stats(torch.from_numpy(mean), torch.from_numpy(std))
    loss_weights = resume["loss_weights"] if resume else {**DEFAULT_WEIGHTS, **json.loads(args.loss_weights or "{}")}

    ds = WindowDataset(train_seqs, cfg.window, cache.fps, args.seed)
    steps_per_epoch = max(1, len(ds) // args.batch_size)
    total = args.max_steps or args.epochs * steps_per_epoch
    optimizer = torch.optim.AdamW(param_groups([encoder, temporal], args.weight_decay), lr=args.lr,
                                  betas=(0.9, 0.98), fused=on_cuda)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(args.warmup_steps, total, args.min_lr_frac))
    scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16")
    state: dict[str, Any] = {"epoch": 0, "step": 0, "best_val": None, "best_epoch": None, "last_val": None}
    if resume:
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        if resume.get("scaler"):
            scaler.load_state_dict(resume["scaler"])
        state.update(resume["state"])

    run_args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (run / "args.json").write_text(json.dumps(run_args, indent=1), encoding="utf-8")
    info = {"args": run_args, "split": split, "backbone_weights": str(weights) if weights else None,
            "loss_weights": loss_weights}
    jlog = JsonLog(run / "log.jsonl")
    n_train = sum(len(s) for s in train_seqs)
    log.info("cache %s: %d train sequences (%d frames, %d cases), %d val sequences (%d cases)", cache.root,
             len(train_seqs), n_train, len(split["train"]), len(val_seqs), len(split["val"]))
    log.info("model: %s, %.1f M trainable parameters; %s, amp %s; %d windows of %d per epoch → %d steps/epoch, "
             "%d steps total", cfg.backbone, (count_parameters(encoder) + count_parameters(temporal)) / 1e6,
             device, amp, len(ds), cfg.window, steps_per_epoch, total)
    if resume:
        log.info("resumed at epoch %d, step %d", state["epoch"], state["step"])

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + state["step"])
    done = bool(args.max_steps and state["step"] >= args.max_steps)
    for epoch in range(state["epoch"], args.epochs):
        if done:
            break
        ds.set_epoch(epoch)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                                             pin_memory=on_cuda, drop_last=len(ds) >= args.batch_size,
                                             worker_init_fn=worker_init if args.workers else None)
        encoder.train()
        temporal.train()
        t0, acc_n, acc = time.time(), 0, {"loss": 0.0}
        for batch in loader:
            out, valid = forward_batch(encoder, temporal, batch, device, amp_dtype, args.color_jitter, gen)
            labels = {k: v.to(device, non_blocking=True) for k, v in batch["labels"].items()}
            loss, terms = vision_losses(out, labels, valid, loss_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {float(loss)} at step {state['step']}: {terms}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]],
                                                  args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            state["step"] += 1
            acc_n += 1
            acc["loss"] += float(loss.detach())
            for k, v in terms.items():
                acc[k] = acc.get(k, 0.0) + float(v)
            if state["step"] % args.log_every == 0:
                dt = time.time() - t0
                rec = {"kind": "train", "epoch": epoch, "step": state["step"], "lr": scheduler.get_last_lr()[0],
                       "grad_norm": float(grad), "windows_per_s": acc_n * args.batch_size / max(dt, 1e-9),
                       "gpu_peak_gb": torch.cuda.max_memory_allocated(device) / 1e9 if on_cuda else 0.0,
                       **{k: v / acc_n for k, v in acc.items()}}
                jlog.write(rec)
                log.info("ep %d step %d  loss %.4f  lr %.2e  %.1f win/s  %.1f GB  %s", epoch, state["step"],
                         rec["loss"], rec["lr"], rec["windows_per_s"], rec["gpu_peak_gb"],
                         " ".join(f"{k} {rec[k]:.3f}" for k in terms))
                t0, acc_n, acc = time.time(), 0, {"loss": 0.0}
            if args.max_steps and state["step"] >= args.max_steps:
                done = True
                break
        state["epoch"] = epoch + 1
        last_epoch = done or state["epoch"] >= args.epochs
        if val_seqs and (state["epoch"] % args.val_every == 0 or last_epoch):
            v = validate(encoder, temporal, val_seqs, cache, device, amp_dtype, loss_weights, args)
            state["last_val"] = v["loss"]
            jlog.write({"kind": "val", "epoch": state["epoch"], "step": state["step"], "loss": v["loss"],
                        "terms": v["terms"], "summary": v["summary"]})
            log.info("val epoch %d: loss %.4f\n%s", state["epoch"], v["loss"], format_report(v["metrics"]))
            score = v["loss"] if args.select_metric == "loss" else -float(v["summary"].get("task14_acc") or 0.0)
            best_key = "best_val" if args.select_metric == "loss" else "best_select"
            prev_best = state.get(best_key)
            if prev_best is None or score < prev_best:
                state.update(best_val=v["loss"], best_epoch=state["epoch"], no_improve=0)
                state[best_key] = score
                save_checkpoint(run / "best.pt", encoder, temporal, {**info, "state": dict(state)})
                (run / "val_best.json").write_text(json.dumps(
                    {"epoch": state["epoch"], "step": state["step"], "loss": v["loss"], "terms": v["terms"],
                     "summary": v["summary"], "metrics": v["metrics"]}, indent=1), encoding="utf-8")
            else:
                state["no_improve"] = int(state.get("no_improve", 0)) + 1
                if args.patience > 0 and state["no_improve"] >= args.patience:
                    log.info("early stopping at epoch %d: no %s improvement for %d checks (best %.4f at ep %s)",
                             state["epoch"], args.select_metric, state["no_improve"], prev_best, state["best_epoch"])
                    done = True
        elif not val_seqs:
            save_checkpoint(run / "best.pt", encoder, temporal, {**info, "state": dict(state)})
        save_checkpoint(run / "last.pt", encoder, temporal, {**info, "state": dict(state)}, optimizer, scheduler,
                        scaler)
    log.info("training done: epoch %d, step %d, best val loss %s (epoch %s)", state["epoch"], state["step"],
             state["best_val"], state["best_epoch"])
    if not args.no_export:
        export_run(run, "best", args.export_device or device, args.export_dir)
    return state


def main(argv: list[str] | None = None) -> Any:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.export_only:
        dev = args.export_device or args.device
        return export_run(args.run, "best", dev, args.export_dir, args.cache)
    return train(args)


if __name__ == "__main__":
    main()
