"""Phase 1 check: GR00T loaded by RLinf, fed by our converters, acts like the eval backend.

    scripts/start_train.sh python -m astra.rl.model_check [--checkpoint DIR] [--n-obs N] [--k K]

Same observations (the test fakes through Astra's adapter, packed exactly as AstraStageEnv sends them)
into
  A. Astra's Gr00tPolicyBackend (Gr00tPolicy.get_action, as at evaluation), first 20 steps of the chunk
  B. RLinf's GR00T_N1_7_ForRLActionPrediction.predict_action_batch(mode="eval") with the "astra"
     converters (no exploration noise)
GR00T samples its actions from noise, and the two paths draw that noise differently, so equal seeds
do not give equal actions. The check compares the action distributions instead: K samples per
observation from each, and the gap between their means against the gap between two halves of A's own
samples. Then B in mode="train" (flow-SDE exploration) must return log-probs and values. PASSED when
B's means sit no further from A's than A's halves sit from each other (x1.5).

RLinf's text padding must be off (rl_head_config.padding_value 0): padding input_ids to 570 tokens
changes GR00T's actions (the action head attends over the padded backbone tokens), measured here as
a gap of 0.655 against 0.390. With it off the gap is 0.396.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

CHUNK = 20  # control steps executed per inference, as runtime.yaml executor.execute_steps.groot


def rlinf_model_cfg(checkpoint: str, chunk: int = CHUNK):
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "model_type": "gr00t_n1d7", "model_path": checkpoint, "precision": "bf16",
        "embodiment_tag": "new_embodiment", "num_action_chunks": chunk, "denoising_steps": 4,
        "obs_converter_type": "astra", "add_value_head": True,
        "rl_head_config": {"joint_logprob": False, "noise_method": "flow_sde", "ignore_last": False,
                           "safe_get_logprob": False, "noise_anneal": False, "noise_params": [0.7, 0.3, 400],
                           "noise_level": 0.5, "action_noise_scale": 0.0, "add_value_head": True,
                           "chunk_critic_input": False, "detach_critic_input": True, "disable_dropout": True,
                           "use_vlm_value": False, "value_vlm_mode": "mean_token", "padding_value": 0},
    })


def mean_gap(x: np.ndarray, y: np.ndarray, sd: np.ndarray) -> float:
    """Mean |difference of sample means| over (obs, step, dim), in units of sd. x, y: (N, K, T, D)."""
    return float((np.abs(x.mean(axis=1) - y.mean(axis=1)) / sd).mean())


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/workspace/checkpoints/checkpoint-30000-rlinf")
    ap.add_argument("--n-obs", type=int, default=3)
    ap.add_argument("--k", type=int, default=16, help="samples (seeds) per observation")
    args = ap.parse_args(argv)
    sys.path.insert(0, "/workspace/src/tests")

    import torch
    from fakes import make_raw_obs

    from astra.adapter.observation_adapter import ObservationAdapter
    from astra.orchestrator.stage_specs import STAGE_PROMPTS
    from astra.policies.groot_policy import Gr00tPolicyBackend
    from astra.rl import rlinf_env
    from astra.schema import load_schema
    from astra.types import OrchestratorEvent, OrchestratorOutput, Stage

    rlinf_env.register()
    prompt = STAGE_PROMPTS[2]
    adapter = ObservationAdapter(load_schema("/workspace/src/astra/config/schema.yaml"), {"history_seconds": 3.0},
                                 use_stage_conditioning=False)
    adapter.load()
    adapter.reset()
    rng = np.random.default_rng(0)
    canon, views = [], []
    for _ in range(args.n_obs):
        o = adapter.process(make_raw_obs(rng))
        canon.append(o)
        views.append(adapter.groot_view(o, prompt))
    env_obs = {
        "main_images": torch.from_numpy(np.stack([v.video["head"][0, 0] for v in views])),
        "extra_view_images": torch.from_numpy(np.stack([np.stack([v.video[k][0, 0] for k in ("left_wrist", "right_wrist")])
                                                        for v in views])),
        "states": rlinf_env.pack_state(torch.from_numpy(np.stack([np.asarray(o.state, np.float32) for o in canon]))),
        "task_descriptions": [prompt] * args.n_obs,
    }
    state_err = np.abs(rlinf_env.unpack_state(env_obs["states"].to(torch.bfloat16).float())
                       - np.stack([o.state for o in canon])).max()
    print(f"[0] state after RLinf's bf16 round trip: max error {state_err:.2e}")

    # A: the eval backend
    backend = Gr00tPolicyBackend(args.checkpoint, device="cuda:0", strict=True)
    backend.load()
    orch = OrchestratorOutput(Stage.PACK_COMPONENT, 0, prompt, OrchestratorEvent.NONE, 10.0)

    def eval_sample(i: int, seed: int) -> np.ndarray:
        torch.manual_seed(seed)
        return backend.predict(canon[i], views[i], orch).actions[:CHUNK]

    a_eval = np.stack([[eval_sample(i, 1000 * i + k) for k in range(args.k)] for i in range(args.n_obs)])

    # Exact checks on observation 0: processed inputs, and the sampler with and without autocast.
    from gr00t.data.types import MessageType
    from gr00t.policy.gr00t_policy import _rec_to_dtype

    pol = backend.policy
    language = {backend.language_key: [[prompt]]}
    raw0 = {"video": views[0].video, "state": views[0].state, "language": language}
    step = pol._to_vla_step_data(pol._unbatch_observation(raw0)[0])
    eval_inputs = pol.collate_fn([pol.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])])
    eval_inputs = dict(eval_inputs.get("inputs", eval_inputs))
    rl_inputs = pol.processor.process_observation(
        {k: v[:1] for k, v in rlinf_env.convert_obs({k: v[:1] for k, v in env_obs.items()}).items()},
        pol.embodiment_tag)
    diffs = {}
    for k in sorted(set(eval_inputs) | set(rl_inputs)):
        a, b = eval_inputs.get(k), rl_inputs.get(k)
        if a is None or b is None:
            diffs[k] = "missing in " + ("eval" if a is None else "rlinf")
        elif tuple(a.shape) != tuple(b.shape):
            diffs[k] = f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
        else:
            diffs[k] = float((torch.as_tensor(a).float() - torch.as_tensor(b).float()).abs().max())
    print(f"[A] processed inputs, eval path vs RLinf path (max |diff| per key): {diffs}")
    inputs16 = _rec_to_dtype(pol.collate_fn([pol.processor([{"type": MessageType.EPISODE_STEP.value,
                                                             "content": step}])]), dtype=torch.bfloat16)
    inputs16 = {k: ({kk: (vv.to("cuda:0") if hasattr(vv, "to") else vv) for kk, vv in v.items()}
                    if isinstance(v, dict) else (v.to("cuda:0") if hasattr(v, "to") else v))
                for k, v in inputs16.items()}
    outs = {}
    for name, ctx in (("plain", None), ("autocast", torch.autocast("cuda", dtype=torch.bfloat16))):
        torch.manual_seed(4242)
        with torch.inference_mode():
            if ctx is None:
                outs[name] = pol.model.get_action(**inputs16)["action_pred"].float().cpu()
            else:
                with ctx:
                    outs[name] = pol.model.get_action(**inputs16)["action_pred"].float().cpu()
    torch.manual_seed(4242)
    with torch.inference_mode():
        again = pol.model.get_action(**inputs16)["action_pred"].float().cpu()
    print(f"[B] same inputs, same seed (normalised actions): plain vs plain {float((again - outs['plain']).abs().max()):.5f}, "
          f"plain vs autocast {float((outs['autocast'] - outs['plain']).abs().max()):.5f}")
    backend = pol = None  # free the eval copy before loading the RLinf one
    torch.cuda.empty_cache()

    # B: the RLinf model
    from rlinf.models.embodiment.gr00t import get_model

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = get_model(rlinf_model_cfg(args.checkpoint)).to("cuda:0")
    model.eval()
    load_s = time.time() - t0
    mem_model = torch.cuda.memory_allocated() / 2**30
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        rows = []
        for i in range(args.n_obs):
            one = {k: v[i:i + 1] for k, v in env_obs.items()}
            row = []
            for k in range(args.k):
                torch.manual_seed(77 + 1000 * i + k)
                act, _ = model.predict_action_batch(one, mode="eval")
                row.append(np.asarray(act)[0])
            rows.append(row)
        a_rl = np.stack(rows)  # (N, K, T, 23)
        act_b, res = model.predict_action_batch(env_obs, mode="train")

    sd = a_eval.std(axis=1).mean(axis=0) + 1e-3  # (T, 23)
    h = args.k // 2
    d_same = mean_gap(a_eval[:, :h], a_eval[:, h:], sd)  # two halves of the eval samples
    d_cross = mean_gap(a_eval[:, :h], a_rl[:, :h], sd)   # eval half vs RLinf half, same sample sizes
    print(f"[1] RLinf model loaded in {load_s:.0f} s: {mem_model:.2f} GiB, {trainable / 1e9:.2f}B of "
          f"{total / 1e9:.2f}B parameters trainable")
    print(f"[2] action distributions, {args.k} samples x {args.n_obs} observations (mean sample std "
          f"{float(a_eval.std(axis=1).mean()):.3f}): gap of means eval vs eval {d_same:.3f}, eval vs RLinf "
          f"{d_cross:.3f} (std units); per group eval vs RLinf: "
          + ", ".join(f"{n} {mean_gap(a_eval[..., sl][:, :h], a_rl[..., sl][:, :h], sd[:, sl]):.3f}"
                      for n, sl in (("left_eef", slice(0, 9)), ("right_eef", slice(9, 18)),
                                    ("gripper", slice(18, 20)), ("base", slice(20, 23)))))
    for n, sl in (("left_eef", slice(0, 9)), ("right_eef", slice(9, 18)), ("gripper", slice(18, 20)),
                  ("base", slice(20, 23))):
        same = np.abs(a_eval[:, :h, :, sl].mean(1) - a_eval[:, h:, :, sl].mean(1)).mean()
        cross = np.abs(a_eval[:, :h, :, sl].mean(1) - a_rl[:, :h, :, sl].mean(1)).mean()
        print(f"    {n:9s} absolute gap of means: eval vs eval {same:.4f}, eval vs RLinf {cross:.4f}; "
              f"means eval {a_eval[..., sl].mean():.3f}, RLinf {a_rl[..., sl].mean():.3f}")
    lp, val = res.get("prev_logprobs"), res.get("prev_values")
    print(f"[3] mode train: actions {tuple(np.asarray(act_b).shape)}, logprobs "
          f"{None if lp is None else tuple(lp.shape)}, values {None if val is None else tuple(val.shape)}, "
          f"cached inputs {sorted(res.get('forward_inputs', {}))[:8]}")
    print(f"[4] peak GPU memory (inference, batch {args.n_obs}): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    ok = d_cross < 1.5 * d_same + 0.02 and lp is not None and val is not None
    print("MODEL CHECK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
