"""Action parity between the eval GR00T image and the RL training image. Run by scripts/rl_parity_test.sh.

    python rl_parity_test.py dump OUT.npz      # inside one image: seeded actions for fixed inputs
    python rl_parity_test.py compare A.npz B.npz

RL post-training starts from checkpoint-30000 as the training image runs it (Isaac-GR00T at
RL_GR00T_COMMIT, torch from the sim image, SDPA attention), while the eval server runs it at
ISAAC_GR00T_COMMIT. Training only improves the policy we submit if both give the same actions for the
same inputs, so "dump" runs the same observations and seeds through the Astra pipeline in each image,
and "compare" sets the gap against the policy's own seed-to-seed spread.

Inputs are the test fakes (synthetic images, seeded), so this checks the model's numerics, not
task performance. Mounts: /astra = this repo, /task = the task repo, /ckpt = the checkpoint,
/hf = the hub cache with Cosmos-Reason2-2B.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

N_OBS = 4  # observations, each with its own seed
SPREAD_SEEDS = 4  # extra seeds on observation 0 to measure the seed-to-seed spread
PROMPT = "Lift the chamber top"


def dump(out: Path) -> int:
    sys.path[:0] = ["/astra/src", "/astra/src/tests", "/task"]
    import torch
    import transformers

    from astra.adapter.observation_adapter import ObservationAdapter
    from astra.policies.groot_policy import Gr00tPolicyBackend
    from astra.schema import load_schema
    from astra.types import OrchestratorEvent, OrchestratorOutput, Stage
    from fakes import make_raw_obs

    try:
        import flash_attn

        attn = f"flash_attn {flash_attn.__version__}"
    except ImportError:
        attn = "sdpa (no flash_attn)"
    import gr00t

    env = (f"torch {torch.__version__} | transformers {transformers.__version__} | numpy {np.__version__} | "
           f"{attn} | gr00t {Path(gr00t.__file__).parent}")
    print(env)

    backend = Gr00tPolicyBackend("/ckpt", device="cuda:0", strict=True)
    backend.load()
    adapter = ObservationAdapter(load_schema("/astra/src/astra/config/schema.yaml"), {"history_seconds": 3.0},
                                 use_stage_conditioning=False)
    adapter.load()
    adapter.reset()
    orch = OrchestratorOutput(Stage.LIFT_LID, 0, PROMPT, OrchestratorEvent.NONE, 10.0)
    rng = np.random.default_rng(0)
    obs = []
    for _ in range(N_OBS):
        o = adapter.process(make_raw_obs(rng))
        obs.append((o, adapter.groot_view(o, PROMPT)))

    def act(i: int, seed: int) -> np.ndarray:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        return np.asarray(backend.predict(obs[i][0], obs[i][1], orch).actions, np.float64)

    actions = np.stack([act(i, 1000 + i) for i in range(N_OBS)])
    spread = np.stack([act(0, 2000 + s) for s in range(SPREAD_SEEDS)])
    np.savez(out, actions=actions, spread=spread, env=env)
    print(f"saved {out}: actions {actions.shape}, finite {np.isfinite(actions).all()}")
    return 0


def compare(a_path: Path, b_path: Path) -> int:
    a, b = np.load(a_path), np.load(b_path)
    print(f"A {a_path.name}: {a['env']}\nB {b_path.name}: {b['env']}")
    gap = np.abs(a["actions"] - b["actions"])
    s = a["spread"]
    seed_spread = np.abs(s[:, None] - s[None, :]).max(axis=(0, 1))  # per step and dim, over seed pairs
    print(f"A vs B, same inputs and seeds: max |diff| {gap.max():.6f}, mean {gap.mean():.6f}, "
          f"bit-identical {np.array_equal(a['actions'], b['actions'])}")
    print(f"seed-to-seed spread in A (obs 0): max {seed_spread.max():.4f}, mean {seed_spread.mean():.4f}")
    ratio = gap.max() / max(seed_spread.max(), 1e-12)
    ok = ratio < 0.1
    print(f"gap / spread = {ratio:.4f} -> {'PARITY OK' if ok else 'PARITY FAILED'} (threshold 0.1)")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "dump":
        sys.exit(dump(Path(sys.argv[2])))
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        sys.exit(compare(Path(sys.argv[2]), Path(sys.argv[3])))
    print(__doc__)
    sys.exit(2)
