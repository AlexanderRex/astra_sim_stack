"""Router, scripted wipe, and the full AstraPolicy loop against a fake env."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import yaml
from fakes import FakeEnv
from test_postprocess import canon, model_action

from astra.policies.base import PolicyBackend
from astra.policies.router import PolicyRouter
from astra.policies.scripted_wipe import ScriptedWipe, default_waypoints
from astra.types import (
    ActionChunk,
    OrchestratorEvent,
    OrchestratorOutput,
    PolicySource,
    Stage,
)

from conftest import SRC


class FrameRecorder(list):
    """Video writer stand-in: BasePolicy.add_video_frame calls add_image once per frame."""

    def add_image(self, image):
        self.append(image)


def orch_out(event=OrchestratorEvent.NONE, stage=Stage.LIFT_LID, arm=None):
    return OrchestratorOutput(stage, 0, "p", event, 0, arm)


class Dummy(PolicyBackend):
    """Learned-policy stand-in: a chunk that holds the observed pose (or fails on demand)."""

    source = PolicySource.ACT
    fps = 50.0

    def __init__(self, fail=False, T=40):
        super().__init__()
        self.fail, self.T, self.calls, self.resets = fail, T, 0, 0

    def load(self):
        self.loaded = True

    def reset(self):
        self.resets += 1

    def predict(self, obs, view, orch):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        a = model_action(pos_l=tuple(obs.eef_base_pos[0]), pos_r=tuple(obs.eef_base_pos[1]), base=(0.2, 0, 0))
        return ActionChunk(np.tile(a, (self.T, 1)), self.source, self.fps, obs.tick, orch.stage)


class FakeAdapter:
    def act_view(self, obs, stage):
        return None

    def groot_view(self, obs, prompt):
        return None


def router(act=None, script=None, **cfg):
    r = PolicyRouter({"stage_to_source": ["act", "act", "act", "script", "act", "act"], **cfg}, act, None, script)
    r.load()
    r.reset()
    return r


def test_router_switching():
    script = ScriptedWipe({})
    r = router(Dummy(), script)
    assert r.active_source == PolicySource.ACT
    assert r.select_source(orch_out()) == (PolicySource.ACT, False)
    assert r.select_source(orch_out(OrchestratorEvent.ADVANCE_KEEP_QUEUE, Stage.PACK_COMPONENT)) == (PolicySource.ACT, False)
    assert r.select_source(orch_out(OrchestratorEvent.ADVANCE, Stage.WIPE_CHAMBER)) == (PolicySource.ACT, True)
    assert r.select_source(orch_out(OrchestratorEvent.ENTER_SCRIPT, Stage.WIPE_CHAMBER, 1)) == (PolicySource.SCRIPT, True)
    chunk = r.get_chunk(canon(grip=(0, 1.2)), orch_out(stage=Stage.WIPE_CHAMBER, arm=1), FakeAdapter())
    assert chunk.source == PolicySource.SCRIPT and script.started and script.wiping_arm == 1
    assert r.select_source(orch_out(OrchestratorEvent.RETRY, Stage.WIPE_CHAMBER)) == (PolicySource.ACT, True)
    assert r.backends[PolicySource.ACT].resets >= 2


def test_router_faults_fall_back_to_hold():
    r = router(Dummy(fail=True))
    c = r.get_chunk(canon(), orch_out(), FakeAdapter())
    assert c.source == PolicySource.HOLD and r.fault_count == 1
    np.testing.assert_allclose(c.actions[0, 0:3], [0.5, 0.2, 1.0])
    assert router().get_chunk(canon(), orch_out(), FakeAdapter()).source == PolicySource.HOLD  # no backends


def test_scripted_wipe_pattern():
    sw = ScriptedWipe({"n_contacts": 6, "dwell_s": 0.5, "press_s": 0.1, "lift_m": 0.03, "press_depth_m": 0.02})
    sw.load()
    assert sw.waypoints.shape == (6, 6)
    obs = canon(grip=(0.0, 1.2))
    sw.start(obs, 1)
    rows = []
    while not sw.done:
        c = sw.predict(obs, None, orch_out(stage=Stage.WIPE_CHAMBER, arm=1))
        assert c.fps == 50.0 and c.source == PolicySource.SCRIPT
        rows.append(c.actions)
    rows = np.concatenate(rows)
    assert sw.contacts_done == 6
    z = rows[:, 9 + 2]
    pressed = z < 1.0 - 0.019
    # six separate dwell phases at the pressed depth, each at least dwell_s long
    edges = np.flatnonzero(np.diff(pressed.astype(int)) == 1)
    assert len(edges) == 6
    assert np.all(rows[:, 19] == 1.0) and np.all(rows[:, 18] == 0.0)  # right closed, left as observed
    np.testing.assert_allclose(rows[:, 0:3], np.tile([0.5, 0.2, 1.0], (len(rows), 1)))  # other arm still
    np.testing.assert_allclose(rows[:, 20:], 0.0)
    assert len(default_waypoints(5, 0.04)) == 5


def test_scripted_wipe_waypoint_file(tmp_path):
    (tmp_path / "wp.yaml").write_text("waypoints:\n  - [0, 0, 0, 0, 0, 2]\n  - [0.05, 0, 0, 0, 0, 1]\n")
    sw = ScriptedWipe({"waypoints": str(tmp_path / "wp.yaml"), "n_contacts": 2})
    sw.load()
    np.testing.assert_allclose(sw.waypoints[0, 3:], [0, 0, 1])


# ---------------------------------------------------------------- full loop
def write_configs(tmp_path, **runtime_over):
    schema = yaml.safe_load((SRC / "astra/config/schema.yaml").read_text())
    runtime = yaml.safe_load((SRC / "astra/config/runtime.yaml").read_text())
    runtime["device"] = "cpu"
    for k, v in runtime_over.items():
        runtime[k] = {**runtime.get(k, {}), **v} if isinstance(v, dict) else v
    (tmp_path / "schema.yaml").write_text(yaml.safe_dump(schema, sort_keys=False))
    (tmp_path / "runtime.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False))
    return {
        "astra_schema": str(tmp_path / "schema.yaml"),
        "astra_runtime": str(tmp_path / "runtime.yaml"),
        "actions_dim": 19,
        "accepted_action_dims": [19, 20],
        "decimation": 4,
        "env_cfg": {"num_envs": 1},
        "save_path": str(tmp_path / "out"),
    }


def make_policy(usr_args, backend=None):
    from astra.policy import AstraPolicy

    pol = AstraPolicy(usr_args)
    if backend is not None:
        pol.router.backends[PolicySource.ACT] = backend
    pol.reset_model()
    return pol


def test_eval_holds_with_fk_and_no_models(tmp_path, rng):
    usr = write_configs(tmp_path)
    pol = make_policy(usr)
    env = FakeEnv(rng, max_steps=60)
    frames = FrameRecorder()
    assert pol.eval(env, env.first_obs(), usr, frames) is False
    acts = np.stack(env.actions)
    assert acts.shape == (60, 20)
    assert np.all(acts[:, 14:16] == 1.0)  # grippers open
    np.testing.assert_allclose(acts[:, 16:20], 0.0)  # base still
    np.testing.assert_allclose(acts[1:, 0:7], np.repeat(acts[:1, 0:7], 59, 0), atol=1e-5)  # arm held
    assert len(frames) == pytest.approx(60 * 30 / 50, abs=2)
    summary = json.loads((tmp_path / "out" / "astra_episode.json").read_text())
    assert summary["stop_reason"] == "env terminated" and summary["ticks"] == 60


def test_eval_runs_a_policy_and_respects_the_safety_filter(tmp_path, rng):
    usr = write_configs(tmp_path)
    dummy = Dummy(T=40)
    pol = make_policy(usr, dummy)
    env = FakeEnv(rng, max_steps=100)
    pol.eval(env, env.first_obs(), usr, None)
    acts = np.stack(env.actions)
    assert dummy.calls == 4  # re-plan every 25 ticks
    np.testing.assert_allclose(acts[:, 16], 0.2, atol=1e-6)  # base velocity passed through
    steps = np.linalg.norm(np.diff(acts[:, 0:3], axis=0), axis=1)
    assert steps.max() <= 0.02 + 1e-6
    q = acts[:, 3:7]
    assert np.all(np.sum(q[1:] * q[:-1], axis=1) > 0)  # no quaternion sign flips


def test_eval_legacy_wheels_format(tmp_path, rng):
    usr = write_configs(tmp_path)
    usr["accepted_action_dims"] = [20]
    usr["actions_dim"] = 20
    pol = make_policy(usr, Dummy())
    env = FakeEnv(rng, max_steps=5)
    pol.eval(env, env.first_obs(), usr, None)
    acts = np.stack(env.actions)
    assert acts.shape == (5, 20)
    np.testing.assert_allclose(acts[:, 16:20], np.tile([0.2, 0.2, 0.2, 0.2], (5, 1)), atol=1e-6)


def test_grpc_batch_resets_only_completed_environments(tmp_path, rng, monkeypatch):
    from grpc_runner import run_astra_episodes

    class BatchedEnv:
        def __init__(self):
            self.slots = [FakeEnv(rng), FakeEnv(rng)]
            self.observation = self.batch()
            self.actions = []

        def batch(self):
            first, second = [slot.first_obs()["policy"] for slot in self.slots]
            return {"policy": {key: torch.cat((first[key], second[key])) for key in first},
                    "embodiment_general_obs": {}}

        def final_observation(self, index):
            return self.finals[index]

        def step(self, actions):
            self.actions.append(actions.copy())
            step = len(self.actions)
            self.step_applied = step != 2
            self.finals = [slot.first_obs() for slot in self.slots]
            finished = 0 if step < 3 else 1
            self.slots[finished] = FakeEnv(rng)
            return self.batch(), torch.tensor([step == 1, step == 3]), torch.tensor([step == 2, False])

    usr = write_configs(tmp_path)
    usr.update(env_cfg={"num_envs": 2}, test_num=3)
    monkeypatch.chdir(tmp_path)
    policy = make_policy(usr)
    env = BatchedEnv()
    run_astra_episodes(policy, env, usr)

    assert np.asarray(env.actions).shape == (3, 2, 20)
    assert not np.allclose(env.actions[0][0], env.actions[0][1])  # each uses its own observations
    assert not np.allclose(env.actions[0][0], env.actions[1][0])  # slot 0 restarted
    np.testing.assert_array_equal(env.actions[1][1], env.actions[2][1])  # rejected Step never advanced slot 1
    first = json.loads((tmp_path / "eval_result/env_0/test_0/astra_episode.json").read_text())
    second = json.loads((tmp_path / "eval_result/env_1/test_0/astra_episode.json").read_text())
    assert first["ticks"] == 1
    assert second["ticks"] == 2
    assert (tmp_path / "eval_result/env_0/test_1/astra_episode.json").is_file()


def test_eval_rejects_a_wrong_rate(tmp_path, rng):
    usr = write_configs(tmp_path)
    pol = make_policy(usr)
    env = FakeEnv(rng, max_steps=5)
    with pytest.raises(ValueError, match="differs"):
        pol.eval(env, env.first_obs(), dict(usr, decimation=8), None)


def test_eval_without_a_checkpoint_holds(tmp_path, rng):
    usr = write_configs(tmp_path)
    pol = make_policy(usr)
    env = FakeEnv(rng, max_steps=30)
    pol.eval(env, env.first_obs(), usr, None)
    assert len(env.actions) == 30


def test_eval_stops_at_the_episode_limit(tmp_path, rng):
    usr = write_configs(tmp_path, episode_limit_s=1.0)
    pol = make_policy(usr)
    env = FakeEnv(rng, max_steps=10_000)
    pol.eval(env, env.first_obs(), usr, None)
    assert len(env.actions) == 50


def _groot_with_modality(monkeypatch, tmp_path, video=("head", "left_wrist", "right_wrist"), state=None):
    """Gr00tPolicyBackend around a stub Gr00tPolicy whose modality config matches the Galbot fine-tune
    (state: checkpoint-25000's seven groups unless given)."""
    from types import SimpleNamespace

    import astra.policies.groot_policy as gp

    seen = {}
    cfg = {
        "video": SimpleNamespace(modality_keys=list(video), delta_indices=[0]),
        "state": SimpleNamespace(modality_keys=list(gp.STATE_KEYS if state is None else state), delta_indices=[0]),
        "action": SimpleNamespace(modality_keys=list(gp.GROUP_SLICES), delta_indices=list(range(40))),
        "language": SimpleNamespace(modality_keys=["annotation.human.task_description"], delta_indices=[0]),
    }

    class StubPolicy:
        def __init__(self, **kwargs):
            pass

        def get_modality_config(self):
            return cfg

        def get_action(self, observation):
            seen["language"] = observation["language"]
            seen["state"] = observation["state"]
            dims = {k: s.stop - s.start for k, s in gp.GROUP_SLICES.items()}
            return {k: np.zeros((1, 40, d), np.float32) for k, d in dims.items()}, {}

    monkeypatch.setattr(gp, "_import_gr00t", lambda: (StubPolicy, SimpleNamespace(NEW_EMBODIMENT="new_embodiment")))
    return gp.Gr00tPolicyBackend(str(tmp_path), device="cpu"), seen


def test_groot_uses_the_checkpoint_language_key(monkeypatch, tmp_path, schema, rng):
    from fakes import make_raw_obs

    from astra.adapter.observation_adapter import ObservationAdapter

    backend, seen = _groot_with_modality(monkeypatch, tmp_path)
    backend.load()
    assert backend.language_key == "annotation.human.task_description" and backend.action_horizon == 40
    a = ObservationAdapter(schema, {"history_seconds": 3.0}, use_stage_conditioning=False)
    a.load()
    a.reset()
    obs = a.process(make_raw_obs(rng))
    chunk = backend.predict(obs, a.groot_view(obs, "open the lid"), orch_out())
    assert chunk.actions.shape == (40, 23)
    assert seen["language"] == {"annotation.human.task_description": [["open the lid"]]}


def test_groot_rejects_a_checkpoint_with_other_cameras(monkeypatch, tmp_path):
    backend, _ = _groot_with_modality(monkeypatch, tmp_path, video=("ego_view",))
    with pytest.raises(ValueError, match="video keys"):
        backend.load()


def test_groot_sends_the_state_groups_of_the_checkpoint(monkeypatch, tmp_path, schema, rng):
    """checkpoint-30000 reads five state groups, checkpoint-25000 seven; each gets only its own."""
    from fakes import make_raw_obs

    from astra.adapter.observation_adapter import ObservationAdapter

    a = ObservationAdapter(schema, {"history_seconds": 3.0}, use_stage_conditioning=False)
    a.load()
    a.reset()
    obs = a.process(make_raw_obs(rng))
    old = ["left_arm_q", "right_arm_q", "gripper", "left_eef_world", "right_eef_world"]
    for keys in (old, old + ["left_eef_base", "right_eef_base"]):
        backend, seen = _groot_with_modality(monkeypatch, tmp_path, state=keys)
        backend.load()
        backend.predict(obs, a.groot_view(obs, "Pick up the sponge"), orch_out())
        assert list(seen["state"]) == keys
    np.testing.assert_array_equal(seen["state"]["left_eef_base"][0, 0], obs.state[34:43])
    backend, _ = _groot_with_modality(monkeypatch, tmp_path, state=old + ["torso_q"])
    with pytest.raises(ValueError, match="torso_q"):
        backend.load()


def test_groot_backend_through_a_server(schema, rng):
    """Server mode: the backend talks to a GR00T-protocol server (ZeroMQ REQ/REP, msgpack-numpy)."""
    pytest.importorskip("zmq")
    pytest.importorskip("msgpack_numpy")
    import threading

    import zmq
    from fakes import make_raw_obs

    import astra.policies.groot_policy as gp
    from astra.adapter.observation_adapter import ObservationAdapter
    from astra.policies.groot_client import pack, unpack

    modality = {
        "video": {"modality_keys": list(gp.VIDEO_KEYS), "delta_indices": [0]},
        "state": {"modality_keys": list(gp.STATE_KEYS), "delta_indices": [0]},
        "action": {"modality_keys": list(gp.GROUP_SLICES), "delta_indices": list(range(40)),
                   "action_configs": [  # checkpoint-25000, as the server serialises it
                       {"rep": "relative", "type": "eef", "format": "xyz+rot6d", "state_key": "left_eef_base"},
                       {"rep": "relative", "type": "eef", "format": "xyz+rot6d", "state_key": "right_eef_base"},
                       {"rep": "absolute", "type": "non_eef", "format": "default", "state_key": None},
                       {"rep": "absolute", "type": "non_eef", "format": "default", "state_key": None}]},
        "language": {"modality_keys": ["annotation.human.task_description"], "delta_indices": [0]},
    }
    dims = {k: s.stop - s.start for k, s in gp.GROUP_SLICES.items()}
    seen = {}
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    port = sock.bind_to_random_port("tcp://127.0.0.1")

    def serve(n):  # the real server's reply shapes (gr00t/policy/server_client.py)
        for _ in range(n):
            req = unpack(sock.recv())
            ep = req["endpoint"]
            if ep == "ping":
                reply = {"status": "ok"}
            elif ep == "get_modality_config":
                reply = {k: {"__ModalityConfig__": True, "as_json": v} for k, v in modality.items()}
            elif ep == "get_action":
                seen["obs"] = req["data"]["observation"]
                reply = [{k: np.full((1, 40, d), 0.5, np.float32) for k, d in dims.items()}, {}]
            elif ep == "reset":
                reply = {}
            else:
                reply = {"error": f"Unknown endpoint: {ep}"}
            sock.send(pack(reply))

    t = threading.Thread(target=serve, args=(5,), daemon=True)
    t.start()
    backend = gp.Gr00tPolicyBackend(None, server=f"127.0.0.1:{port}", server_wait_s=5)
    backend.load()  # ping + get_modality_config
    assert backend.loaded and backend.language_key == "annotation.human.task_description"
    assert backend.arm_actions == "relative (left_eef->left_eef_base, right_eef->right_eef_base)"
    a = ObservationAdapter(schema, {"history_seconds": 3.0}, use_stage_conditioning=False)
    a.load()
    a.reset()
    obs = a.process(make_raw_obs(rng))
    chunk = backend.predict(obs, a.groot_view(obs, "Lift the chamber top"), orch_out())
    assert chunk.actions.shape == (40, 23) and chunk.source == PolicySource.GROOT
    assert seen["obs"]["language"] == {"annotation.human.task_description": [["Lift the chamber top"]]}
    assert seen["obs"]["video"]["head"].dtype == np.uint8 and seen["obs"]["video"]["head"].shape == (1, 1, 480, 640, 3)
    assert seen["obs"]["state"]["left_eef_world"].dtype == np.float32
    assert list(seen["obs"]["state"]) == list(gp.STATE_KEYS)
    backend.reset()
    with pytest.raises(RuntimeError, match="Unknown endpoint"):
        backend.policy.call("nope")
    t.join(5)
    backend.policy.close()
    sock.close(0)
    ctx.term()


def test_runtime_overrides_merge_into_runtime_yaml(tmp_path):
    from astra.policy import load_runtime_config

    rt_path = SRC / "astra" / "config" / "runtime.yaml"
    base = load_runtime_config(rt_path)
    cfg = load_runtime_config(rt_path, {"groot": {"server": "127.0.0.1:5555"},
                                        "router": {"stage_to_source": ["groot"] * 6}, "episode_limit_s": 90.0})
    assert cfg["groot"]["server"] == "127.0.0.1:5555"
    assert cfg["groot"]["strict"] == base["groot"]["strict"]          # nested keys merge
    assert cfg["router"]["stage_to_source"] == ["groot"] * 6          # lists replace
    assert cfg["router"]["default_source"] == base["router"]["default_source"]
    assert cfg["episode_limit_s"] == 90.0
    with pytest.raises(KeyError, match="grooot"):
        load_runtime_config(rt_path, {"grooot": {"server": "x"}})


def test_groot_stage1_config_overrides_known_sections():
    from astra.policy import load_runtime_config

    usr = yaml.safe_load((SRC / "astra" / "config" / "groot_stage1.yml").read_text())
    cfg = load_runtime_config(SRC / "astra" / "config" / "runtime.yaml", usr["astra_runtime_overrides"])
    assert cfg["groot"]["server"] and set(cfg["router"]["stage_to_source"]) == {"groot"}
    assert cfg["episode_limit_s"] < cfg["orchestrator"]["stage_budget_s"][0]


def test_groot_submission_config_loads_the_baked_checkpoint_in_process():
    from astra.policy import load_runtime_config

    usr = yaml.safe_load((SRC / "astra" / "config" / "groot_submission.yml").read_text())
    cfg = load_runtime_config(SRC / "astra" / "config" / "runtime.yaml", usr["astra_runtime_overrides"])
    assert cfg["checkpoints"]["groot"] == "/opt/groot/checkpoint" and cfg["groot"]["server"] is None
    assert set(cfg["router"]["stage_to_source"]) == {"groot"} and "test_num" not in usr
