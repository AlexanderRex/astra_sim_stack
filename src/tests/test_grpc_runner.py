"""The runner keeps going after a policy error, but not when the policy cannot move the simulation, and steps
several environments of a one-robot policy together."""

import sys
import types

import pytest
import torch

import grpc_runner


class SteppingEnv:
    def __init__(self, endpoint):
        self.observation = {"policy": {"joint_pos": torch.zeros(1, 77)}, "embodiment_general_obs": {}}

    def step(self, action):
        self.observation = {**self.observation}  # a new observation after every step
        return self.observation, torch.tensor([False]), torch.tensor([False])


def run(tmp_path, monkeypatch, eval_fn, test_num):
    module = types.ModuleType("crashing_policy")

    class Policy:
        calls = 0

        def __init__(self, args):
            pass

        def reset_model(self):
            pass

        def eval(self, env, observation, args, video_writer):
            Policy.calls += 1
            eval_fn(Policy.calls, env)

    module.Policy = Policy
    monkeypatch.setitem(sys.modules, "crashing_policy", module)
    monkeypatch.setattr(grpc_runner, "GrpcEnv", SteppingEnv)
    config = tmp_path / "policy.yml"
    config.write_text(f"policy_name: crashing_policy:Policy\ntest_num: {test_num}\n")
    grpc_runner.main(str(config))
    return Policy


def test_policy_error_after_a_step_does_not_end_the_run(tmp_path, monkeypatch):
    def eval_fn(call, env):
        env.step(None)
        if call == 1:
            raise IndexError("bad frame")

    assert run(tmp_path, monkeypatch, eval_fn, test_num=3).calls == 3


def test_repeated_error_without_a_step_is_raised(tmp_path, monkeypatch):
    def eval_fn(call, env):
        raise ValueError("broken before the first step")

    with pytest.raises(ValueError):
        run(tmp_path, monkeypatch, eval_fn, test_num=10)


class EchoPolicy:
    """Answers each step with its own environment's joint value, so a mixed-up batch shows."""

    def __init__(self, usr_args):
        pass

    def reset_model(self):
        pass

    def eval(self, env, observation, config, video_writer):
        while True:
            value = float(env.observation["policy"]["joint_pos"][0, 0])
            _, terminated, _ = env.step(torch.full((1, 19), value))
            if terminated.any():
                return


class _Stop(Exception):
    pass


class TwoRobotEnv:
    def __init__(self):
        self.steps = 0
        self.observation = self._observation()

    def _observation(self):
        return {"policy": {"joint_pos": torch.tensor([[10.0 + self.steps], [20.0 + self.steps]])},
                "embodiment_general_obs": {}}

    def step(self, actions):
        assert actions.shape == (2, 19)
        assert (actions[:, 0] == self.observation["policy"]["joint_pos"][:, 0].numpy()).all()
        self.steps += 1
        if self.steps == 6:
            raise _Stop
        self.observation = self._observation()
        return self.observation, torch.tensor([self.steps == 3, False]), torch.tensor([False, False])


def test_batched_environments_each_get_their_own_slice():
    env = TwoRobotEnv()
    with pytest.raises(_Stop):
        grpc_runner.run_batched(env, {"policy_name": "test_grpc_runner:EchoPolicy"}, 2)
    assert env.steps == 6
