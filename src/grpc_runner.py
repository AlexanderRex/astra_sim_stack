"""Runs a policy from src/ against the evaluation service: python grpc_runner.py CONFIG.yml

The service speaks gRPC: it gives observations and takes actions, has no reset call and exchanges
no metadata. This wraps it as the env the policies here are written for (policy/base.py in the
task repo): step(action) returns (observation, terminated, truncated), and
observation["policy"][name] is a tensor of shape (num_envs, ...).
"""

import importlib
import os
import sys
import traceback

import grpc
import numpy as np
import torch
import yaml
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.chamber_schema import OBSERVATION_SCHEMA
from robofinals.distributed.grpc_policy import PolicyClient

TIMEOUT_S = 300 * 60  # the service's own wall-clock limit for one episode


class GrpcEnv:
    def __init__(self, endpoint):
        channel = grpc.insecure_channel(endpoint, options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)])
        grpc.channel_ready_future(channel).result(timeout=TIMEOUT_S)
        self._client = PolicyClient(channel)
        self.observation, _, _ = self._unpack(self._client.get_observation(pb.Empty(), timeout=TIMEOUT_S))
        self.final_observations = []
        self.step_applied = False

    @staticmethod
    def _observation(observations):
        policy = {
            name: torch.from_numpy(
                np.stack([np.frombuffer(getattr(o, name), dtype=dtype).reshape(shape) for o in observations])
            )
            for name, dtype, shape in OBSERVATION_SCHEMA
        }
        # The second group is what BasePolicy.encode_obs merges in; the service has only one.
        return {"policy": policy, "embodiment_general_obs": {}}

    @classmethod
    def _unpack(cls, transition):
        return (cls._observation(transition.observations), torch.tensor(list(transition.terminated)),
                torch.tensor(list(transition.truncated)))

    def final_observation(self, index):
        return self._observation([self.final_observations[index]])

    def step(self, action):
        rows = torch.as_tensor(action).detach().cpu().numpy().astype(np.float32)
        try:
            transition = self._client.step(pb.ActionBatch(actions=[pb.Action(values=row) for row in rows]), timeout=TIMEOUT_S)
            self.step_applied = True
        except grpc.RpcError as error:
            # The service reset an episode on its wall-clock limit and wants that read first.
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
            transition = self._client.get_observation(pb.Empty(), timeout=TIMEOUT_S)
            self.step_applied = False
        self.final_observations = transition.final_observations
        self.observation, terminated, truncated = self._unpack(transition)
        return self.observation, terminated, truncated


def _environment_observation(observation, index):
    return {group: {name: value[index:index + 1] for name, value in fields.items()}
            for group, fields in observation.items()}


def run_astra_episodes(policy, env, usr_args):
    """Advance the whole gRPC batch while keeping one Astra episode per environment."""
    num_envs = usr_args["env_cfg"]["num_envs"]
    limit = usr_args.get("test_num")
    if limit is not None and limit <= 0:
        return
    single_args = {**usr_args, "env_cfg": {**usr_args["env_cfg"], "num_envs": 1}}
    policies = [policy, *(policy.for_environment(single_args) for _ in range(num_envs - 1))]
    episode_numbers = [0] * num_envs
    completed = 0

    def start(index, observation):
        controller = policies[index]
        controller.reset_model()
        directory = "./eval_result" if num_envs == 1 else f"./eval_result/env_{index}"
        args = {**single_args, "save_path": f"{directory}/test_{episode_numbers[index]}"}
        return controller.episode_actions(_environment_observation(observation, index), args,
                                          evaluator_manages_reset=True)

    episodes = [start(index, env.observation) for index in range(num_envs)]
    try:
        actions = [next(episode) for episode in episodes]
        while limit is None or completed < limit:
            observation, terminated, truncated = env.step(np.stack([action.vector for action in actions]))
            ended = torch.logical_or(terminated, truncated).tolist()
            for index, finished in enumerate(ended):
                if finished:
                    terminal = env.final_observation(index)
                    try:
                        episodes[index].send((terminal, True))
                    except StopIteration:
                        pass
                    else:
                        raise RuntimeError(f"Astra episode {index} did not stop at an evaluator reset")
                    completed += 1
                    episode_numbers[index] += 1
                elif env.step_applied:
                    actions[index] = episodes[index].send((_environment_observation(observation, index), False))
            if limit is not None and completed >= limit:
                break
            for index, finished in enumerate(ended):
                if finished:
                    episodes[index] = start(index, observation)
                    actions[index] = next(episodes[index])
    finally:
        for episode in episodes:
            episode.close()


def main(config_path):
    with open(config_path) as f:
        usr_args = yaml.safe_load(f)
    module, _, name = usr_args["policy_name"].partition(":")
    policy = getattr(importlib.import_module(module), name)(usr_args)
    env = GrpcEnv(os.environ.get("ECM27_EVAL_ENDPOINT", "127.0.0.1:50000"))
    num_envs = len(env.observation["policy"]["joint_pos"])
    # Fixed by the interface: 19 values per action (20 with legacy wheels), 0.02 s per step.
    usr_args.update(actions_dim=19, accepted_action_dims=[19, 20], decimation=4, env_cfg={"num_envs": num_envs})
    if hasattr(policy, "episode_actions"):
        run_astra_episodes(policy, env, usr_args)
        return

    episodes = usr_args.get("test_num")  # absent: run until the evaluator stops the container
    done = 0
    failures_without_a_step = 0
    while episodes is None or done < episodes:
        usr_args["save_path"] = f"./eval_result/test_{done}"  # where a policy may write its own files
        before = env.observation  # replaced by every step
        policy.reset_model()
        try:
            policy.eval(env, env.observation, usr_args, None)
        except grpc.RpcError:
            raise  # the service has gone away; nothing left to run
        except Exception:
            # A policy error would end the container and every episode still to come. Start the
            # policy again instead, unless it keeps failing before the simulation moves at all.
            traceback.print_exc()
            failures_without_a_step = failures_without_a_step + 1 if env.observation is before else 0
            if failures_without_a_step >= 3:
                raise
        done += 1


if __name__ == "__main__":
    main(sys.argv[1])
