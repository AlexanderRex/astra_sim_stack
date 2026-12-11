#!/usr/bin/env python3
"""VR teleoperation of Galbot in the task scene over CloudXR, run inside the sim container.

The environment is built the way the evaluation service builds it (docker/eval_server.json), headless
and without the robot cameras, but stepped by DirectStep: env.step takes about 35 ms per 20 ms control
tick, too slow for real time. Nothing is scored here. The left and right controllers move the hands by their own motion since
teleoperation was started (Play in the headset client; Pause, move, Play again works as a clutch), the
triggers close the grippers, the left stick drives the base and the right stick turns it.
"""

import argparse
import csv
import os
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from scipy.spatial.transform import Rotation

CONFIG = "/workspace/eval_server.json"
ARM_TERMS = ("left_arm_action", "right_arm_action")
HAND_TERMS = ("left_hand_action", "right_hand_action")


def follow(ee0: np.ndarray, ctrl0: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
    """Hand target (xyz + quat xyzw, base frame) moved and turned as the controller has since (ee0, ctrl0)."""
    rot = Rotation.from_quat(ctrl[3:]) * Rotation.from_quat(ctrl0[3:]).inv() * Rotation.from_quat(ee0[3:])
    return np.concatenate((ee0[:3] + ctrl[:3] - ctrl0[:3], rot.as_quat())).astype(np.float32)


class Lead:
    """Aims a hand target ahead along its own motion, by the time the arm drives take to follow (about 0.2 s)."""

    def __init__(self, seconds: float):
        self.seconds, self.last, self.velocity = seconds, None, np.zeros(6)

    def __call__(self, pose: np.ndarray, now: float) -> np.ndarray:
        rot = Rotation.from_quat(pose[3:])
        if self.last is not None:
            xyz, last_rot, then = self.last
            moved = np.concatenate((pose[:3] - xyz, (rot * last_rot.inv()).as_rotvec()))
            self.velocity += (1 - np.exp((then - now) / 0.05)) * (moved / (now - then) - self.velocity)
        self.last = pose[:3], rot, now
        ahead = self.seconds * self.velocity
        return np.concatenate((pose[:3] + ahead[:3], (Rotation.from_rotvec(ahead[3:]) * rot).as_quat()))


def self_test() -> None:
    ee0 = np.array([0.5, 0.2, 0.9, 0.0, 0.0, 0.0, 1.0])
    ctrl0 = np.array([0.3, 0.1, 1.2, *Rotation.from_euler("x", 30, degrees=True).as_quat()])
    assert np.allclose(follow(ee0, ctrl0, ctrl0), ee0, atol=1e-6)
    turned = Rotation.from_euler("z", 90, degrees=True) * Rotation.from_quat(ctrl0[3:])
    out = follow(ee0, ctrl0, np.array([0.4, 0.1, 1.2, *turned.as_quat()]))
    assert np.allclose(out[:3], [0.6, 0.2, 0.9], atol=1e-6)
    assert np.isclose(Rotation.from_quat(out[3:]).as_euler("xyz", degrees=True)[2], 90.0, atol=1e-4)
    lead, pose = Lead(0.2), np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    for step in range(100):  # 0.5 m/s along x while turning at 1 rad/s about z
        pose = np.array([0.01 * step, 0.0, 0.0, *Rotation.from_euler("z", 0.02 * step).as_quat()])
        out = lead(pose, 0.02 * step)
    assert np.allclose(out[:3] - pose[:3], [0.1, 0.0, 0.0], atol=1e-4)
    assert np.isclose(Rotation.from_quat(out[3:]).as_euler("xyz")[2], 0.02 * 99 + 0.2, atol=1e-4)
    print("self-test passed")


def build_pipeline():
    """Both controllers to 19 action values in one node: NVIDIA's stock retargeters take 4 ms a step for the same."""
    from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
    from isaacteleop.retargeting_engine.interface import BaseRetargeter, OutputCombiner, ValueInput
    from isaacteleop.retargeting_engine.interface.tensor_group_type import OptionalType, TensorGroupType
    from isaacteleop.retargeting_engine.tensor_types import (
        ControllerInput, ControllerInputIndex, DLDataType, NDArrayType, TransformMatrix)

    sides = (ControllersSource.LEFT, ControllersSource.RIGHT)

    class Operator(BaseRetargeter):
        """Left and right hand (xyz + quat xyzw, base frame), two grippers (-1 closed, 1 open), base vx vy wz."""

        def __init__(self, name):
            self.action = np.array([0, 0, 0, 0, 0, 0, 1] * 2 + [1, 1, 0, 0, 0], dtype=np.float32)
            super().__init__(name)

        def input_spec(self):
            return {**{side: OptionalType(ControllerInput()) for side in sides}, "transform": TransformMatrix()}

        def output_spec(self):
            return {"action": TensorGroupType("action", [
                NDArrayType("action", shape=(19,), dtype=DLDataType.FLOAT, dtype_bits=32)])}

        def _compute_fn(self, inputs, outputs, context):
            matrix = np.from_dlpack(inputs["transform"][0])
            turn, sticks = Rotation.from_matrix(matrix[:3, :3]), np.zeros((2, 2))
            for i, side in enumerate(sides):
                controller = inputs[side]
                if controller.is_none:  # not tracked: the hand holds, the base stops
                    continue
                grip = [np.from_dlpack(controller[index]) for index in (
                    ControllerInputIndex.GRIP_POSITION, ControllerInputIndex.GRIP_ORIENTATION)]
                self.action[7 * i:7 * i + 3] = turn.apply(grip[0]) + matrix[:3, 3]
                self.action[7 * i + 3:7 * i + 7] = (turn * Rotation.from_quat(grip[1])).as_quat()
                self.action[14 + i] = -1.0 if controller[ControllerInputIndex.TRIGGER_VALUE] > 0.5 else 1.0
                sticks[i] = controller[ControllerInputIndex.THUMBSTICK_X], controller[ControllerInputIndex.THUMBSTICK_Y]
            (left_x, left_y), (right_x, _) = sticks
            self.action[16:] = 0.5 * left_y, -0.5 * left_x, -right_x
            outputs["action"][0] = self.action.copy()

    controllers, operator = ControllersSource(name="controllers"), Operator("operator")
    world = ValueInput("world_T_anchor", TransformMatrix())
    return OutputCombiner({"action": operator.connect(
        {**{side: controllers.output(side) for side in sides}, "transform": world.output(ValueInput.VALUE)}
    ).output("action")})


class DirectStep:
    """The physics half of env.step, on PhysX's own tensors: same joint targets, no action managers or scoring."""

    def __init__(self, sim_env):
        import warp as wp
        from isaaclab.app.settings_manager import get_settings_manager

        robot, term = sim_env.scene["robot"], sim_env.action_manager.get_term
        self.sim, self.view, self.ids = sim_env.sim, robot.root_view, robot._ALL_INDICES
        self.decimation, self.settings = sim_env.cfg.decimation, get_settings_manager()
        arms = [term(name) for name in ARM_TERMS]
        self.links = [0, *(arm._body_idx for arm in arms)]  # base, left hand, right hand
        self.joints = np.array([arm._joint_ids for arm in arms])
        self.columns = np.array([arm._jacobi_joint_ids for arm in arms])
        self.com = robot.data.body_com_pos_b.warp.numpy()[0, self.links[1:]].astype(np.float64)[..., None]
        self.damping = arms[0]._ik_controller.cfg.ik_params["lambda_val"] ** 2 * np.eye(6)
        self.grips = [(t._joint_ids, t._open_command.numpy(), t._close_command.numpy()) for t in map(term, HAND_TERMS)]
        base = term("base_velocity_action")
        self.wheels, self.wheel_scale, self.alpha = base._wheel_ids, base._wheel_scale, base._smoothing_alpha
        self.base = np.zeros(3)
        # Isaac Lab's own target buffers, so an env.reset() lands here too; the numpy views write through.
        self.pos, self.vel = robot._joint_pos_target_sim, robot._joint_vel_target_sim
        self.root_vel = wp.zeros((1, 6), dtype=wp.float32, device="cpu")
        self.pos_np, self.vel_np, self.root_vel_np = (a.numpy()[0] for a in (self.pos, self.vel, self.root_vel))

    def poses(self) -> tuple[np.ndarray, np.ndarray]:
        """World positions and rotation matrices of the base and the two hands."""
        links = self.view.get_link_transforms().numpy()[0, self.links].astype(np.float64)
        return links[:, :3], Rotation.from_quat(links[:, 3:]).as_matrix()

    def hands(self) -> list[np.ndarray]:
        """Both hands, xyz + quat xyzw in the base frame, as the arm actions take them."""
        xyz, rot = self.poses()
        return [np.concatenate((rot[0].T @ (xyz[i] - xyz[0]), Rotation.from_matrix(rot[0].T @ rot[i]).as_quat()))
                for i in (1, 2)]

    def command(self, action: np.ndarray) -> None:
        hands = action[:14].reshape(2, 7)
        self.target_xyz, self.target_rot = hands[:, :3], Rotation.from_quat(hands[:, 3:]).as_matrix()
        for (joints, opened, closed), grip in zip(self.grips, action[14:16]):
            self.pos_np[joints] = closed if grip < 0 else opened
        self.base += self.alpha * (action[16:19] - self.base)
        vx, vy, wz = self.base
        self.vel_np[self.wheels] = self.wheel_scale * np.array((vx - vy - wz, vx + vy + wz, vx + vy - wz, vx - vy + wz))

    def apply(self) -> None:
        xyz, rot = self.poses()
        base, hands = rot[0], rot[1:]
        jac = self.view.get_jacobians().numpy()[0]  # a row per joint below; PhysX gives it at the center of mass
        J = np.stack([jac[link][:, cols].T for link, cols in zip(self.links[1:], self.columns)]).astype(np.float64)
        J[..., :3] -= np.cross(J[..., 3:], (hands @ self.com).transpose(0, 2, 1))
        error = np.concatenate((xyz[0] + self.target_xyz @ base.T - xyz[1:], Rotation.from_matrix(
            base @ self.target_rot @ hands.transpose(0, 2, 1)).as_rotvec()), axis=1)[..., None]
        step = J @ np.linalg.solve(J.transpose(0, 2, 1) @ J + self.damping, error)
        self.pos_np[self.joints] = self.view.get_dof_positions().numpy()[0, self.joints] + step[..., 0]
        self.root_vel_np[:3] = base @ (*self.base[:2], 0.0)
        self.root_vel_np[5] = self.base[2]
        self.view.set_dof_position_targets(self.pos, self.ids)
        self.view.set_dof_velocity_targets(self.vel, self.ids)
        self.view.set_root_velocities(self.root_vel, self.ids)

    def __call__(self, action: np.ndarray) -> None:
        self.command(action)
        for substep in range(self.decimation):
            self.apply()
            # The picture needs the poses once per tick.
            self.settings.set_bool("/physics/fabricUpdateTransformations", substep == self.decimation - 1)
            self.sim.step(render=False)

    def check(self, sim_env) -> None:
        """Stop if the task repo's own action terms would command the robot differently than this class does."""
        import torch

        left, right = self.hands()
        left[:3] += 0.03
        right[:3] -= 0.03
        action = np.concatenate((left, right, (-1, 1, 0.3, -0.2, 0.5))).astype(np.float32)

        def commanded():
            return np.concatenate((self.pos_np, self.vel_np, self.view.get_root_velocities().numpy()[0]))

        pos, vel = self.pos_np.copy(), self.vel_np.copy()
        sim_env.action_manager.process_action(torch.from_numpy(action)[None])
        sim_env.action_manager.apply_action()
        sim_env.scene["robot"].write_data_to_sim()
        expected = commanded()
        self.pos_np[:], self.vel_np[:] = pos, vel
        self.command(action)
        self.apply()
        worst = np.abs(commanded() - expected).max()
        self.base[:] = 0.0
        if worst > 1e-4:
            raise RuntimeError(f"DirectStep differs from the task repo's action terms by {worst:.2g}")


def main(profile: bool = False, xr_scale: float | None = None, lead: float = 0.0) -> None:
    os.environ.setdefault("ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA", "0.1")  # what the gRPC evaluation service sets
    sys.argv = [sys.argv[0], "--remote_protocol=grpc", f"--eval_env_config={CONFIG}", "--xr"]
    from robofinals.applications.eval.entrypoints import env_server as es  # parses args as the service does
    from robofinals.distributed.eval_config import load_eval_config

    # Headless + XR: Isaac Lab starts the XR session itself; with the Kit window it waits for Start XR.
    es.app_launcher_args.update(headless=True, xr=True)
    # The service's limit of one CPU thread leaves 15 TBB workers spinning in XR and slows the main thread.
    os.environ.pop("PXR_WORK_THREAD_LIMIT", None)
    es.app_launcher_args["limit_cpu_threads"] = 8
    # Kit waits out 120 Hz on every render (the loop below keeps time); one robot steps faster without PhysX workers.
    settings = {"/app/settings/persistent": "false", "/app/runLoops/main/rateLimitEnabled": "false",
                "/persistent/physics/numThreads": "0"}
    if xr_scale is not None:
        settings["/persistent/xr/profile/ar/render/resolutionMultiplier"] = xr_scale
    es.app_launcher_args["kit_args"] = " ".join(f"--{key}={value}" for key, value in settings.items())
    env = es.make_env(load_eval_config(CONFIG), es.app_launcher_args)

    import isaaclab.sim as sim_utils
    import torch
    from isaaclab_teleop import (CLOUDXR_JS_ENV, IsaacTeleopCfg, XrAnchorRotationMode, XrCfg,
                                 create_isaac_teleop_device, poll_control_events)
    from isaacteleop.teleop_session_manager import RetargetingExecutionConfig

    sim_env = env.unwrapped
    base_link = f"{sim_env.scene.env_prim_paths[0]}/Robot/base_link"
    if not sim_utils.get_current_stage().GetPrimAtPath(base_link).IsValid():
        raise RuntimeError(f"no robot base link at {base_link}")
    missing = {*ARM_TERMS, *HAND_TERMS} - set(sim_env.action_manager.active_terms)
    if missing or sim_env.action_manager.total_action_dim != 19:
        raise RuntimeError(f"unexpected action terms {sim_env.action_manager.active_terms}")

    xr = XrCfg(anchor_prim_path=base_link, anchor_rotation_mode=XrAnchorRotationMode.FOLLOW_PRIM_SMOOTHED)
    device = create_isaac_teleop_device(
        IsaacTeleopCfg(pipeline_builder=build_pipeline, sim_device="cpu", xr_cfg=xr, target_frame_prim_path=base_link,
                       retargeting_execution=RetargetingExecutionConfig(mode="sync")),
        sim_device="cpu", cloudxr_env_file=CLOUDXR_JS_ENV, auto_launch_cloudxr=True,
    )

    with torch.inference_mode():
        env.reset()
        robot = DirectStep(sim_env)
        robot.check(sim_env)

    def reset() -> None:
        sim_env.scene.update(sim_env.physics_dt)  # DirectStep leaves Isaac Lab's cached state stale
        env.reset()
        robot.base[:] = 0.0

    trace_file = nullcontext()
    if profile:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        trace_path = Path.home() / ".cloudxr" / "logs" / f"galbot-profile-{stamp}.csv"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Galbot profile: {trace_path}", flush=True)
        trace_file = trace_path.open("x", newline="", buffering=1)
    active, anchors, due = False, None, 0.0
    with trace_file as trace, device, torch.inference_mode():
        reset()
        p_cores = Path("/sys/devices/cpu_core/cpus")  # on hybrid Intel CPUs, e.g. "0-7": keep this thread on the fast cores
        if p_cores.exists():
            first, _, last = p_cores.read_text().strip().partition("-")
            os.sched_setaffinity(0, range(int(first), int(last or first) + 1))
        print("Galbot VR teleoperation ready: connect the headset, then press Play.", flush=True)
        writer = csv.writer(trace) if trace is not None else None
        if writer is not None:
            writer.writerow(["ticks", "sample_ms", "device_ms", "step_ms", "render_ms", *[
                f"{side}_{kind}_{axis}" for side in ("left", "right") for kind in ("target", "actual")
                for axis in ("x", "y", "z", "qx", "qy", "qz", "qw")]])
        while es.simulation_app.is_running():
            # Real time: a frame that took longer than a control tick is followed by the ticks it missed, up to three.
            sleep(max(0.0, due - perf_counter()))
            started = perf_counter()
            ticks = min(3, 1 + int((started - due) / sim_env.step_dt))
            due = max(due + ticks * sim_env.step_dt, started)
            teleop = device.advance()
            ctrl_events = poll_control_events(device)
            if ctrl_events.is_active is not None and ctrl_events.is_active != active:
                active, anchors = ctrl_events.is_active, None  # re-anchor the hands on every Play
            if ctrl_events.should_reset:
                reset()
                device.reset()
                anchors = None
            t = None if teleop is None else teleop.cpu().numpy().reshape(-1)
            if not active or t is None or not np.isfinite(t).all():
                sim_env.sim.render()
                continue
            controllers = [t[0:7], t[7:14]]
            if anchors is None:
                anchors = list(zip(robot.hands(), controllers))
                leads = [Lead(lead) for _ in controllers]
            targets = [follow(ee0, c0, c) for (ee0, c0), c in zip(anchors, controllers)]
            action = np.concatenate((*(ahead(target, started) for ahead, target in zip(leads, targets)), t[14:]))
            input_ready = perf_counter()
            for _ in range(ticks):
                robot(action)
            stepped = perf_counter()
            sim_env.sim.render()
            if writer is not None:
                rendered, actual = perf_counter(), robot.hands()
                writer.writerow([ticks, *(round(1000 * ms, 3) for ms in (
                    started, input_ready - started, stepped - input_ready, rendered - stepped)),
                    *targets[0], *actual[0], *targets[1], *actual[1]])
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Write loop timings and hand poses to a CSV.")
    parser.add_argument("--xr-scale", type=float, help="Set the XR render resolution multiplier.")
    parser.add_argument("--lead", type=float, default=0.0,
                        help="Aim the hands this many seconds ahead, to cancel the arm drives' lag (about 0.2).")
    args = parser.parse_args()
    if args.xr_scale is not None and not 0.1 <= args.xr_scale <= 2.0:
        parser.error("--xr-scale must be between 0.1 and 2.0")
    if args.self_test:
        self_test()
    else:
        main(profile=args.profile, xr_scale=args.xr_scale, lead=args.lead)
