#!/usr/bin/env python3
"""VR teleoperation of Galbot in the task scene over CloudXR, run inside the sim container.

The environment is built the way the evaluation service builds it (docker/eval_server.json), headless
and without the robot cameras. The left and right controllers move the hands by their own motion since
teleoperation was started (Play in the headset client; Pause, move, Play again works as a clutch), the
triggers close the grippers, the left stick drives the base and the right stick turns it.
"""

import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

CONFIG = "/workspace/eval_server.json"
ARM_TERMS = ("left_arm_action", "right_arm_action")


def follow(ee0: np.ndarray, ctrl0: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
    """Hand target (xyz + quat xyzw, base frame) moved and turned as the controller has since (ee0, ctrl0)."""
    rot = Rotation.from_quat(ctrl[3:]) * Rotation.from_quat(ctrl0[3:]).inv() * Rotation.from_quat(ee0[3:])
    return np.concatenate((ee0[:3] + ctrl[:3] - ctrl0[:3], rot.as_quat())).astype(np.float32)


def self_test() -> None:
    ee0 = np.array([0.5, 0.2, 0.9, 0.0, 0.0, 0.0, 1.0])
    ctrl0 = np.array([0.3, 0.1, 1.2, *Rotation.from_euler("x", 30, degrees=True).as_quat()])
    assert np.allclose(follow(ee0, ctrl0, ctrl0), ee0, atol=1e-6)
    turned = Rotation.from_euler("z", 90, degrees=True) * Rotation.from_quat(ctrl0[3:])
    out = follow(ee0, ctrl0, np.array([0.4, 0.1, 1.2, *turned.as_quat()]))
    assert np.allclose(out[:3], [0.6, 0.2, 0.9], atol=1e-6)
    assert np.isclose(Rotation.from_quat(out[3:]).as_euler("xyz", degrees=True)[2], 90.0, atol=1e-4)
    print("self-test passed")


def build_pipeline():
    """Controller poses (base frame after the device's rebase), trigger grippers and stick base velocity: 20 values."""
    from isaacteleop.retargeters import (
        GripperRetargeter,
        GripperRetargeterConfig,
        LocomotionRootCmdRetargeter,
        LocomotionRootCmdRetargeterConfig,
        Se3AbsRetargeter,
        Se3RetargeterConfig,
        TensorReorderer,
    )
    from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource, HandsSource
    from isaacteleop.retargeting_engine.interface import OutputCombiner, ValueInput
    from isaacteleop.retargeting_engine.tensor_types import TransformMatrix

    controllers = ControllersSource(name="controllers")
    hands = HandsSource(name="hands")
    world = controllers.transformed(ValueInput("world_T_anchor", TransformMatrix()).output(ValueInput.VALUE))
    inputs, order, types, links = {}, [], {}, {}
    for side, ctrl, hand in (("left", ControllersSource.LEFT, HandsSource.LEFT),
                             ("right", ControllersSource.RIGHT, HandsSource.RIGHT)):
        # Raw controller grip pose: no rotation offset, no flattening.
        pose = Se3AbsRetargeter(Se3RetargeterConfig(
            input_device=ctrl, zero_out_xy_rotation=False, use_wrist_rotation=False, use_wrist_position=False,
            target_offset_roll=0.0), name=f"{side}_pose").connect({ctrl: world.output(ctrl)})
        grip = GripperRetargeter(GripperRetargeterConfig(hand_side=side), name=f"{side}_grip").connect(
            {ctrl: world.output(ctrl), hand: hands.output(hand)})  # -1 closed, +1 open
        inputs[f"{side}_pose"] = [f"{side}_{k}" for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
        inputs[f"{side}_grip"] = [f"{side}_grip"]
        types.update({f"{side}_pose": "array", f"{side}_grip": "scalar"})
        links.update({f"{side}_pose": pose.output("ee_pose"), f"{side}_grip": grip.output("gripper_command")})
    base = LocomotionRootCmdRetargeter(LocomotionRootCmdRetargeterConfig(), name="base").connect(
        {"controller_left": controllers.output(ControllersSource.LEFT),
         "controller_right": controllers.output(ControllersSource.RIGHT)})
    inputs["base"] = ["vx", "vy", "wz", "hip_height"]
    types["base"] = "array"
    links["base"] = base.output("root_command")
    order = inputs["left_pose"] + inputs["right_pose"] + inputs["left_grip"] + inputs["right_grip"] + inputs["base"]
    reorderer = TensorReorderer(input_config=inputs, output_order=order, name="reorderer", input_types=types)
    return OutputCombiner({"action": reorderer.connect(links).output("output")})


def main() -> None:
    os.environ.setdefault("ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA", "0.1")  # what the gRPC evaluation service sets
    sys.argv = [sys.argv[0], "--remote_protocol=grpc", f"--eval_env_config={CONFIG}", "--xr"]
    from robofinals.applications.eval.entrypoints import env_server as es  # parses args as the service does
    from robofinals.distributed.eval_config import load_eval_config

    # Headless + XR: Isaac Lab starts the XR session itself; with the Kit window it waits for Start XR.
    es.app_launcher_args.update(headless=True, xr=True)
    env = es.make_env(load_eval_config(CONFIG), es.app_launcher_args)

    import torch
    from isaaclab_teleop import (CLOUDXR_JS_ENV, IsaacTeleopCfg, XrAnchorRotationMode, XrCfg,
                                 create_isaac_teleop_device, poll_control_events)

    sim_env = env.unwrapped
    base_link = f"{sim_env.scene.env_prim_paths[0]}/Robot/base_link"
    import isaaclab.sim as sim_utils

    if not sim_utils.get_current_stage().GetPrimAtPath(base_link).IsValid():
        raise RuntimeError(f"no robot base link at {base_link}")
    missing = set(ARM_TERMS) - set(sim_env.action_manager.active_terms)
    if missing or sim_env.action_manager.total_action_dim != 19:
        raise RuntimeError(f"unexpected action terms {sim_env.action_manager.active_terms}")
    arms = [sim_env.action_manager.get_term(name) for name in ARM_TERMS]

    xr = XrCfg(anchor_prim_path=base_link, anchor_rotation_mode=XrAnchorRotationMode.FOLLOW_PRIM_SMOOTHED)
    device = create_isaac_teleop_device(
        IsaacTeleopCfg(pipeline_builder=build_pipeline, sim_device="cpu", xr_cfg=xr, target_frame_prim_path=base_link),
        sim_device="cpu", cloudxr_env_file=CLOUDXR_JS_ENV, auto_launch_cloudxr=True)

    def hand_poses() -> list[np.ndarray]:
        # The IK term's own view of each hand, in the frame and quaternion order its command uses.
        return [np.concatenate([t.numpy()[0] for t in arm._compute_frame_pose()]) for arm in arms]

    env.reset()
    active, anchors = False, None
    print("Galbot VR teleoperation ready: connect the headset, then press Play.", flush=True)
    with device:
        while es.simulation_app.is_running():
            with torch.inference_mode():
                teleop = device.advance()
                ctrl_events = poll_control_events(device)
                if ctrl_events.is_active is not None and ctrl_events.is_active != active:
                    active, anchors = ctrl_events.is_active, None  # re-anchor the hands on every Play
                if ctrl_events.should_reset:
                    env.reset()
                    device.reset()
                    anchors = None
                if teleop is None or not active:
                    sim_env.sim.render()
                    continue
                t = teleop.cpu().numpy().reshape(-1)
                controllers = [t[0:7], t[7:14]]
                if anchors is None:
                    anchors = list(zip(hand_poses(), controllers))
                targets = [follow(ee0, c0, c) for (ee0, c0), c in zip(anchors, controllers)]
                action = np.concatenate((*targets, t[14:16], t[16:19])).astype(np.float32)
                env.step(torch.from_numpy(action)[None])
    env.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        main()
