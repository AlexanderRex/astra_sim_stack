"""Shared data types and fixed vector layouts for the Astra runtime loop.

Purpose
-------
Single place that defines the data passed between the runtime layers, so every subsystem agrees on
shapes, orderings and units. Nothing here has behaviour; it is the contract between modules.

Three vector layouts matter:

1. **Sim action (19-D)**, fixed by the env (``galbot.py`` ``MobileActionsCfg``, field order):

   ====== ============================================================================
   dims   meaning
   ====== ============================================================================
   0:7    left EEF pose target: x, y, z + quaternion, robot root (base) frame, absolute
   7:14   right EEF pose target: same
   14     left gripper: BinaryJointPositionAction, value < 0 closes, otherwise opens
   15     right gripper: same
   16:19  base velocity vx, vy, wz: body frame, m/s, m/s, rad/s (GalbotBaseVelocityAction)
   ====== ============================================================================

   Quaternion component order inside 3:7 / 10:14 must be verified against the pinned Isaac Lab
   (upstream names them quat_x, quat_y, quat_z, quat_w). See ``schema.yaml: action_quat_order``.

   The env also accepts the legacy 20-D form of the demos recorded before the velocity interface:
   dims 16:20 hold wheel1..wheel4 values, which the env projects to ``[vx, vy, wz]``
   (``BASE_VEL_FROM_WHEELS``). The env smooths the 19-D form (first order, alpha 0.1 per control
   step) and applies the 20-D form as is, because recorded wheel values are already smoothed.
   An env revision without the velocity interface takes only 20 values, and there the wheel values
   barely move the base. ``usr_args["actions_dim"]`` / ``["accepted_action_dims"]`` say what the
   env takes.

2. **Model action (23-D)**, shared by ACT and GR00T (rotation as rot6d to avoid quaternion sign flips):
   ``[left_eef xyz+rot6d 9 | right_eef 9 | gripper L,R 2 | base_vel vx,vy,wz 3]``.

3. **State (34-D)**, built by the observation adapter:
   ``[left_arm_q 7 | right_arm_q 7 | gripper 2 | left_eef_world 9 | right_eef_world 9]``.
   The arm joint angles say where the hands are relative to the robot. The two world-frame EEF
   poses (xyz + rot6d, straight from the observation) say where they are in the room, which is the
   only hint of where the robot stands; they are their own groups so a model can be trained without
   them. Nothing in the state needs forward kinematics.

``scripts/convert_dataset.py`` writes the training data in the model action and state layouts above.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum

import numpy as np

# ----------------------------------------------------------------------------- timing
CONTROL_HZ: float = 50.0  # sim.dt = 1/200, decimation 4; asserted against usr_args["decimation"]
DATA_FPS: float = 50.0  # the demonstrations hold one row per control step, so chunks are in control time
EPISODE_LIMIT_S: float = 900.0  # ChamberServiceTask.episode_length_s (15 min of sim time)

# ----------------------------------------------------------------------------- sim action (19)
SIM_ACTION_DIM: int = 19
SIM_LEFT_EEF = slice(0, 7)
SIM_RIGHT_EEF = slice(7, 14)
SIM_LEFT_GRIPPER: int = 14
SIM_RIGHT_GRIPPER: int = 15
SIM_BASE_VEL = slice(16, 19)  # vx, vy, wz in the body frame: m/s, m/s, rad/s
SIM_ACTION_DIM_LEGACY: int = 20  # recorded demos and env revisions without the velocity interface
SIM_WHEELS_LEGACY = slice(16, 20)  # wheel1..wheel4 values
# The env's own mapping: wheels = WHEELS_FROM_BASE_VEL @ [vx, vy, wz], and back.
WHEELS_FROM_BASE_VEL = np.array([[1, -1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1]], dtype=np.float32)
BASE_VEL_FROM_WHEELS = np.array([[1, 1, 1, 1], [-1, 1, 1, -1], [-1, 1, -1, 1]], dtype=np.float32) / 4.0
GRIPPER_CLOSE: float = -1.0  # Isaac Lab BinaryJointPositionAction: close when action < 0
GRIPPER_OPEN: float = 1.0
GRIPPER_CLOSED_RAD: float = 1.703  # close_command_expr of left/right_gripper_joint

# ----------------------------------------------------------------------------- model action (23)
MODEL_ACTION_DIM: int = 23
MODEL_LEFT_EEF = slice(0, 9)
MODEL_RIGHT_EEF = slice(9, 18)
MODEL_GRIPPER = slice(18, 20)
MODEL_BASE_VEL = slice(20, 23)

# ----------------------------------------------------------------------------- state (34)
STATE_DIM: int = 34
STATE_LEFT_ARM_Q = slice(0, 7)
STATE_RIGHT_ARM_Q = slice(7, 14)
STATE_GRIPPER = slice(14, 16)
STATE_LEFT_EEF_WORLD = slice(16, 25)
STATE_RIGHT_EEF_WORLD = slice(25, 34)

# ----------------------------------------------------------------------------- chamber lid
# The lid is a hinged revolute joint on the chamber articulation (``Lid001_joint``, range -90°..0°),
# not a free object. The sim normalizes its angle to [0, 1] (0 = closed, 1 = open, 90°).
# Its state is NOT in the policy observation; Astra estimates it (kinematics while holding, vision).
LID_RANGE_RAD: float = float(np.pi / 2)  # full swing, 90°
LID_OPEN_SIM_TH: float = 0.4  # stage 1 sim condition: normalized angle >= 0.4 (≈ 36°), latched
LID_CLOSED_SIM_TH: float = 0.005  # stage 6 sim condition: normalized angle <= 0.005 (≈ 0.45°)

# Camera names used inside Astra → observation keys in the env (see schema.yaml).
CAMERA_NAMES: tuple[str, ...] = ("head", "left_wrist", "right_wrist")

# ----------------------------------------------------------------------------- vision event classifier
# Fixed vocabularies of the vision event classifier (orchestrator/vision_event_classifier.py). Their
# order is part of the checkpoint contract: the label builder (scripts/build_vision_labels.py) and
# a checkpoint's meta.json must use the same order.
VISION_OBJECTS: tuple[str, ...] = (
    "chamber", "lid_handle", "old_part", "empty_box", "full_box", "sponge", "replacement_part", "table",
)
# Objects with a discrete state head, and the classes of each (same order as the head outputs).
OBJECT_STATE_CLASSES: dict[str, tuple[str, ...]] = {
    "old_part": ("in_chamber", "in_hand", "in_box", "elsewhere"),
    "replacement_part": ("in_box", "in_hand", "seated", "elsewhere"),
    "sponge": ("on_table", "in_hand", "in_chamber", "elsewhere"),
}
# One outcome check per stage goal, in Stage order.
OUTCOME_CHECKS: tuple[str, ...] = (
    "lid_open", "part_out", "part_in_box", "chamber_wiped", "replacement_seated", "lid_shut",
)
CONTACT_NAMES: tuple[str, ...] = ("sponge_chamber", "left_hand_lid_handle", "right_hand_lid_handle")
# Sub-steps of WIPE_CHAMBER (task scoring points 4a and 4b): pick up the sponge, then wipe the four walls and
# the floor of the chamber in any order. Faces are named in the env frame, in the task's own order
# (compute_stage_flags.WIPE_FACE_NAMES). The classifier predicts which one is happening now ("none" between
# them); the orchestrator's WipeTracker remembers which are done.
WIPE_STEPS: tuple[str, ...] = (
    "none", "sponge_pickup", "wall_x_neg", "wall_x_pos", "wall_y_neg", "wall_y_pos", "floor",
)
WIPE_FACES: tuple[str, ...] = WIPE_STEPS[2:]
# Proprio input of the vision classifier: 34-D state + gripper commands (2, 1 = close) + base velocity (3).
VISION_PROPRIO_DIM: int = STATE_DIM + 2 + 3


class Stage(IntEnum):
    """Orchestrator stages; order = ChamberServiceTask.success_stages. DONE = all six finished."""

    LIFT_LID = 0
    EXTRACT_COMPONENT = 1
    PACK_COMPONENT = 2
    WIPE_CHAMBER = 3
    PLACE_REPLACEMENT = 4
    CLOSE_LID = 5
    DONE = 6


class Phase(IntEnum):
    """Sub-phase inside a stage, derived from gripper events and predicted by the stage classifier."""

    APPROACH = 0
    GRASP = 1
    TRANSPORT = 2
    PLACE = 3
    RETRACT = 4


class PolicySource(str, Enum):
    """Which producer generated an action chunk (tag carried from layer 4 into layer 5)."""

    ACT = "act"
    GROOT = "groot"
    SCRIPT = "script"  # scripted wiping primitive
    HOLD = "hold"  # safety hold: repeat the current pose, grippers unchanged, base velocity zero


class OrchestratorEvent(str, Enum):
    """Event emitted by the orchestrator on a tick; consumed by the router and the chunk executor."""

    NONE = "none"
    ADVANCE = "advance"  # new stage, grippers free: flush queues, maybe switch model
    ADVANCE_KEEP_QUEUE = "advance_keep_queue"  # new stage while carrying (2→3): keep queue, blend
    RETRY = "retry"  # same stage again: flush queues, optional move to pre-grasp pose
    ENTER_SCRIPT = "enter_script"  # hand control to the scripted wiping primitive
    EXIT_SCRIPT = "exit_script"  # hand control back to the learned policy


@dataclass
class CanonicalObs:
    """Validated, model-agnostic observation for one control tick (output of layer 2).

    Attributes:
        tick: control-step counter since the last reset (0-based).
        t: sim time in seconds since reset (``tick / CONTROL_HZ``).
        images: camera name (``CAMERA_NAMES``) → RGB image, HWC uint8, native resolution
            (head 480×640, wrists 224×224).
        state: (34,) float32 state vector, layout ``STATE_*``.
        joint_pos: (77,) absolute joint positions as received (see ``ObservationAdapter``), for
            detectors/FK.
        joint_vel: (77,) joint velocities.
        gripper_raw: (2,) measured left/right gripper joint position in rad (0 open, 1.703 closed).
        eef_base_pos: (2, 3) left/right EEF position in the base frame (from FK).
        eef_base_rotmat: (2, 3, 3) left/right EEF rotation matrix in the base frame (from FK).
        eef_base_valid: True if ``eef_base_*`` hold a real pose: from FK, or (without a URDF) the
            last commanded pose. False right after reset without FK, when no pose is known.
        eef_base_from_fk: True if ``eef_base_*`` come from forward kinematics (measured), False if
            they repeat the last command.
        last_action: (19,) the sim action sent on the previous tick (from obs["actions"]); (20,) on
            an env revision without the velocity interface.
        valid: False if validation failed and the observation was replaced by the last valid one.
        issues: human-readable validation messages for logging.
    """

    tick: int
    t: float
    images: dict[str, np.ndarray]
    state: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    gripper_raw: np.ndarray
    eef_base_pos: np.ndarray
    eef_base_rotmat: np.ndarray
    last_action: np.ndarray
    valid: bool = True
    issues: list[str] = field(default_factory=list)
    eef_base_valid: bool = True
    eef_base_from_fk: bool = True


@dataclass
class ActView:
    """Inputs for the ACT policy (LeRobot format, before the checkpoint's own preprocessor).

    Attributes:
        images: LeRobot feature key (e.g. ``observation.images.first_person_camera_rgb``) →
            float32 CHW in [0, 1], 224×224. No ImageNet normalisation here.
        state: (34,) float32, raw units; the LeRobot preprocessor applies mean/std.
        stage_one_hot: (6,) float32 subtask conditioning (all zeros when stage conditioning is off).
    """

    images: dict[str, np.ndarray]
    state: np.ndarray
    stage_one_hot: np.ndarray


@dataclass
class Gr00tView:
    """Inputs for GR00T N1.7 in the ``Gr00tPolicy.get_action`` observation format.

    Attributes:
        video: ``{"head": (1,1,480,640,3), "left_wrist": (1,1,224,224,3), ...}`` uint8 (B=1, T=1).
        state: ``{"left_arm_q": (1,1,7), "right_arm_q": (1,1,7), "gripper": (1,1,2),
            "left_eef_world": (1,1,9), "right_eef_world": (1,1,9)}`` float32 raw units.
        language: ``{"task": [[prompt]]}``; Gr00tPolicyBackend renames the key to the checkpoint's
            language modality key (``annotation.human.task_description`` for the Galbot fine-tune).
    """

    video: dict[str, np.ndarray]
    state: dict[str, np.ndarray]
    language: dict[str, list[list[str]]]


@dataclass
class EventState:
    """Proprioceptive events for one tick (output of the event detectors in layer 3).

    Attributes:
        holding: (left, right) True if the gripper is commanded closed but stopped short of fully
            closed, i.e. an object is between the fingers.
        grasp: (left, right) rising edge of ``holding`` on this tick (debounced).
        release: (left, right) gripper re-opened after holding on this tick.
        drop: (left, right) ``holding`` fell while still commanded closed (object slipped).
        empty_grasp: (left, right) the gripper settled fully closed on this tick while commanded
            closed: the grasp missed.
        in_contact: True if the contact proxy (EEF tracking error while holding the sponge) is active.
        wipe_count: number of qualified wipe contacts (dwell ≥ threshold, separated by breaks)
            since the WIPE_CHAMBER stage started.
        region: name of the workspace region the active EEF is in ("chamber", "empty_box",
            "full_box", "table", "lid_handle", "none"), from base-frame EEF position.
        lid_tracking: True while an arm holds the lid handle and the kinematic lid estimate is live.
        lid_angle_kin: normalized lid angle (0 closed … 1 open) estimated from the rotation of the
            holding hand since the handle grasp; None when not tracking.
        lid_angle_kin_peak: largest ``lid_angle_kin`` seen in the current stage (survives release).
        lid_angle_kin_min: smallest ``lid_angle_kin`` seen in the current stage (CLOSE_LID).
        lid_slip: True while the holding hand is off the hinge arc (kinematic estimate unreliable).
        contact_available: False when the contact proxy cannot run (no forward kinematics).
        arm_regions: (left, right) region of each EEF.
        active_arm: arm holding an object, else the arm that held one last; None before any grasp.
    """

    holding: tuple[bool, bool] = (False, False)
    grasp: tuple[bool, bool] = (False, False)
    release: tuple[bool, bool] = (False, False)
    drop: tuple[bool, bool] = (False, False)
    empty_grasp: tuple[bool, bool] = (False, False)
    in_contact: bool = False
    wipe_count: int = 0
    region: str = "none"
    lid_tracking: bool = False
    lid_angle_kin: float | None = None
    lid_angle_kin_peak: float = 0.0
    lid_angle_kin_min: float = 1.0
    lid_slip: bool = False
    contact_available: bool = True
    arm_regions: tuple[str, str] = ("none", "none")
    active_arm: int | None = None


@dataclass
class StagePrediction:
    """Output of the learned stage classifier for one tick.

    Attributes:
        stage_probs: (7,) probabilities over Stage 0..5 and DONE.
        phase_probs: (5,) probabilities over Phase.
        progress: estimated progress inside the current stage, 0..1.
        scene_ok: probability that the object state matches the stage goal (e.g. part in box).
        lid_open: regressed normalized lid angle from the cameras (0 closed … 1 open); the only lid
            signal once the hand has released the handle. Trained on the lid joint value per frame.
        outcome_ok: (6,) probability that each stage goal holds (``OUTCOME_CHECKS`` order), from the
            vision event classifier; None from the older stage classifier. When set, the
            orchestrator uses ``outcome_ok[current stage]`` as ``scene_ok``.
        lid_open_sigma: standard deviation of ``lid_open`` (vision event classifier), else None.
        lid_shut: probability that the lid is fully shut (angle ≤ 0.005), else None.
    """

    stage_probs: np.ndarray
    phase_probs: np.ndarray
    progress: float
    scene_ok: float
    lid_open: float = 0.0
    outcome_ok: np.ndarray | None = None
    lid_open_sigma: float | None = None
    lid_shut: float | None = None


class CheckResult(str, Enum):
    """Three-way result of one vision outcome check: unknown never counts as success."""

    SUCCESS = "success"
    FAILURE = "failure"
    UNKNOWN = "unknown"


@dataclass
class VisionEvents:
    """Object-level output of the vision event classifier for one tick.

    Attributes:
        object_state_probs: name in ``OBJECT_STATE_CLASSES`` → (4,) class probabilities.
        object_xyz: (8, 3) object positions in the base frame (``VISION_OBJECTS`` order), metres.
        object_visible: (8,) probability that each object is visible in at least one camera.
        grasped_probs: (2, 9) per hand (left, right): probabilities over [none, *VISION_OBJECTS].
        contact_probs: (3,) contact probabilities (``CONTACT_NAMES`` order).
        checks: (6,) debounced three-way result of each outcome check (``OUTCOME_CHECKS`` order).
        tick: control tick of the newest frame the prediction used.
        wipe_step_probs: (7,) probabilities of the current WIPE_CHAMBER sub-step (``WIPE_STEPS`` order).
    """

    object_state_probs: dict[str, np.ndarray]
    object_xyz: np.ndarray
    object_visible: np.ndarray
    grasped_probs: np.ndarray
    contact_probs: np.ndarray
    checks: tuple[CheckResult, ...]
    tick: int = 0
    wipe_step_probs: np.ndarray | None = None

    def grasped_object(self, arm: int) -> str:
        """Most likely object in hand ``arm`` (0 left, 1 right), "none" when empty."""
        return ("none", *VISION_OBJECTS)[int(np.argmax(self.grasped_probs[arm]))]

    def object_state(self, name: str) -> str:
        """Most likely state class of ``name`` (a key of ``OBJECT_STATE_CLASSES``)."""
        return OBJECT_STATE_CLASSES[name][int(np.argmax(self.object_state_probs[name]))]


@dataclass
class OrchestratorOutput:
    """Decision of the task orchestrator for one tick (output of layer 3).

    Attributes:
        stage: current stage.
        phase: current most-likely phase.
        prompt: fixed language prompt for the stage (GR00T ``language.task``).
        event: what changed on this tick (see ``OrchestratorEvent``).
        budget_left_s: remaining time budget of the current stage in seconds.
        retries: number of retries already used in this stage.
        active_arm: arm currently holding an object (0 left, 1 right), None when both are free;
            the router hands it to the scripted wipe on ENTER_SCRIPT.
    """

    stage: Stage
    phase: Phase
    prompt: str
    event: OrchestratorEvent
    budget_left_s: float
    retries: int = 0
    active_arm: int | None = None


@dataclass
class ActionChunk:
    """A predicted sequence of model-space actions (output of layer 4).

    Attributes:
        actions: (T, 23) float32 in the model action layout, absolute targets, physical units,
            gripper dims in [0, 1] (1 = closed) or logits converted to probabilities.
        source: which producer generated it.
        fps: time base of the chunk (DATA_FPS for learned policies, CONTROL_HZ for scripts).
        start_tick: control tick of the observation the chunk was predicted from.
        stage: stage the chunk was produced for (used to drop stale chunks after a switch).
    """

    actions: np.ndarray
    source: PolicySource
    fps: float
    start_tick: int
    stage: Stage


@dataclass
class SimAction:
    """The 19-D action sent to the env on one tick (output of layer 5, input of layer 6).

    Attributes:
        vector: (19,) float32 in the sim action layout ``SIM_*``, or (20,) in the legacy wheel form.
        tick: control tick it is meant for.
        source: producer of the chunk this action came from (for logging).
        clamped: True if the safety filter modified the action.
    """

    vector: np.ndarray
    tick: int
    source: PolicySource
    clamped: bool = False
