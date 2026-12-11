# astra

Runtime policy stack for the ChamberServiceTask (Galbot-Mobile in the Isaac Lab sim). It covers
layers 2 to 6 of the ACT / GR00T N1.7 switchable system:

1. Observation adapter
2. Task orchestrator
3. Router and policies
4. Action post-processor
5. Sim action interface

The offline training pipeline is not here yet.

The standalone RGB workbench localizer runs through `src/camera_localization.yml`.
See [camera localization](../../docs/camera-localization.md) for the sensor contract and runtime check.

**Status: GR00T completes stages 1 and 2 in the sim; ACT not loaded yet.** Every layer is
implemented and covered by unit tests and fake-env episodes (`src/tests`). The fine-tuned GR00T N1.7
checkpoint `checkpoint-30000` loads offline and drives the robot through the full stack in the
simulator, scoring up to 3 of 13 points (see [GR00T](#gr00t)). Its successor `checkpoint-25000`
(relative EEF actions, wipe sub-step prompts) is the default now; it loads and runs the same way. The ACT wrapper is written against LeRobot 0.5.1 but no ACT checkpoint has been
loaded. There is no stage classifier yet, so the orchestrator cannot confirm a stage and move on.

## Data flow (one 50 Hz control tick)

```text
env server (layer 1, provided)
  │ raw obs: joint_pos (77), joint_vel, eef pose (world frame), 3 RGB cameras, last action
  ▼
adapter/        2  raw obs → CanonicalObs (52-D state: arm joints, grippers, world EEF, base EEF by FK) → ACT / GR00T views
  ▼
orchestrator/   3  stage 0-5, phase, prompt, event (advance / retry / script)
  ▼
policies/       4  router picks ACT | GR00T | scripted wipe | hold → ActionChunk (T, 23) @ 50 Hz
  ▼
postprocess/    5  chunk executor (chunk time → control ticks) → safety filter → codec → SimAction (19)
  ▼
control/        6  task_env.step(); DiffIK, binary grippers and base velocity run in the env
```

`policy.py` holds `AstraPolicy(BasePolicy)`, which is the entry point the task repo's evaluation
harness loads. `eval()` runs the loop above, and its docstring has the full per-tick pseudocode.

## Layout

| Path | Contents |
|---|---|
| `types.py` | Vector layouts, enums (`Stage`, `Phase`, `PolicySource`, `OrchestratorEvent`) and the data passed between layers |
| `schema.py` | Loads `config/schema.yaml` and turns joint and camera names into indices |
| `config/schema.yaml` | Single source of truth: joint names, default joint positions, cameras, state / action layouts, quaternion order, rates |
| `config/runtime.yaml` | Checkpoint paths and the tuning parameters for each layer |
| `config/astra_eval.yml` | Config for the evaluation harness (`policy_name: astra.policy:AstraPolicy`) |
| `config/groot_stage1.yml` | Harness config for the GR00T stage-1 sim test (GR00T server, GR00T on every stage, 90 s limit) |
| `checkpoints/` | Local checkpoints and the Hugging Face cache (`hf_home/hub`); not tracked in git |
| `adapter/` | `ObservationAdapter`, `HistoryBuffer`, view builders, rotation conversions |
| `orchestrator/` | `TaskOrchestrator`, `EventDetectors`, `StageClassifier`, `STAGE_SPECS`, `STAGE_PROMPTS` |
| `policies/` | `PolicyRouter`, `PolicyBackend`, `ActPolicy`, `Gr00tPolicyBackend`, `ScriptedWipe` |
| `policies/groot_client.py` | Client for Isaac-GR00T's inference server (ZeroMQ + msgpack) |
| `postprocess/` | `ChunkExecutor`, `SafetyFilter`, `ActionCodec` |
| `control/` | `SimActionInterface` |
| `policy.py` | `AstraPolicy`, the harness entry point |
| `../tests/` | Unit tests and fake-env episodes (`python3 -m pytest src/tests`) |
| `diagrams/make_policy_diagram_pdf.py` | Renders the system diagram (`astra_policy_diagram.pdf` / `.png`, not tracked in git) |
| `diagrams/make_event_vision_model_pdf.py` | Renders the proposed event-detection vision model (`astra_event_vision_model.pdf`, not tracked in git; a proposal, not implemented) |

## Vector layouts

| Vector | Layout |
|---|---|
| Sim action (19) | `[L EEF pose 7 (xyz + quat, base frame, absolute) \| R EEF pose 7 \| L grip \| R grip \| base vx, vy, wz]` |
| Model action (23) | `[left_eef 9 (xyz + rot6d) \| right_eef 9 \| gripper 2 (0 open, 1 closed) \| base_vel 3]` |
| State (52) | `[left_arm_q 7 \| right_arm_q 7 \| gripper 2 \| left_eef_world 9 \| right_eef_world 9 \| left_eef_base 9 \| right_eef_base 9]` |

The model action layout and the state layout are the training data's. `*_eef_base` is arm_link7 in
the robot root frame by forward kinematics of the arm joints, with the torso held at its default pose
exactly as the converter of `galbot_gr00t_v21` computes it. The first 34 values are the recorded
layout (`STATE_DIM_RECORDED`) that `scripts/convert_dataset.py` writes (its `--self-test` compares it
with `types.py`), and ACT and the stage classifier read only those.

ACT and GR00T both use the model action space. `postprocess/action_codec.py` is the only place that
maps it onto the sim action. The env also takes the legacy 20-value form of the older demos (four
wheel values in place of the base velocity); the codec can emit either (`sim_action_format`).

## Sim facts the design depends on

These were checked in the task repo (`third_party/task_repo`, pinned to upstream `main`) and in the dataset.

- **Grippers.** `BinaryJointPositionAction` closes when the value is **< 0**. Send −1 to close and
  +1 to open, never 0 for close.
- **Arm commands.** DiffIK takes **absolute** EEF poses in the robot root frame.
- **Base commands.** Body-frame `[vx, vy, wz]` in m/s, m/s, rad/s. The env smooths them (alpha 0.1
  per control step). Legacy wheel values are projected to the same three and not smoothed again.
- **Start pose.** The base is reset around the pose the demonstrations start from, (0.40, −0.85)
  with 90° yaw: ±0.10 m in x and y, ±10° in yaw.
- **EEF observations are in the world frame.** They do not say where the hands are relative to the
  robot; the arm joint angles do, and those are in the state. The world poses go into the state as
  two separate groups, because they are the only hint of where the robot stands in the room.
  Their frame is also turned about 180° from the frame the DiffIK command uses (a constant offset,
  measured on the demos), so an observed orientation never equals a commanded one.
- **Gripper observations.** `gripper_pos` holds the left and right driven gripper joints, absolute:
  0 open, 1.703 closed. They are joints 65 and 69 of `joint_pos`.
- **Joint positions are relative.** The service sends `joint_pos` minus the default pose. The
  adapter adds `JOINT_DEFAULT_POS` from the task repo's `robofinals/distributed/chamber_schema.py`,
  so everything after it works with absolute angles, as the dataset does. That file also lists the
  77 joint names.
- **Noisy joints.** `joint_pos` has 77 entries, about 40 of them passive rollers that are pure
  noise. Build the state by joint name only.
- **Rates.** Control runs at 50 Hz (physics 200 Hz, decimation 4). The demonstrations hold one row
  per control step (measured on three episodes: 19.4 ms per step), so they are 50 Hz too; their
  LeRobot export is labelled 30 fps, which is wrong. Episodes are limited to 900 s of sim time.
- **Stage flags are chained.** Each of the 6 flags requires the previous one, so the orchestrator
  retries and never skips.
- **Nothing comes back but observations.** `step` returns `(observation, terminated, truncated)`:
  no reward, stage flags or score. The policy has to track its own progress.
- **The lid is a hinge, not a loose part.** It is `Lid001_joint` on the chamber, range −90° to 0°,
  normalized so 0 = closed and 1 = open. Stage 1 needs it at ≥ 0.4 (about 36°). Stage 6 needs it at
  ≤ 0.005 (about 0.45°). The policy can't observe the lid angle, so the orchestrator estimates it:
  from the hand's rotation while holding the handle (kinematics), and from vision after the release.
- **Wiping.** One point for picking the sponge up, then one for each of the five cavity faces
  (four walls and the floor) that the sponge touches for at least 0.5 s, counted only after
  stage 3. This is why `policies/scripted_wipe.py` exists.
- **Score.** 13 points: lid 2, extract 1, pack 1, wipe 6, replacement 2, close lid 1.
- **Synchronous stepping.** The env steps in lockstep with the policy, so inference time does not
  cost sim time.
- **Frozen sample.** The root-level LeRobot export of the dataset has a frozen
  `observation.state`. Use the raw HDF5 episodes instead.

## Running

```bash
./scripts/build_policy.sh                                  # after changing src/requirements.txt
./scripts/start_sim.sh --headless                          # terminal 1: env server
./scripts/start_policy.sh src/astra/config/astra_eval.yml  # terminal 2: one evaluation run
```

`policy.py` imports `policy.base` from the task repo, which is on `PYTHONPATH` inside the policy
container. Each episode writes a summary (stage times, retries, clamps, holds, events) to
`eval_result/test_<n>/astra_episode.json`. That is the policy's own estimate; the simulator's metrics
are the authority.

`scripts/run_headless.sh [CONFIG]` does both steps without the Kit window: it starts the env
server, runs the policy, then interrupts the service so it closes the episode and writes its score.
The service's own record of each run is the authority: `third_party/task_repo/eval_result/episodes/
<run>/env_0000/episode_000000/` holds `score.json`, `events.jsonl` (every action, scored points) and
one 50 fps video per camera.

A policy config can change `runtime.yaml` without editing it: `astra_runtime_overrides` in the
config is merged into it (sections merge key by key, other values replace; an unknown top-level
section is an error).

LeRobot (for ACT) is not in the policy image yet: add it to `src/requirements.txt` (the task repo
pins `lerobot==0.5.1` as an extra) before setting an ACT checkpoint.

Tests run without the sim, Isaac or a GPU (needs numpy, SciPy, PyYAML, OpenCV, torch and pytest; the
GR00T client test also needs pyzmq and msgpack-numpy and is skipped without them):

```bash
pip install numpy scipy pyyaml opencv-python torch pytest pyzmq msgpack-numpy
python3 -m pytest src/tests
```

If the task repo's `policy.base` cannot be imported (submodule missing, or mediapy not installed),
the tests register a minimal stand-in for `BasePolicy`.

Render the diagrams (the output is gitignored):

```bash
python3 src/astra/diagrams/make_policy_diagram_pdf.py [OUTPUT_DIR]      # system diagram, needs matplotlib
python3 src/astra/diagrams/make_event_vision_model_pdf.py [OUTPUT.pdf]  # event vision model proposal, needs reportlab
```

## GR00T

Isaac-GR00T cannot share the policy image's Python environment (it pins numpy 1.26.4 and torch 2.9;
the task repo needs numpy 2). It runs next to the policy in its own image (`astra/gr00t`, built at
the Isaac-GR00T commit pinned in `docker/versions.env`), and `Gr00tPolicyBackend` talks to it when
`runtime.yaml` sets `groot.server` (`policies/groot_client.py`: pyzmq and msgpack-numpy only, no
GR00T install in the policy image). With `groot.server: null` the backend loads `checkpoints.groot`
in-process instead, which needs GR00T installed.

```bash
scripts/start_groot_server.sh [CHECKPOINT_DIR]               # terminal 1: serves 127.0.0.1:5555, offline
scripts/run_headless.sh src/astra/config/groot_stage1.yml    # terminal 2: stage 1, "Lift the chamber top"
docker stop astra-groot-server                               # frees ~6 GB of GPU memory
```

`CHECKPOINT_DIR` defaults to `src/astra/checkpoints/checkpoint-25000` (gitignored; earlier
checkpoints are kept in `src/astra/checkpoints/old/`). Unpack a checkpoint archive there, for example
`tar --zstd -xf checkpoint-25000.tar.zst -C src/astra/checkpoints/`. The first start builds the
image and clones Isaac-GR00T into `third_party/isaac_gr00t` (gitignored).

Checkpoints:

| Checkpoint | Data | State groups | Arm actions | Wipe prompts (`orchestrator.wipe_steps.enabled`) |
|---|---|---|---|---|
| `checkpoint-25000` (galbot_run2, default) | `galbot_gr00t_v21`, 13 instructions, batches 1-4 | the 7 of the 52-D state | relative to `*_eef_base` (xyz+rot6d) | sub-steps (`true`, the default) |
| `old/checkpoint-30000` (galbot_run1) | 6 instructions, batches 1-3 | the first 5 (34 values) | absolute, root frame | "Wipe the chamber" (`false`) |

The backend reads the state groups and the arm action representation from the checkpoint and logs
them on load; GR00T turns relative arm actions back into absolute root-frame targets itself, so the
rest of the stack is the same for both. The prompts are not in the checkpoint: set
`orchestrator.wipe_steps.enabled: false` (in `astra_runtime_overrides`) to run `checkpoint-30000`.

What it needs:

- **Two models.** The fine-tuned checkpoint, and `nvidia/Cosmos-Reason2-2B` at the pinned
  `COSMOS_REVISION` in `checkpoints/hf_home/hub` (override with `HF_CACHE`). Only Cosmos's tokenizer,
  processor and config are used; the checkpoint carries its own backbone weights. The scripts print
  the download command if it is missing. Download into the cache with `HF_HUB_CACHE`, not `HF_HOME`
  (that also moves the login token).
- **Offline loading.** `scripts/gr00t_common.sh` sets it up: `HF_HUB_OFFLINE`, a `refs/main` for the
  pinned snapshot, `GROOT_PATCH_MISTRAL=1` (transformers otherwise calls the Hub from the tokenizer
  loader) and `NO_ALBUMENTATIONS_UPDATE=1`.
- **The trained prompts.** GR00T is conditioned on the exact task strings of the training data,
  `STAGE_PROMPTS` in `orchestrator/stage_specs.py` (a test keeps them equal to
  `scripts/convert_dataset.py`). With `wipe_steps` on, WIPE_CHAMBER sends the 13-instruction labels'
  sub-steps instead of "Wipe the chamber" (`orchestrator/wipe_steps.py`): "Pick up the sponge", then
  "Wipe right wall", "Wipe floor", "Wipe left wall", "Wipe far wall", "Wipe near wall" (the
  converter's evaluation order), then "Put the sponge down". A step ends on its sim score point
  under the sim stage oracle, otherwise on a proxy (a gripper holding something; a new qualified
  wipe contact), or after `pickup_timeout_s` / `face_timeout_s`. Each change emits `new_prompt`,
  which drops GR00T's queued actions, as the converter's evaluation recipe says. Under the oracle the
  stage ends as the labels do: 15 ticks after the sponge gripper opens, or 20 s after the sim's
  wipe flag. "Done" is never sent: the control loop stops when all stages are done. The language
  key is read from the checkpoint's modality config (`annotation.human.task_description`), and
  the backend checks the served video and state keys on load.

`scripts/groot_load_test.sh [CHECKPOINT_DIR]` checks a checkpoint against this runtime in the same
image with networking off: weights, a prediction through `ObservationAdapter` and
`Gr00tPolicyBackend`, output ranges, latency and GPU memory. Its images are synthetic, so it proves
loading and interfaces, not task performance. `checkpoint-25000`, `checkpoint-30000` and
`checkpoint-27500` all pass: all weights match, about 50-60 ms per 40-step chunk, about 6 GiB of
GPU memory. Through the server the
round trip is also about 50 ms; the env steps in lockstep, so this costs no sim time.

**`checkpoint-25000` (2026-12-09).** Open loop on the 25 held-out batch-4 episodes of
`galbot_gr00t_v21_val` (802 frames, 40-step chunks; neither checkpoint trained on them), through
`ObservationAdapter` and `Gr00tPolicyBackend` with each frame's training prompt. The runtime-built
state matches the recorded one to 2.4e-7. Medians, right (working) arm, against the recorded targets:

| | chunk start | chunk mean | start rotation | jump at a 20-step re-plan |
|---|---|---|---|---|
| `checkpoint-25000` | 30 mm | 64 mm | 6.4° | 51 mm |
| `checkpoint-30000` | 48 mm | 76 mm | 10.1° | 59 mm |
| stay at the measured pose | 35 mm | 73 mm | | |

The new checkpoint is better on each of these in 22-25 of the 25 episodes; the idle left arm's start
error halves (18 → 9 mm). The re-plan jump is still about ten times a normal step (4.6 mm). In the
sim (`groot_stage1.yml`, 90 s, one run) it scored 3 / 13: `1b_lid_stable_open` at 8.7 s and
`2_part_lifted_1cm` at 15.0 s, still on the stage-1 prompt.

In the stage-3 test (20 episodes from the recorded stage-3 starts, 30 s each; RLinf harness, run
`data/rl/stage_tests/2026-12-09_ckpt25000_s3`), `checkpoint-25000` succeeded in 1 of 20.
`checkpoint-30000` succeeded in 5 of 20 from the same starts. Paired, 4 starts were solved only by
30000 and none only by 25000 (p = 0.125), and 17 of the 19 starts are in 25000's training data. It
carries the part to the box but releases it tilted or on the rim, then turns back to the chamber. Lower
open-loop error has not turned into stage-3 success.

**First sim results (2026-11-27, `checkpoint-30000`, stage 1 only, 90 s).** The robot drives to the
chamber and brings both hands to the front of the lid, scoring `1a_lid_lifted_1cm` (at 4 s in one
run, 35 s in another). In the complete run it hovered at the lid edge until about 86 s, then lifted
the lid clearly; the 90 s limit ended the run mid-lift, before `1b_lid_stable_open` could register.
The gripper command stayed open throughout, so the hands push the lid up from below. See the open
questions.

**Latest sim results (2026-11-29 UTC, `checkpoint-30000`, `groot_stage1.yml`, 90 s).** Three runs
on the current code, scores recorded by the evaluation service:

| Run | Score | Scored points (sim time) |
|---|---|---|
| `20261129T042727Z_e95078624b` | 1 / 13 | `1a_lid_lifted_1cm` |
| `20261129T043206Z_49ec9d794a` | 3 / 13 | `1a`, `1b_lid_stable_open`, `2_part_lifted_1cm` |
| `20261129T043631Z_a04812b985` | 3 / 13 | `1a` 3.8 s, `1b` 15.2 s (stage 1), `2_part_lifted_1cm` 21.0 s (stage 2) |

GR00T completed stage 2 without being asked. The orchestrator stayed on stage 1 for the whole run
(`final_stage: LIFT_LID` in `astra_episode.json`), so GR00T got the stage-1 prompt throughout. The
orchestrator also retried stage 1 three times after the sim had already scored it; each retry
flushes the queued chunk.

## Before first run

- [ ] Verify `action_quat_order` and `obs_quat_order`: command the current FK pose and check that
      the arm stays still.
- [ ] Set checkpoint paths in `runtime.yaml` (relative paths resolve against that file), or
      `groot.server` for GR00T (see [GR00T](#gr00t)).
- [ ] Optional wipe waypoint file `scripted_wipe.waypoints` (format in `scripted_wipe.py`).
      The stage classifier is a TorchScript file
      (`checkpoints.stage_classifier`, contract in `stage_classifier.py`).

## What runs with what is configured

The stack degrades rather than stopping when parts are missing:

| Missing | Effect |
|---|---|
| ACT and GR00T checkpoints | The router stays on HOLD: the robot holds its FK pose. |
| Stage classifier | Vision terms in the stage predicates are skipped, stability windows count ticks since the release, stalls are not detected (budget and failure retries remain). |
| Waypoint file | The scripted wipe presses a grid around the hand-over position, assuming a horizontal surface there. |

Retries come from the stage budget, classifier stalls and failure predicates (empty grasp, drop,
lid not open after release). After `max_retries_per_stage` the
orchestrator keeps going without flushing.

## Open questions

- **How the demos open the lid.** In the first GR00T runs the hands push the lid up with the
  grippers open, while the facts above describe a hinged lid opened by its handle. Check the demo
  videos: gripped or pushed, swung on the hinge or lifted. Also check that the gripper channel
  decodes correctly from the model action.
- **GR00T's stage-1 time varies widely.** The demos open the lid in about 25 s. The first full run
  took about 86 s, mostly hovering at the lid edge; the latest 3-point run finished stage 1 in
  15 s. Run several longer episodes (raise `episode_limit_s` and the stage-1 budget in
  `groot_stage1.yml`) before judging.
- **Stage-1 retries after the sim scored it.** In the latest 3-point run the orchestrator retried
  stage 1 three times after `1b_lid_stable_open`. Find which failure predicate fired (without a
  stage classifier the lid estimate is weak) before relying on retries.

- **Base-frame calibration.** The wipe waypoints are fixed in
  the base frame, but the demos drive the base (in the three episodes we checked it ends 1.6 to 1.9 m
  from where it started). They hold only while the base stands where it stood at calibration. Otherwise they need
  the chamber pose relative to the base, which this stack does not estimate yet. The random start
  pose of the base (±0.5 rad yaw) makes this necessary from the first tick.
- **Base smoothing in old and new demos.** Demos recorded as 20 values store the smoothed base
  command; 19-value recordings store the raw one. Mixing them in one training set needs one
  convention (smooth the new ones offline, or decode as `wheels20`).

## Suggested implementation order

Before any of it, replay one demo's recorded actions open loop with the task repo's
`scripts/run_replay_eval.sh DATASET.hdf5 action` (from `scripts/start_sim.sh --shell`). That checks
the action contract, the base motion and the data rate without a model or FK.

1. `schema.py`, `adapter/rotations.py`, FK (`perception/galbot.py`). Validate FK against
   `obs["actions"]` with the arm still.
2. `postprocess/action_codec.py`, `postprocess/safety.py`, `control/sim_interface.py`, plus a hold
   policy. Check end to end that the robot holds still.
3. `adapter/observation_adapter.py` and `views.py`, `postprocess/chunk_executor.py`,
   `policies/act_policy.py`. The orchestrator stays disabled (`orchestrator.enabled: false`).
4. `orchestrator/event_detectors.py`, then `stage_specs.py` / `task_orchestrator.py`, then
   `stage_classifier.py`.
5. `policies/scripted_wipe.py`, `policies/groot_policy.py`, `policies/router.py` switching.

## Conventions

- **No hard-coded indices.** Everything goes through `schema.yaml` / `Schema`.
- **Normalization belongs to the models.** Views are never normalized; each checkpoint's own
  processor does it.
- **Shared with the offline builder.** The future dataset builder must import the same code: the
  adapter, `rotations.py` and `ActionCodec.encode`. That keeps training and runtime inputs identical.
- **Stage labels come from the orchestrator.** Label the demos with the orchestrator's own stage
  boundaries (the same detectors run over the recorded episodes), not with the sim flags. Otherwise
  the stage a policy is conditioned on at runtime differs from the one it was trained with.
- **rot6d** means the first two **rows** of the rotation matrix, as in GR00T N1.7.
- **Time is sim time** (`tick / control_hz`), never wall-clock time.
