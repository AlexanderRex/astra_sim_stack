# astra_sim_stack

Isaac Sim 6.0.1 and Isaac Lab in Docker for the task repo
([`third_party/task_repo`](third_party/task_repo)).

## Requirements

- Linux x86_64 with an NVIDIA GPU and driver 570.169 or newer (`nvidia-smi` works).
- Docker with Buildx and Compose v2.
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), registered as a Docker runtime.
- Git LFS (scene and robot assets).
- An X server and `xhost` (package `x11-xserver-utils`) for the Kit window.
- About 100 GB free disk for the build. The base image `nvcr.io/nvidia/isaac-sim:6.0.1` is public on NGC; no login is needed.

## Usage

```bash
./scripts/build_sim.sh   # submodules, LFS assets, then the images
./scripts/start_sim.sh   # opens Kit with the scene, then serves policies on 127.0.0.1:50000
```

`./scripts/start_sim.sh --headless` starts the server without the Kit window: about 2.5 times more
steps per second, so use it for evaluation runs and keep the window for debugging.
`./scripts/start_sim.sh --shell` opens a shell in the server's container, or in a new one.

`third_party/task_repo` is mounted into the container at `/workspace/task`, so edits to it
need no rebuild. Recordings and eval results are written into that directory.
Rebuild with `./scripts/build_sim.sh` after changing its dependencies, `docker/`, or the submodule commits.
Versions and image names are in [`docker/versions.env`](docker/versions.env).

## Dataset conversion

### Prepare dataset conversion metadata

Prepare dataset metadata by using `compute_stage_flags.py` script. The script goes through all recorded robot demos and works out, for every moment in each one, how much of the task the robot has finished so far. The task has six steps:

- open the lid
- lift the old part out
- put it in the box
- wipe the inside of the chamber with the sponge
- put the new part in
- close the lid

The script can't rerun the simulator, so it looks at where the lid, the two parts and the sponge are in each frame. From that it decides when each step counts as done, using the same rules the simulator's task uses (for example, "lid open and not moving for 1 second").
It saves those per-frame progress labels to files. Dataset converter then attaches them to the training data, so the model knows which stage of the task it's in.
One thing it has to guess: the recordings don't say whether the sponge actually touched a wall. So it counts a wall as wiped if the sponge was close enough to it for long enough.

```bash
uv run scripts/compute_stage_flags.py <ORIGINAL_DS_PATH> <CONVERTED_DS_PATH>.work --workers 8
```
GR00T fine-tuning needs the demonstrations as a LeRobot v2.1 dataset. `scripts/convert_dataset.py`
builds one from the folder that holds the batch folders (needs [uv](https://docs.astral.sh/uv/),
which installs the script's own dependencies):

Self test the converter's own logic without any data:
```bash
uv run scripts/convert_dataset.py --self-test
```
Convert data
```bash
uv run scripts/convert_dataset.py <ORIGINAL_DS_PATH> <CONVERTED_DS_PATH> --workers 4
```

Put the final dataset together from the cases already converted, adding the step-by-step labels (which part of the task each moment belongs to).
```bash
uv run scripts/convert_dataset.py <ORIGINAL_DS_PATH> <CONVERTED_DS_PATH> --merge-only
```

Check the result:
```bash
uv run scripts/validate_lerobot_v21.py <CONVERTED_DS_PATH>

```
## Policy

The policy runs in its own light container (`astra/policy`: Python, CUDA torch, the task repo's
dependencies, no Isaac). It is a gRPC client of the task repo's evaluation service, which listens
on `127.0.0.1:50000`; this is the interface submissions use.

```bash
./scripts/build_policy.sh                 # once, and after changing src/requirements.txt
./scripts/start_sim.sh [--headless]       # terminal 1: evaluation service
./scripts/start_policy.sh [src/CONFIG.yml] # terminal 2: one evaluation run
```

`./scripts/run_headless.sh [src/CONFIG.yml]` does the last two steps in one terminal: it starts the
service headless in the background, runs the policy against it and stops the service afterwards.
At the end it prints the score the service recorded; the result the policy prints is not
authoritative. The service keeps each episode's score, events and camera videos in
`third_party/task_repo/eval_result/episodes/`.

Policy code and configs live in [`src/`](src), mounted at `/workspace/src`. A config names the
policy class (`policy_name: module:Class`) and how many episodes to run (`test_num`); see
[`src/smoke.yml`](src/smoke.yml), the default, which sends zero actions for 30 s to check the
connection. Classes implement the interface in `third_party/task_repo/policy/base.py`;
[`src/grpc_runner.py`](src/grpc_runner.py) connects them to the service. Extra packages go in
`src/requirements.txt`.

The service owns the env: task, scene, number of envs and seed are set in
[`docker/eval_server.json`](docker/eval_server.json), and a policy cannot change or reset them.

## Tests

The tests import the policy code, which needs torch, so they run in the policy image
(`scripts/build_policy.sh` first):

```bash
docker compose --env-file docker/versions.env -f docker/docker-compose.yml run --rm \
    --entrypoint python policy -m pytest -p no:cacheprovider /workspace/tests
```

## RL post-training

PPO on one task stage at a time with [RLinf](https://github.com/RLinf/RLinf), starting from the
fine-tuned GR00T N1.7 checkpoint. It runs in its own image (`astra/train`: the sim image plus RLinf
and Isaac-GR00T) on one 32 GB GPU, with the task's environment, scorer and action checks as in the
evaluation service. Code is in [`src/astra/rl/`](src/astra/rl), the config in
[`src/astra/rl/config/stage3_ppo_gr00t.yaml`](src/astra/rl/config/stage3_ppo_gr00t.yaml).

Episodes start from scene states recorded in the demonstrations at the moment the stage begins;
the earlier stages are credited as done, and the episode reward is +1 when the task's scorer
credits the stage. For stage 3 (pack the part into the box) a shaping term rewards bringing the
part towards the box, and dropping it costs 0.5.

```bash
./scripts/build_train.sh                                  # once: astra/train
python3 scripts/prepare_rl_checkpoint.py                  # checkpoint-30000 -> checkpoint-30000-rlinf
uv run scripts/build_rl_start_states.py <RAW_DIR> data/rl/stage3_starts.npz --stage 3
./scripts/train_rl.sh stage3_ppo_gr00t runner.max_epochs=200 runner.save_interval=20 \
    runner.logger.experiment_name=<EXP>
```

`<RAW_DIR>` is the folder with the raw demonstration batches (as for `compute_stage_flags.py`).
`DATA_DIR` (default `data/`) holds the start states and runs; logs and checkpoints go to
`DATA_DIR/rl/runs/<EXP>/`. One epoch (8 episodes of 8 s, then the update) takes about 2.3 minutes, and
a checkpoint costs 23 GB (6.9 GB of weights, the rest optimizer state for resuming).

To resume a stopped run, start it again with the same experiment name and
`runner.resume_dir=/workspace/data/rl/runs/<EXP>/<EXP>/checkpoints/global_step_N`.

Evaluate a checkpoint (or, without `runner.ckpt_path`, the untrained policy) from the stage's real
starts:

```bash
./scripts/eval_rl.sh stage3_ppo_gr00t runner.logger.experiment_name=eval/<NAME> \
    runner.ckpt_path=/workspace/data/rl/runs/<EXP>/<EXP>/checkpoints/global_step_N/actor/model_state_dict/full_weights.pt \
    algorithm.eval_rollout_epoch=36 env.eval.seed=200 env.eval.video_cfg.save_video=False
```

Episodes are 4 x `eval_rollout_epoch`; the success rate is `success_once` in
`DATA_DIR/rl/runs/eval/<NAME>/eval_metrics.json`. Add
`+env.eval.astra.diag_path=/workspace/data/rl/diag/<NAME>.jsonl +env.eval.astra.diag_episode_steps=400`
to record per stage-3 episode where the part went (over the box, in it, released, where it came to
rest).

Stage-3 results after 200 epochs, 144 episodes each on the same starts (eval seed 200):

| Policy | Stage 3 success | Mean return |
|---|---|---|
| Untrained (checkpoint-30000) | 16/144 (11.1%) | 0.74 |
| RL step 100 | 15/144 (10.4%) | 0.65 |
| RL step 160 | 26/144 (18.1%) | 0.89 |
| RL step 180 | 26/144 (18.1%) | 0.84 |

Checkpoints swing from one save to the next (on 48 episodes, step 120 scored 3 and step 180 scored 12), so
pick one by evaluating several. In the failed episodes the part mostly comes to rest in the box with
its centre just above the rim, which the scorer does not count, or falls to the floor; the shaping
target 5 cm above the rim does not reward lowering it in.

Notes:

- The PPO update uses old log-probabilities the actor computes itself (`actor.recompute_old_logprobs`).
  Those from the rollout model differ by bf16 noise that depends on the batch, enough to put about
  30% of the ratios outside PPO's clip before any update.
- Host memory peaks at about 52 GB of 60 while saving a checkpoint. `train_rl.sh` raises Ray's
  out-of-memory kill threshold to 0.985; at the default 0.95 Ray killed a worker and the run hung.
- In a git worktree, `third_party/task_repo` and `src/astra/checkpoints` can be symlinks to the main
  checkout; `start_train.sh` mounts their targets. Do not commit the symlinks.

## CPU pinning

The env server keeps 9 to 16 cores busy with spinning worker threads, and that slows its own
simulation step. Pinning the sim container to a few cores makes it faster. On an i9-14900HX laptop
(8 P-cores, 16 E-cores; headless, three cameras, smoke policy) the server ran 7.8 to 11.4 steps/s on
all 24 cores and 14.5 to 15.8 steps/s on four cores (four P-cores, or two P-cores and two E-cores).
On two cores Kit did not finish starting.

```bash
./scripts/bench_sim.sh all 0-3 0-7   # steps/s for each CPU set; 1 to 2 minutes per set
export SIM_CPUSET=0-3                 # start_sim.sh and run_headless.sh then pin the server
```

`SIM_CPUSET` takes Docker's `--cpuset-cpus` syntax; unset, the server uses all CPUs.
`lscpu -e=CPU,CORE,MAXMHZ` lists the CPUs; on Intel hybrid CPUs the P-cores have the higher MAXMHZ.
These numbers come from one laptop, so measure your machine with `bench_sim.sh` before choosing a set.

## Known issues

- **First build is long.** It pulls Isaac Sim (tens of GB) and builds three images. Later runs reuse
  `astra/isaac-lab-slim` until `docker/isaac-lab-slim.Dockerfile`, the Isaac Sim version or base
  image in `docker/versions.env`, the task repo's `runtime-constraints.txt` or the Isaac Lab commit
  change. The full base image is deleted
  after the slim one is built; `docker builder prune --all` frees its build cache.
- **First start is slow.** Kit compiles RTX
  shaders on the CPU for 5 to 15 minutes, logging little besides `carb.tasking is likely stuck`; that is
  not a hang. The caches persist in Docker volumes. On laptops, switch the CPU profile from powersave.
- **Host user must be uid 1000.** Both containers run as uid 1000: the Isaac Lab image fixes it for
  `isaaclab`, and the policy matches it. Both write into the mounted
  `third_party/task_repo`; with another host uid, they cannot write recordings or results there.
- **The task repo is patched locally.** `build_sim.sh` applies
  [`docker/patches/task-repo-9759226-import-fixes.patch`](docker/patches/task-repo-9759226-import-fixes.patch) to the
  submodule's working tree to fix import errors, so `git status` there shows it modified.
- **`xhost +local:`** lets every local user's process open windows on your X display.

## Development base controller

`src/base_drive.py` drives the base through waypoints (`src/base_drive.yml` holds the start
position; units are metres and radians):

```bash
scripts/run_headless.sh src/base_drive.yml
```

It uses only the standard observation. `Odometry` takes the base pose from the world hand poses
(`eef_pos`, `eef_quat`) minus the arm forward kinematics in `src/astra/perception`, and velocity
and time from consecutive observations (0.02 s per step). Each waypoint needs a stationary
dwell; timeouts, lack of progress, stale observations and the end of the episode are failures.
The report goes to `eval_result/test_*/base_drive.json` in the task submodule.

Offline checks: `python -m pytest tests/test_base_drive.py -q`.

The 5 mm and 0.5° defaults and `tests/base_drive_validation.json` (three retreat, return and turn
episodes from `src/base_drive_precision_clearance.yml`) come from an earlier run that read the
base pose from the simulator; the accuracy of the observation-based pose is not measured yet.
In the lid push runs of #13, a three-waypoint route of about 3 m from the standard start to the
west side of the enclosure ended within 9 mm and 1.5° of each waypoint by this pose.
