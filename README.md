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

## VR check

`scripts/xr_check.sh` checks that a Meta Quest 3 can drive the simulator over CloudXR, with stereo
rendering in the headset, before any robot-specific teleoperation exists. It runs Isaac Lab's Franka
cube-stacking demo without the Kit window (the right controller moves the arm, its trigger closes the
gripper) and starts the CloudXR runtime and its web proxy; everything needed is already in the sim
image. Without the window Isaac Lab starts the XR session itself; with it (`--visualizer kit`) the
headset gets no picture until someone clicks **Start XR** in Kit's XR panel.

1. Put the headset and this machine on the same network (Wi-Fi 6, ideally a dedicated router; many
   office networks block device-to-device traffic). If `ufw` is active, open the CloudXR ports to
   the local network, for example:

   ```bash
   sudo ufw allow from 192.168.0.0/16 to any port 49100,48322 proto tcp
   sudo ufw allow from 192.168.0.0/16 to any port 47998 proto udp
   ```

2. Start the demo; it prints the client URL and this machine's IP. The first start downloads the
   demo's assets (a few minutes).

   ```bash
   ./scripts/xr_check.sh
   ```

3. In the headset's own browser (not a PC browser seen through Link), open
   <https://nvidia.github.io/IsaacCapture/client/release-1.3.x>, enter the IP under **Server IP**,
   open the certificate link it shows (`https://<ip>:48322/`), choose **Advanced**, then
   **Proceed**, go back and press **Connect**. If the page says it uses IWER (Immersive Web Emulator
   Runtime), the browser reported no VR support and the client is emulating a headset: allow
   **Spatial data** for the Browser in the Quest's privacy settings, reopen the page, and in its
   settings choose **VR Immersive**, device **Quest 3** and at most **100 Mbps** (the server rejects
   more).

The check passes when the scene appears in stereo in the headset and the arm follows the controller
(press **Play** in the client's panel if it does not).
Running the script accepts the
[NVIDIA CloudXR EULA](https://github.com/NVIDIA/IsaacTeleop/blob/main/deps/cloudxr/CLOUDXR_LICENSE).
The demo loads its robot from NVIDIA's Isaac 5.1 assets, because the 6.0 set the image points at is
not published; the script mounts a corrected copy of `apps/isaaclab.python.kit`. NVIDIA's guide
names an RTX 5090 (or RTX PRO 6000) and a Threadripper 7960X for 45 FPS with 120 Hz physics in XR,
so expect a lower frame rate on a laptop. Details:
[`docs/source/how-to/cloudxr_teleoperation.rst`](third_party/IsaacLab/docs/source/how-to/cloudxr_teleoperation.rst).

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
