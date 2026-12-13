# Extract the old part

The lid starts open and the robot starts in a randomized front pose. The part must finish held at least 20 cm above its seat.

With the simulator and policy images built and the task submodule initialized, run:

```bash
scripts/run_standalone_stage.sh 2 --trials 5
```

The launcher applies the fixture patch for this test and removes it on exit.
The controller uses camera frames and robot encoders. Native scores and policy logs
are written under `third_party/task_repo/eval_result`.
