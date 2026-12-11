# Install the new part

The lid starts open, the old part is in the box, and the replacement starts in its tray. A stable installation must end within 5 cm of the seat.

With the simulator and policy images built and the task submodule initialized, run:

```bash
scripts/run_standalone_stage.sh 5 --trials 5
```

The launcher applies the fixture patch for this test and removes it on exit.
The controller uses camera frames and robot encoders. Native scores and policy logs
are written under `third_party/task_repo/eval_result`.
