# Close the lid

The replacement starts seated, the lid starts open, and the robot starts from a randomized side pose. Stable closure must end within 0.5°.

With the simulator and policy images built and the task submodule initialized, run:

```bash
scripts/run_standalone_stage.sh 6 --trials 5
```

The launcher applies the fixture patch for this test and removes it on exit.
The controller uses camera frames and robot encoders. Native scores and policy logs
are written under `third_party/task_repo/eval_result`.
