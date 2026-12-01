# Open the lid

The closed lid is approached from a randomized front pose. The scorer requires a stable opening with a final angle of at least 36°.

With the simulator and policy images built and the task submodule initialized, run:

```bash
scripts/run_standalone_stage.sh 1 --trials 5
```

The launcher applies the fixture patch for this test and removes it on exit.
The controller uses camera frames and robot encoders. Native scores and policy logs
are written under `third_party/task_repo/eval_result`.
