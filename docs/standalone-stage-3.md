# Pack the old part

The robot and held part start with randomized translation and heading. The scorer verifies a stable placement inside the box after release.

With the simulator and policy images built and the task submodule initialized, run:

```bash
scripts/run_standalone_stage.sh 3 --trials 5
```

The launcher applies the fixture patch for this test and removes it on exit.
The controller uses camera frames and robot encoders. Native scores and policy logs
are written under `third_party/task_repo/eval_result`.
