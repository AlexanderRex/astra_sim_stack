# Open the lid

The closed lid is approached from a randomized front pose. The controller pushes it toward
the 90° stop, withdraws the wrist, then samples the lid angle in head-camera frames for
8 simulated seconds, with up to 2 additional seconds to confirm an ambiguous final
reading. Two below-stop estimates trigger another press while the panel is still
reachable. The independent scorer requires a stable opening with a final angle of
at least 36° in all five trials.

With the simulator and policy images built and the task submodule initialized, run:

```bash
scripts/run_standalone_stage.sh 1 --trials 5
```

The launcher applies the fixture patch for this test and removes it on exit.
The controller uses camera frames and robot encoders. Native scores and policy logs
are written under `third_party/task_repo/eval_result`.

The base stays parked during the initial handle lift and follows the later sweep.
For the finishing press, the left wrist sets up on the inboard side of the chamber,
clear of the low table support. The base carries the prepared wrist toward the
camera-localized hinge, then backs away to unload the wrist before the arm retracts.
The policy logs the fingertip position, setup error, elbow and wrist encoder
angles, and the commanded base stroke.
