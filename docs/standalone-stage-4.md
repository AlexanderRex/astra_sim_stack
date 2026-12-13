# Wipe the chamber

This stage picks up the tabletop sponge, wipes the floor and four walls, then
releases the sponge flat on the tabletop. The controller uses cameras and robot
encoders. The simulator scores the five contacts and the final sponge position.

## Validation status

The wipe is still unreliable across randomized starts. Earlier variants passed
three of four independent trials. Missed contacts and loss of the sponge during
withdrawal have both prevented a clean five-trial batch.

With the simulator and policy images built and the task submodule initialized, run:

```bash
scripts/run_standalone_stage.sh 4 --trials 5
```

Native scores and policy traces are saved under `third_party/task_repo/eval_result`.

## Recovery check

In one fixed-start fault-injection episode, the gripper opened after the floor wipe. The robot found and regrasped the sponge, then recovered it a second time after a slip at the right wall. It completed all five contacts and verified the tabletop return at 152.38 simulated seconds. The sponge was still on the table at the 170-second observation. This check covered the recovery sequence in a single episode.
