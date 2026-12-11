# Chamber service validation

An earlier controller revision completed all six stages in **4 of 5 randomized starts** on the original simulator layout. The controller used RGB camera images and robot encoders. The simulator recorded scores and final placement measurements separately.

| Trial | Score | Wipe contacts | Sponge on table after wiping | Replacement offset | Lid at finish |
| --- | ---: | ---: | --- | ---: | ---: |
| 1 | 13/13 | 5/5 | Yes | 3.38 cm | 0° |
| 2 | 13/13 | 5/5 | Yes | 2.12 cm | 0° |
| 3 | 13/13 | 5/5 | Yes | 2.84 cm | 0° |
| 4 | 2/13 | — | — | — | 90° |
| 5 | 13/13 | 5/5 | Yes | 3.07 cm | 0° |

Trial 4 stopped at extraction. During the final descent the old part's measured position shifted roughly 10 cm sideways in the camera frame, and the gripper closed beside the handle.

## Running the controller

Run `python grpc_runner.py service_workbench.yml` from `src` in the policy environment with the single-robot simulator service running. The entry point sequences opening, extraction, packing, wiping and sponge return, replacement, and closure. The runner continues until the simulator ends the session.
