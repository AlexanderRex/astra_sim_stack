"""Close the lid in isolated randomized trials."""

import math

from standalone_trials import evaluate
from stage6_close import close_lid


def run_trial(env, output):
    return close_lid(env, env.observation, output, side_spawn=True)


def check_score(completed, score):
    closed = score["points"]["6_lid_closed_stable"]
    angle = math.degrees(score["lid_closing_at_end_rad"])
    return closed and angle <= .5, f"Stable closure scored={closed}  Final angle={angle:.2f} deg"


if __name__ == "__main__":
    raise SystemExit(evaluate(__doc__, 6, 2500, run_trial, check_score))
