"""Pack the held old part in isolated randomized trials."""

from standalone_trials import evaluate
from stage3_pack import pack_part


def run_trial(env, output):
    return pack_part(env, env.observation, None, output)


def check_score(completed, score):
    scored = score["points"]["3_part_in_box_stable"]
    return completed and scored, f"Release finished={completed}  Pack scored={scored}"


if __name__ == "__main__":
    raise SystemExit(evaluate(__doc__, 3, 1700, run_trial, check_score))
