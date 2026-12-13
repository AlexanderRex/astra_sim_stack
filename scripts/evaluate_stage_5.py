"""Install the replacement part in isolated randomized trials."""

from standalone_trials import evaluate
from stage5_install import install_part


def run_trial(env, output):
    return install_part(env, env.observation, output)


def check_score(completed, score):
    lifted = score["points"]["5a_new_part_lifted_1cm"]
    placed = score["points"]["5b_new_part_placed_stable"]
    error = float(score["replacement_distance_at_end_m"])
    return lifted and placed and completed and error <= .05, f"Lifted={lifted}  Installation scored={placed}  Final error={error:.3f} m"


if __name__ == "__main__":
    raise SystemExit(evaluate(__doc__, 5, 2700, run_trial, check_score))
