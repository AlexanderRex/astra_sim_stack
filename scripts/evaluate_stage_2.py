"""Extract the exposed old part in isolated randomized trials."""

from standalone_trials import evaluate
from stage2_extract import ExtractPartPolicy


def run_trial(env, output):
    config = {"actions_dim": 19, "env_cfg": {"num_envs": 1}, "save_path": output}
    policy = ExtractPartPolicy(config)
    policy.reset_model()
    held = policy.eval(env, env.observation, config, None)
    return held, False


def check_score(completed, score):
    scored = score["points"]["2_part_lifted_1cm"]
    lift = float(score["part_lift_at_end_m"])
    return scored and completed and lift >= .20, f"Lift scored={scored}  Part held={completed}  Final lift={lift:.3f} m"


if __name__ == "__main__":
    raise SystemExit(evaluate(__doc__, 2, 700, run_trial, check_score))
