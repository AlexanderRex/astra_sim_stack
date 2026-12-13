"""Evaluate tabletop sponge pickup, five contacts, and return."""

from standalone_trials import evaluate
from stage4_sponge_pickup import wipe_from_table


def run_trial(env, output):
    return wipe_from_table(env, env.observation, output, require_contact_confirmation=False)


def check_score(completed, score):
    faces = score["wipe_faces_completed"]
    returned = score["sponge_on_table"]
    return faces == 5 and returned and completed, (
        f"Wipe faces={faces}/5  Sponge returned={returned}  Released={completed}"
    )


if __name__ == "__main__":
    raise SystemExit(evaluate(__doc__, 4, 8500, run_trial, check_score))
