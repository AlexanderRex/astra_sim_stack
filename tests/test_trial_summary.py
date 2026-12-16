import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from trial_summary import summarize  # noqa: E402


def write(path, earned, seconds, reason):
    names = ["1a", "1b", "2", "3"]
    path.mkdir(parents=True)
    path.joinpath("score.json").write_text(json.dumps({
        "points": {name: index < earned for index, name in enumerate(names)},
        "episode_sim_time_s": seconds, "end_reason": reason}))


def test_summary_counts_full_episodes_and_first_misses(tmp_path):
    write(tmp_path / "sim0/a", 4, 50., "terminated")
    write(tmp_path / "sim0/b", 2, 900., "truncated")
    write(tmp_path / "sim1/a", 4, 70., "terminated")
    text = summarize(tmp_path)
    assert "Full score: 2 of 3, mean time 60.0 s" in text
    assert "Points: 10 of 12" in text
    assert "First point missed: 2 x1" in text
