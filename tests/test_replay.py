"""Replay bench: each policy's counts on synthetic traces for the UC1 cases (silence, user speaking, robot speaking, barge-in, cancelled, expired)."""

import sys
import json
import random
import subprocess
from pathlib import Path

import pytest

from reachy_mini_conversation_app.replay import PolicyName, PolicyResult, load_trace, replay_trace


FIXTURES = Path(__file__).parent / "fixtures" / "replay"
SCRIPT = Path(__file__).parents[1] / "scripts" / "replay_trace.py"

# items, started, over user, over robot, stale started, dropped valid, cut off
Counts = tuple[int, int, int, int, int, int, int]

EXPECTED: dict[str, dict[PolicyName, Counts]] = {
    # The task finishes in silence.
    "uc1a_silence": {
        "immediate": (1, 1, 0, 0, 0, 0, 0),
        "baseline": (1, 0, 0, 0, 0, 1, 0),  # no response ever ends
        "dispatcher": (1, 1, 0, 0, 0, 0, 0),
        "dispatcher-no-revalidation": (1, 1, 0, 0, 0, 0, 0),
    },
    # It finishes while the user is speaking.
    "uc1b_user_speaking": {
        "immediate": (1, 1, 1, 0, 0, 0, 0),
        "baseline": (1, 1, 0, 1, 0, 0, 0),  # the answer's audio is still playing
        "dispatcher": (1, 1, 0, 0, 0, 0, 0),
        "dispatcher-no-revalidation": (1, 1, 0, 0, 0, 0, 0),
    },
    # Two finish while the robot talks: one during a response, one during its playback.
    "uc1c_robot_speaking": {
        "immediate": (2, 2, 0, 2, 0, 0, 0),
        "baseline": (2, 2, 0, 2, 0, 0, 0),
        "dispatcher": (2, 2, 0, 0, 0, 0, 0),
        "dispatcher-no-revalidation": (2, 2, 0, 0, 0, 0, 0),
    },
    # The user speaks over the announcement.
    "uc1d_barge_in": {
        "immediate": (1, 1, 0, 0, 0, 0, 1),
        "baseline": (1, 1, 0, 1, 0, 0, 0),
        "dispatcher": (1, 2, 0, 0, 0, 0, 1),  # sent again once the user was answered
        "dispatcher-no-revalidation": (1, 2, 0, 0, 0, 0, 1),
    },
    # The task is cancelled while the user speaks.
    "uc1e_cancelled": {
        "immediate": (1, 1, 1, 0, 0, 0, 0),
        "baseline": (1, 1, 0, 1, 1, 0, 0),
        "dispatcher": (1, 0, 0, 0, 0, 0, 0),
        "dispatcher-no-revalidation": (1, 1, 0, 0, 1, 0, 0),
    },
    # The announcement expires while the user speaks.
    "uc1f_expired": {
        "immediate": (1, 1, 1, 0, 0, 0, 0),
        "baseline": (1, 1, 0, 1, 1, 0, 0),
        "dispatcher": (1, 0, 0, 0, 0, 0, 0),
        "dispatcher-no-revalidation": (1, 1, 0, 0, 1, 0, 0),
    },
}


def _counts(result: PolicyResult) -> Counts:
    return (
        result.items,
        result.started,
        result.over_user,
        result.over_robot,
        result.stale_started,
        result.dropped_valid,
        result.interrupted,
    )


@pytest.mark.parametrize("name", EXPECTED)
def test_policy_counts_on_fixture(name: str) -> None:
    """Each policy scores as the case predicts."""
    results = replay_trace(load_trace(FIXTURES / f"{name}.jsonl"))
    assert {result.policy: _counts(result) for result in results} == EXPECTED[name]


def test_latency_runs_from_the_first_eligible_gap() -> None:
    """The baseline waits for a response to end; the dispatcher sends within a tick of the gap."""
    by_policy = {r.policy: r for r in replay_trace(load_trace(FIXTURES / "uc1d_barge_in.jsonl"))}
    assert by_policy["baseline"].latency_max_s == pytest.approx(5.0, abs=0.1)
    assert by_policy["dispatcher"].latency_max_s == pytest.approx(0.0, abs=0.1)
    assert replay_trace(load_trace(FIXTURES / "uc1a_silence.jsonl"), ("baseline",))[0].latency_mean_s is None


def test_trace_is_sorted_by_monotonic_time(tmp_path: Path) -> None:
    """Lines written out of order replay as if in order."""
    lines = (FIXTURES / "uc1b_user_speaking.jsonl").read_text().splitlines()
    random.Random(0).shuffle(lines)
    shuffled = tmp_path / "shuffled.jsonl"
    shuffled.write_text("\n".join(lines) + "\n")
    assert [e.ts_mono for e in load_trace(shuffled)] == sorted(e.ts_mono for e in load_trace(shuffled))
    assert replay_trace(load_trace(shuffled)) == replay_trace(load_trace(FIXTURES / "uc1b_user_speaking.jsonl"))


def test_load_trace_names_the_bad_line(tmp_path: Path) -> None:
    """A line that is not an event is reported with its number."""
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"kind": "conv.turn"}\n')
    with pytest.raises(ValueError, match=r"bad\.jsonl:1"):
        load_trace(bad)


def test_script_prints_json_for_chosen_policies() -> None:
    """The script runs from the command line and honours --policy and --json."""
    run = subprocess.run(
        [sys.executable, str(SCRIPT), str(FIXTURES / "uc1a_silence.jsonl"), "--policy", "immediate", "--json"],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": str(Path(__file__).parents[1] / "src")},
    )
    [result] = json.loads(run.stdout)
    assert result["policy"] == "immediate" and result["started"] == 1
