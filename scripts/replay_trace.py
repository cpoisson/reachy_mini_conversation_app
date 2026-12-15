#!/usr/bin/env python3
"""Replay a recorded event trace (``EVENT_TRACE_PATH``) against announcement policies and report each one."""

import json
import argparse
from pathlib import Path
from dataclasses import asdict

from reachy_mini_conversation_app.replay import (
    POLICY_NAMES,
    DEFAULT_TICK_S,
    DEFAULT_DRAIN_S,
    POLICIES_BY_NAME,
    DEFAULT_ANNOUNCE_S,
    DEFAULT_QUIET_GAP_S,
    PolicyName,
    load_trace,
    format_table,
    replay_trace,
)


def main() -> None:
    """Parse arguments, replay the trace and print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="JSONL trace written by the app")
    parser.add_argument(
        "--policy",
        action="append",
        choices=POLICIES_BY_NAME,
        help="policy to run; repeat for several (default: all)",
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    parser.add_argument(
        "--quiet-gap", type=float, default=DEFAULT_QUIET_GAP_S, help="seconds of silence before a send"
    )
    parser.add_argument(
        "--announce-s", type=float, default=DEFAULT_ANNOUNCE_S, help="seconds a simulated announcement lasts"
    )
    parser.add_argument("--tick", type=float, default=DEFAULT_TICK_S, help="simulated clock step, in seconds")
    parser.add_argument("--drain", type=float, default=DEFAULT_DRAIN_S, help="seconds simulated after the last event")
    args = parser.parse_args()

    policies: tuple[PolicyName, ...] = (
        tuple(POLICIES_BY_NAME[name] for name in args.policy) if args.policy else POLICY_NAMES
    )
    results = replay_trace(
        load_trace(args.trace),
        policies,
        quiet_gap_s=args.quiet_gap,
        announce_s=args.announce_s,
        tick_s=args.tick,
        drain_s=args.drain,
    )
    print(json.dumps([asdict(result) for result in results], indent=2) if args.json else format_table(results))


if __name__ == "__main__":
    main()
