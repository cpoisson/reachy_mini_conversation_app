---
title: Reasoner Experiment
emoji: ⏰
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: apache-2.0
short_description: Conversation app test build with an announcer
tags:
  - reachy_mini
  - reachy_mini_python_app
---

# Reasoner Experiment

A test build of the Reachy Mini conversation app in which results of background tools, such as a timer,
are announced only when the robot can speak: the user is silent, no response is active and the robot's
own audio has finished. An announcement the user cuts off is said again.

It installs next to the conversation app without replacing it: the package is
`reachy_mini_reasoner_experiment`, and its settings live in their own directory.

- Source: [{{FORK_URL}}]({{FORK_URL}}), `{{REF}}` at commit
  [`{{SHORT_SHA}}`]({{FORK_URL}}/commit/{{SHA}}). The build renames the package; see `scripts/build_space.sh`
  in the fork.
- Testing on a robot: [TESTING_ON_ROBOT.md](TESTING_ON_ROBOT.md).

## Experiment defaults

| Setting | Default here | Upstream default |
|---|---|---|
| `ANNOUNCER_ENABLED` (formerly `ANNOUNCEMENT_DISPATCHER_ENABLED`) | on | off |
| `EVENT_TRACE_PATH` | `events.jsonl` in the app's settings directory | none |
| Settings directory | `~/.config/reachy_mini/reasoner_experiment` | `~/.config/reachy_mini/conversation_app` |

Set `ANNOUNCER_ENABLED=0` in the settings directory's `.env` to compare with the behaviour of
pollen-robotics/reachy_mini_conversation_app#619.

## Credits

- [Reachy Mini conversation app](https://github.com/pollen-robotics/reachy_mini_conversation_app) by Pollen
  Robotics, Apache 2.0.
- Background tools and the `set_timer` example: Fabien Danieau's
  [pollen-robotics/reachy_mini_conversation_app#619](https://github.com/pollen-robotics/reachy_mini_conversation_app/pull/619).
