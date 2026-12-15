# talker-reasoner

`talker-reasoner` is this fork's integration branch for a talker–reasoner split: the realtime
conversation (the talker) stays fast and responsive, while longer work runs in the background and
reports back when the robot can speak without talking over anyone. `main` mirrors Pollen's `main`;
this branch carries the prototype.

## Relation to Pollen's work

The branch starts from Pollen's `feat/background-tasks`, by Fabien Danieau:

- [pollen-robotics/reachy_mini_conversation_app#618](https://github.com/pollen-robotics/reachy_mini_conversation_app/pull/618)
  adds MCP Tool Spaces.
- [pollen-robotics/reachy_mini_conversation_app#619](https://github.com/pollen-robotics/reachy_mini_conversation_app/pull/619),
  stacked on #618, adds `long_running` tools: the call is answered at once with a task id, the
  result is announced later, and `task_status`, `task_cancel` and `set_timer` come with it.

This branch builds on those PRs rather than beside them: a delegated task is a `long_running`
tool. The prototype adds an in-process event bus for the tool-call lifecycle, an announcer that
decides when a background result may be spoken (user silent, no active response, playback
finished), and a task manager that runs each task on a task backend: the app's timer scheduler, a
fixed reply, an OpenAI-compatible endpoint, or an agent gateway speaking the task API. Without its
feature flag (`ANNOUNCER_ENABLED`), the app behaves as in #619.

The branch is rebased or merged forward when Pollen's branches move.
`scripts/check_fork_only_changes.py` checks that a branch based on `talker-reasoner` changes, in files that
come from Pollen, only lines this fork added (`git blame` against the fork base).

## Running it

Same as the app: follow [the README](README.md#installation), then

```bash
uv sync --group dev
uv run reachy-mini-conversation-app        # needs the Reachy Mini daemon running
uv run pytest tests/ -v                    # no robot needed
```
