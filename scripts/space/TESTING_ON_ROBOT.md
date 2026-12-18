# Testing the Reasoner Experiment on a Reachy Mini

Build of `{{REF}}` at commit `{{SHA}}` from {{FORK_URL}}.

The commands assume a Reachy Mini Wireless reachable as `reachy-mini.local`, with user `pollen`. The app
keeps its settings, memory and trace in `/home/pollen/.config/reachy_mini/reasoner_experiment/`, called
the settings directory below; the app creates it on its first start. The conversation app's own settings
are not read.

## Start and stop

Start **Reasoner Experiment** (`reachy_mini_reasoner_experiment`) from the dashboard,
<http://reachy-mini.local:8000>, or:

```bash
curl -X POST http://reachy-mini.local:8000/api/apps/start-app/reachy_mini_reasoner_experiment
curl -X POST http://reachy-mini.local:8000/api/apps/stop-current-app
```

The app's web UI is at <http://reachy-mini.local:7860/>. It starts with the default personality, which has
the `set_timer`, `task_status` and `task_cancel` tools.

At start the app logs which mode it runs in:

```bash
ssh pollen@reachy-mini.local 'journalctl -u reachy-mini-daemon --since "5 min ago" | grep -E "Announcer:|Announcement dispatcher|Instance directory"'
```

## Announcer on or off

The announcer is on by default (builds before #20 log it as "Announcement dispatcher"). To compare with the
behaviour of upstream #619, turn it off, then restart the app. `ANNOUNCEMENT_DISPATCHER_ENABLED`, its former
name, still works when `ANNOUNCER_ENABLED` is not set:

```bash
# Off (baseline)
ssh pollen@reachy-mini.local 'mkdir -p ~/.config/reachy_mini/reasoner_experiment; f=~/.config/reachy_mini/reasoner_experiment/.env; touch $f; sed -i "/^ANNOUNCER_ENABLED=/d;/^ANNOUNCEMENT_DISPATCHER_ENABLED=/d" $f; echo ANNOUNCER_ENABLED=0 >> $f'
# On again
ssh pollen@reachy-mini.local 'sed -i "/^ANNOUNCER_ENABLED=/d;/^ANNOUNCEMENT_DISPATCHER_ENABLED=/d" ~/.config/reachy_mini/reasoner_experiment/.env'

curl -X POST http://reachy-mini.local:8000/api/apps/restart-current-app
```

These settings go in the same `.env`:

| Setting | Default | What it does |
|---|---|---|
| `ANNOUNCEMENT_QUIET_GAP_MS` | 600 | Silence before an announcement when nothing but announcements was said in the conversation window. |
| `ANNOUNCEMENT_CONVERSATION_GAP_MS` | 2000 | Silence before an announcement when you spoke or the robot answered you in the window. Longer: fewer announcements you cut off by going on after a pause, but each one comes later. |
| `ANNOUNCEMENT_CONVERSATION_WINDOW_S` | 10 | That window, in seconds. |
| `ANNOUNCEMENT_HEARD_MS` | 1000 | A cut-off announcement uses up one of its retries only if this much of its audio played. Cut sooner, it is sent again without counting. |
| `ANNOUNCEMENT_TURN_TIMEOUT_S` | 10 | How long a turn the server never answers holds announcements. |
| `TIMER_STALE_AFTER_S` | 600 | A timer not announced this long after it rang is dropped. |

Timers are never dropped for being cut off (builds from #14 on); other announcements are dropped at their
third counted cut-off.

With the announcer on, timers are kept in `timers.sqlite3` in the settings directory, so they outlive a
backend restart and an app restart (builds from #8 on).

## The trace

Every tool call, task, conversation-state change and announcement is appended, one JSON object per line,
to `events.jsonl` in the settings directory. The file grows across runs and `ts.mono` restarts with each
run, so move it aside between runs (app stopped) and label each copy:

```bash
ssh pollen@reachy-mini.local 'cd ~/.config/reachy_mini/reasoner_experiment && mv events.jsonl events-on-1.jsonl'
scp 'pollen@reachy-mini.local:.config/reachy_mini/reasoner_experiment/events-*.jsonl' .
```

Set `EVENT_TRACE_PATH` in the `.env` to write elsewhere.

The trace also keeps what the user and the robot said (`conv.transcript`, final transcripts only), so a
session can be read back after the robot reboots, when its journal is gone.

## UC1: a timer and when the robot speaks

Run each step with the announcer on, then off. Note what you heard and keep the trace of each run.

| Step | What you do | Announcer on | Announcer off (#619) |
|---|---|---|---|
| a | "Set a timer for 30 seconds." Then stay silent. | About 30 s later, the robot says the timer is done. | Same. |
| b | Set a 30 s timer, and start talking just before it ends; keep talking a few seconds. | The robot waits until you stop and it has answered you, then announces the timer after about 2 s of silence (you spoke in the last 10 s). It does not talk over you. | The announcement can start while you are still talking, or just after your turn, mixed with its reply to you. |
| c | Set a 30 s timer, then ask a long question at about 20 s ("Tell me the whole story of the Moon landing"), so the timer ends while the robot answers. | The robot finishes its answer, its audio ends, then after about 2 s it announces the timer. | The announcement follows the end of the answer's generation, which comes before its audio ends: the announcement plays right after the answer, with no pause. |
| d | Set a 10 s timer; when the robot starts announcing it, talk over it for a few seconds ("wait, wait, I'm not done"). | The announcement stops (a very short word may not stop it; it then counts as heard); once you are done and it has answered you, the robot says it again. Trace: `announce.interrupted` with `counted: true` if more than 1 s of it played, else `reason: "cut_before_heard"`, `counted: false`; then a new `announce.sent`. | The announcement stops and is not repeated. |
| e | Set a 60 s timer, then say "cancel the timer" before it ends. | Nothing is announced. Trace: `task.cancelled` with `reason: "user"`, no `announce.sent` for it. | Nothing is announced. |
| f | "Set a pasta timer for 2 minutes." Then: "Make it 1 minute instead." Wait 2 minutes. | One announcement, about 1 minute after the correction; nothing at 2 minutes. Trace: `task.superseded` for the first timer with `by` the second's id, `task.done` only for the second. | Usually two timers: the robot announces at 1 and at 2 minutes. |
| g | Lively conversation. Set a 30 s timer, then keep a conversation going through the ring and for about a minute after it: ask short questions and answer the robot right back, pausing no more than a second or so. Then stop talking. | The timer is never lost. Trace: announcements you cut off before about 1 s of them played are `announce.interrupted` with `reason: "cut_before_heard"`, `counted: false`; after two counted cut-offs (more than 1 s heard) the robot makes one short head move (`announce.cue`) and waits for about 4 s of silence. Once you stop, `announce.heard`. No `announce.dropped` with `reason: "retries_exhausted"` for the timer. | The timer is announced right after a reply, often over you, and lost once cut off. |
| h | Set a 30 s timer and keep talking. When the robot starts to announce it, speak at once, before you hear a word ("D'accord, et donc ?"). Then, after its reply, ask "combien de temps restait-il sur mon minuteur ?". | Cut off unheard, the announcement is taken out of the conversation: the robot's reply to your interruption does not know the timer rang. Right after that reply (about 0.6 s of silence), the robot announces the timer. If you ask about it first, the robot answers (from `task_status` or by saying it rang) and the timer is not announced again. Trace: `announce.interrupted` with `reason: "cut_before_heard"`, `conv.item_deleted` (or `conv.item_delete_failed` with the error), then `announce.sent` and `announce.heard`, or `announce.heard` with `via: "user_turn"` and `by: "task_status"` or `"transcript"`. | The timer is announced right after a reply and lost once cut off. |

To read the announcements of a run on the Mac (`played_s` is how much of the announcement played before
the cut-off):

```bash
jq -c 'select(.kind | startswith("announce.")) | [.ts.mono, .kind, .payload.reason, .payload.counted, .payload.played_s]' events-on-1.jsonl
```

## UC1: timers and restarts

| Step | What you do | Announcer on | Announcer off (#619) |
|---|---|---|---|
| r | "Set a timer for 2 minutes." Then change the language in the settings page (the conversation reconnects). Wait. | The timer is still announced, about 2 minutes after it was set (in the new language). Trace: `conv.session` `closed` with `reason: "restart"`, `cause: "language_changed"`, then `conv.session` `open`; `task.done` from `timers`, then `announce.heard`. | The timer is lost. Trace: `task.cancelled` with `reason: "restart"`. |
| s | "Set a timer for 1 minute." Stop the app, wait 1.5 minutes, start it again. | Soon after the start, the robot says the timer rang about 30 s ago. Past 10 minutes (`TIMER_STALE_AFTER_S`) it says nothing: `announce.dropped` with `reason: "stale"`. | The timer is lost. |

Ask "what timers are running?" at any point: `task_status` lists the app's timers with the time left.

In the trace, an announcement goes through `announce.queued`, `announce.sent`, then `announce.heard`, or
`announce.interrupted` and back to `sent`, or `announce.dropped`; `announce.cue` marks the head move. With the
announcer off there are no `announce.*` events, only `task.*` and `conv.*`.

## Delegate: questions answered by an agent gateway

Builds from #10 on. With the announcer on and a task-API service configured (here an agent gateway), the
default personality also gets the `delegate` tool: the robot hands a question it cannot answer itself to the
service, says a short lead-in, and says the answer when it comes, without talking over you.

On the Mac, in the agent gateway's directory, with a token of at least 16 characters:

```bash
export AGENT_GATEWAY_TOKEN=$(openssl rand -hex 16); echo $AGENT_GATEWAY_TOKEN
uv run agent-gateway --host 0.0.0.0 --port 8780
```

Without its config file the gateway has only the `stub` (echo) and `stub-fail` profiles: for a run without
inference, add `TASK_API_PROFILE=stub` or `stub-fail` to the robot's `.env`.

On the robot, point the app at it (replace `<mac-hostname>` and `<token>`), restart the app, and check:

```bash
ssh pollen@reachy-mini.local 'f=~/.config/reachy_mini/reasoner_experiment/.env; touch $f; sed -i "/^DECISION_BACKEND_/d;/^TASK_API_/d" $f; printf "TASK_API_URL=http://<mac-hostname>.local:8780\nTASK_API_TOKEN=<token>\n" >> $f'
curl -X POST http://reachy-mini.local:8000/api/apps/restart-current-app
ssh pollen@reachy-mini.local 'curl -s -H "Authorization: Bearer <token>" http://<mac-hostname>.local:8780/health'
ssh pollen@reachy-mini.local 'journalctl -u reachy-mini-daemon --since "5 min ago" | grep -E "Delegating to|delegate"'
```

The request and the last few turns of the conversation are sent to the backend. `DELEGATE_STALE_AFTER_S`
(default 300) and `DELEGATE_CONNECT_BUDGET_S` (default 5) go in the same `.env`. With the announcer off, the
tool is not offered.

| Step | What you do | Expected |
|---|---|---|
| a | "Résume-moi les nouveautés de speech-to-speech." Then stay silent. | A short lead-in ("je regarde"), then, once the backend answers (a few seconds with Inference Providers), the answer in French, in one to three sentences. The inference backend has no web access: the flow is under test, not the content. Trace, under the `delegate` call id: `tool.requested`, `tool.accepted`, `task.assigned` (the robot's choice), `task.routed` (the service's), `task.done`, then `announce.queued`, `announce.sent`, `announce.heard`. |
| b | Same question, then right after the lead-in change subject ("au fait, quelle heure est-il ?") and keep talking a little. | The robot answers the new question; the delegated answer comes after, once you are silent and that reply has played, after the quiet gap. It never starts over you. Kept talking for more than 5 minutes after the question: it is dropped (`announce.dropped` with `reason: "expired"`). |
| c | Ask, then before the answer rephrase: "non, plutôt les nouveautés de Reachy Mini." | Only the second answer is spoken. Trace: the first call ends with `task.superseded` (`by` the second call id), the second with `task.done`. If the first answer had already arrived but was not spoken: `task.withdrawn` and `announce.dropped` with `reason: "superseded"`. |
| d | Stop the backend (Ctrl-C), then ask. | The lead-in, then within about 5 s one sentence saying the robot could not reach its backend. Trace: `task.failed` with `failure: "unreachable"`. A backend stopped while it works on a request ends it with its own note, said in one sentence; a backend killed (`kill -9`) and restarted gives "lost" (`failure: "lost"`). |

Ask "qu'est-ce qui tourne en ce moment ?" while a request runs: `task_status` lists it. "Laisse tomber" cancels
it (`task_cancel`): nothing is announced, even if the answer had already arrived.

## Task backends

Builds from #18 on. `tasks.toml` in the settings directory replaces `TASK_API_URL` (format in the README,
"Task backends"). A small file to try the three backend types, with the backend above as the task API and
an OpenAI-compatible endpoint for quick questions (replace the placeholders; tokens go in the `.env`):

```toml
default = { backend = "gateway" }

[[backends]]
name = "gateway"
type = "task-api"
url = "http://<mac-hostname>.local:8780"
token_env = "TASK_API_TOKEN"
profile = "research"

[[backends]]
name = "quick"
type = "openai"
url = "https://router.huggingface.co/v1"
model = "<model id>"
token_env = "HF_TOKEN"

[[backends]]
name = "no-code"
type = "local"
reply = "I can't work on code from here."

[[rules]]
kind = "question"
backend = "quick"

[[rules]]
keywords = ["code", "bug"]
backend = "no-code"
```

Copy it to `~/.config/reachy_mini/reasoner_experiment/tasks.toml`, restart the app, and check the log line
`Task backends: gateway, quick, no-code`. Each choice is in `task_decisions.jsonl`, next to `events.jsonl`.

| Step | What you do | Expected |
|---|---|---|
| e | "Quelle est la capitale du Pérou ?" (a question the robot may delegate). | If delegated with `kind: question`, the answer comes from `quick` within a few seconds. `task_decisions.jsonl`: `reason: "kind:question"`, then an outcome line. Trace: `task.assigned` with `type: "openai"`, no `task.routed`. The model may also answer itself: the tool is for what it cannot do. |
| f | "Il y a un bug dans mon code, tu peux regarder ?" | The fixed reply of `no-code`, said in the robot's words. `task_decisions.jsonl`: `reason: "keyword:bug"` (or `kind:coding`, which has no rule here: the default). |
| g | Anything delegated with the backend on its default rule. | Tasks panel: the row shows `gateway · research`. A backend that reports milestones shows the last one under the row; `task_status` lists the last three. Nothing is spoken for them. |
| h | A backend task that asks a question (`input_required`). | The robot asks it at the next quiet moment; your answer goes back through `answer_task`, the backend's `POST /tasks/{id}/input` gets it, and the panel's "Asks:" line goes away. Answered first in the agent's own terminal: the queued question is not asked (`announce.dropped` with `reason: "invalid"` after `task.input_resolved`), or, if you answer anyway, the robot says it was already answered. |
| i | Stop the backend while a long task runs; start it again a few minutes later. | No failure spoken: the robot retries every minute, the stream resumes and the task ends normally. |
