/** Talk view sidebar: timers, delegated requests and long-running tools, in progress and done.
 * Opened from the header's Tasks button, whose badge counts the tasks in progress. The list comes
 * from tasks.list, then from each tasks.changed push; the page only ticks for countdowns. */

import { cancelTask, listTasks, subscribe, untilReady } from "../api.js";
import { h, prettifyToolName } from "../ui.js";

const STATE_LABELS = Object.freeze({ running: "Running", sent: "Sent", routed: "Routed" });

const OUTCOME_LABELS = Object.freeze({
  queued: "Queued",
  announcing: "Announcing",
  cut_off: "Cut off",
  heard: "Heard",
  dropped: "Dropped",
  cancelled: "Cancelled",
  failed: "Failed",
  done: "Done",
});

// The settings pills' colours: green, orange, red.
const OUTCOME_TONES = Object.freeze({
  heard: "is-active",
  done: "is-active",
  cut_off: "is-warn",
  dropped: "is-danger",
  failed: "is-danger",
});

const ICONS = Object.freeze({
  timer:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 2.5M10 2h4"/></svg>',
  delegate:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 2L11 13"/><path d="M22 2l-7 20-4-9-9-4z"/></svg>',
  tool:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L3 18l3 3 6.3-6.3a4 4 0 0 0 5.4-5.4l-2.6 2.6-2.4-.6-.6-2.4z"/></svg>',
});

const TICK_MS = 1000;

/** Build the panel, driven by the header `toggle` button and its `count` badge. Returns { root, dispose }. */
export function createTasksPanel({ toggle, count, signal }) {
  let tasks = [];
  let serverNow = 0;
  let offsetMs = 0; // robot clock minus this browser's, so countdowns follow the robot
  let tick = null;
  const openIds = new Set();

  const body = h("div", { class: "tasks-panel__body" });
  const root = h(
    "aside",
    { id: "tasks-panel", class: "talk-log tasks-panel", "aria-label": "Tasks" },
    h("h2", { class: "talk-log__title" }, "Tasks"),
    body
  );
  const onToggle = () => setOpen(root.hidden);
  toggle.addEventListener("click", onToggle);
  toggle.hidden = false;
  setOpen(false);
  render();

  const unsubscribe = subscribe("tasks.changed", apply);
  // Retried: the desktop app can load this page before the app has mounted /rpc.
  untilReady(listTasks, signal)
    .then(apply)
    .catch((error) => {
      if (!signal.aborted) console.warn("Failed to load the tasks", error);
    });

  function apply(snapshot) {
    if (signal.aborted || !snapshot || snapshot.now < serverNow) return;
    serverNow = snapshot.now;
    offsetMs = snapshot.now * 1000 - Date.now();
    tasks = snapshot.tasks || [];
    render();
  }

  function setOpen(open) {
    root.hidden = !open;
    toggle.classList.toggle("is-active", open);
    toggle.setAttribute("aria-expanded", String(open));
    toggle.setAttribute("aria-label", open ? "Hide tasks" : "Show tasks");
  }

  function render() {
    const inProgress = tasks.filter((task) => task.finished_at == null);
    const done = tasks.filter((task) => task.finished_at != null);
    count.textContent = String(inProgress.length);
    count.hidden = inProgress.length === 0;
    const sections = [section("In progress", inProgress), section("Done", done)].filter(Boolean);
    body.replaceChildren(...(sections.length ? sections : [h("p", { class: "tasks-panel__empty" }, "No tasks")]));
    clearInterval(tick);
    tick = inProgress.length ? setInterval(updateClocks, TICK_MS) : null;
    updateClocks();
  }

  function section(title, rows) {
    if (!rows.length) return null;
    return h(
      "section",
      { class: "tasks-panel__section" },
      h("h3", { class: "tasks-panel__heading" }, title),
      h("ol", { class: "tasks-panel__list" }, rows.map(row))
    );
  }

  function row(task) {
    const open = openIds.has(task.id);
    const running = task.finished_at == null;
    const summary = h(
      "button",
      {
        type: "button",
        class: "tasks-row__summary",
        "aria-expanded": String(open),
        onclick: () => {
          if (openIds.has(task.id)) openIds.delete(task.id);
          else openIds.add(task.id);
          render();
        },
      },
      h("span", { class: "tasks-row__icon", html: ICONS[task.kind] || ICONS.tool }),
      h(
        "span",
        { class: "tasks-row__text" },
        h("span", { class: "tasks-row__label" }, labelOf(task)),
        running ? chip(STATE_LABELS[task.state] || task.state, "") : outcomeChip(task)
      )
    );
    return h(
      "li",
      { class: ["tasks-row", open && "is-open"] },
      h(
        "div",
        { class: "tasks-row__head" },
        summary,
        h("div", { class: "tasks-row__meta" }, running ? runningMeta(task) : clock(task.finished_at)),
        running ? cancelButton(task) : null
      ),
      !running && task.kind === "delegate" && task.result
        ? h("p", { class: "tasks-row__result" }, task.result)
        : null,
      running && task.question ? h("p", { class: "tasks-row__result" }, `Asks: ${task.question}`) : null,
      open && task.timeline.length
        ? h(
            "ol",
            { class: "tasks-row__timeline" },
            task.timeline.map(({ kind, at }) =>
              h("li", {}, h("span", {}, kind), h("span", {}, `+${(at - task.started_at).toFixed(1)} s`))
            )
          )
        : null
    );
  }

  function runningMeta(task) {
    if (task.kind === "timer" && task.due_at != null) {
      return [
        h("strong", { class: "tasks-row__clock", dataset: { countdown: task.due_at } }),
        h("span", {}, clock(task.due_at)),
      ];
    }
    // Where a delegated request went: its task backend and profile, else what the service reported.
    const where = task.task_backend ? [task.task_backend, task.profile] : [task.backend, task.target];
    const progress = task.milestone || task.progress;
    return [
      where[0] ? h("span", {}, where.filter(Boolean).join(" · ")) : null,
      task.task_class === "long" ? h("span", {}, "long") : null,
      h("strong", { class: "tasks-row__clock", dataset: { elapsed: task.started_at } }),
      progress ? h("span", { class: "tasks-row__progress" }, progress) : null,
    ];
  }

  function cancelButton(task) {
    const button = h("button", { type: "button", class: "tasks-row__cancel" }, "Cancel");
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        await cancelTask(task.task_id);
      } catch (error) {
        console.warn("Failed to cancel task", task.task_id, error);
        button.disabled = false;
      }
    });
    return button;
  }

  function clock(seconds) {
    const date = new Date(seconds * 1000 - offsetMs);
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function updateClocks() {
    const now = (Date.now() + offsetMs) / 1000;
    for (const el of body.querySelectorAll("[data-countdown]")) {
      el.textContent = minutesSeconds(Number(el.dataset.countdown) - now);
    }
    for (const el of body.querySelectorAll("[data-elapsed]")) {
      el.textContent = minutesSeconds(now - Number(el.dataset.elapsed));
    }
  }

  return {
    root,
    dispose() {
      unsubscribe();
      clearInterval(tick);
      toggle.removeEventListener("click", onToggle);
      toggle.classList.remove("is-active");
      toggle.hidden = true;
    },
  };
}

function labelOf(task) {
  if (task.label) return task.label;
  if (task.kind === "timer" && task.due_at != null) return minutesSeconds(task.due_at - task.started_at);
  return prettifyToolName(task.name);
}

function chip(text, tone) {
  return h("span", { class: ["settings-pill", "tasks-row__chip", tone] }, text);
}

function outcomeChip(task) {
  const label = OUTCOME_LABELS[task.outcome] || task.outcome || "";
  const withReason = task.reason && (task.outcome === "dropped" || task.outcome === "failed");
  return chip(withReason ? `${label} · ${task.reason}` : label, OUTCOME_TONES[task.outcome] || "");
}

function minutesSeconds(seconds) {
  const total = Math.max(0, Math.round(seconds));
  return `${String(Math.floor(total / 60)).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
}
