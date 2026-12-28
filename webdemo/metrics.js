"use strict";

// Values and scene-equal aggregation come ONLY from the public metrics API.
const DIMENSIONS = ["round", "domain", "scene", "difficulty", "seed", "track"];
const OPTION_KEYS = { round: "rounds", domain: "domains", scene: "scenes", difficulty: "difficulties", seed: "seeds", track: "tracks" };
const ui = { status: document.getElementById("load-status"), tab: "overview", data: null,
  selection: { round: null, domain: "all", scene: "all", difficulty: "all", seed: "all", track: "common" },
  group: "primary", sort: {}, request: 0, tables: {} };

function formatValue(value, unit) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (unit === "count") return value.toLocaleString(undefined, { maximumFractionDigits: 2 });
  const digits = unit === "m" || !unit || unit === "unitless" ? 3 : 2;
  const number = value.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return number + (unit === "%" ? "%" : unit && unit !== "unitless" ? ` ${unit}` : "");
}
function csvCell(value) {
  if (value === null || value === undefined) return "";
  const text = String(value);
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}
function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function definitions() {
  // Backend selects the scientific track; shared acquisition definitions may
  // legitimately use a different track tag and must not disappear here.
  return ui.data.metric_defs.filter((d) => ui.group === "all" || (ui.group === "primary" ? d.primary : d.group === ui.group));
}
function updateOptions() {
  for (const name of DIMENSIONS) {
    const select = document.getElementById(`filter-${name}`);
    select.replaceChildren(...ui.data.options[OPTION_KEYS[name]].map((o) => new Option(o.label, o.value)));
    select.value = ui.data.selection[name]; select.disabled = false;
  }
  const group = document.getElementById("filter-group");
  const groups = [...new Set(ui.data.metric_defs.map((d) => d.group))];
  group.replaceChildren(new Option("Primary metrics", "primary"), new Option("All metrics", "all"),
    ...groups.map((g) => new Option(g, g)));
  group.value = ui.group; group.disabled = false;
}
function metricCell(metric, definition, aggregate) {
  const td = element("td");
  const value = metric?.value;
  const status = metric?.status || "unavailable";
  td.append(element("span", value === null || value === undefined
    ? (status === "not_applicable" ? "N/A" : "—") : formatValue(value, definition.unit),
  value === null || value === undefined ? "na" : ""));
  if (aggregate && metric) {
    const applicable = metric.expected - metric.not_applicable;
    td.append(element("small", `n ${metric.n}/${applicable} · Scene ${metric.scene_n}/${metric.scene_expected}`, "count"));
    if (metric.not_applicable) td.append(element("small", `N/A ${metric.not_applicable}/${metric.expected}`, "count"));
    if (status !== "complete") td.append(element("small", status === "partial" ? "Partial" : status, "count"));
  } else if (status !== "complete" && status !== "completed") {
    td.append(element("small", status, "count"));
  }
  td.title = [definition.description, metric?.reason].filter(Boolean).join("\n");
  return td;
}
function makeTable(name, rows, aggregate, includeScene) {
  const defs = definitions();
  const base = aggregate ? ["method", ...(includeScene ? ["scene", "domain"] : []), "completion"]
    : ["method", "scene", "domain", "difficulty", "seed", "status", "reason", "action_evidence", "view"];
  const labels = { method: "Method", scene: "Scene", domain: "Domain", difficulty: "Difficulty", seed: "Seed", completion: "Completed / expected", status: "Status", reason: "Reason / scope", action_evidence: "Actions", view: "Recording / model" };
  const columns = [...base.map((id) => ({ id, label: labels[id] })), ...defs.map((d) => ({ ...d, metric: true }))];
  function raw(row, column) {
    if (column.metric) return row.metrics?.[column.id]?.value ?? null;
    if (column.id === "completion") return row.completed_runs;
    if (column.id === "view") return row.view_url;
    if (column.id === "action_evidence") return row.actions?.status ?? null;
    return row[column.id];
  }
  const sorting = ui.sort[name];
  if (sorting) {
    const col = columns.find((c) => c.id === sorting.id);
    if (col) rows = [...rows].sort((a, b) => {
      const x = raw(a, col), y = raw(b, col);
      if (x === null || x === undefined) return y === null || y === undefined ? 0 : 1;
      if (y === null || y === undefined) return -1;
      return (typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y))) * sorting.direction;
    });
  }
  ui.tables[name] = { rows, columns, raw };
  const host = document.getElementById(`${name}-table`);
  if (!rows.length) { host.replaceChildren(element("div", "No runs match these filters.", "empty")); return; }
  const table = element("table"), head = element("thead"), tr = element("tr");
  for (const column of columns) {
    const th = element("th"), button = element("button", column.label + (sorting?.id === column.id ? sorting.direction === 1 ? " ↑" : " ↓" : ""));
    th.title = [column.description, column.direction === "higher" ? "Higher is better." : column.direction === "lower" ? "Lower is better." : ""].filter(Boolean).join(" ");
    button.type = "button";
    button.addEventListener("click", () => { ui.sort[name] = { id: column.id, direction: sorting?.id === column.id ? -sorting.direction : 1 }; render(); });
    th.append(button); tr.append(th);
  }
  head.append(tr); table.append(head); const body = element("tbody");
  for (const row of rows) {
    const tr = element("tr");
    for (const column of columns) {
      if (column.metric) { tr.append(metricCell(row.metrics?.[column.id], column, aggregate)); continue; }
      const td = element("td");
      if (column.id === "completion") {
        td.append(element("span", `${row.completed_runs}/${row.expected_runs}`));
        td.append(element("small", `Failed ${row.failed_runs} · Unsupported ${row.unsupported_runs} · Pending ${row.pending_runs}`, "count"));
      } else if (column.id === "view" && row.view_url) {
        const a = element("a", (row.view_label || "Open viewer") + " ↗"); a.href = row.view_url; td.append(a);
      } else if (column.id === "status") {
        td.append(element("span", row.status, `status status-${row.status}`));
      } else if (column.id === "action_evidence") {
        const detail = element("details"), actions = row.actions || {};
        detail.append(element("summary", actions.status || "unavailable"));
        const entries = [
          ["executed_total", "Started actions"], ["completed", "Completed within budget"],
          ["rejected", "Rejected"], ["trajectory_started", "Trajectory started"],
          ["hover_started", "Hover started"], ["capture_started", "Capture started"],
          ["move_to_started", "Move-to started"], ["bootstrap_started", "Bootstrap started"],
          ["keep_decisions", "Keep decisions (not new actions)"], ["expired", "Expired"],
          ["completed_after_cutoff", "Completed after cutoff"], ["censored_started", "Started, then censored"],
          ["refused_endpoint_completions", "Rejected endpoint receipts without start"],
          ["rejected_timed_within_budget", "Timed rejections within budget"],
          ["rejected_timestamp_unknown", "Rejection timestamp unknown"],
          ["unknown_kind_started", "Unknown action type started"], ["execution_evidence_status", "Execution evidence status"],
          ["budget_s", "Budget (s)"], ["actual_elapsed_s", "Actual elapsed (s)"],
        ];
        for (const [key, label] of entries) detail.append(element("div", `${label}: ${actions[key] === null || actions[key] === undefined ? "Unknown" : actions[key]}`));
        if (actions.reason) detail.append(element("div", actions.reason));
        td.className = "action-detail"; td.append(detail);
      } else {
        const value = raw(row, column); td.textContent = value === null || value === undefined || value === "" ? "—" : String(value);
        if (["method", "scene", "reason", "domain"].includes(column.id)) td.className = "text";
        if (column.id === "reason") td.title = row.reason || "";
      }
      tr.append(td);
    }
    body.append(tr);
  }
  table.append(body); host.replaceChildren(table);
}
function render() {
  if (!ui.data) return;
  const s = ui.data.summary;
  ui.status.classList.remove("error");
  ui.status.textContent = `${s.total_runs} runs · Completed ${s.completed} · Failed ${s.failed} · Unsupported ${s.unsupported} · Pending ${s.pending} · ${s.scene_count} scenes / ${s.method_count} methods`;
  const notes = ["Means include only qualified runs. Raw partial values from failed runs remain in Runs and are excluded from means.",
    "Scene-equal macro means; no combined score or winner.", ...(ui.data.notices || [])];
  if (ui.data.overview.mixed_domains) notes.unshift("Mixed mesh and GS domains: descriptive means only. Use the Domain filter to view them separately.");
  document.getElementById("scope-note").textContent = notes.join(" ");
  makeTable("overview", ui.data.overview.methods, true, false);
  makeTable("scenes", ui.data.scenes.flatMap((s) => s.methods.map((m) => ({ ...m, scene: s.scene, domain: s.domain }))), true, true);
  makeTable("runs", ui.data.rows, false, true);
  const defs = document.getElementById("metric-definitions");
  defs.replaceChildren(...definitions().map((d) => element("p", `${d.label} (${d.unit || "unitless"}) · ${d.track}: ${d.description}`)));
  for (const button of document.querySelectorAll("[data-export]")) button.disabled = false;
}
async function load() {
  const request = ++ui.request; ui.status.textContent = "Loading metrics…";
  const query = new URLSearchParams(Object.entries(ui.selection).filter(([, value]) => value !== null && value !== undefined));
  try {
    const response = await fetch(`/api/metrics?${query}`, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (request !== ui.request) return;
    if (data.schema !== "activebench_campaign_metrics_v1") throw new Error("Unsupported metrics schema");
    ui.data = data; ui.selection = { ...data.selection }; updateOptions(); render();
    const url = new URL(location.href); url.search = new URLSearchParams({ ...ui.selection, group: ui.group }); history.replaceState(null, "", url);
  } catch (error) {
    if (request !== ui.request) return;
    ui.status.textContent = `Metrics could not be loaded: ${error.message}`; ui.status.classList.add("error");
  }
}
for (const button of document.querySelectorAll("[data-tab]")) {
  button.addEventListener("click", () => {
    ui.tab = button.dataset.tab;
    for (const tab of document.querySelectorAll("[data-tab]")) tab.setAttribute("aria-selected", String(tab === button));
    for (const name of ["overview", "scenes", "runs"]) document.getElementById(`view-${name}`).hidden = name !== ui.tab;
  });
}
for (const name of DIMENSIONS) {
  const select = document.getElementById(`filter-${name}`);
  select.add(new Option("Loading…", "")); select.disabled = true;
  select.addEventListener("change", () => { ui.selection[name] = select.value; load(); });
}
document.getElementById("filter-group").addEventListener("change", (event) => { ui.group = event.target.value; render(); });
document.getElementById("reset-filters").addEventListener("click", () => {
  const round = ui.data?.options.rounds.find((option) => option.value !== "all")?.value ?? null;
  ui.selection = { round, domain: "all", scene: "all", difficulty: "all", seed: "all", track: "common" };
  ui.group = "primary"; ui.sort = {}; load();
});
for (const button of document.querySelectorAll("[data-export]")) {
  button.disabled = true;
  button.addEventListener("click", () => {
    const table = ui.tables[button.dataset.export]; if (!table) return;
    const extra = ["round", "domain", "scene", "difficulty", "seed", "track"].map((k) => `filter_${k}=${ui.selection[k]}`).join("; ");
    const columns = table.columns.flatMap((c) => c.metric ? [
      { label: `${c.label} [${c.unit || "unitless"}]`, get: (r) => r.metrics?.[c.id]?.value ?? null },
      ...["status", "reason", "n", "expected", "not_applicable", "scene_n", "scene_expected"].map((k) => ({ label: `${c.id}_${k}`, get: (r) => r.metrics?.[c.id]?.[k] ?? null })),
    ] : [{ label: c.label, get: (r) => c.id === "completion" ? `${r.completed_runs}/${r.expected_runs}` : table.raw(r, c) }]);
    if (button.dataset.export !== "runs") for (const key of ["expected_runs", "completed_runs", "failed_runs", "unsupported_runs", "pending_runs"]) columns.push({ label: key, get: (r) => r[key] });
    else for (const key of ["status", "executed_total", "started", "completed", "completed_after_cutoff", "rejected", "rejected_timed_within_budget", "rejected_timestamp_unknown", "expired", "trajectory_started", "hover_started", "capture_started", "move_to_started", "bootstrap_started", "keep_decisions", "refused_endpoint_completions", "censored_started", "execution_evidence_status"]) columns.push({ label: `actions_${key}`, get: (r) => r.actions?.[key] ?? null });
    const lines = [[extra], columns.map((c) => c.label), ...table.rows.map((r) => columns.map((c) => c.get(r)))];
    const blob = new Blob(["\uFEFF" + lines.map((r) => r.map(csvCell).join(",")).join("\r\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob), a = element("a"); a.href = url; a.download = `activebench-${button.dataset.export}-${ui.selection.track}.csv`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
}
const initial = new URLSearchParams(location.search);
for (const name of DIMENSIONS) if (initial.has(name)) ui.selection[name] = initial.get(name);
if (initial.has("group")) ui.group = initial.get("group");
load();
