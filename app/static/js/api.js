/* Shared API client, formatters and Chart.js helpers */

const API = {
  async request(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const data = await res.json();
        detail = data.detail || data.message || detail;
      } catch (_) { /* non-JSON error */ }
      throw new Error(detail);
    }
    const type = res.headers.get("content-type") || "";
    if (type.includes("application/json")) return res.json();
    return res.text();
  },
  get(path) { return this.request(path); },
  post(path, body) { return this.request(path, { method: "POST", body: JSON.stringify(body || {}) }); },
  del(path) { return this.request(path, { method: "DELETE" }); },
};

const CLASS_COLORS = {
  "Normal": "#34d399",
  "DoS/DDoS": "#f43f5e",
  "Port Scan": "#f59e0b",
  "Brute Force": "#a78bfa",
  "Web Attack": "#38bdf8",
  "Bot": "#fb923c",
  "Infiltration": "#e879f9",
};

const SEVERITY_COLORS = {
  "Critical": "#f43f5e",
  "High": "#fb923c",
  "Medium": "#facc15",
  "Low": "#38bdf8",
  "Info": "#64748b",
};

const ORG_FALLBACK_COLORS = ["#38bdf8", "#34d399", "#a78bfa", "#fb923c", "#f472b6", "#facc15"];

function fmtNum(n, digits = 0) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return Number(n).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

function fmtCompact(n) {
  if (n === null || n === undefined) return "—";
  return Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 }).format(n);
}

function fmtPct(x, digits = 1, alreadyPercent = false) {
  if (x === null || x === undefined || Number.isNaN(Number(x))) return "—";
  const value = alreadyPercent ? Number(x) : Number(x) * 100;
  return `${value.toFixed(digits)}%`;
}

function fmtSigned(x, digits = 1) {
  if (x === null || x === undefined) return "—";
  const v = Number(x) * 100;
  const sign = v > 0 ? "+" : "";
  return `${sign}${v.toFixed(digits)} pp`;
}

function fmtDateTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function timeAgo(iso) {
  if (!iso) return "—";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return iso;
  const diff = Math.max(0, Date.now() - then) / 1000;
  if (diff < 45) return "just now";
  if (diff < 3600) return `${Math.round(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.round(diff / 3600)}h ago`;
  return `${Math.round(diff / 86400)}d ago`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function classColor(label) { return CLASS_COLORS[label] || "#94a3b8"; }
function orgColor(org) { return (org && org.color) || ORG_FALLBACK_COLORS[0]; }

function classPill(label) {
  if (!label) return '<span class="dim">—</span>';
  return `<span class="class-pill"><span class="dot" style="--c:${classColor(label)}"></span>${escapeHtml(label)}</span>`;
}

function severityBadge(severity) {
  if (!severity) return '<span class="dim">—</span>';
  return `<span class="sev sev-${String(severity).toLowerCase()}">${escapeHtml(severity)}</span>`;
}

function statusChip(status) {
  const map = {
    completed: ["chip-success", "completed"],
    running: ["chip-info", "running"],
    queued: ["chip-neutral", "queued"],
    starting: ["chip-info", "starting"],
    failed: ["chip-danger", "failed"],
    interrupted: ["chip-warn", "interrupted"],
    cancelled: ["chip-warn", "cancelled"],
    ready: ["chip-success", "ready"],
    preparing: ["chip-info", "preparing"],
    not_prepared: ["chip-neutral", "not prepared"],
    error: ["chip-danger", "error"],
  };
  const [cls, label] = map[status] || ["chip-neutral", status || "unknown"];
  return `<span class="chip ${cls}">${escapeHtml(label)}</span>`;
}

function orgInitials(name) {
  return String(name || "?")
    .split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]).join("").toUpperCase();
}

function spinnerHtml(label = "Loading") {
  return `<span class="loading"></span> <span class="muted small">${escapeHtml(label)}…</span>`;
}

function emptyState(title, text = "", icon = "i-database") {
  return `<div class="empty-state">
    <svg><use href="#${icon}"/></svg>
    <strong>${escapeHtml(title)}</strong>
    <span>${escapeHtml(text)}</span>
  </div>`;
}

/**
 * Show an empty state inside a chart container without destroying the canvas,
 * so the chart can render normally as soon as data arrives on a later poll.
 */
function chartEmpty(canvasId, title, text = "", icon = "i-chart") {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const box = canvas.parentElement;
  if (!box) return;
  box.classList.add("has-chart-empty");
  let overlay = box.querySelector(":scope > .chart-empty-overlay");
  if (!overlay) {
    overlay = document.createElement("div");
    overlay.className = "chart-empty-overlay";
    box.appendChild(overlay);
  }
  overlay.innerHTML = emptyState(title, text, icon);
  overlay.style.display = "flex";
  canvas.style.display = "none";
}

function chartReady(canvasId) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return null;
  const overlay = canvas.parentElement?.querySelector(":scope > .chart-empty-overlay");
  if (overlay) overlay.style.display = "none";
  canvas.style.display = "";
  return canvas;
}

const charts = {};

function renderChart(canvasId, config) {
  const el = document.getElementById(canvasId);
  if (!el || typeof Chart === "undefined") return null;
  if (charts[canvasId]) { charts[canvasId].destroy(); }
  const chart = new Chart(el.getContext("2d"), config);
  charts[canvasId] = chart;
  return chart;
}

function destroyChart(canvasId) {
  if (charts[canvasId]) { charts[canvasId].destroy(); delete charts[canvasId]; }
}

if (typeof Chart !== "undefined") {
  Chart.defaults.color = "#8296b4";
  Chart.defaults.borderColor = "rgba(148,163,184,0.09)";
  Chart.defaults.font.family = '"Inter","Segoe UI",system-ui,sans-serif';
  Chart.defaults.font.size = 10.5;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.boxWidth = 7;
  Chart.defaults.plugins.legend.labels.boxHeight = 7;
  Chart.defaults.plugins.legend.labels.padding = 14;
  Chart.defaults.plugins.tooltip.backgroundColor = "rgba(6,12,23,0.96)";
  Chart.defaults.plugins.tooltip.borderColor = "rgba(148,163,184,0.22)";
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.titleColor = "#e8eefb";
  Chart.defaults.plugins.tooltip.bodyColor = "#b9c6da";
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.cornerRadius = 8;
  Chart.defaults.plugins.tooltip.displayColors = true;
  Chart.defaults.plugins.tooltip.boxPadding = 4;
  Chart.defaults.elements.line.tension = 0.35;
  Chart.defaults.elements.line.borderWidth = 2;
  Chart.defaults.elements.point.radius = 2.4;
  Chart.defaults.elements.point.hoverRadius = 4;
  Chart.defaults.elements.bar.borderRadius = 4;
  Chart.defaults.animation.duration = 600;
}

const GRID = { color: "rgba(148,163,184,0.07)", drawTicks: false };
const AXIS = {
  grid: GRID,
  border: { display: false },
  ticks: { color: "#7387a4", padding: 6, maxTicksLimit: 7 },
};

function lineOptions(extra = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: { legend: { display: false }, ...(extra.plugins || {}) },
    scales: {
      x: { ...AXIS, grid: { display: false }, ...(extra.x || {}) },
      y: {
        ...AXIS,
        beginAtZero: false,
        ticks: { color: "#7387a4", padding: 6, callback: (v) => (v <= 1 ? `${Math.round(v * 100)}%` : v) },
        ...(extra.y || {}),
      },
    },
    ...extra,
  };
}

function barOptions(horizontal = false, extra = {}) {
  const valueAxis = {
    ...AXIS,
    beginAtZero: true,
    ticks: { color: "#7387a4", padding: 6, callback: (v) => (v <= 1 && v > 0 ? `${Math.round(v * 100)}%` : v) },
  };
  return {
    responsive: true,
    maintainAspectRatio: false,
    indexAxis: horizontal ? "y" : "x",
    plugins: { legend: { position: "bottom" }, ...(extra.plugins || {}) },
    scales: horizontal
      ? { x: valueAxis, y: { ...AXIS, grid: { display: false } } }
      : { x: { ...AXIS, grid: { display: false } }, y: valueAxis },
    ...extra,
  };
}

function doughnutOptions(extra = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    cutout: "66%",
    plugins: {
      legend: { position: "bottom", labels: { padding: 12, font: { size: 10 } } },
      ...(extra.plugins || {}),
    },
    ...extra,
  };
}

function toast(message, type = "info", title = "FEDSHIELD") {
  const container = document.getElementById("toastContainer");
  if (!container) return;
  const el = document.createElement("div");
  el.className = `toast ${type === "error" ? "is-error" : type === "success" ? "is-success" : ""}`;
  el.setAttribute("role", "alert");
  el.setAttribute("aria-live", "assertive");
  el.setAttribute("aria-atomic", "true");
  const icon = type === "error" ? "⚠" : type === "success" ? "✓" : "•";
  el.innerHTML = `
    <div class="toast-header">
      <strong class="me-auto">${escapeHtml(title)}</strong>
      <span class="mono" style="font-size:9px">${icon}</span>
      <button type="button" class="btn-close ms-2" data-bs-dismiss="toast" aria-label="Close"></button>
    </div>
    <div class="toast-body">${escapeHtml(message)}</div>`;
  container.appendChild(el);
  const instance = new bootstrap.Toast(el, { delay: type === "error" ? 6500 : 3800 });
  el.addEventListener("hidden.bs.toast", () => el.remove());
  instance.show();
}

function debounce(fn, wait = 220) {
  let timer;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), wait); };
}

function setHtml(id, html) {
  const el = document.getElementById(id);
  if (el) el.innerHTML = html;
}

function on(id, event, handler) {
  const el = document.getElementById(id);
  if (el) el.addEventListener(event, handler);
}
