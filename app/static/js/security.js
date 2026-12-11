/* Security center */

(function () {
  const SEVERITY_ORDER = ["Critical", "High", "Medium", "Low", "Info"];

  function renderKpis(data) {
    const counts = data.counts || {};
    const summary = data.summary || {};
    setHtml("secOpen", fmtNum(counts.open));
    setHtml("secTotalAlerts", `${fmtNum(counts.total)} alerts in history`);
    setHtml("secCritical", fmtNum(counts.critical));
    setHtml("secAnalyzed", fmtNum(summary.total));
    setHtml("secBatches", summary.batches ? `${summary.batches} analysis batch${summary.batches === 1 ? "" : "es"}` : "no batches");
    setHtml("secAttacks", fmtNum(summary.attacks));
    setHtml("secRate", summary.total ? `${fmtPct(summary.detection_rate)} detection rate` : "—");
  }

  function renderTimeline(timeline) {
    const rows = (timeline || []).slice(-24);
    if (!rows.length) {
      destroyChart("securityTimeline");
      chartEmpty("securityTimeline", "No activity yet", "Run a detection batch to populate the timeline.", "i-clock");
      return;
    }
    chartReady("securityTimeline");
    renderChart("securityTimeline", {
      type: "bar",
      data: {
        labels: rows.map((r) => `${String(r.hour).slice(11, 13)}:00`),
        datasets: [
          {
            type: "bar",
            label: "Analyzed",
            data: rows.map((r) => r.total),
            backgroundColor: "rgba(56,189,248,.35)",
            borderRadius: 3,
            order: 2,
          },
          {
            type: "line",
            label: "Attacks",
            data: rows.map((r) => r.attacks),
            borderColor: "#f43f5e",
            backgroundColor: "rgba(244,63,94,.12)",
            fill: true,
            order: 1,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { position: "bottom" } },
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: "#7387a4", maxTicksLimit: 10 } },
          y: { beginAtZero: true, grid: { color: "rgba(148,163,184,.07)" }, border: { display: false }, ticks: { color: "#7387a4", precision: 0 } },
        },
      },
    });
  }

  function renderSeverity(bySeverity) {
    const rows = (bySeverity || []).filter((r) => r.count > 0)
      .sort((a, b) => SEVERITY_ORDER.indexOf(a.label) - SEVERITY_ORDER.indexOf(b.label));
    if (!rows.length) {
      destroyChart("securitySeverity");
      chartEmpty("securitySeverity", "No risk data", "Detections populate severity levels.", "i-alert");
      return;
    }
    chartReady("securitySeverity");
    renderChart("securitySeverity", {
      type: "doughnut",
      data: {
        labels: rows.map((r) => r.label),
        datasets: [{
          data: rows.map((r) => r.count),
          backgroundColor: rows.map((r) => SEVERITY_COLORS[r.label] || "#64748b"),
          borderColor: "rgba(5,9,18,.9)",
          borderWidth: 2,
        }],
      },
      options: doughnutOptions(),
    });
  }

  function renderClasses(byClass) {
    const rows = (byClass || []).filter((r) => r.count > 0);
    if (!rows.length) {
      destroyChart("securityClasses");
      chartEmpty("securityClasses", "No predictions yet", "Run detection to classify flows.", "i-shield");
      return;
    }
    chartReady("securityClasses");
    renderChart("securityClasses", {
      type: "bar",
      data: {
        labels: rows.map((r) => r.label),
        datasets: [{
          data: rows.map((r) => r.count),
          backgroundColor: rows.map((r) => classColor(r.label)),
          borderRadius: 4,
        }],
      },
      options: barOptions(true, {
        plugins: { legend: { display: false } },
        scales: {
          x: { beginAtZero: true, grid: { color: "rgba(148,163,184,.06)" }, border: { display: false }, ticks: { color: "#7387a4" } },
          y: { grid: { display: false }, border: { display: false }, ticks: { color: "#c3d2e6", font: { size: 10 } } },
        },
      }),
    });
  }

  function renderSources(sources) {
    const tbody = document.getElementById("sourceRows");
    if (!sources || !sources.length) {
      tbody.innerHTML = `<tr><td colspan="4" class="muted">No malicious sources yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = sources.map((s) => `
      <tr>
        <td class="mono" style="color:#e2eaf6">${escapeHtml(s.src_ip)}</td>
        <td class="num">${fmtNum(s.hits)}</td>
        <td class="num">${fmtNum(s.orgs)}</td>
        <td>${severityBadge(s.severity)}</td>
      </tr>`).join("");
  }

  function renderOrgRisk(rows) {
    const box = document.getElementById("orgRisk");
    if (!rows || !rows.length) {
      box.innerHTML = `<div class="muted small">No organization data.</div>`;
      return;
    }
    const max = Math.max(...rows.map((r) => r.attacks || 0), 1);
    box.innerHTML = rows.map((r) => `
      <div class="mb-2">
        <div class="d-flex justify-content-between tiny mb-1">
          <span><span class="org-row-dot" style="background:${r.color || "#38bdf8"}"></span>${escapeHtml(r.name)}</span>
          <span class="mono">${fmtNum(r.attacks)} attacks / ${fmtNum(r.total)} flows</span>
        </div>
        <div class="progress progress-thin"><div class="progress-bar" style="width:${Math.round(((r.attacks || 0) / max) * 100)}%"></div></div>
      </div>`).join("");
  }

  function alertCard(a) {
    const isOpen = a.status === "open";
    return `
      <div class="alert-row">
        <div class="alert-ico ${String(a.severity).toLowerCase()}">
          <svg><use href="${a.severity === "Critical" ? "#i-alert" : "#i-shield"}"/></svg>
        </div>
        <div class="alert-body">
          <div class="d-flex align-items-center gap-2 flex-wrap">
            <div class="alert-title" style="flex:1">${escapeHtml(a.title)}</div>
            ${severityBadge(a.severity)}
            <span class="chip ${isOpen ? "chip-warn" : "chip-success"}">${escapeHtml(a.status)}</span>
          </div>
          <div class="alert-text">${escapeHtml(a.message)}</div>
          <div class="alert-foot">
            <span class="org-row-dot" style="background:${a.org_color || "#38bdf8"};width:6px;height:6px;border-radius:50%"></span>
            <span>${escapeHtml(a.org_name)}</span><span>·</span>
            <span>${fmtDateTime(a.created_at)}</span><span>·</span>
            <span class="mono">${escapeHtml(a.category)}</span>
            ${isOpen ? `<button class="btn btn-ghost btn-xs" style="margin-left:auto" data-ack="${a.id}">Acknowledge</button>` : ""}
          </div>
        </div>
      </div>`;
  }

  async function loadAlerts() {
    const status = document.getElementById("alertStatus").value;
    try {
      const params = new URLSearchParams({ limit: "100" });
      if (status) params.set("status", status);
      const data = await API.get(`/api/alerts?${params.toString()}`);
      const alerts = data.alerts || [];
      setHtml("alertList", alerts.length
        ? alerts.map(alertCard).join("")
        : emptyState(status === "open" ? "No open alerts" : "No alerts found", "Detection batches generate incidents automatically.", "i-check"));
    } catch (err) {
      toast(err.message, "error", "Alerts");
    }
  }

  async function load() {
    try {
      const data = await API.get("/api/security");
      renderKpis(data);
      renderTimeline(data.timeline);
      renderSeverity(data.by_severity);
      renderClasses(data.by_class);
      renderSources(data.top_sources);
      renderOrgRisk(data.by_org);
      await loadAlerts();
    } catch (err) {
      toast(err.message, "error", "Security center");
    }
  }

  document.addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-ack]");
    if (!btn) return;
    const id = btn.dataset.ack;
    btn.disabled = true;
    try {
      await API.post(`/api/alerts/${id}/acknowledge`, {});
      toast("Alert acknowledged.", "success", "SOC");
      await load();
    } catch (err) {
      toast(err.message, "error", "Alert");
      btn.disabled = false;
    }
  });

  on("alertStatus", "change", loadAlerts);
  on("refreshSecurityBtn", "click", load);
  load();
  setInterval(load, 30000);
})();
