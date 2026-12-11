/* Threat detection */

(function () {
  let organizations = [];
  let currentBatch = null;
  let filtersReady = false;

  function fillOrgSelects() {
    const options = organizations.map((o) => `<option value="${o.id}">${escapeHtml(o.name)}</option>`).join("");
    const runSelect = document.getElementById("detectionOrg");
    const filterSelect = document.getElementById("filterOrg");
    if (runSelect) runSelect.innerHTML = `<option value="">All organizations</option>${options}`;
    if (filterSelect) filterSelect.innerHTML = `<option value="">All silos</option>${options}`;
    filtersReady = true;
  }

  async function loadOrganizations() {
    try {
      const data = await API.get("/api/organizations");
      organizations = data.organizations || [];
      fillOrgSelects();
    } catch (_) { /* handled globally */ }
  }

  async function loadModel() {
    try {
      const overview = await API.get("/api/overview");
      const audit = overview.latest_global;
      const run = overview.federated_run;
      setHtml("heroModelAcc", audit ? fmtPct(audit.accuracy) : "—");
      setHtml("heroModelRound", run ? `R${run.rounds_completed}` : "—");
      const exists = overview.demo && overview.demo.has_global_model;
      setHtml("heroModelStatus", exists ? "ready" : "missing");
      setHtml("detAlerts", fmtNum((overview.alert_counts || {}).open || 0));
      setHtml("modelBadge", exists
        ? `<span class="chip chip-success">global_model.pt loaded</span>`
        : `<span class="chip chip-warn">train a federated model first</span>`);
      if (audit) {
        setHtml("detConfidence", `mean attack confidence ${fmtPct(overview.detection_summary.avg_attack_confidence)}`);
      }
    } catch (_) { /* ignore */ }
  }

  function renderClassChart(summary) {
    const rows = (summary.by_class || []).filter((r) => r.count > 0);
    if (!rows.length) {
      destroyChart("detClassChart");
      chartEmpty("detClassChart", "No predictions yet", "Run an analysis batch to classify flows.", "i-shield");
      return;
    }
    chartReady("detClassChart");
    renderChart("detClassChart", {
      type: "bar",
      data: {
        labels: rows.map((r) => r.label),
        datasets: [{
          data: rows.map((r) => r.count),
          backgroundColor: rows.map((r) => classColor(r.label)),
          borderRadius: 5,
        }],
      },
      options: barOptions(true, {
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { color: "rgba(148,163,184,.06)" }, border: { display: false }, ticks: { color: "#7387a4" } },
          y: { grid: { display: false }, border: { display: false }, ticks: { color: "#c3d2e6", font: { size: 10 } } },
        },
      }),
    });
  }

  function renderSeverityChart(summary) {
    const rows = (summary.by_severity || []).filter((r) => r.count > 0)
      .sort((a, b) => ["Critical", "High", "Medium", "Low", "Info"].indexOf(a.label) - ["Critical", "High", "Medium", "Low", "Info"].indexOf(b.label));
    if (!rows.length) {
      destroyChart("detSeverityChart");
      chartEmpty("detSeverityChart", "No severity data", "Alerts appear after detection.", "i-alert");
      return;
    }
    chartReady("detSeverityChart");
    renderChart("detSeverityChart", {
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

  function renderOrgChart(summary) {
    const rows = (summary.by_org || []).filter((r) => r.total > 0);
    if (!rows.length) {
      destroyChart("detOrgChart");
      chartEmpty("detOrgChart", "No silo data", "Run detection across the organizations.", "i-building");
      return;
    }
    chartReady("detOrgChart");
    renderChart("detOrgChart", {
      type: "bar",
      data: {
        labels: rows.map((r) => r.name),
        datasets: [
          { label: "Analyzed", data: rows.map((r) => r.total), backgroundColor: "rgba(56,189,248,.55)", borderRadius: 4 },
          { label: "Attacks", data: rows.map((r) => r.attacks || 0), backgroundColor: "rgba(244,63,94,.75)", borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom" } },
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: "#8296b4", font: { size: 9.5 } } },
          y: { grid: { color: "rgba(148,163,184,.07)" }, border: { display: false }, beginAtZero: true, ticks: { color: "#7387a4" } },
        },
      },
    });
  }

  async function loadSummary() {
    try {
      const summary = await API.get("/api/detection/summary");
      setHtml("detTotal", fmtNum(summary.total));
      setHtml("detBatches", summary.batches ? `${summary.batches} batch${summary.batches === 1 ? "" : "es"} analyzed` : "no batches yet");
      setHtml("detAttacks", fmtNum(summary.attacks));
      setHtml("detRate", summary.total ? `${fmtPct(summary.detection_rate)} of analyzed flows` : "—");
      setHtml("detNormal", fmtNum(summary.normal));
      setHtml("detAlerts", fmtNum(summary.by_severity.find((s) => s.label === "Critical")
        ? (summary.by_severity.find((s) => s.label === "Critical").count || 0) : 0));
      renderClassChart(summary);
      renderSeverityChart(summary);
      renderOrgChart(summary);
      if (!currentBatch && summary.latest_batch) {
        currentBatch = summary.latest_batch.batch_id;
      }
      return summary;
    } catch (err) {
      toast(err.message, "error", "Detection summary");
      return null;
    }
  }

  function renderRows(rows) {
    const tbody = document.getElementById("detectionRows");
    if (!tbody) return;
    if (!rows || !rows.length) {
      tbody.innerHTML = `<tr><td colspan="10"><div class="empty-state" style="padding:26px">
        <strong>No matching detections</strong><span>Run an analysis batch or relax the filters.</span>
      </div></td></tr>`;
      return;
    }
    tbody.innerHTML = rows.map((d) => `
      <tr>
        <td class="mono tiny" style="white-space:nowrap">${fmtDateTime(d.detected_at)}</td>
        <td><span class="org-row-dot" style="background:${d.org_color || "#38bdf8"}"></span>${escapeHtml(d.org_name)}</td>
        <td class="mono tiny dim">${escapeHtml(d.flow_id)}</td>
        <td class="mono tiny" style="white-space:nowrap">${escapeHtml(d.src_ip)} <span class="dim">→</span> ${escapeHtml(d.dst_ip)}</td>
        <td><span class="chip chip-neutral">${escapeHtml(d.protocol)}</span></td>
        <td>${classPill(d.predicted_class)}</td>
        <td class="tiny muted">${escapeHtml(d.actual_label || "—")}</td>
        <td><div class="conf-bar"><div class="bar"><span style="width:${Math.round((d.confidence || 0) * 100)}%"></span></div><span class="val">${fmtPct(d.confidence, 0)}</span></div></td>
        <td>${severityBadge(d.severity)}</td>
        <td><span class="mono tiny" style="color:${d.threat_score >= 70 ? "#fb7185" : d.threat_score >= 40 ? "#fbbf24" : "#7dd3fc"}">${d.threat_score}</span></td>
      </tr>`).join("");
  }

  function updateBatchLabel() {
    const label = document.getElementById("batchLabel");
    if (!label) return;
    label.textContent = currentBatch
      ? `Batch ${currentBatch} · sorted newest first · filters apply to this batch`
      : "No batch selected.";
  }

  async function loadResults() {
    const params = new URLSearchParams({ limit: "250" });
    if (currentBatch) params.set("batch_id", currentBatch);
    const orgId = document.getElementById("filterOrg")?.value;
    const severity = document.getElementById("filterSeverity")?.value;
    const attacksOnly = document.getElementById("filterAttacks")?.checked;
    if (orgId) params.set("org_id", orgId);
    if (severity) params.set("severity", severity);
    if (attacksOnly) params.set("attacks_only", "true");
    try {
      const data = await API.get(`/api/detection/results?${params.toString()}`);
      renderRows(data.detections);
      updateBatchLabel();
    } catch (err) {
      toast(err.message, "error", "Detection results");
    }
  }

  async function refreshAll() {
    await loadSummary();
    await loadModel();
    await loadResults();
  }

  on("sampleSize", "input", (e) => {
    document.getElementById("sampleValue").textContent = e.target.value;
  });

  on("refreshDetectionBtn", "click", refreshAll);
  on("filterOrg", "change", loadResults);
  on("filterSeverity", "change", loadResults);
  on("filterAttacks", "change", loadResults);

  on("runDetectionBtn", "click", async () => {
    const btn = document.getElementById("runDetectionBtn");
    const size = Number(document.getElementById("sampleSize").value);
    const orgId = document.getElementById("detectionOrg").value;
    btn.disabled = true;
    btn.innerHTML = `<span class="loading"></span> Analyzing…`;
    try {
      const result = await API.post("/api/detection/run", {
        sample_size: size, org_id: orgId ? Number(orgId) : null,
      });
      currentBatch = result.batch_id;
      toast(`Analyzed ${fmtNum(result.analyzed)} flows · ${fmtNum(result.attacks)} attacks · ${result.alerts_created} alerts created.`, "success", "Detection complete");
      await refreshAll();
    } catch (err) {
      toast(err.message, "error", "Detection failed");
    } finally {
      btn.disabled = false;
      btn.innerHTML = `<svg><use href="#i-search"/></svg>Analyze traffic`;
    }
  });

  async function init() {
    await loadOrganizations();
    await refreshAll();
  }

  init();
})();
