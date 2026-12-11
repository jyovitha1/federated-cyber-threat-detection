/* Federated learning console */

(function () {
  let wasActive = false;
  let activeRunId = null;
  let chartSig = "";
  let eventsSig = "";
  let runModalId = null;

  const stageNames = {
    idle: "idle",
    starting: "starting server",
    running: "federating",
    baseline: "local baselines",
    queued: "queued",
    cancelling: "cancelling",
  };

  function config() {
    return {
      rounds: Number(document.getElementById("roundsInput").value),
      local_epochs: Number(document.getElementById("epochsInput").value),
      batch_size: Number(document.getElementById("batchInput").value),
      learning_rate: Number(document.getElementById("lrInput").value),
    };
  }

  function setLaunchDisabled(disabled) {
    ["startDemoBtn", "startFederatedBtn", "startBaselineBtn"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.disabled = disabled;
    });
    const cancel = document.getElementById("cancelBtn");
    if (cancel) cancel.disabled = !disabled;
  }

  function renderHeader(active, stage, run, elapsed) {
    const label = document.getElementById("activeRunLabel");
    const badge = document.getElementById("stageBadge");
    const elapsedEl = document.getElementById("activeElapsed");
    const clients = document.getElementById("activeClients");
    const clientsMeta = document.getElementById("activeClientsMeta");

    if (active && run) {
      const kind = run.kind === "local_baseline" ? "Local baseline (privacy comparison)" : "Federated training · FedAvg";
      label.innerHTML = `${escapeHtml(kind)} <span class="dim mono" style="font-size:12px">#${run.id}</span>`;
      badge.className = "chip chip-info";
      badge.textContent = stageNames[stage] || stage || run.status;
      elapsedEl.textContent = `${Math.round(elapsed || 0)}s`;
    } else {
      label.textContent = run ? `Last run #${run.id} · ${run.kind.replaceAll("_", " ")}` : "No active run";
      badge.className = "chip chip-success";
      badge.textContent = run ? run.status : "idle";
      elapsedEl.textContent = "—";
    }

    const processList = document.getElementById("processList");
    return { clients, clientsMeta, processList };
  }

  function renderProcesses(processes, active) {
    const box = document.getElementById("processList");
    if (!box) return;
    if (!processes || !processes.length) {
      box.innerHTML = `<div class="muted small">${active ? "Starting subprocesses…" : "No processes running."}</div>`;
      return;
    }
    box.innerHTML = processes.map((p) => `
      <div class="stat-line">
        <span class="l d-flex align-items-center gap-2">
          <span class="dot" style="color:${p.alive ? "#34d399" : "#f43f5e"};box-shadow:none"></span>
          ${escapeHtml(p.role)}
        </span>
        <span class="v mono tiny">pid ${p.pid} · ${p.alive ? "alive" : "exited"}</span>
      </div>`).join("");
  }

  function renderEvents(events, active) {
    const box = document.getElementById("eventConsole");
    if (!box) return;
    const list = events || [];
    const sig = list.map((e) => e.id).join(",");
    if (!list.length) {
      box.innerHTML = `<div class="console-line"><span class="ts">--:--:--</span><span class="lvl">i</span><span class="msg">No events yet. Launch a run to stream the federation log.</span></div>`;
      eventsSig = "";
      return;
    }
    if (sig === eventsSig) return;
    eventsSig = sig;
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
    box.innerHTML = list.map((e) => {
      const level = e.level || "info";
      const sym = level === "error" ? "x" : level === "warning" ? "!" : level === "success" ? "✓" : "i";
      return `<div class="console-line ${escapeHtml(level)}">
        <span class="ts">${fmtTime(e.created_at)}</span>
        <span class="lvl">${sym}</span>
        <span class="msg">${escapeHtml(e.message)}</span>
      </div>`;
    }).join("");
    if (nearBottom) box.scrollTop = box.scrollHeight;
  }

  function renderRounds(rounds) {
    const tbody = document.getElementById("roundTable");
    if (!tbody) return;
    if (!rounds || !rounds.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="muted">No rounds completed yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = rounds.map((r) => `
      <tr>
        <td class="mono">R${r.round}</td>
        <td class="num">${fmtPct(r.global_accuracy)}</td>
        <td class="num">${fmtPct(r.global_f1)}</td>
        <td class="num">${fmtPct(r.local_accuracy)}</td>
        <td class="num">${r.duration_ms != null ? (r.duration_ms / 1000).toFixed(1) + "s" : "—"}</td>
      </tr>`).join("");
  }

  function renderOrgRounds(orgRounds) {
    const tbody = document.getElementById("orgRoundTable");
    if (!tbody) return;
    if (!orgRounds || !orgRounds.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="muted">Waiting for a federated run.</td></tr>`;
      return;
    }
    const latestByOrg = {};
    orgRounds.forEach((row) => {
      const existing = latestByOrg[row.org_id];
      if (!existing || row.round > existing.round) latestByOrg[row.org_id] = row;
    });
    const rows = Object.values(latestByOrg).sort((a, b) => a.org_id - b.org_id);
    tbody.innerHTML = rows.map((r) => {
      const delta = (r.global_accuracy != null && r.local_accuracy != null)
        ? r.global_accuracy - r.local_accuracy : null;
      return `
        <tr>
          <td><span class="org-row-dot" style="background:${r.org_color || "#38bdf8"}"></span><span class="strong">${escapeHtml(r.org_name)}</span></td>
          <td class="mono">R${r.round}</td>
          <td class="num">${fmtPct(r.local_accuracy)}</td>
          <td class="num">${fmtPct(r.global_accuracy)}</td>
          <td class="num">${fmtPct(r.global_f1)}</td>
          <td class="num">${fmtNum(r.samples)}</td>
          <td class="num" style="color:${delta != null && delta >= 0 ? "#6ee7b7" : "#fb7185"}">${delta != null ? fmtSigned(delta) : "—"}</td>
        </tr>`;
    }).join("");
  }

  function renderTelemetry(rounds) {
    const sig = (rounds || []).map((r) => `${r.round}:${r.global_accuracy}:${r.global_f1}`).join("|");
    if (sig === chartSig) return;
    chartSig = sig;
    if (!rounds || !rounds.length) {
      destroyChart("telemetryChart");
      chartEmpty("telemetryChart", "No round telemetry", "Launch a federated run to see the convergence curve.", "i-chart");
      return;
    }
    chartReady("telemetryChart");
    renderChart("telemetryChart", {
      type: "line",
      data: {
        labels: rounds.map((r) => `R${r.round}`),
        datasets: [
          {
            label: "Audit accuracy",
            data: rounds.map((r) => r.global_accuracy),
            borderColor: "#22d3ee",
            backgroundColor: "rgba(34,211,238,.12)",
            fill: true,
          },
          {
            label: "Macro F1",
            data: rounds.map((r) => r.global_f1),
            borderColor: "#a78bfa",
            backgroundColor: "transparent",
          },
          {
            label: "Local accuracy",
            data: rounds.map((r) => r.local_accuracy),
            borderColor: "#34d399",
            borderDash: [5, 4],
            backgroundColor: "transparent",
          },
        ],
      },
      options: lineOptions({
        plugins: { legend: { display: true, position: "bottom" } },
        y: { min: 0.35, max: 1 },
      }),
    });
  }

  function renderRunHistory(runs) {
    const tbody = document.getElementById("runHistory");
    if (!tbody) return;
    if (!runs || !runs.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted">No training runs yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = runs.map((r) => `
      <tr>
        <td class="mono strong">#${r.id}</td>
        <td>${r.kind === "federated" ? '<span class="chip chip-info">federated</span>' : '<span class="chip chip-purple">baseline</span>'}</td>
        <td>${statusChip(r.status)}</td>
        <td class="num">${r.kind === "federated" ? `${r.rounds_completed}/${r.rounds_requested}` : r.rounds_completed || "—"}</td>
        <td class="num">${r.local_epochs}</td>
        <td class="tiny muted">${fmtDateTime(r.created_at)}</td>
        <td class="tiny muted">${r.finished_at ? fmtDateTime(r.finished_at) : "—"}</td>
        <td><button class="btn btn-ghost btn-xs" data-inspect="${r.id}">Inspect</button></td>
      </tr>`).join("");
  }

  async function getDetail(runId) {
    if (!runId) return null;
    try {
      return await API.get(`/api/training/runs/${runId}`);
    } catch (_) {
      return null;
    }
  }

  async function refreshRuns() {
    try {
      const data = await API.get("/api/training/runs?limit=20");
      renderRunHistory(data.runs);
    } catch (_) { /* silent */ }
  }

  async function poll() {
    let data;
    try {
      data = await API.get("/api/training/active");
    } catch (err) {
      return;
    }

    const active = !!data.active;
    const run = data.run;
    setLaunchDisabled(active);

    if (active) {
      activeRunId = data.run_id;
    }

    const header = renderHeader(active, data.stage, run, data.elapsed_seconds);
    renderProcesses(data.processes, active);

    let detail = null;
    let rounds = [];
    let events = data.events || [];

    if (active && activeRunId) {
      detail = await getDetail(activeRunId);
      rounds = (detail && detail.rounds) || [];
      events = data.events || [];
    } else {
      const latest = await API.get("/api/training/runs?limit=1").catch(() => ({ runs: [] }));
      const latestRun = (latest.runs || [])[0];
      if (latestRun) {
        detail = await getDetail(latestRun.id);
        rounds = (detail && detail.rounds) || [];
        events = (detail && detail.events) || [];
        if (!run) {
          data.run = latestRun;
          renderHeader(false, latestRun.status, latestRun, 0);
        }
      }
    }

    // Header metrics
    const latestRound = rounds.length ? rounds[rounds.length - 1] : null;
    setHtml("activeRound", latestRound ? `R${latestRound.round}` : "—");
    setHtml("activeAcc", latestRound ? fmtPct(latestRound.global_accuracy) : "—");
    setHtml("activeF1", latestRound ? fmtPct(latestRound.global_f1) : "—");

    const clients = (data.processes || []).filter((p) => p.role.startsWith("client-"));
    const aliveClients = clients.filter((p) => p.alive).length;
    const clientLabel = document.getElementById("activeClients");
    const clientMeta = document.getElementById("activeClientsMeta");
    if (clientLabel) {
      clientLabel.textContent = clients.length ? `${aliveClients}/${clients.length}` : (run ? "—" : "—");
    }
    if (clientMeta) {
      clientMeta.textContent = clients.length ? "client processes" : (data.stage === "baseline" ? "silo processes" : "connected");
    }

    // Progress
    const total = run ? (run.kind === "federated" ? run.rounds_requested : 0) : 0;
    const done = run ? run.rounds_completed || 0 : 0;
    const bar = document.getElementById("progressBar");
    const progressLabel = document.getElementById("progressLabel");
    const progressValue = document.getElementById("progressValue");
    if (active && run && run.kind === "local_baseline") {
      if (bar) bar.style.width = "45%";
      if (progressLabel) progressLabel.textContent = "Stand-alone baseline models training inside each silo…";
      if (progressValue) progressValue.textContent = `${run.local_epochs} epochs × ${(data.processes || []).length} silos`;
    } else if (active) {
      const pct = total ? Math.round((done / total) * 100) : 0;
      if (bar) bar.style.width = `${pct}%`;
      if (progressLabel) progressLabel.textContent = `FedAvg round ${done} of ${total || "?"}`;
      if (progressValue) progressValue.textContent = `${done} / ${total || "?"}`;
    } else {
      if (bar) bar.style.width = done && total ? `${Math.round((done / total) * 100)}%` : "0%";
      if (progressLabel) progressLabel.textContent = run ? `Last run #${run.id} ${run.status}` : "Idle — launch a run to begin";
      if (progressValue) progressValue.textContent = `${done} / ${total || 0}`;
    }

    renderTelemetry(rounds);
    renderRounds(rounds);
    renderOrgRounds((detail && detail.org_rounds) || []);
    renderEvents(events, active);

    if (wasActive && !active) {
      await refreshRuns();
      if (data.run && data.run.status === "completed") {
        toast(`Run #${data.run.id} completed successfully.`, "success", "Federated learning");
      } else if (data.run && data.run.status === "failed") {
        toast(data.run.error || "Training failed.", "error", "Federated learning");
      }
    }
    wasActive = active;

    if (active) {
      await refreshRuns();
    }
  }

  async function start(kind) {
    const cfg = config();
    if (!cfg.rounds || !cfg.local_epochs) {
      toast("Rounds and local epochs are required.", "error", "Configuration");
      return;
    }
    setLaunchDisabled(true);
    try {
      if (kind === "demo") {
        await API.post("/api/training/quickstart", {
          rounds: cfg.rounds, baseline_epochs: 8, local_epochs: cfg.local_epochs,
          batch_size: cfg.batch_size, learning_rate: cfg.learning_rate,
        });
        toast("Full demo started: baselines then federated training.", "success");
      } else if (kind === "federated") {
        await API.post("/api/training/federated", cfg);
        toast("Federated training started.", "success");
      } else {
        await API.post("/api/training/baseline", { epochs: 8 });
        toast("Local baseline training started.", "success");
      }
      chartSig = "";
      eventsSig = "";
      setTimeout(poll, 500);
    } catch (err) {
      toast(err.message, "error", "Could not start training");
      setLaunchDisabled(false);
    }
  }

  async function cancel() {
    if (!activeRunId) return;
    if (!confirm("Cancel the active training run?")) return;
    try {
      await API.post(`/api/training/runs/${activeRunId}/cancel`, {});
      toast("Cancellation requested.", "warning");
      poll();
    } catch (err) {
      toast(err.message, "error", "Cancel");
    }
  }

  async function inspect(runId) {
    runModalId = runId;
    const body = document.getElementById("runModalBody");
    document.getElementById("runModalTitle").textContent = `Run #${runId}`;
    document.getElementById("runModalEyebrow").textContent = "Training run detail";
    body.innerHTML = `<span class="loading"></span> <span class="muted small">Loading…</span>`;
    bootstrap.Modal.getOrCreateInstance(document.getElementById("runModal")).show();
    try {
      const detail = await API.get(`/api/training/runs/${runId}`);
      const run = detail.run;
      const rounds = detail.rounds || [];
      const audit = (detail.evals || []).filter((e) => e.model_type === "global_audit").slice(-1)[0];
      const perOrg = {};
      (detail.evals || []).forEach((e) => {
        if (!e.org_id) return;
        perOrg[e.org_id] = perOrg[e.org_id] || {};
        perOrg[e.org_id][e.model_type] = e;
      });
      body.innerHTML = `
        <div class="row g-3">
          <div class="col-lg-4">
            <div class="panel panel-flat panel-tight">
              <div class="eyebrow">Summary</div>
              <div class="stat-line"><span class="l">Kind</span><span class="v">${escapeHtml(run.kind)}</span></div>
              <div class="stat-line"><span class="l">Status</span><span class="v">${statusChip(run.status)}</span></div>
              <div class="stat-line"><span class="l">Rounds</span><span class="v">${run.rounds_completed}/${run.rounds_requested || "—"}</span></div>
              <div class="stat-line"><span class="l">Local epochs</span><span class="v">${run.local_epochs}</span></div>
              <div class="stat-line"><span class="l">Batch / LR</span><span class="v mono">${run.batch_size} / ${run.learning_rate}</span></div>
              <div class="stat-line"><span class="l">Server</span><span class="v mono tiny">${escapeHtml(run.server_address || "local process")}</span></div>
              <div class="stat-line"><span class="l">Started</span><span class="v tiny">${fmtDateTime(run.started_at)}</span></div>
              <div class="stat-line"><span class="l">Finished</span><span class="v tiny">${fmtDateTime(run.finished_at)}</span></div>
              ${run.error ? `<div class="analysis-note mt-2"><svg><use href="#i-alert"/></svg><div>${escapeHtml(run.error)}</div></div>` : ""}
            </div>
            ${audit ? `<div class="panel panel-flat panel-tight mt-3">
              <div class="eyebrow">Server audit holdout</div>
              <div class="stat-line"><span class="l">Accuracy</span><span class="v">${fmtPct(audit.accuracy)}</span></div>
              <div class="stat-line"><span class="l">Macro F1</span><span class="v">${fmtPct(audit.f1)}</span></div>
              <div class="stat-line"><span class="l">Precision</span><span class="v">${fmtPct(audit.precision)}</span></div>
              <div class="stat-line"><span class="l">Recall</span><span class="v">${fmtPct(audit.recall)}</span></div>
              <div class="stat-line"><span class="l">ROC-AUC</span><span class="v">${fmtPct(audit.roc_auc)}</span></div>
            </div>` : ""}
          </div>
          <div class="col-lg-8">
            <div class="panel panel-flat panel-tight">
              <div class="eyebrow">Rounds</div>
              <div class="table-shell">
                <table class="data-table">
                  <thead><tr><th>Round</th><th>Global acc</th><th>Global F1</th><th>Local acc</th><th>Duration</th></tr></thead>
                  <tbody>${rounds.length ? rounds.map((r) => `
                    <tr><td class="mono">R${r.round}</td><td class="num">${fmtPct(r.global_accuracy)}</td>
                    <td class="num">${fmtPct(r.global_f1)}</td><td class="num">${fmtPct(r.local_accuracy)}</td>
                    <td class="num">${r.duration_ms != null ? (r.duration_ms / 1000).toFixed(1) + "s" : "—"}</td></tr>`).join("")
                    : `<tr><td colspan="5" class="muted">No rounds recorded.</td></tr>`}</tbody>
                </table>
              </div>
            </div>
            <div class="panel panel-flat panel-tight mt-3">
              <div class="eyebrow">Per-organization evaluation</div>
              <div class="table-shell">
                <table class="data-table">
                  <thead><tr><th>Organization</th><th>Local acc</th><th>Global acc</th><th>Global F1</th></tr></thead>
                  <tbody>${Object.keys(perOrg).length ? Object.values(perOrg).map((set) => `
                    <tr>
                      <td class="strong">${escapeHtml((set.global || set.local || {}).org_name || "—")}</td>
                      <td class="num">${fmtPct((set.local || {}).accuracy)}</td>
                      <td class="num">${fmtPct((set.global || {}).accuracy)}</td>
                      <td class="num">${fmtPct((set.global || {}).f1)}</td>
                    </tr>`).join("") : `<tr><td colspan="4" class="muted">No evaluations.</td></tr>`}</tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
        <div class="panel panel-flat panel-tight mt-3">
          <div class="eyebrow">Event log</div>
          <div class="console" id="modalConsole" style="height:200px">${(detail.events || []).slice(-60).map((e) => `
            <div class="console-line ${escapeHtml(e.level || "info")}">
              <span class="ts">${fmtTime(e.created_at)}</span>
              <span class="lvl">${e.level === "error" ? "x" : e.level === "warning" ? "!" : "i"}</span>
              <span class="msg">${escapeHtml(e.message)}</span>
            </div>`).join("") || '<div class="console-line"><span class="msg">No events recorded.</span></div>'}
          </div>
        </div>`;
    } catch (err) {
      body.innerHTML = emptyState("Could not load run", err.message, "i-alert");
    }
  }

  document.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-inspect]");
    if (btn) inspect(Number(btn.dataset.inspect));
  });

  on("startDemoBtn", "click", () => start("demo"));
  on("startFederatedBtn", "click", () => start("federated"));
  on("startBaselineBtn", "click", () => start("baseline"));
  on("cancelBtn", "click", cancel);

  on("loadLogsBtn", "click", async () => {
    if (!runModalId) return;
    const btn = document.getElementById("loadLogsBtn");
    btn.disabled = true;
    btn.innerHTML = `<span class="loading"></span> Loading`;
    try {
      const data = await API.get(`/api/training/runs/${runModalId}/logs`);
      const box = document.getElementById("modalConsole");
      const entries = Object.entries(data.logs || {});
      if (!entries.length) {
        toast("No process logs found for this run.", "info");
      } else {
        box.innerHTML = entries.map(([name, content]) =>
          `<div class="console-line"><span class="lvl">▸</span><span class="msg"><b style="color:#a5f3fc">${escapeHtml(name)}</b>\n${escapeHtml(content)}</span></div>`
        ).join("");
      }
    } catch (err) {
      toast(err.message, "error", "Logs");
    } finally {
      btn.disabled = false;
      btn.innerHTML = "Load process logs";
    }
  });

  poll();
  refreshRuns();
  setInterval(poll, 3200);
})();
