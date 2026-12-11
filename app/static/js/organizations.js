/* Organizations / data silo management */

(function () {
  const CLASSES = ["Normal", "DoS/DDoS", "Port Scan", "Brute Force", "Web Attack", "Bot", "Infiltration"];
  let orgCache = [];

  function classStrip(dist) {
    const total = Object.values(dist || {}).reduce((a, b) => a + b, 0) || 1;
    return CLASSES.map((c) => {
      const v = (dist || {})[c] || 0;
      if (!v) return "";
      return `<span style="width:${(v / total) * 100}%;background:${classColor(c)}" title="${escapeHtml(c)}: ${v}"></span>`;
    }).join("");
  }

  function accuracyBox(label, value, color) {
    return `<div style="flex:1;padding:9px 11px;border-radius:9px;border:1px solid rgba(148,163,184,.12);background:rgba(148,163,184,.035)">
      <div class="tiny muted" style="letter-spacing:.08em;text-transform:uppercase">${label}</div>
      <div class="mono" style="font-size:15px;font-weight:650;color:${color};margin-top:3px">${value}</div>
    </div>`;
  }

  function orgCard(org) {
    const delta = (org.global_accuracy != null && org.local_accuracy != null)
      ? org.global_accuracy - org.local_accuracy : null;
    return `
      <div class="col-xl-6">
        <div class="panel h-100" style="border-left:3px solid ${orgColor(org)}">
          <div class="oc-head d-flex align-items-center gap-2">
            <div class="org-avatar" style="--org-color:${orgColor(org)}">${escapeHtml(orgInitials(org.name))}</div>
            <div style="min-width:0">
              <h3 class="section-title text-truncate">${escapeHtml(org.name)}</h3>
              <div class="tiny muted">${escapeHtml(org.sector || "")}</div>
            </div>
            <div style="margin-left:auto;display:flex;gap:6px;align-items:center">
              ${statusChip(org.status)}
              <span class="chip chip-neutral">${escapeHtml(org.data_source || "synthetic")}</span>
            </div>
          </div>
          <p class="small muted" style="margin:12px 0 12px;line-height:1.5">${escapeHtml(org.description || "Private network telemetry silo.")}</p>

          <div class="org-stats" style="grid-template-columns:repeat(4,1fr)">
            <div class="org-stat"><div class="v">${fmtCompact(org.samples)}</div><div class="l">Flows</div></div>
            <div class="org-stat"><div class="v">${fmtCompact(org.attack_samples || 0)}</div><div class="l">Attacks</div></div>
            <div class="org-stat"><div class="v">${fmtNum(org.feature_count || 0)}</div><div class="l">Features</div></div>
            <div class="org-stat"><div class="v">${fmtNum(Object.keys(org.class_distribution || {}).filter((k) => (org.class_distribution[k] || 0) > 0).length)}</div><div class="l">Classes</div></div>
          </div>

          <div class="class-strip">${classStrip(org.class_distribution)}</div>

          <div class="d-flex gap-2 mt-3">
            ${accuracyBox("Local model", org.local_accuracy != null ? fmtPct(org.local_accuracy) : "—", "#a78bfa")}
            ${accuracyBox("Global model", org.global_accuracy != null ? fmtPct(org.global_accuracy) : "—", "#22d3ee")}
            ${accuracyBox("FedAvg Δ", delta != null ? fmtSigned(delta) : "—", delta != null && delta >= 0 ? "#34d399" : "#fb7185")}
          </div>

          <div class="d-flex justify-content-between align-items-center mt-3 gap-2 flex-wrap">
            <span class="tiny dim">${escapeHtml(org.dataset_name || "dataset not prepared")}${org.prepared_at ? " · " + timeAgo(org.prepared_at) : ""}</span>
            <div class="d-flex gap-2">
              <button class="btn btn-ghost btn-xs" data-action="detail" data-id="${org.id}">Details</button>
              <button class="btn btn-ghost btn-xs" data-action="dataset" data-id="${org.id}">Data source</button>
              <button class="btn btn-outline-accent btn-xs" data-action="prepare" data-id="${org.id}">
                ${org.status === "ready" ? "Rebuild" : "Prepare"}
              </button>
            </div>
          </div>
        </div>
      </div>`;
  }

  function updateSummary(orgs) {
    const ready = orgs.filter((o) => o.status === "ready");
    const flows = orgs.reduce((s, o) => s + (o.samples || 0), 0);
    const attacks = orgs.reduce((s, o) => s + (o.attack_samples || 0), 0);
    const accs = orgs.map((o) => o.global_accuracy).filter((v) => v != null);
    setHtml("orgTotal", fmtNum(orgs.length));
    setHtml("orgReadyMeta", `${ready.length} ready · ${orgs.length - ready.length} pending`);
    setHtml("orgFlows", fmtCompact(flows));
    setHtml("orgAttacks", fmtCompact(attacks));
    setHtml("orgAttackRate", flows ? `${fmtPct(attacks / flows)} of all flows` : "—");
    setHtml("orgGlobal", accs.length ? fmtPct(accs.reduce((a, b) => a + b, 0) / accs.length) : "—");
  }

  async function load() {
    try {
      const data = await API.get("/api/organizations");
      orgCache = data.organizations || [];
      setHtml("orgGrid", orgCache.length
        ? orgCache.map(orgCard).join("")
        : `<div class="col-12">${emptyState("No organizations", "Register a silo to begin.", "i-building")}</div>`);
      updateSummary(orgCache);
    } catch (err) {
      toast(err.message, "error", "Organizations");
    }
  }

  async function prepare(orgId, { silent = false } = {}) {
    const org = orgCache.find((o) => o.id === orgId);
    if (!silent && !confirm(`Rebuild the dataset for ${org ? org.name : "this organization"}?`)) return;
    try {
      await API.post(`/api/organizations/${orgId}/prepare`, {});
      toast(`Dataset prepared for ${org ? org.name : "organization"}.`, "success");
    } catch (err) {
      toast(err.message, "error", "Preparation failed");
    }
    await load();
  }

  async function prepareAll() {
    const btn = document.getElementById("prepareAllBtn");
    btn.disabled = true;
    try {
      for (const org of orgCache) {
        btn.innerHTML = `<span class="loading"></span> ${escapeHtml(org.name)}`;
        await API.post(`/api/organizations/${org.id}/prepare`, {});
      }
      toast("All organization datasets are prepared.", "success");
      await load();
    } catch (err) {
      toast(err.message, "error", "Prepare all");
    } finally {
      btn.disabled = false;
      btn.innerHTML = `<svg><use href="#i-refresh"/></svg>Prepare all`;
    }
  }

  function openDataset(orgId) {
    const org = orgCache.find((o) => o.id === orgId);
    document.getElementById("datasetOrgId").value = orgId;
    document.getElementById("datasetModalTitle").textContent = `Dataset source · ${org ? org.name : ""}`;
    document.getElementById("datasetSource").value = org && org.data_source !== "synthetic" ? org.data_source : "synthetic";
    document.getElementById("datasetFile").value = org && org.data_source !== "synthetic" ? (org.data_path || "") : "";
    toggleFileGroup();
    bootstrap.Modal.getOrCreateInstance(document.getElementById("datasetModal")).show();
  }

  function toggleFileGroup() {
    const source = document.getElementById("datasetSource").value;
    document.getElementById("datasetFileGroup").style.display = source === "synthetic" ? "none" : "block";
  }

  async function openDetail(orgId) {
    const body = document.getElementById("detailBody");
    body.innerHTML = `<span class="loading"></span> <span class="muted small">Loading details…</span>`;
    bootstrap.Modal.getOrCreateInstance(document.getElementById("orgDetailModal")).show();
    try {
      const detail = await API.get(`/api/organizations/${orgId}`);
      const org = detail.organization;
      document.getElementById("detailEyebrow").textContent = org.sector || "Organization";
      document.getElementById("detailTitle").textContent = org.name;
      const ds = detail.dataset;
      const evals = detail.evals || [];
      const detections = detail.detections || [];
      const dist = org.class_distribution || {};

      body.innerHTML = `
        <div class="row g-3">
          <div class="col-lg-5">
            <div class="panel panel-flat panel-tight">
              <div class="eyebrow">Identity</div>
              <div class="stat-line"><span class="l">Status</span><span class="v">${statusChip(org.status)}</span></div>
              <div class="stat-line"><span class="l">Data source</span><span class="v">${escapeHtml(org.data_source || "synthetic")}</span></div>
              <div class="stat-line"><span class="l">Dataset</span><span class="v">${escapeHtml(org.dataset_name || "—")}</span></div>
              <div class="stat-line"><span class="l">Owned flows</span><span class="v">${fmtNum(org.samples)}</span></div>
              <div class="stat-line"><span class="l">Features</span><span class="v">${fmtNum(org.feature_count)}</span></div>
              <div class="stat-line"><span class="l">Prepared</span><span class="v">${fmtDateTime(org.prepared_at)}</span></div>
              <div class="stat-line"><span class="l">Raw path</span><span class="v mono tiny" style="max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${escapeHtml(org.data_path || "")}">${escapeHtml(org.data_path || "—")}</span></div>
            </div>
            <div class="panel panel-flat panel-tight mt-3">
              <div class="eyebrow">Class distribution</div>
              <div class="chart-box sm" style="height:190px"><canvas id="orgClassChart"></canvas></div>
            </div>
          </div>
          <div class="col-lg-7">
            <div class="panel panel-flat panel-tight">
              <div class="eyebrow">Recent model evaluations</div>
              <div class="table-shell">
                <table class="data-table">
                  <thead><tr><th>Type</th><th>Run</th><th>Accuracy</th><th>F1</th><th>ROC-AUC</th><th>Samples</th></tr></thead>
                  <tbody>
                    ${evals.length ? evals.map((e) => `
                      <tr>
                        <td><span class="chip ${e.model_type === "global" ? "chip-info" : e.model_type === "global_audit" ? "chip-purple" : "chip-neutral"}">${escapeHtml(e.model_type.replaceAll("_", " "))}</span></td>
                        <td class="mono tiny">${e.run_id ? "#" + e.run_id : "—"} <span class="dim">${escapeHtml(e.run_kind || "")}</span></td>
                        <td class="num">${fmtPct(e.accuracy)}</td>
                        <td class="num">${fmtPct(e.f1)}</td>
                        <td class="num">${e.roc_auc != null ? fmtPct(e.roc_auc, 1) : "—"}</td>
                        <td class="num">${fmtNum(e.samples)}</td>
                      </tr>`).join("")
                      : `<tr><td colspan="6" class="muted">No model evaluations yet.</td></tr>`}
                  </tbody>
                </table>
              </div>
            </div>
            <div class="panel panel-flat panel-tight mt-3">
              <div class="eyebrow">Latest detections at this silo</div>
              <div class="table-shell">
                <table class="data-table">
                  <thead><tr><th>Time</th><th>Flow</th><th>Prediction</th><th>Confidence</th><th>Severity</th></tr></thead>
                  <tbody>
                    ${detections.length ? detections.slice(0, 8).map((d) => `
                      <tr>
                        <td class="mono tiny">${fmtTime(d.detected_at)}</td>
                        <td class="mono tiny">${escapeHtml(d.src_ip)} → ${escapeHtml(d.dst_ip)}</td>
                        <td>${classPill(d.predicted_class)}</td>
                        <td class="num">${fmtPct(d.confidence, 0)}</td>
                        <td>${severityBadge(d.severity)}</td>
                      </tr>`).join("")
                      : `<tr><td colspan="5" class="muted">No detections recorded.</td></tr>`}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
        <div class="d-flex justify-content-between align-items-center mt-3">
          <span class="tiny dim">Local tensors: ${ds ? escapeHtml(ds.train_path || "") : "dataset not prepared"}</span>
          <button class="btn btn-danger-soft btn-xs" data-action="delete" data-id="${org.id}">Remove silo</button>
        </div>`;

      const labels = CLASSES.filter((c) => (dist[c] || 0) > 0);
      renderChart("orgClassChart", {
        type: "bar",
        data: {
          labels,
          datasets: [{
            data: labels.map((c) => dist[c] || 0),
            backgroundColor: labels.map(classColor),
            borderRadius: 4,
          }],
        },
        options: barOptions(true, {
          plugins: { legend: { display: false } },
          scales: {
            x: { grid: { color: "rgba(148,163,184,.07)" }, border: { display: false }, ticks: { color: "#7387a4" } },
            y: { grid: { display: false }, border: { display: false }, ticks: { color: "#9db0cb", font: { size: 9.5 } } },
          },
        }),
      });
    } catch (err) {
      body.innerHTML = emptyState("Could not load organization", err.message, "i-alert");
    }
  }

  async function removeOrg(orgId) {
    const org = orgCache.find((o) => o.id === orgId);
    if (!confirm(`Remove ${org ? org.name : "this organization"} from the federation? Its datasets will be deleted.`)) return;
    try {
      await API.del(`/api/organizations/${orgId}`);
      bootstrap.Modal.getInstance(document.getElementById("orgDetailModal"))?.hide();
      toast("Organization removed.", "success");
      await load();
    } catch (err) {
      toast(err.message, "error", "Remove organization");
    }
  }

  document.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-action]");
    if (!btn) return;
    const id = Number(btn.dataset.id);
    const action = btn.dataset.action;
    if (action === "detail") openDetail(id);
    else if (action === "prepare") prepare(id);
    else if (action === "dataset") openDataset(id);
    else if (action === "delete") removeOrg(id);
  });

  on("refreshOrgsBtn", "click", load);
  on("prepareAllBtn", "click", prepareAll);
  on("datasetSource", "change", toggleFileGroup);

  on("datasetApplyBtn", "click", async () => {
    const orgId = Number(document.getElementById("datasetOrgId").value);
    const source = document.getElementById("datasetSource").value;
    const filePath = document.getElementById("datasetFile").value.trim();
    if (source !== "synthetic" && !filePath) {
      toast("Enter the absolute path to the CSV file.", "error", "Dataset");
      return;
    }
    const btn = document.getElementById("datasetApplyBtn");
    btn.disabled = true;
    btn.innerHTML = `<span class="loading"></span> Preparing…`;
    try {
      await API.post(`/api/organizations/${orgId}/dataset-source`, {
        source_type: source, file_path: source === "synthetic" ? null : filePath,
      });
      bootstrap.Modal.getInstance(document.getElementById("datasetModal"))?.hide();
      toast("Dataset source updated and prepared.", "success");
      await load();
    } catch (err) {
      toast(err.message, "error", "Dataset source");
    } finally {
      btn.disabled = false;
      btn.innerHTML = "Apply &amp; prepare";
    }
  });

  on("createOrgBtn", "click", async () => {
    const name = document.getElementById("newOrgName").value.trim();
    const sector = document.getElementById("newOrgSector").value.trim();
    const description = document.getElementById("newOrgDesc").value.trim();
    if (name.length < 2 || sector.length < 2) {
      toast("Enter a name and sector.", "error", "New organization");
      return;
    }
    const btn = document.getElementById("createOrgBtn");
    btn.disabled = true;
    btn.innerHTML = `<span class="loading"></span> Creating…`;
    try {
      await API.post("/api/organizations", { name, sector, description });
      bootstrap.Modal.getInstance(document.getElementById("addOrgModal"))?.hide();
      document.getElementById("newOrgName").value = "";
      document.getElementById("newOrgSector").value = "";
      document.getElementById("newOrgDesc").value = "";
      toast(`${name} registered and dataset generated.`, "success");
      await load();
    } catch (err) {
      toast(err.message, "error", "New organization");
    } finally {
      btn.disabled = false;
      btn.innerHTML = "Create organization";
    }
  });

  load();
  setInterval(load, 30000);
})();
