/* Command center */

(function () {
  const CLASSES = ["Normal", "DoS/DDoS", "Port Scan", "Brute Force", "Web Attack", "Bot", "Infiltration"];

  function renderKpis(data) {
    const c = data.counts || {};
    setHtml("kpiOrgs", `${fmtNum(c.organizations)}`);
    setHtml("kpiOrgsMeta", `<span class="up">${fmtNum(c.ready_organizations)}</span> silos ready for FedAvg`);
    setHtml("kpiFlows", fmtCompact(c.total_samples));
    setHtml("kpiFlowsMeta", "private flows across silos");
    setHtml("kpiRounds", fmtNum(c.rounds_completed));
    setHtml("kpiRoundsMeta", data.federated_run
      ? `run #${data.federated_run.id} · ${data.federated_run.status}`
      : "no federated run yet");
    const p = data.performance || {};
    setHtml("kpiAccuracy", p.global_accuracy != null
      ? `${fmtPct(p.global_accuracy, 2)}<span class="unit">accuracy</span>` : "-");
    setHtml("kpiAccuracyMeta", p.global_f1 != null
      ? `macro F1 ${fmtPct(p.global_f1, 2)} · audit holdout` : "train the global model");
    setHtml("kpiAttacks", fmtNum(c.attacks_detected));
    setHtml("kpiAttacksMeta", `of ${fmtNum(c.detections)} classified flows`);
    setHtml("kpiAlerts", fmtNum(c.open_alerts));
    setHtml("kpiAlertsMeta", `<span class="${c.critical_alerts ? "down" : "up"}">${fmtNum(c.critical_alerts)}</span> critical severity`);
    if (data.federated_run) {
      setHtml("privacyEpochs", `${data.federated_run.local_epochs} per round`);
    }
  }

  function renderConvergence(rounds) {
    if (!rounds || !rounds.length) {
      destroyChart("convergenceChart");
      chartEmpty("convergenceChart", "No federated rounds yet", "Run the demo to generate FedAvg telemetry.", "i-cpu");
      return;
    }
    chartReady("convergenceChart");
    const labels = rounds.map((r) => `R${r.round}`);
    renderChart("convergenceChart", {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Global accuracy (audit)",
            data: rounds.map((r) => r.global_accuracy),
            borderColor: "#22d3ee",
            backgroundColor: "rgba(34,211,238,.12)",
            fill: true,
            pointBackgroundColor: "#22d3ee",
          },
          {
            label: "Global macro F1",
            data: rounds.map((r) => r.global_f1),
            borderColor: "#a78bfa",
            backgroundColor: "transparent",
            pointBackgroundColor: "#a78bfa",
          },
          {
            label: "Mean local accuracy",
            data: rounds.map((r) => r.local_accuracy),
            borderColor: "#34d399",
            borderDash: [5, 4],
            backgroundColor: "transparent",
            pointBackgroundColor: "#34d399",
          },
        ],
      },
      options: lineOptions({
        plugins: {
          legend: {
            display: true, position: "bottom",
            labels: { padding: 14, font: { size: 10 } },
          },
        },
        y: { min: 0.4, max: 1, ticks: { callback: (v) => `${Math.round(v * 100)}%` } },
      }),
    });
  }

  function renderThreatMix(summary) {
    const rows = (summary.by_class || []).filter((r) => r.count > 0);
    if (!rows.length) {
      destroyChart("threatMixChart");
      chartEmpty("threatMixChart", "No detections yet", "Analyze live traffic on the Threat Detection page.", "i-shield");
      setHtml("threatMixLegend", "");
      return;
    }
    chartReady("threatMixChart");
    renderChart("threatMixChart", {
      type: "doughnut",
      data: {
        labels: rows.map((r) => r.label),
        datasets: [{
          data: rows.map((r) => r.count),
          backgroundColor: rows.map((r) => classColor(r.label)),
          borderColor: "rgba(5,9,18,.9)",
          borderWidth: 2,
          hoverOffset: 5,
        }],
      },
      options: doughnutOptions(),
    });
    setHtml("threatMixLegend", rows.map((r) =>
      `<span class="severity-legend"><span class="item"><span class="sw" style="background:${classColor(r.label)}"></span>${escapeHtml(r.label)} · ${fmtNum(r.count)}</span></span>`
    ).join(""));
  }

  function classStrip(dist) {
    const total = Object.values(dist || {}).reduce((a, b) => a + b, 0) || 1;
    return CLASSES.map((c) => {
      const v = dist[c] || 0;
      if (!v) return "";
      return `<span style="width:${(v / total) * 100}%;background:${classColor(c)}" title="${escapeHtml(c)}: ${v}"></span>`;
    }).join("");
  }

  function renderOrgs(orgs) {
    if (!orgs || !orgs.length) {
      setHtml("orgCards", `<div class="col-12">${emptyState("No organizations", "Seed data on startup or add a silo.", "i-building")}</div>`);
      return;
    }
    document.getElementById("orgCards").innerHTML = orgs.map((org) => {
      const metrics = [
        ["Local acc", org.local_accuracy != null ? fmtPct(org.local_accuracy) : "—"],
        ["Global acc", org.global_accuracy != null ? fmtPct(org.global_accuracy) : "—"],
        ["Attacks", fmtCompact(org.attack_samples || 0)],
      ];
      return `
        <div class="col-lg-4 col-md-6">
          <a class="org-card d-block text-reset" href="/organizations" style="--org-color:${orgColor(org)}">
            <div class="oc-head">
              <div class="org-avatar">${escapeHtml(orgInitials(org.name))}</div>
              <div style="min-width:0">
                <h3 class="text-truncate">${escapeHtml(org.name)}</h3>
                <div class="sector text-truncate">${escapeHtml(org.sector || "")}</div>
              </div>
              <div style="margin-left:auto">${statusChip(org.status)}</div>
            </div>
            <p class="desc">${escapeHtml(org.description || "Private network telemetry silo.")}</p>
            <div class="org-stats">
              ${metrics.map(([l, v]) => `<div class="org-stat"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("")}
            </div>
            <div class="class-strip">${classStrip(org.class_distribution)}</div>
            <div class="org-foot">
              <span class="tiny muted">${fmtNum(org.samples)} flows · ${fmtNum(org.feature_count || 0)} features</span>
              <span class="chip chip-neutral">${escapeHtml(org.data_source || "synthetic")}</span>
            </div>
          </a>
        </div>`;
    }).join("");
  }

  function renderDetections(rows) {
    const tbody = document.getElementById("recentDetections");
    if (!tbody) return;
    if (!rows || !rows.length) {
      tbody.innerHTML = `<tr><td colspan="6"><div class="empty-state" style="padding:22px">
        <strong>No classified flows yet</strong>
        <span>Run a detection batch to populate the SOC feed.</span>
        <a href="/detection" class="btn btn-outline-accent btn-xs mt-2">Analyze traffic</a>
      </div></td></tr>`;
      return;
    }
    tbody.innerHTML = rows.map((d) => `
      <tr>
        <td class="mono tiny" style="white-space:nowrap">${fmtTime(d.detected_at)}</td>
        <td><span class="org-row-dot" style="background:${d.org_color || "#38bdf8"}"></span>${escapeHtml(d.org_name)}</td>
        <td class="mono tiny" style="white-space:nowrap">${escapeHtml(d.src_ip)} <span class="dim">→</span> ${escapeHtml(d.dst_ip)} <span class="chip chip-neutral" style="margin-left:4px">${escapeHtml(d.protocol)}</span></td>
        <td>${classPill(d.predicted_class)}</td>
        <td>
          <div class="conf-bar"><div class="bar"><span style="width:${Math.round((d.confidence || 0) * 100)}%"></span></div><span class="val">${fmtPct(d.confidence, 0)}</span></div>
        </td>
        <td>${severityBadge(d.severity)}</td>
      </tr>`).join("");
  }

  function renderEvents(events) {
    const box = document.getElementById("eventFeed");
    if (!box) return;
    if (!events || !events.length) {
      box.innerHTML = `<div class="empty-state" style="padding:24px"><strong>No events yet</strong><span>Events appear when datasets are prepared or training starts.</span></div>`;
      return;
    }
    box.innerHTML = events.slice(0, 10).map((e) => `
      <div class="event-item">
        <span class="event-dot ${escapeHtml(e.level || "info")}"></span>
        <div class="event-body">
          <div class="event-msg">${escapeHtml(e.message)}</div>
          <div class="event-meta">${fmtDateTime(e.created_at)}${e.org_name ? " · " + escapeHtml(e.org_name) : ""}</div>
        </div>
      </div>`).join("");
  }

  function renderAlerts(alerts) {
    const box = document.getElementById("alertFeed");
    if (!box) return;
    if (!alerts || !alerts.length) {
      box.innerHTML = `<div class="empty-state" style="padding:26px"><strong>No open incidents</strong><span>Detection batches raise alerts automatically.</span></div>`;
      return;
    }
    box.innerHTML = alerts.slice(0, 5).map((a) => `
      <div class="alert-row">
        <div class="alert-ico ${String(a.severity).toLowerCase()}">
          <svg><use href="${a.severity === "Critical" ? "#i-alert" : "#i-shield"}"/></svg>
        </div>
        <div class="alert-body">
          <div class="alert-title">${escapeHtml(a.title)}</div>
          <div class="alert-text">${escapeHtml(a.message)}</div>
          <div class="alert-foot">
            ${severityBadge(a.severity)}
            <span class="org-row-dot" style="background:${a.org_color || "#38bdf8"};width:6px;height:6px;border-radius:50%"></span>
            ${escapeHtml(a.org_name)}
            <span>·</span><span>${timeAgo(a.created_at)}</span>
          </div>
        </div>
      </div>`).join("");
  }

  async function load() {
    try {
      const data = await API.get("/api/overview");
      renderKpis(data);
      renderConvergence(data.rounds);
      renderThreatMix(data.detection_summary);
      renderOrgs(data.organizations);
      renderDetections(data.recent_detections);
      renderEvents(data.recent_events);
      renderAlerts(data.recent_alerts);
    } catch (err) {
      toast(err.message, "error", "Dashboard");
    }
  }

  on("quickDemoBtn", "click", async () => {
    const btn = document.getElementById("quickDemoBtn");
    btn.disabled = true;
    btn.innerHTML = `<span class="loading"></span> Starting demo…`;
    try {
      const active = await API.get("/api/training/active");
      if (active.active) {
        toast("A training job is already running. Opening the FL console.", "info");
        window.location.href = "/training";
        return;
      }
      await API.post("/api/training/quickstart", {
        rounds: 5, baseline_epochs: 8, local_epochs: 3, batch_size: 128, learning_rate: 0.001,
      });
      toast("Demo started: local baselines, then federated training.", "success");
      setTimeout(() => { window.location.href = "/training"; }, 900);
    } catch (err) {
      toast(err.message, "error", "Could not start demo");
      btn.disabled = false;
      btn.innerHTML = `<svg><use href="#i-play"/></svg>Run full demo`;
    }
  });

  load();
  setInterval(load, 20000);
})();
