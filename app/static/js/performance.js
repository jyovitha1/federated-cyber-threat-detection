/* Performance analysis: local baselines vs federated global model */

(function () {
  const CLASSES = ["Normal", "DoS/DDoS", "Port Scan", "Brute Force", "Web Attack", "Bot", "Infiltration"];
  const SHORT = ["Normal", "DoS", "Scan", "Brute", "Web", "Bot", "Infl"];

  function banner(html) {
    setHtml("perfBanner", html);
  }

  function renderKpis(data) {
    const audit = data.audit;
    const comparison = data.comparison || [];
    setHtml("perfAcc", audit ? fmtPct(audit.accuracy, 2) : "-");
    setHtml("perfF1", audit ? fmtPct(audit.f1, 2) : "-");
    setHtml("perfAuc", audit && audit.roc_auc != null ? fmtPct(audit.roc_auc, 2) : "-");
    setHtml("perfAttackRecall", audit && audit.attack_recall != null ? fmtPct(audit.attack_recall, 2) : "-");

    const deltas = comparison.map((c) => c.delta_accuracy).filter((v) => v != null);
    if (deltas.length) {
      const mean = deltas.reduce((a, b) => a + b, 0) / deltas.length;
      setHtml("perfLift", fmtSigned(mean));
      setHtml("perfLiftMeta", `mean across ${deltas.length} silos`);
    } else {
      setHtml("perfLift", "—");
      setHtml("perfLiftMeta", "train local baselines first");
    }
  }

  function renderComparison(comparison) {
    if (!comparison || !comparison.length) {
      destroyChart("comparisonChart");
      chartEmpty("comparisonChart", "Nothing to compare yet", "Train local baselines and a federated model.", "i-chart");
      return;
    }
    chartReady("comparisonChart");
    renderChart("comparisonChart", {
      type: "bar",
      data: {
        labels: comparison.map((c) => c.org_name),
        datasets: [
          {
            label: "Local-only baseline",
            data: comparison.map((c) => c.baseline_accuracy ?? (c.local ? c.local.accuracy : null)),
            backgroundColor: "rgba(167,139,250,.65)",
            borderRadius: 4,
          },
          {
            label: "Federated global",
            data: comparison.map((c) => (c.global ? c.global.accuracy : null)),
            backgroundColor: "rgba(34,211,238,.75)",
            borderRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom" } },
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: "#8296b4", font: { size: 10 } } },
          y: {
            beginAtZero: false, min: 0.5, max: 1,
            grid: { color: "rgba(148,163,184,.07)" }, border: { display: false },
            ticks: { color: "#7387a4", callback: (v) => `${Math.round(v * 100)}%` },
          },
        },
      },
    });
  }

  function renderRounds(rounds) {
    if (!rounds || !rounds.length) {
      destroyChart("perfRoundsChart");
      chartEmpty("perfRoundsChart", "No federated rounds", "Launch a federated run.", "i-refresh");
      return;
    }
    chartReady("perfRoundsChart");
    renderChart("perfRoundsChart", {
      type: "line",
      data: {
        labels: rounds.map((r) => `R${r.round}`),
        datasets: [
          {
            label: "Audit accuracy",
            data: rounds.map((r) => r.global_accuracy),
            borderColor: "#22d3ee",
            backgroundColor: "rgba(34,211,238,.14)",
            fill: true,
          },
          {
            label: "Macro F1",
            data: rounds.map((r) => r.global_f1),
            borderColor: "#a78bfa",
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

  function renderClassF1(audit) {
    const per = (audit && audit.per_class) || {};
    const rows = CLASSES.filter((c) => per[c]);
    if (!rows.length) {
      destroyChart("perfClassChart");
      chartEmpty("perfClassChart", "No per-class metrics", "Complete a federated run.", "i-layers");
      return;
    }
    chartReady("perfClassChart");
    renderChart("perfClassChart", {
      type: "bar",
      data: {
        labels: rows,
        datasets: [{
          label: "F1",
          data: rows.map((c) => per[c].f1),
          backgroundColor: rows.map(classColor),
          borderRadius: 5,
        }],
      },
      options: barOptions(true, {
        plugins: { legend: { display: false } },
        scales: {
          x: {
            beginAtZero: true, max: 1,
            grid: { color: "rgba(148,163,184,.07)" }, border: { display: false },
            ticks: { color: "#7387a4", callback: (v) => `${Math.round(v * 100)}%` },
          },
          y: { grid: { display: false }, border: { display: false }, ticks: { color: "#c3d2e6", font: { size: 10 } } },
        },
      }),
    });
  }

  function renderConfusion(audit) {
    const box = document.getElementById("confusionMatrix");
    const matrix = (audit && audit.confusion) || [];
    if (!matrix.length) {
      box.innerHTML = `<div class="empty-state" style="padding:22px"><strong>No confusion matrix</strong><span>Run federated training to populate server-side audit results.</span></div>`;
      return;
    }
    const max = Math.max(...matrix.flat().filter((v) => Number.isFinite(v)), 1);
    let html = `<div class="confusion-grid"><div class="cell head rowhead" style="background:transparent">true ↓ / pred →</div>`;
    html += SHORT.map((s) => `<div class="cell head">${s}</div>`).join("");
    matrix.forEach((row, i) => {
      html += `<div class="cell head rowhead">${SHORT[i]}</div>`;
      row.forEach((value, j) => {
        const intensity = value ? Math.max(0.15, Math.min(1, value / max)) : 0;
        const color = i === j
          ? `rgba(34,211,238,${intensity * 0.75})`
          : `rgba(244,63,94,${intensity * 0.75})`;
        html += `<div class="cell ${i === j ? "diag" : ""}" style="background:${color};color:${intensity > 0.45 ? "#f8fbff" : "#b9c6da"}">${value || ""}</div>`;
      });
    });
    html += `</div>`;
    box.innerHTML = html;
  }

  function renderComparisonRows(comparison) {
    const tbody = document.getElementById("comparisonRows");
    if (!comparison || !comparison.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted">No evaluations available yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = comparison.map((c) => {
      const local = c.local || {};
      const global = c.global || {};
      const delta = c.delta_accuracy;
      const localAcc = c.baseline_accuracy ?? local.accuracy;
      const localF1 = c.baseline_f1 ?? local.f1;
      return `
        <tr>
          <td><span class="org-row-dot" style="background:${c.color || "#38bdf8"}"></span><span class="strong">${escapeHtml(c.org_name)}</span></td>
          <td class="num">${fmtNum(c.samples || global.samples || local.samples)}</td>
          <td class="num">${fmtPct(localAcc, 2)}</td>
          <td class="num">${fmtPct(localF1, 2)}</td>
          <td class="num" style="color:#a5f3fc">${fmtPct(global.accuracy, 2)}</td>
          <td class="num">${fmtPct(global.f1, 2)}</td>
          <td class="num" style="color:${delta != null && delta >= 0 ? "#6ee7b7" : "#fb7185"}">${delta != null ? fmtSigned(delta, 2) : "-"}</td>
          <td class="num">${fmtPct(global.attack_recall, 2)}</td>
        </tr>`;
    }).join("");
  }

  function renderAudit(audit, run) {
    const box = document.getElementById("auditScorecard");
    if (!audit) {
      box.innerHTML = `<div class="empty-state" style="padding:22px"><strong>No audit evaluation</strong><span>Complete a federated run to evaluate the global model on the server holdout.</span></div>`;
      return;
    }
    const lines = [
      ["Global accuracy", fmtPct(audit.accuracy, 2)],
      ["Macro precision", fmtPct(audit.precision, 2)],
      ["Macro recall", fmtPct(audit.recall, 2)],
      ["Macro F1", fmtPct(audit.f1, 2)],
      ["ROC-AUC (macro)", audit.roc_auc != null ? fmtPct(audit.roc_auc, 2) : "-"],
      ["Attack recall", audit.attack_recall != null ? fmtPct(audit.attack_recall, 2) : "-"],
      ["Cross-entropy loss", audit.loss != null ? Number(audit.loss).toFixed(4) : "—"],
      ["Holdout flows", fmtNum(audit.samples)],
      ["Federated run", run ? `#${run.id} · ${run.rounds_completed} rounds` : "—"],
      ["Evaluated", fmtDateTime(audit.created_at)],
    ];
    box.innerHTML = lines.map(([l, v]) =>
      `<div class="stat-line"><span class="l">${l}</span><span class="v">${v}</span></div>`
    ).join("") + `<div class="analysis-note mt-3"><svg><use href="#i-lock"/></svg><div>The audit holdout is generated separately from every silo and is only used for evaluation, never for training or aggregation.</div></div>`;
  }

  function renderPerClass(audit) {
    const tbody = document.getElementById("perClassRows");
    const per = (audit && audit.per_class) || {};
    const rows = CLASSES.filter((c) => per[c]);
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="muted">No audit class metrics.</td></tr>`;
      return;
    }
    tbody.innerHTML = rows.map((c) => `
      <tr>
        <td>${classPill(c)}</td>
        <td class="num">${fmtPct(per[c].precision)}</td>
        <td class="num">${fmtPct(per[c].recall)}</td>
        <td class="num">${fmtPct(per[c].f1)}</td>
        <td class="num">${fmtNum(per[c].support)}</td>
      </tr>`).join("");
  }

  async function load() {
    try {
      const data = await API.get("/api/performance");
      renderKpis(data);
      if (!data.federated_run) {
        banner(`<div class="analysis-note mb-3" style="border-color:rgba(245,158,11,.25);background:rgba(245,158,11,.06)">
          <svg><use href="#i-info"/></svg>
          <div><strong style="color:#fde68a">No federated run yet.</strong> Complete a FedAvg run to unlock the global model comparison. <a href="/training">Open the FL console →</a></div>
        </div>`);
      } else if (!data.baseline_run) {
        banner(`<div class="analysis-note mb-3">
          <svg><use href="#i-info"/></svg>
          <div><strong style="color:#bae6fd">Local baselines are missing.</strong> The global model is evaluated, but FedAvg lift needs stand-alone silo models. Run the full demo from the <a href="/training">FL console</a>.</div>
        </div>`);
      } else if (data.audit && data.audit.accuracy != null && data.comparison.length) {
        const deltas = data.comparison.map((c) => c.delta_accuracy).filter((v) => v != null);
        if (deltas.length) {
          const better = deltas.filter((d) => d > 0).length;
          banner(`<div class="analysis-note mb-3" style="border-color:rgba(52,211,153,.2);background:rgba(52,211,153,.05)">
            <svg><use href="#i-check"/></svg>
            <div><strong style="color:#a7f3d0">Federated model outperforms local-only training at ${better}/${deltas.length} silos</strong> on the shared audit holdout (mean Δ ${fmtSigned(deltas.reduce((a, b) => a + b, 0) / deltas.length)}).</div>
          </div>`);
        }
      } else {
        banner("");
      }
      renderComparison(data.comparison);
      renderRounds(data.rounds);
      renderClassF1(data.audit);
      renderConfusion(data.audit);
      renderComparisonRows(data.comparison);
      renderAudit(data.audit, data.federated_run);
      renderPerClass(data.audit);
    } catch (err) {
      toast(err.message, "error", "Performance");
    }
  }

  on("perfRefreshBtn", "click", load);
  load();
})();
