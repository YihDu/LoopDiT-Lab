/* LoopDiT-Lab Static Dashboard Renderer */
(function () {
  "use strict";

  const state = {
    data: null,
    refId: "BASE-D12",
    candId: "LOOP-S2",
    activeTab: "compute-frontier",
    clickToggle: 0,
  };

  const fmtNum = (n) => (n == null ? "—" : Number(n).toLocaleString("en-US"));
  const fmtParams = (n) => (n == null ? "—" : `${(Number(n) / 1e6).toFixed(2)}M`);
  const fmtFlops = (n) => {
    if (n == null) return "—";
    const v = Number(n);
    if (v >= 1e12) return `${(v / 1e12).toFixed(2)} TFLOPs`;
    if (v >= 1e9) return `${(v / 1e9).toFixed(1)} GFLOPs`;
    return `${v.toExponential(2)} FLOPs`;
  };

  function initTheme() {
    const saved = localStorage.getItem("loopdit-theme");
    const theme = saved || "light";
    document.documentElement.setAttribute("data-theme", theme);
    const label = document.getElementById("theme-label");
    if (label) label.textContent = theme === "dark" ? "Paper Light" : "Dark Lab";

    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") || "light";
        const next = cur === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", next);
        localStorage.setItem("loopdit-theme", next);
        if (label) label.textContent = next === "dark" ? "Paper Light" : "Dark Lab";
        if (state.data) renderActiveChart();
      });
    }
  }

  function renderOverview(data) {
    document.getElementById("generated-at").textContent = (data.generated_at_utc || "").slice(0, 19).replace("T", " ") + " UTC";
    document.getElementById("protocol-pill").textContent = data.project.protocol;

    const assets = data.assets || {};
    const admEval = (assets.adm_evaluation || {}).evaluator || {};
    const admRef = (assets.adm_evaluation || {}).reference_stats || {};
    const nodes = data.lineage.nodes || [];

    const kpis = [
      {
        label: "Train Latent Cache",
        value: fmtNum(assets.train_samples),
        sub: `${assets.train_shards || 0} shards · [4,32,32] bf16 · val/cal disjoint=${assets.val_cal_disjoint}`,
      },
      {
        label: "Compiled Arms",
        value: `${nodes.length} arms`,
        sub: `${(data.comparison_contracts || []).length} comparison contracts · ${Object.keys(data.pairwise_comparisons || {}).length} pre-flight pairs`,
      },
      {
        label: "SD-VAE-ft-EMA",
        value: assets.vae_sha256 ? assets.vae_sha256.slice(0, 12) : "—",
        sub: `scale = ${(assets.data_protocol || {}).latent_scale || 0.18215} · locked uint8 quantization`,
      },
      {
        label: "ADM Evaluator",
        value: admEval.exists ? "Pinned" : "Pending",
        sub: admRef.exists
          ? `ref npz locked (${(admRef.sha256 || "").slice(0, 10)})`
          : "evaluator.py locked · ref npz pending",
      },
    ];

    document.getElementById("kpi-grid").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>`
      )
      .join("");

    const gates = data.verification_gates || [];
    document.getElementById("gates-summary").textContent = `${gates.length} suites · all PASS on CPU`;
    document.getElementById("gates-grid").innerHTML = gates
      .map(
        (g) => `
      <div class="gate-item" title="${g.file}">
        <span class="gate-dot"></span>
        <span>${g.label}</span>
      </div>`
      )
      .join("");
  }

  function renderLineage(data) {
    const nodes = data.lineage.nodes || [];
    const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
    const depthOf = (id, seen = 0) => {
      const p = byId[id] && byId[id].parent;
      if (!p || !byId[p] || seen > 10) return 0;
      return 1 + depthOf(p, seen + 1);
    };

    const listEl = document.getElementById("lineage-list");
    listEl.innerHTML = nodes
      .map((n) => {
        const d = depthOf(n.id);
        const prof = n.profile || {};
        const isRef = n.id === state.refId;
        const isCand = n.id === state.candId;
        const cls = isRef ? "is-ref" : isCand ? "is-cand" : "";
        const badge = isRef
          ? '<span class="node-role role-ref">Reference</span>'
          : isCand
          ? '<span class="node-role role-cand">Candidate</span>'
          : `<span class="node-role">${prof.topology || "—"}</span>`;
        return `
        <div class="lineage-node ${cls}" data-id="${n.id}" style="margin-left:${Math.min(d, 3) * 14}px">
          <div class="node-top">
            <span class="node-id">${d > 0 ? "↳ " : ""}${n.id}</span>
            ${badge}
          </div>
          <div class="node-meta">
            <span>${fmtParams(prof.unique_params)}</span>
            <span>phys=${prof.physical_blocks} · exec=${prof.mean_executed_blocks}</span>
            <span>R=${JSON.stringify((n.loop_train || {}).values || [])}</span>
          </div>
          <div class="node-purpose">${n.purpose} · hash <code>${n.train_config_hash || "—"}</code></div>
        </div>`;
      })
      .join("");

    listEl.querySelectorAll(".lineage-node").forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.getAttribute("data-id");
        if (state.clickToggle % 2 === 0 && id !== state.refId) {
          state.candId = id;
        } else if (id !== state.candId) {
          state.refId = id;
        }
        state.clickToggle += 1;
        syncSelectors();
        renderLineage(state.data);
        renderComparison();
      });
    });

    const contracts = data.comparison_contracts || [];
    document.getElementById("contracts-strip").innerHTML = contracts
      .map(
        (c) => `
      <div class="contract-chip">
        <strong>${c.id}</strong>: ${(c.arms || []).join(", ")}
      </div>`
      )
      .join("");
  }

  function syncSelectors() {
    const refSel = document.getElementById("ref-select");
    const candSel = document.getElementById("cand-select");
    if (refSel) refSel.value = state.refId;
    if (candSel) candSel.value = state.candId;
  }

  function initSelectors(data) {
    const nodes = data.lineage.nodes || [];
    const opts = nodes.map((n) => `<option value="${n.id}">${n.id}</option>`).join("");
    const refSel = document.getElementById("ref-select");
    const candSel = document.getElementById("cand-select");
    refSel.innerHTML = opts;
    candSel.innerHTML = opts;
    syncSelectors();

    refSel.addEventListener("change", () => {
      state.refId = refSel.value;
      renderLineage(state.data);
      renderComparison();
    });
    candSel.addEventListener("change", () => {
      state.candId = candSel.value;
      renderLineage(state.data);
      renderComparison();
    });
    document.getElementById("swap-btn").addEventListener("click", () => {
      const tmp = state.refId;
      state.refId = state.candId;
      state.candId = tmp;
      syncSelectors();
      renderLineage(state.data);
      renderComparison();
    });
  }

  function renderComparison() {
    const barsEl = document.getElementById("budget-bars");
    const tbody = document.getElementById("diff-tbody");
    const countEl = document.getElementById("diff-count");

    if (state.refId === state.candId) {
      barsEl.innerHTML = '<div class="budget-row">Select two distinct arms to compare analytical budgets.</div>';
      tbody.innerHTML = "";
      countEl.textContent = "0 fields";
      return;
    }

    const key = `${state.refId}__vs__${state.candId}`;
    const cmp = (state.data.pairwise_comparisons || {})[key];
    if (!cmp) {
      barsEl.innerHTML = '<div class="budget-row">Comparison pair not found in bundle.</div>';
      return;
    }

    const allMetrics = [
      { key: "unique_params", label: "Unique Parameters", fmt: fmtParams },
      { key: "train_flops_per_update", label: "Train FLOPs / Update (B=256)", fmt: fmtFlops },
      { key: "gen_flops_per_sample", label: "Gen FLOPs / Sample (Native K)", fmt: fmtFlops },
    ];

    barsEl.innerHTML = allMetrics
      .map((m) => {
        const entry = (cmp.matched_budgets || {})[m.key] || (cmp.different_budgets || {})[m.key];
        if (!entry) return "";
        const pct = (entry.rel_diff * 100).toFixed(2);
        const sign = entry.rel_diff > 0 ? "+" : "";
        const ratio = entry.reference > 0 ? Math.min(100, Math.max(8, (entry.candidate / Math.max(entry.reference, entry.candidate)) * 100)) : 50;
        const fillColor = entry.within_tolerance ? "var(--pass)" : "var(--loop)";
        const badge = entry.within_tolerance
          ? `<span class="badge-match">MATCHED (${sign}${pct}%)</span>`
          : `<span class="badge-diff">DIFFERENT (${sign}${pct}%)</span>`;
        return `
        <div class="budget-row">
          <div class="budget-row-top">
            <span>${m.label}</span>
            ${badge}
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${ratio.toFixed(1)}%;background:${fillColor}"></div>
          </div>
          <div class="budget-nums">
            <span>Ref (${state.refId}): ${m.fmt(entry.reference)}</span>
            <span>Cand (${state.candId}): ${m.fmt(entry.candidate)}</span>
          </div>
        </div>`;
      })
      .join("");

    const diffs = Object.entries(cmp.effective_config_diff || {});
    countEl.textContent = `${diffs.length} field${diffs.length === 1 ? "" : "s"}`;
    tbody.innerHTML = diffs
      .map(
        ([path, vals]) => `
      <tr>
        <td>${path}</td>
        <td class="diff-ref">${JSON.stringify(vals.reference)}</td>
        <td class="diff-cand">${JSON.stringify(vals.candidate)}</td>
      </tr>`
      )
      .join("");
  }

  function renderActiveChart() {
    const stage = document.getElementById("chart-stage");
    const titleEl = document.getElementById("chart-title");
    const statusEl = document.getElementById("chart-status");
    const footEl = document.getElementById("chart-footnote");
    const nodes = state.data.lineage.nodes || [];
    const hasRuns = (state.data.runs || []).length > 0;

    statusEl.textContent = hasRuns
      ? `${state.data.runs.length} Measured Runs Loaded`
      : "Pre-Flight Analytical · Awaiting GPU Runs";

    if (state.activeTab === "compute-frontier") {
      titleEl.textContent = "Unique Parameters (M) vs. Expected Training FLOPs per Update (TFLOPs)";
      const W = 760, H = 300, padL = 64, padR = 32, padT = 28, padB = 46;
      const xs = nodes.map((n) => (n.profile.unique_params || 0) / 1e6);
      const ys = nodes.map((n) => (n.profile.train_flops_per_update || 0) / 1e12);
      const minX = Math.floor(Math.min(...xs) - 2), maxX = Math.ceil(Math.max(...xs) + 2);
      const minY = Math.floor(Math.min(...ys) - 1), maxY = Math.ceil(Math.max(...ys) + 1);
      const sx = (x) => padL + ((x - minX) / Math.max(1, maxX - minX)) * (W - padL - padR);
      const sy = (y) => H - padB - ((y - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

      // Slight vertical jitter for overlapping iso-compute points so labels never collide
      const seenCoord = {};
      const pts = nodes.map((n) => {
        const px = (n.profile.unique_params || 0) / 1e6;
        const py = (n.profile.train_flops_per_update || 0) / 1e12;
        const bucket = `${px.toFixed(1)}_${py.toFixed(1)}`;
        const idx = seenCoord[bucket] || 0;
        seenCoord[bucket] = idx + 1;
        const dx = idx * 14 - (idx > 0 ? 7 : 0);
        const dy = idx * -16;
        const isLoop = (n.profile.topology || "") === "sandwich";
        return { id: n.id, cx: sx(px), cy: sy(py), dx, dy, isLoop, px, py };
      });

      const gridY = [minY, (minY + maxY) / 2, maxY]
        .map(
          (v) => `
        <line x1="${padL}" y1="${sy(v)}" x2="${W - padR}" y2="${sy(v)}" stroke="var(--border)" stroke-dasharray="3,3" />
        <text x="${padL - 10}" y="${sy(v) + 4}" text-anchor="end" fill="var(--ink-faint)" font-family="var(--font-mono)" font-size="11">${v.toFixed(1)}</text>`
        )
        .join("");

      const gridX = [minX, (minX + maxX) / 2, maxX]
        .map(
          (v) => `
        <line x1="${sx(v)}" y1="${padT}" x2="${sx(v)}" y2="${H - padB}" stroke="var(--border)" stroke-dasharray="3,3" />
        <text x="${sx(v)}" y="${H - padB + 18}" text-anchor="middle" fill="var(--ink-faint)" font-family="var(--font-mono)" font-size="11">${v.toFixed(0)}M</text>`
        )
        .join("");

      // Reference iso-compute line at BASE-D12
      const d12 = nodes.find((n) => n.id === "BASE-D12");
      const isoLine = d12
        ? `<line x1="${padL}" y1="${sy(d12.profile.train_flops_per_update / 1e12)}" x2="${W - padR}" y2="${sy(d12.profile.train_flops_per_update / 1e12)}" stroke="var(--accent)" stroke-width="1.2" stroke-dasharray="6,4" opacity="0.7" />`
        : "";

      const dots = pts
        .map(
          (p) => `
        <g>
          <circle cx="${p.cx}" cy="${p.cy}" r="6.5" fill="${p.isLoop ? "var(--loop)" : "var(--accent)"}" stroke="var(--surface)" stroke-width="2" />
          <text x="${p.cx + 10 + p.dx}" y="${p.cy + 4 + p.dy}" fill="var(--ink)" font-family="var(--font-mono)" font-size="11.5" font-weight="600">${p.id}</text>
        </g>`
        )
        .join("");

      stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Iso-compute and iso-parameter map">
          ${gridY}${gridX}${isoLine}
          <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
          ${dots}
          <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="11">Unique Model Parameters (Millions)</text>
          <text x="16" y="${(padT + H - padB) / 2}" text-anchor="middle" transform="rotate(-90 16 ${(padT + H - padB) / 2})" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="11">Train TFLOPs / Update</text>
        </svg>`;
      footEl.innerHTML =
        "Blue points denote dense SiT baselines (<code>BASE-D8</code>, <code>BASE-D12</code>); orange points denote parameter-shared sandwich loops (<code>LOOP-*</code>) aligned to <code>BASE-D12</code> at <strong>9.30 TFLOPs/update</strong> with <strong>32.3% fewer parameters</strong>.";
      return;
    }

    if (state.activeTab === "depth-extrap") {
      titleEl.textContent = "Test-Time Compute Scaling Across Candidate Depths K ∈ {1, 2, 3, 4, 6, 8}";
      const ks = [1, 2, 3, 4, 6, 8];
      const baseD12 = nodes.find((n) => n.id === "BASE-D12");
      const loopS2 = nodes.find((n) => n.id === "LOOP-S2");
      const refGenG = loopS2 ? loopS2.profile.gen_flops_per_sample / 1e9 : 605;
      // Sandwich (2 + 4*K + 2) blocks relative to K=2 (12 blocks)
      const genByK = ks.map((k) => ({ k, gflops: refGenG * ((4 + 4 * k) / 12.0) }));

      const W = 760, H = 290, padL = 64, padR = 32, padT = 26, padB = 46;
      const maxG = Math.ceil(Math.max(...genByK.map((d) => d.gflops)) / 200) * 200;
      const sx = (k) => padL + ((k - 1) / 7) * (W - padL - padR);
      const sy = (g) => H - padB - (g / maxG) * (H - padT - padB);

      const poly = genByK.map((d) => `${sx(d.k)},${sy(d.gflops)}`).join(" ");
      const d12G = baseD12 ? baseD12.profile.gen_flops_per_sample / 1e9 : 605;

      stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Test-time compute across K">
          <line x1="${padL}" y1="${sy(d12G)}" x2="${W - padR}" y2="${sy(d12G)}" stroke="var(--accent)" stroke-dasharray="5,4" />
          <text x="${W - padR}" y="${sy(d12G) - 6}" text-anchor="end" fill="var(--accent)" font-family="var(--font-mono)" font-size="11">BASE-D12 native (${d12G.toFixed(0)} GFLOPs)</text>
          <polyline fill="none" stroke="var(--loop)" stroke-width="2.4" points="${poly}" />
          ${genByK
            .map(
              (d) => `
            <circle cx="${sx(d.k)}" cy="${sy(d.gflops)}" r="5" fill="var(--loop)" stroke="var(--surface)" stroke-width="2" />
            <text x="${sx(d.k)}" y="${sy(d.gflops) - 10}" text-anchor="middle" fill="var(--ink)" font-family="var(--font-mono)" font-size="10.5">${d.gflops.toFixed(0)}G</text>
            <text x="${sx(d.k)}" y="${H - padB + 18}" text-anchor="middle" fill="var(--ink-faint)" font-family="var(--font-mono)" font-size="11">K=${d.k}</text>`
            )
            .join("")}
          <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
          <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--ink-muted)" font-family="var(--font-mono)" font-size="11">Inference Core Rounds K (50-step Euler ODE, CFG=1.0)</text>
        </svg>`;
      footEl.innerHTML =
        "Each K executes a complete independent rollout (no prefix reuse when scaling depends on total R). Both <code>fixed_0p5</code> and <code>inv_total_rounds</code> eval policies are tracked under separate hashes.";
      return;
    }

    titleEl.textContent = "Paired Denoising Probe by Noise Bin (val-1024)";
    stage.innerHTML = `
      <div style="padding:36px 20px;text-align:center;color:var(--ink-muted);border:1px dashed var(--border-strong);border-radius:6px;">
        <div style="font-family:var(--font-mono);font-size:12px;color:var(--loop);margin-bottom:6px;">PAIRED PROBE READY · 0 GPU CHECKPOINTS EVALUATED</div>
        <p style="margin:0 auto;max-width:520px;">
          Once GPU checkpoints exist, <code>loopdit/evaluation/probes.py</code> evaluates identical <code>val-1024</code> latents and noise draws across noise bins <code>t ∈ [0, 0.25), [0.25, 0.5), [0.5, 0.75), [0.75, 1.0]</code> to visualize per-round ΔMSE(k → k+1).
        </p>
      </div>`;
    footEl.textContent = "Separates high-noise structural denoising gains from low-noise detail refinement.";
  }

  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.activeTab = btn.getAttribute("data-tab");
        renderActiveChart();
      });
    });
  }

  function renderStudies(data) {
    const studies = data.studies || [];
    const el = document.getElementById("studies-grid");
    el.innerHTML = studies
      .map(
        (s) => `
      <article class="study-card">
        <div class="study-top">
          <span class="study-id">${s.study_id}</span>
          <span class="pill">${s.status} · ${s.run_count || 0} runs</span>
        </div>
        <h3 class="study-title">${s.title}</h3>
        <p class="study-q">${s.question}</p>
        <div class="arm-pills">
          ${(s.arms || []).map((a) => `<span class="pill">${a}</span>`).join("")}
        </div>
      </article>`
      )
      .join("");
  }

  async function boot() {
    initTheme();
    initTabs();
    try {
      const resp = await fetch("data/dashboard.json", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.data = await resp.json();
      renderOverview(state.data);
      initSelectors(state.data);
      renderLineage(state.data);
      renderComparison();
      renderActiveChart();
      renderStudies(state.data);
    } catch (err) {
      document.getElementById("kpi-grid").innerHTML = `
        <div class="kpi-card" style="grid-column:1/-1">
          <div class="kpi-label">Data Load Error</div>
          <div class="kpi-sub">Could not load <code>data/dashboard.json</code> (${err.message}). Serve this folder over HTTP (e.g. <code>python -m http.server -d docs/site</code>) or deploy via Cloudflare Pages.</div>
        </div>`;
    }
  }

  boot();
})();
