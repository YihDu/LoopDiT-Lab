/* LoopDiT-Lab 精简研究展板逻辑（去工程噪声，聚焦科学问题） */
(function () {
  "use strict";

  const RQS = [
    {
      id: "RQ1",
      shortTitle: "等算力下，循环是否优于标准 Dense？",
      shortDesc: "省掉约 1/3 参数的循环结构，在相同训练算力下能否追平甚至超过 12 层标准模型。",
      question: "当训练计算量完全一致时，参数共享的 8 层循环模型能否追平或超越 12 层 Dense 基线？",
      arms: ["BASE-D12", "LOOP-U2", "LOOP-S2", "LOOP-VR", "LOOP-VH"],
      pair: ["BASE-D12", "LOOP-S2"],
      method: "对齐单步训练算力，对比同等计算预算下的生成质量与去噪误差。",
      decision: "若追平或占优，直接以此为起点引入稀疏容量与状态机制；若落后，先定位是优化问题还是容量上限。",
    },
    {
      id: "RQ2",
      shortTitle: "等参数下，用循环换质量是否划算？",
      shortDesc: "参数量完全相同时，多循环一轮带来的生成收益是否值回增加的计算耗时。",
      question: "与同等参数量的 8 层 Dense 模型相比，循环核心换来的质量提升是否值得额外的计算开销？",
      arms: ["BASE-D8", "LOOP-U2", "LOOP-S2"],
      pair: ["BASE-D8", "LOOP-S2"],
      method: "固定物理参数量完全一致，并排记录质量增益与真实算力/耗时代价。",
      decision: "画出“用时间换参数”的真实边界，指导端侧与参数受限场景的设计。",
    },
    {
      id: "RQ3",
      shortTitle: "推理时多循环几轮（K=1..8），质量真会变好吗？",
      shortDesc: "区分固定轮数、可变轮数与不同残差缩放，验证测试时计算外推是否真实成立。",
      question: "训练深度分布与残差缩放规则，如何决定模型在推理阶段把轮数扩展到 K=1..8 时的表现？",
      arms: ["LOOP-S2", "LOOP-VR", "LOOP-VH"],
      pair: ["LOOP-VR", "LOOP-VH"],
      method: "对同一模型分别测试不同推理轮数 K 与缩放策略，区分读出失配与真实收益。",
      decision: "找到能稳定外推的缩放法则，再决定是否加入每轮特化或输入重注。",
    },
    {
      id: "RQ4",
      shortTitle: "循环在哪个去噪阶段有用？能否迁移到多模态？",
      shortDesc: "拆解高噪结构与低噪细节的收益差异，并探索向 MoE / MoT 多模态生成的迁移。",
      question: "循环计算的边际收益集中在高噪结构还是低噪细节？扩展到图文多模态（如 MoT）后规律是否保持？",
      arms: ["噪声区间探针", "MoE / 状态重注", "多模态 MoT 迁移"],
      pair: ["LOOP-S2", "LOOP-VR"],
      method: "按噪声区间拆解每轮误差改善，再逐步接入稀疏容量与多模态双塔结构。",
      decision: "若不同噪声阶段收益分化显著，则转向按噪声自适应分配循环深度的架构。",
    },
  ];

  const ARM_DESC = {
    "BASE-D12": "等算力基准 · 12 层 Dense",
    "BASE-D8": "等参数基准 · 8 层 Dense",
    "LOOP-U2": "共享核心 · 无缩放 (R=2)",
    "LOOP-S2": "共享核心 · 缩放 α=0.5 (R=2)",
    "LOOP-VR": "可变轮数 R∈{1,2,3} · 1/R 缩放",
    "LOOP-VH": "可变轮数 R∈{1,2,3} · 固定 α=0.5",
  };

  const state = {
    data: null,
    view: "overview",
    refId: "BASE-D12",
    candId: "LOOP-S2",
    activeTab: "compute-frontier",
    clickToggle: 0,
  };

  const fmtParams = (n) => (n == null ? "—" : `${(Number(n) / 1e6).toFixed(1)}M`);
  const fmtFlops = (n) => {
    if (n == null) return "—";
    const v = Number(n);
    if (v >= 1e12) return `${(v / 1e12).toFixed(2)} TFLOPs`;
    if (v >= 1e9) return `${(v / 1e9).toFixed(0)} GFLOPs`;
    return `${v.toExponential(2)}`;
  };

  function switchView(v) {
    state.view = v;
    document.querySelectorAll(".view").forEach((el) => el.classList.toggle("active", el.id === `view-${v}`));
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.getAttribute("data-view") === v));
    if (v === "charts" && state.data) renderActiveChart();
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function initNavigation() {
    document.querySelectorAll(".nav-item").forEach((b) =>
      b.addEventListener("click", () => switchView(b.getAttribute("data-view")))
    );
    document.querySelectorAll("[data-jump]").forEach((b) =>
      b.addEventListener("click", () => switchView(b.getAttribute("data-jump")))
    );
  }

  function initTheme() {
    const saved = localStorage.getItem("loopdit-theme") || "light";
    document.documentElement.setAttribute("data-theme", saved);
    const btn = document.getElementById("theme-toggle");
    btn.textContent = saved === "dark" ? "浅色" : "深色";
    btn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("loopdit-theme", next);
      btn.textContent = next === "dark" ? "浅色" : "深色";
      if (state.data && state.view === "charts") renderActiveChart();
    });
  }

  function renderOverview(data) {
    const nodes = data.lineage.nodes || [];
    const runs = data.runs || [];

    document.getElementById("infra-status-line").textContent =
      runs.length > 0 ? `已收录 ${runs.length} 组实验` : "基建就绪 · 待首轮实验";

    document.getElementById("summary-strip").innerHTML = [
      { label: "研究起点", value: "ImageNet-256", sub: "受控潜空间流匹配基准，面向多模态扩展" },
      { label: "首批对照臂", value: `${nodes.length} 组模型`, sub: "覆盖等算力、等参数与可变轮数外推" },
      { label: "当前阶段", value: runs.length > 0 ? `${runs.length} 条记录` : "待启动训练", sub: "预算契约与数值基线已对齐" },
    ]
      .map(
        (s) => `
      <div class="summary-item">
        <div class="summary-label">${s.label}</div>
        <div class="summary-value">${s.value}</div>
        <div class="summary-sub">${s.sub}</div>
      </div>`
      )
      .join("");

    document.getElementById("rq-overview-grid").innerHTML = RQS.map(
      (rq) => `
      <div class="rq-overview-card" data-open-rq="${rq.id}">
        <span class="rq-num">${rq.id}</span>
        <h4>${rq.shortTitle}</h4>
        <p>${rq.shortDesc}</p>
      </div>`
    ).join("");
    document.querySelectorAll("[data-open-rq]").forEach((el) => el.addEventListener("click", () => switchView("rqs")));

    document.getElementById("arms-strip").innerHTML = nodes
      .map((n) => {
        const prof = n.profile || {};
        const isLoop = prof.topology === "sandwich";
        return `
        <div class="arm-mini">
          <div class="arm-mini-top">
            <span class="arm-mini-id">${n.id}</span>
            <span class="tag ${isLoop ? "tag-loop" : "tag-accent"}">${isLoop ? "循环" : "Dense"}</span>
          </div>
          <div class="arm-mini-role">${ARM_DESC[n.id] || ""}</div>
          <div class="arm-mini-nums">${fmtParams(prof.unique_params)} 参数 · 执行 ${prof.mean_executed_blocks} 块</div>
        </div>`;
      })
      .join("");
  }

  function renderRQs() {
    const el = document.getElementById("rq-detail-list");
    el.innerHTML = RQS.map(
      (rq) => `
      <article class="rq-card">
        <div class="rq-card-top">
          <div>
            <span class="rq-num">${rq.id}</span>
            <h3>${rq.shortTitle}</h3>
          </div>
        </div>
        <p class="rq-body">${rq.question}</p>
        <div class="rq-cols">
          <div class="rq-col">
            <div class="rq-col-title">怎么对比</div>
            <p>${rq.method}</p>
          </div>
          <div class="rq-col">
            <div class="rq-col-title">结果如何指导下一步</div>
            <p>${rq.decision}</p>
          </div>
        </div>
        <div class="rq-foot">
          <div class="arm-pills">${rq.arms.map((a) => `<span class="pill">${a}</span>`).join("")}</div>
          <button class="btn-subtle" data-pair-ref="${rq.pair[0]}" data-pair-cand="${rq.pair[1]}" type="button">
            对比 ${rq.pair[0]} vs ${rq.pair[1]} →
          </button>
        </div>
      </article>`
    ).join("");

    el.querySelectorAll("[data-pair-ref]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.refId = btn.getAttribute("data-pair-ref");
        state.candId = btn.getAttribute("data-pair-cand");
        syncSelectors();
        renderLineage(state.data);
        renderComparison();
        switchView("comparator");
      });
    });
  }

  function renderLineage(data) {
    const nodes = data.lineage.nodes || [];
    const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
    const depthOf = (id, s = 0) => (!byId[id] || !byId[id].parent || !byId[byId[id].parent] || s > 8 ? 0 : 1 + depthOf(byId[id].parent, s + 1));

    const el = document.getElementById("lineage-list");
    el.innerHTML = nodes
      .map((n) => {
        const d = depthOf(n.id);
        const prof = n.profile || {};
        const isRef = n.id === state.refId;
        const isCand = n.id === state.candId;
        const badge = isRef
          ? '<span class="tag tag-accent">基准</span>'
          : isCand
          ? '<span class="tag tag-loop">候选</span>'
          : "";
        return `
        <div class="lineage-node ${isRef ? "is-ref" : isCand ? "is-cand" : ""}" data-id="${n.id}" style="margin-left:${Math.min(d, 3) * 14}px">
          <div class="node-top">
            <span class="node-id">${d > 0 ? "↳ " : ""}${n.id}</span>
            ${badge}
          </div>
          <div class="node-meta">${ARM_DESC[n.id] || ""} · ${fmtParams(prof.unique_params)}</div>
        </div>`;
      })
      .join("");

    el.querySelectorAll(".lineage-node").forEach((nodeEl) => {
      nodeEl.addEventListener("click", () => {
        const id = nodeEl.getAttribute("data-id");
        if (state.clickToggle % 2 === 0 && id !== state.refId) state.candId = id;
        else if (id !== state.candId) state.refId = id;
        state.clickToggle += 1;
        syncSelectors();
        renderLineage(state.data);
        renderComparison();
      });
    });
  }

  function syncSelectors() {
    document.getElementById("ref-select").value = state.refId;
    document.getElementById("cand-select").value = state.candId;
  }

  function initSelectors(data) {
    const opts = (data.lineage.nodes || []).map((n) => `<option value="${n.id}">${n.id}</option>`).join("");
    const r = document.getElementById("ref-select");
    const c = document.getElementById("cand-select");
    r.innerHTML = opts;
    c.innerHTML = opts;
    syncSelectors();
    r.addEventListener("change", () => { state.refId = r.value; renderLineage(state.data); renderComparison(); });
    c.addEventListener("change", () => { state.candId = c.value; renderLineage(state.data); renderComparison(); });
    document.getElementById("swap-btn").addEventListener("click", () => {
      [state.refId, state.candId] = [state.candId, state.refId];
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
      barsEl.innerHTML = '<div class="budget-row">请选择两个不同的模型进行对比。</div>';
      tbody.innerHTML = "";
      countEl.textContent = "0 项";
      return;
    }
    const cmp = (state.data.pairwise_comparisons || {})[`${state.refId}__vs__${state.candId}`];
    if (!cmp) return;

    const metrics = [
      { key: "unique_params", label: "参数量", fmt: fmtParams },
      { key: "train_flops_per_update", label: "单步训练算力", fmt: fmtFlops },
      { key: "gen_flops_per_sample", label: "单样本推理算力", fmt: fmtFlops },
    ];
    barsEl.innerHTML = metrics
      .map((m) => {
        const e = (cmp.matched_budgets || {})[m.key] || (cmp.different_budgets || {})[m.key];
        if (!e) return "";
        const pct = (e.rel_diff * 100).toFixed(1);
        const sign = e.rel_diff > 0 ? "+" : "";
        const ratio = e.reference > 0 ? Math.min(100, Math.max(8, (e.candidate / Math.max(e.reference, e.candidate)) * 100)) : 50;
        return `
        <div class="budget-row">
          <div class="budget-row-top">
            <span>${m.label}</span>
            <span class="tag ${e.within_tolerance ? "tag-pass" : "tag-loop"}">${e.within_tolerance ? "已对齐" : "差异"} (${sign}${pct}%)</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${ratio.toFixed(1)}%;background:${e.within_tolerance ? "var(--pass)" : "var(--loop)"}"></div></div>
          <div class="budget-nums">
            <span>${state.refId}: ${m.fmt(e.reference)}</span>
            <span>${state.candId}: ${m.fmt(e.candidate)}</span>
          </div>
        </div>`;
      })
      .join("");

    const diffs = Object.entries(cmp.effective_config_diff || {});
    countEl.textContent = `${diffs.length} 项`;
    tbody.innerHTML = diffs
      .map(([k, v]) => `<tr><td>${k}</td><td class="diff-ref">${JSON.stringify(v.reference)}</td><td class="diff-cand">${JSON.stringify(v.candidate)}</td></tr>`)
      .join("");
  }

  function renderActiveChart() {
    const stage = document.getElementById("chart-stage");
    const titleEl = document.getElementById("chart-title");
    const statusEl = document.getElementById("chart-status");
    const footEl = document.getElementById("chart-footnote");
    const nodes = state.data.lineage.nodes || [];

    if (state.activeTab === "compute-frontier") {
      titleEl.textContent = "参数量 vs. 单步训练算力";
      statusEl.textContent = "理论预算分布";
      const W = 740, H = 290, padL = 62, padR = 30, padT = 26, padB = 44;
      const xs = nodes.map((n) => n.profile.unique_params / 1e6);
      const ys = nodes.map((n) => n.profile.train_flops_per_update / 1e12);
      const minX = Math.floor(Math.min(...xs) - 2), maxX = Math.ceil(Math.max(...xs) + 2);
      const minY = Math.floor(Math.min(...ys) - 1), maxY = Math.ceil(Math.max(...ys) + 1);
      const sx = (x) => padL + ((x - minX) / Math.max(1, maxX - minX)) * (W - padL - padR);
      const sy = (y) => H - padB - ((y - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);
      const seen = {};
      const pts = nodes.map((n) => {
        const px = n.profile.unique_params / 1e6, py = n.profile.train_flops_per_update / 1e12;
        const b = `${px.toFixed(1)}_${py.toFixed(1)}`;
        const i = seen[b] || 0;
        seen[b] = i + 1;
        return { id: n.id, cx: sx(px), cy: sy(py), dx: i * 12, dy: i * -16, isLoop: n.profile.topology === "sandwich" };
      });
      const d12 = nodes.find((n) => n.id === "BASE-D12");
      stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          ${[minY, (minY + maxY) / 2, maxY].map((v) => `<line x1="${padL}" y1="${sy(v)}" x2="${W - padR}" y2="${sy(v)}" stroke="var(--border)" stroke-dasharray="3,3" /><text x="${padL - 8}" y="${sy(v) + 4}" text-anchor="end" fill="var(--ink-faint)" font-family="var(--font-mono)" font-size="11">${v.toFixed(1)}</text>`).join("")}
          ${[minX, (minX + maxX) / 2, maxX].map((v) => `<line x1="${sx(v)}" y1="${padT}" x2="${sx(v)}" y2="${H - padB}" stroke="var(--border)" stroke-dasharray="3,3" /><text x="${sx(v)}" y="${H - padB + 18}" text-anchor="middle" fill="var(--ink-faint)" font-family="var(--font-mono)" font-size="11">${v.toFixed(0)}M</text>`).join("")}
          ${d12 ? `<line x1="${padL}" y1="${sy(d12.profile.train_flops_per_update / 1e12)}" x2="${W - padR}" y2="${sy(d12.profile.train_flops_per_update / 1e12)}" stroke="var(--accent)" stroke-dasharray="5,4" opacity="0.65" />` : ""}
          <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
          ${pts.map((p) => `<circle cx="${p.cx}" cy="${p.cy}" r="6" fill="${p.isLoop ? "var(--loop)" : "var(--accent)"}" stroke="var(--surface)" stroke-width="2" /><text x="${p.cx + 10 + p.dx}" y="${p.cy + 4 + p.dy}" fill="var(--ink)" font-family="var(--font-mono)" font-size="11.5" font-weight="600">${p.id}</text>`).join("")}
          <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--ink-muted)" font-size="11.5">参数量（M）</text>
          <text x="16" y="${(padT + H - padB) / 2}" text-anchor="middle" transform="rotate(-90 16 ${(padT + H - padB) / 2})" fill="var(--ink-muted)" font-size="11.5">训练 TFLOPs / 步</text>
        </svg>`;
      footEl.textContent = "蓝色为 Dense 基线，橙色为循环模型：所有循环臂与 BASE-D12 对齐在相同训练算力线上，参数量减少约 1/3。";
      return;
    }

    if (state.activeTab === "depth-extrap") {
      titleEl.textContent = "推理深度外推（K = 1..8）";
      statusEl.textContent = "等待实测曲线";
      const ks = [1, 2, 3, 4, 6, 8];
      const loopS2 = nodes.find((n) => n.id === "LOOP-S2");
      const refG = loopS2 ? loopS2.profile.gen_flops_per_sample / 1e9 : 605;
      const pts = ks.map((k) => ({ k, g: refG * ((4 + 4 * k) / 12.0) }));
      const W = 740, H = 280, padL = 62, padR = 30, padT = 24, padB = 44;
      const maxG = Math.ceil(Math.max(...pts.map((d) => d.g)) / 200) * 200;
      const sx = (k) => padL + ((k - 1) / 7) * (W - padL - padR);
      const sy = (g) => H - padB - (g / maxG) * (H - padT - padB);
      stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          <line x1="${padL}" y1="${sy(refG)}" x2="${W - padR}" y2="${sy(refG)}" stroke="var(--accent)" stroke-dasharray="5,4" />
          <text x="${W - padR}" y="${sy(refG) - 6}" text-anchor="end" fill="var(--accent)" font-family="var(--font-mono)" font-size="11">BASE-D12 (${refG.toFixed(0)} GFLOPs)</text>
          <polyline fill="none" stroke="var(--loop)" stroke-width="2.2" points="${pts.map((d) => `${sx(d.k)},${sy(d.g)}`).join(" ")}" />
          ${pts.map((d) => `<circle cx="${sx(d.k)}" cy="${sy(d.g)}" r="4.8" fill="var(--loop)" stroke="var(--surface)" stroke-width="2" /><text x="${sx(d.k)}" y="${sy(d.g) - 10}" text-anchor="middle" fill="var(--ink)" font-family="var(--font-mono)" font-size="10.5">${d.g.toFixed(0)}G</text><text x="${sx(d.k)}" y="${H - padB + 18}" text-anchor="middle" fill="var(--ink-faint)" font-family="var(--font-mono)" font-size="11">K=${d.k}</text>`).join("")}
          <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
          <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--ink-muted)" font-size="11.5">推理循环轮数 K</text>
        </svg>`;
      footEl.textContent = "上卡实测后，此处叠加展示各模型随 K 变化的 FID 与去噪误差曲线。";
      return;
    }

    titleEl.textContent = "同初始噪声下的多深度生成对比";
    statusEl.textContent = "待上卡生成";
    stage.innerHTML = `
      <div class="empty-grid-preview">
        <div class="empty-tile"><strong>K = 1</strong></div>
        <div class="empty-tile"><strong>K = 2</strong></div>
        <div class="empty-tile"><strong>K = 4</strong></div>
        <div class="empty-tile"><strong>K = 8</strong></div>
      </div>`;
    footEl.textContent = "训练完成后，同一噪声种子在不同推理轮数 K 下的生成图将并排展示于此。";
  }

  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.activeTab = b.getAttribute("data-tab");
        renderActiveChart();
      });
    });
  }

  async function boot() {
    initNavigation();
    initTheme();
    initTabs();
    renderRQs();
    try {
      const resp = await fetch("data/dashboard.json", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.data = await resp.json();
      renderOverview(state.data);
      initSelectors(state.data);
      renderLineage(state.data);
      renderComparison();
      renderActiveChart();
    } catch (err) {
      document.getElementById("summary-strip").innerHTML = `<div class="summary-item">数据加载失败：${err.message}</div>`;
    }
  }

  boot();
})();
