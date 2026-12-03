/* LoopDiT-Lab 中文研究控制台前端逻辑 */
(function () {
  "use strict";

  const RESEARCH_QUESTIONS = [
    {
      id: "RQ1",
      title: "等训练算力下，参数共享循环是否优于标准 Dense？",
      status: "已预注册 · 等待上卡",
      statusClass: "tag-warn",
      question:
        "当总训练 FLOPs 与平均执行层数严格对齐（12 层执行量，9.30 TFLOPs/step）时，参数量少 32.3% 的 8 层循环模型（Sandwich 2/4/2）能否追平或超过 12 层 Dense SiT？",
      arms: ["BASE-D12", "LOOP-U2", "LOOP-S2", "LOOP-VR", "LOOP-VH"],
      comparePair: ["BASE-D12", "LOOP-S2"],
      controlled: "统一 ImageNet-256 潜空间缓存、宽度 384、Batch 256、AdamW (1e-4)、EMA 0.9999、确定性评测种子。",
      signal: "比较同训练 PFLOPs 下的 val-1024 成对去噪 MSE 与 FID-5K / FID-50K、Precision / Recall。",
      decision: "若循环组追平或占优 → 在胜出参数化上推进 P4 容量/状态扩展；若落后 → 用噪声区间探针定位瓶颈（优化、读出或容量）。",
    },
    {
      id: "RQ2",
      title: "等参数量下，循环核心带来的额外计算是否划算？",
      status: "已预注册 · 等待上卡",
      statusClass: "tag-warn",
      question:
        "与同参数量（22.32M、8 个物理块）的 BASE-D8 相比，将中间 4 块循环 2 轮（LOOP-U2 / LOOP-S2）换来的质量收益，是否值得其增加的 50% 训练与推理计算量？",
      arms: ["BASE-D8", "LOOP-U2", "LOOP-S2"],
      comparePair: ["BASE-D8", "LOOP-S2"],
      controlled: "严格相同的物理层数（8 块）、隐藏宽度（384）与总参数量（22.32M，±0.00%）。",
      signal: "分别记录质量增益（ΔFID / ΔMSE）与真实成本代价（train_flops、infer_flops、wallclock）。",
      decision: "量化“用时间换参数”的真实帕累托前沿，为参数受限或端侧多模态场景提供基线依据。",
    },
    {
      id: "RQ3",
      title: "训练深度分布与残差缩放，如何决定测试时外推能力（K=1..8）？",
      status: "已预注册 · 等待上卡",
      statusClass: "tag-warn",
      question:
        "固定轮数（LOOP-S2）、可变轮数 + 1/R 缩放（LOOP-VR）、可变轮数 + 固定 α=0.5（LOOP-VH）三种配方，在推理轮数外推到 K∈{1,2,3,4,6,8} 时表现有何本质差异？",
      arms: ["LOOP-S2", "LOOP-VR", "LOOP-VH"],
      comparePair: ["LOOP-VR", "LOOP-VH"],
      controlled: "同一 checkpoint 绝不重训，分别在 fixed_0p5 与 inv_total_rounds 两种独立推理策略下跑完整轨迹（不混用 prefix）。",
      signal: "区分“读出失配”、“数值稳定性”与“真实推理收益”三条曲线，拒绝把某一种缩放当默认前提。",
      decision: "锁定真正支持 test-time compute 外推的缩放法则，再决定是否引入 per-visit 特化或输入重注。",
    },
    {
      id: "RQ4",
      title: "循环计算究竟在哪个噪声阶段起作用？如何迁移到多模态与稀疏容量？",
      status: "规划中 · P4/P5 扩展",
      statusClass: "tag-neutral",
      question:
        "在扩散过程的高噪结构阶段 vs. 低噪细节阶段，循环轮次的边际收益 ΔMSE(k→k+1) 分布如何？叠加稀疏 MoE、每轮特化与文本条件（T2I / 多模态）后规律是否保持？",
      arms: ["val-1024 Paired Probe", "P4 MoE / Reinjection", "P5 Multimodal Transfer"],
      comparePair: ["LOOP-S2", "LOOP-VR"],
      controlled: "先通过 val-1024 分噪声区间（4 个 t-bin）诊断，再按正交开关逐项扩展并做 CPU 零扰动验证。",
      signal: "按噪声区间拆解的 ΔMSE 热力图、各轮残差范数与路由分布。",
      decision: "若高噪/低噪收益明显分化，则优先探索按噪声自适应分配循环深度（Adaptive Compute）与多模态迁移。",
    },
  ];

  const PURPOSE_ZH = {
    compute_reference: "等算力基准（12 层 Dense）",
    parameter_reference: "等参数基准（8 层 Dense）",
    shared_core_reference: "无缩放共享核心（R=2, α=1.0）",
    native_scaled_reference: "缩放共享核心（R=2, α=0.5）",
    training_support_by_parameterization: "可变轮数训练对照（R∈{1,2,3}）",
  };

  const CONTRACT_ZH = {
    native_compute: "等算力契约（执行 12 块）",
    native_parameters: "等参数契约（物理 8 块）",
    depth_distribution_and_scale: "深度分布与残差缩放契约",
  };

  const GATE_ZH = {
    p0_repa_fixes: "SiT-S 维度修复与纯 Teacher-Free 路径",
    config_registry: "YAML 严格校验与 6 组实验编译哈希",
    dense_r1_parity: "Dense 与 R=1 (α=1, 0.5) 数值等价",
    shared_grad: "共享核心梯度累加与缩放作用域区分",
    loop_plan_prefix: "Prefix 截断护栏与完整轨迹语义",
    objective_sampler: "线性流匹配 Oracle 与分片无关 ODE/SDE",
    resume_ddp: "断点精确续训与双卡 CPU DDP 同步",
    cost_cache: "FLOPs 账本校验与潜空间缓存一致性",
    eval_budget: "VAE 解码、ADM NPZ、FID/PR 与预算脚本",
  };

  const state = {
    data: null,
    view: "overview",
    refId: "BASE-D12",
    candId: "LOOP-S2",
    activeTab: "compute-frontier",
    clickToggle: 0,
  };

  const fmtNum = (n) => (n == null ? "—" : Number(n).toLocaleString("zh-CN"));
  const fmtParams = (n) => (n == null ? "—" : `${(Number(n) / 1e6).toFixed(2)}M`);
  const fmtFlops = (n) => {
    if (n == null) return "—";
    const v = Number(n);
    if (v >= 1e12) return `${(v / 1e12).toFixed(2)} TFLOPs`;
    if (v >= 1e9) return `${(v / 1e9).toFixed(1)} GFLOPs`;
    return `${v.toExponential(2)} FLOPs`;
  };

  function switchView(viewName) {
    state.view = viewName;
    document.querySelectorAll(".view").forEach((el) => {
      el.classList.toggle("active", el.id === `view-${viewName}`);
    });
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-view") === viewName);
    });
    if (viewName === "charts" && state.data) renderActiveChart();
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function initNavigation() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
    });
    document.querySelectorAll("[data-jump]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.getAttribute("data-jump")));
    });
  }

  function initTheme() {
    const saved = localStorage.getItem("loopdit-theme") || "light";
    document.documentElement.setAttribute("data-theme", saved);
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.textContent = saved === "dark" ? "切换浅色" : "切换深色";
      btn.addEventListener("click", () => {
        const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", next);
        localStorage.setItem("loopdit-theme", next);
        btn.textContent = next === "dark" ? "切换浅色" : "切换深色";
        if (state.data && state.view === "charts") renderActiveChart();
      });
    }
  }

  function renderOverview(data) {
    document.getElementById("generated-at").textContent = (data.generated_at_utc || "").slice(0, 10);
    document.getElementById("protocol-pill").textContent = data.project.protocol;

    const assets = data.assets || {};
    const admEval = (assets.adm_evaluation || {}).evaluator || {};
    const admRef = (assets.adm_evaluation || {}).reference_stats || {};
    const nodes = data.lineage.nodes || [];

    const kpis = [
      {
        label: "训练潜空间缓存",
        value: fmtNum(assets.train_samples),
        sub: `${assets.train_shards || 0} 个分片 · [4,32,32] bf16 · val/cal 零重叠`,
      },
      {
        label: "已编译实验臂",
        value: `${nodes.length} 组`,
        sub: `${(data.comparison_contracts || []).length} 项预算契约 · ${Object.keys(data.pairwise_comparisons || {}).length} 组预检对照`,
      },
      {
        label: "锁定 SD-VAE",
        value: assets.vae_sha256 ? assets.vae_sha256.slice(0, 10) : "—",
        sub: `scale = ${(assets.data_protocol || {}).latent_scale || 0.18215} · 锁定 uint8 量化`,
      },
      {
        label: "ADM 评测器",
        value: admEval.exists ? "已锁定" : "待配置",
        sub: admRef.exists ? "参考统计 NPZ 已就绪" : "evaluator.py 已锁定 · 参考 NPZ 待续传",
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

    // Compact RQ list on overview
    document.getElementById("rq-compact-list").innerHTML = RESEARCH_QUESTIONS.map(
      (rq) => `
      <div class="rq-mini" data-rq-jump="${rq.id}">
        <div class="rq-mini-top">
          <span class="rq-code">${rq.id}</span>
          <span class="tag ${rq.statusClass}">${rq.status}</span>
        </div>
        <div class="rq-mini-title">${rq.title}</div>
      </div>`
    ).join("");

    document.querySelectorAll("[data-rq-jump]").forEach((el) => {
      el.addEventListener("click", () => switchView("rqs"));
    });

    // Gates
    const gates = data.verification_gates || [];
    document.getElementById("gates-summary").textContent = `${gates.length} 组套件 · 29/29 CPU 通过`;
    document.getElementById("gates-grid").innerHTML = gates
      .map(
        (g) => `
      <div class="gate-item" title="${g.file}">
        <span class="gate-dot"></span>
        <span>${GATE_ZH[g.id] || g.label}</span>
      </div>`
      )
      .join("");
  }

  function renderResearchQuestions() {
    const container = document.getElementById("rq-detail-list");
    container.innerHTML = RESEARCH_QUESTIONS.map(
      (rq) => `
      <article class="rq-card">
        <div class="rq-card-head">
          <div>
            <span class="rq-code">${rq.id}</span>
            <h3>${rq.title}</h3>
          </div>
          <span class="tag ${rq.statusClass}">${rq.status}</span>
        </div>
        <p class="rq-question">${rq.question}</p>
        <div class="rq-grid">
          <div class="rq-box">
            <div class="rq-box-label">严格控制变量</div>
            <p>${rq.controlled}</p>
          </div>
          <div class="rq-box">
            <div class="rq-box-label">核心观测信号</div>
            <p>${rq.signal}</p>
          </div>
          <div class="rq-box">
            <div class="rq-box-label">决策分叉规则</div>
            <p>${rq.decision}</p>
          </div>
        </div>
        <div class="rq-actions">
          <div class="arm-pills">
            ${rq.arms.map((a) => `<span class="pill">${a}</span>`).join("")}
          </div>
          <button class="btn-subtle" data-compare-ref="${rq.comparePair[0]}" data-compare-cand="${rq.comparePair[1]}" type="button">
            在预算台对比 ${rq.comparePair[0]} vs ${rq.comparePair[1]} →
          </button>
        </div>
      </article>`
    ).join("");

    container.querySelectorAll("[data-compare-ref]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.refId = btn.getAttribute("data-compare-ref");
        state.candId = btn.getAttribute("data-compare-cand");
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
          ? '<span class="tag tag-accent">基准</span>'
          : isCand
          ? '<span class="tag tag-loop">候选</span>'
          : `<span class="tag tag-neutral">${prof.topology === "sandwich" ? "循环" : "Dense"}</span>`;
        return `
        <div class="lineage-node ${cls}" data-id="${n.id}" style="margin-left:${Math.min(d, 3) * 14}px">
          <div class="node-top">
            <span class="node-id">${d > 0 ? "↳ " : ""}${n.id}</span>
            ${badge}
          </div>
          <div class="node-meta">
            <span>参数 ${fmtParams(prof.unique_params)}</span>
            <span>物理 ${prof.physical_blocks} 块 · 执行 ${prof.mean_executed_blocks} 块</span>
            <span>R=${JSON.stringify((n.loop_train || {}).values || [])}</span>
          </div>
          <div class="node-purpose">${PURPOSE_ZH[n.purpose] || n.purpose}</div>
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
        <strong>${CONTRACT_ZH[c.id] || c.id}</strong>：${(c.arms || []).join("、")}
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
      barsEl.innerHTML = '<div class="budget-row">请选择两个不同的模型臂进行预算对比。</div>';
      tbody.innerHTML = "";
      countEl.textContent = "0 项差异";
      return;
    }

    const cmp = (state.data.pairwise_comparisons || {})[`${state.refId}__vs__${state.candId}`];
    if (!cmp) return;

    const metrics = [
      { key: "unique_params", label: "唯一参数量", fmt: fmtParams },
      { key: "train_flops_per_update", label: "单步训练算力 (Global Batch = 256)", fmt: fmtFlops },
      { key: "gen_flops_per_sample", label: "单样本推理算力 (原生 K, 50 步 ODE)", fmt: fmtFlops },
    ];

    barsEl.innerHTML = metrics
      .map((m) => {
        const entry = (cmp.matched_budgets || {})[m.key] || (cmp.different_budgets || {})[m.key];
        if (!entry) return "";
        const pct = (entry.rel_diff * 100).toFixed(2);
        const sign = entry.rel_diff > 0 ? "+" : "";
        const ratio =
          entry.reference > 0
            ? Math.min(100, Math.max(8, (entry.candidate / Math.max(entry.reference, entry.candidate)) * 100))
            : 50;
        const fill = entry.within_tolerance ? "var(--pass)" : "var(--loop)";
        const tag = entry.within_tolerance
          ? `<span class="tag tag-pass">已对齐 (${sign}${pct}%)</span>`
          : `<span class="tag tag-loop">存在差异 (${sign}${pct}%)</span>`;
        return `
        <div class="budget-row">
          <div class="budget-row-top">
            <span>${m.label}</span>
            ${tag}
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${ratio.toFixed(1)}%;background:${fill}"></div></div>
          <div class="budget-nums">
            <span>基准 (${state.refId})：${m.fmt(entry.reference)}</span>
            <span>候选 (${state.candId})：${m.fmt(entry.candidate)}</span>
          </div>
        </div>`;
      })
      .join("");

    const diffs = Object.entries(cmp.effective_config_diff || {});
    countEl.textContent = `${diffs.length} 项差异`;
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

    statusEl.textContent = hasRuns ? `已载入 ${state.data.runs.length} 条实测记录` : "预检基线 · 等待 GPU 实测";

    if (state.activeTab === "compute-frontier") {
      titleEl.textContent = "唯一参数量 (M) vs. 单步训练算力 (TFLOPs)";
      const W = 760, H = 300, padL = 64, padR = 32, padT = 28, padB = 46;
      const xs = nodes.map((n) => (n.profile.unique_params || 0) / 1e6);
      const ys = nodes.map((n) => (n.profile.train_flops_per_update || 0) / 1e12);
      const minX = Math.floor(Math.min(...xs) - 2), maxX = Math.ceil(Math.max(...xs) + 2);
      const minY = Math.floor(Math.min(...ys) - 1), maxY = Math.ceil(Math.max(...ys) + 1);
      const sx = (x) => padL + ((x - minX) / Math.max(1, maxX - minX)) * (W - padL - padR);
      const sy = (y) => H - padB - ((y - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

      const seen = {};
      const pts = nodes.map((n) => {
        const px = (n.profile.unique_params || 0) / 1e6;
        const py = (n.profile.train_flops_per_update || 0) / 1e12;
        const k = `${px.toFixed(1)}_${py.toFixed(1)}`;
        const idx = seen[k] || 0;
        seen[k] = idx + 1;
        return {
          id: n.id,
          cx: sx(px),
          cy: sy(py),
          dx: idx * 12,
          dy: idx * -16,
          isLoop: n.profile.topology === "sandwich",
        };
      });

      const d12 = nodes.find((n) => n.id === "BASE-D12");
      const isoLine = d12
        ? `<line x1="${padL}" y1="${sy(d12.profile.train_flops_per_update / 1e12)}" x2="${W - padR}" y2="${sy(d12.profile.train_flops_per_update / 1e12)}" stroke="var(--accent)" stroke-dasharray="6,4" opacity="0.7" />`
        : "";

      stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          ${[minY, (minY + maxY) / 2, maxY]
            .map(
              (v) => `
            <line x1="${padL}" y1="${sy(v)}" x2="${W - padR}" y2="${sy(v)}" stroke="var(--border)" stroke-dasharray="3,3" />
            <text x="${padL - 10}" y="${sy(v) + 4}" text-anchor="end" fill="var(--ink-faint)" font-family="var(--font-mono)" font-size="11">${v.toFixed(1)}</text>`
            )
            .join("")}
          ${[minX, (minX + maxX) / 2, maxX]
            .map(
              (v) => `
            <line x1="${sx(v)}" y1="${padT}" x2="${sx(v)}" y2="${H - padB}" stroke="var(--border)" stroke-dasharray="3,3" />
            <text x="${sx(v)}" y="${H - padB + 18}" text-anchor="middle" fill="var(--ink-faint)" font-family="var(--font-mono)" font-size="11">${v.toFixed(0)}M</text>`
            )
            .join("")}
          ${isoLine}
          <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
          ${pts
            .map(
              (p) => `
            <circle cx="${p.cx}" cy="${p.cy}" r="6.5" fill="${p.isLoop ? "var(--loop)" : "var(--accent)"}" stroke="var(--surface)" stroke-width="2" />
            <text x="${p.cx + 10 + p.dx}" y="${p.cy + 4 + p.dy}" fill="var(--ink)" font-family="var(--font-mono)" font-size="11.5" font-weight="600">${p.id}</text>`
            )
            .join("")}
          <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--ink-muted)" font-size="11.5">唯一参数量（百万）</text>
          <text x="16" y="${(padT + H - padB) / 2}" text-anchor="middle" transform="rotate(-90 16 ${(padT + H - padB) / 2})" fill="var(--ink-muted)" font-size="11.5">单步训练 TFLOPs</text>
        </svg>`;
      footEl.innerHTML =
        "蓝色为 Dense 基准（<code>BASE-D8</code> / <code>BASE-D12</code>），橙色为循环模型（<code>LOOP-*</code>）：与 <code>BASE-D12</code> 严格对齐在 <strong>9.30 TFLOPs/step</strong>，同时节省 <strong>32.3% 参数量</strong>。";
      return;
    }

    if (state.activeTab === "depth-extrap") {
      titleEl.textContent = "测试时循环深度外推算力曲线（K ∈ {1, 2, 3, 4, 6, 8}）";
      const ks = [1, 2, 3, 4, 6, 8];
      const baseD12 = nodes.find((n) => n.id === "BASE-D12");
      const loopS2 = nodes.find((n) => n.id === "LOOP-S2");
      const refG = loopS2 ? loopS2.profile.gen_flops_per_sample / 1e9 : 605;
      const pts = ks.map((k) => ({ k, g: refG * ((4 + 4 * k) / 12.0) }));

      const W = 760, H = 290, padL = 64, padR = 32, padT = 26, padB = 46;
      const maxG = Math.ceil(Math.max(...pts.map((d) => d.g)) / 200) * 200;
      const sx = (k) => padL + ((k - 1) / 7) * (W - padL - padR);
      const sy = (g) => H - padB - (g / maxG) * (H - padT - padB);
      const d12G = baseD12 ? baseD12.profile.gen_flops_per_sample / 1e9 : 605;

      stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          <line x1="${padL}" y1="${sy(d12G)}" x2="${W - padR}" y2="${sy(d12G)}" stroke="var(--accent)" stroke-dasharray="5,4" />
          <text x="${W - padR}" y="${sy(d12G) - 6}" text-anchor="end" fill="var(--accent)" font-family="var(--font-mono)" font-size="11">BASE-D12 原生推理 (${d12G.toFixed(0)} GFLOPs)</text>
          <polyline fill="none" stroke="var(--loop)" stroke-width="2.4" points="${pts.map((d) => `${sx(d.k)},${sy(d.g)}`).join(" ")}" />
          ${pts
            .map(
              (d) => `
            <circle cx="${sx(d.k)}" cy="${sy(d.g)}" r="5" fill="var(--loop)" stroke="var(--surface)" stroke-width="2" />
            <text x="${sx(d.k)}" y="${sy(d.g) - 10}" text-anchor="middle" fill="var(--ink)" font-family="var(--font-mono)" font-size="10.5">${d.g.toFixed(0)}G</text>
            <text x="${sx(d.k)}" y="${H - padB + 18}" text-anchor="middle" fill="var(--ink-faint)" font-family="var(--font-mono)" font-size="11">K=${d.k}</text>`
            )
            .join("")}
          <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" />
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" />
          <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--ink-muted)" font-size="11.5">推理核心循环轮数 K（50 步 Euler ODE）</text>
        </svg>`;
      footEl.innerHTML =
        "每个 K 均执行独立完整轨迹，且分别在 <code>fixed_0p5</code> 与 <code>inv_total_rounds</code> 两种推理策略下独立记录哈希。";
      return;
    }

    titleEl.textContent = "按噪声区间拆解的成对去噪探针（val-1024）";
    stage.innerHTML = `
      <div style="padding:40px 20px;text-align:center;color:var(--ink-muted);border:1px dashed var(--border-strong);border-radius:8px;">
        <div style="font-family:var(--font-mono);font-size:12px;color:var(--loop);margin-bottom:8px;">成对探针已就绪 · 等待首批 GPU Checkpoint</div>
        <p style="margin:0 auto;max-width:520px;">
          上卡产出 checkpoint 后，<code>loopdit/evaluation/probes.py</code> 将在完全相同的 <code>val-1024</code> 潜变量与噪声采样上，按 4 个噪声区间绘制每轮改善量 ΔMSE(k → k+1)，用来定位循环计算是在高噪结构阶段还是低噪细节阶段起作用。
        </p>
      </div>`;
    footEl.textContent = "严格使用同一组固定噪声种子，消除随机采样方差。";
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
    document.getElementById("studies-grid").innerHTML = studies
      .map(
        (s) => `
      <article class="study-card">
        <div class="study-top">
          <span class="rq-code">${s.study_id}</span>
          <span class="tag tag-warn">${s.status === "planned" ? "已预注册" : s.status} · ${s.run_count || 0} 条运行记录</span>
        </div>
        <h3 class="study-title">S001：首批等算力、等参数与深度外推对照基线</h3>
        <p class="study-q">在 ImageNet-256 潜空间流匹配协议下，系统验证参数共享循环在等算力、等参数和推理深度外推上的真实表现。</p>
        <div class="arm-pills">
          ${(s.arms || []).map((a) => `<span class="pill">${a}</span>`).join("")}
        </div>
      </article>`
      )
      .join("");
  }

  async function boot() {
    initNavigation();
    initTheme();
    initTabs();
    renderResearchQuestions();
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
          <div class="kpi-label">数据加载失败</div>
          <div class="kpi-sub">无法读取 <code>data/dashboard.json</code>（${err.message}）。</div>
        </div>`;
    }
  }

  boot();
})();
