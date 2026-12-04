/* LoopDiT-Lab — 架构演进原理图、自顶向下问题导图与双社区预算核验交互逻辑 */
(function () {
  "use strict";

  const RESEARCH_PILLARS = [
    {
      id: "1",
      title: "一、参照系与循环结构设计",
      desc: "先确立双社区公平标尺，再回答网络哪里该循环、反复迭代时如何保持稳定。",
      qids: ["Q0", "Q1", "Q2"],
    },
    {
      id: "2",
      title: "二、训练信号与扩散双环协同",
      desc: "解决如何训出真正的逐轮正向细化，以及推理算力在步内 K 与跨步 NFE 间如何分配。",
      qids: ["Q3", "Q4"],
    },
    {
      id: "3",
      title: "三、容量补齐与多模态迁移",
      desc: "检验参数复用叠加稀疏专家（MoE）的真实增益，并将规律外推至图文双塔 MoT。",
      qids: ["Q5"],
    },
  ];

  const Q_SHORT_BRIEF = {
    Q0: "等算力、等参数、等深窄宽与现代主干四重锚点",
    Q1: "三明治切分比例与逐轮独立参数粒度",
    Q2: "残差步长作用域、自适应阻尼与锚点重注",
    Q3: "训练深度分布、中间监督信号与截断反传",
    Q4: "内循环 K 与外去噪步 NFE 的最优算力配比",
    Q5: "Loop × 稀疏 MoE 协同与双塔 MoT 迁移",
  };

  const SUB_QUESTIONS = {
    Q0: [
      {
        title: "0.1 同宽基础对照：等算力与等参数标尺",
        desc: "回答循环模型是否优于同等训练算力的 12 层 Dense，以及比等参数 8 层 Dense 多赚了多少。",
        arms: ["BASE-D12", "BASE-D8"],
      },
      {
        title: "0.2 去混淆锚点：深宽比控制与现代稳定主干",
        desc: "排除单纯变深（瘦高 12L×320d）或旧主干深层不稳定带来的误判。",
        arms: ["BASE-TALL-D12", "MODERN-D12"],
      },
    ],
    Q1: [
      {
        title: "1.1 纵向三明治切分：需要多少非共享前后置缓冲？",
        desc: "对比无缓冲纯循环、薄边界宽核心与均衡 2/4/2 三明治结构。",
        arms: ["Q1-PURE-080", "Q1-SAND-161", "LOOP-S2"],
      },
      {
        title: "1.2 横向共享粒度：哪些轻量参数应该按轮次特化？",
        desc: "依次放开逐轮归一化、逐轮 adaLN 调制与连续正弦轮次条件编码。",
        arms: ["Q1-VISIT-NORM", "Q1-VISIT-ADALN", "Q1-ROUND-COND"],
      },
    ],
    Q2: [
      {
        title: "2.1 残差步长与不动点阻尼：如何防止深层过冲？",
        desc: "对比无缩放朴素循环、整块 ODE 步长（Dooop）与自适应残差阻尼门控。",
        arms: ["LOOP-U2", "Q2-WHOLE-CORE", "Q2-ADAPT-GATE"],
      },
      {
        title: "2.2 防空间遗忘与主干稳定性：重注与现代组件的影响",
        desc: "检验每轮重注 Prelude 锚点特征以及切换至 RoPE + RMSNorm + SwiGLU + QK-Norm 的增益。",
        arms: ["Q2-REINJ-ADD", "Q2-MODERN-LOOP"],
      },
    ],
    Q3: [
      {
        title: "3.1 训练深度分布：定视界 1/R 与固定步长解耦",
        desc: "对比将步长绑定总轮数（1/R）与解耦固定步长（α=0.5）在随机深度下的外推行为。",
        arms: ["LOOP-VR", "LOOP-VH"],
      },
      {
        title: "3.2 中间轮监督信号：终点直连 vs 连续轨迹 vs 自蒸馏",
        desc: "正面检验社区争议最大的三类中间监督究竟是助力外推还是抑制深层细化。",
        arms: ["Q3-DEEP-SUP", "Q3-TRAJ-SUP", "Q3-SELF-DISTILL"],
      },
      {
        title: "3.3 深展开训练效率：截断反传（Truncated BPTT）",
        desc: "检验前向展开更深（R∈{2,4,6}）而反向仅传最后 2 轮的显存与收敛性价比。",
        arms: ["Q3-TBPTT-G2"],
      },
    ],
    Q4: [
      {
        title: "4.1 等单图预算帕累托：增加步内 K 还是增加外层 NFE？",
        desc: "固定单图推理 FLOPs，联合扫描 (K, NFE) 与 Loop Guidance 的真实 FID-50K 收益。",
        arms: ["Q4-K-VS-NFE"],
      },
      {
        title: "4.2 跨噪声阶段动态分配 K(t)",
        desc: "按高/中/低噪声区间测绘循环的边际价值，验证中噪段加深分配是否最优。",
        arms: ["Q4-NOISE-STAGE"],
      },
    ],
    Q5: [
      {
        title: "5.1 稀疏容量协同与多模态双塔迁移",
        desc: "在对齐非嵌入参数与训练算力前提下，验证 Loop × Dropless MoE 与图文双塔 Looped MoT。",
        arms: ["Q5-LOOP-MOE", "Q5-LOOP-MOT"],
      },
    ],
  };

  const TIER_META = {
    anchor: { label: "公平基准", cls: "badge-cobalt" },
    runnable: { label: "核心控制实验", cls: "badge-cyan" },
    eval_protocol: { label: "推理分配协议", cls: "badge-emerald" },
    roadmap: { label: "容量与多模态扩展", cls: "badge-violet" },
  };

  const HOTSPOT_DEFS = [
    { qid: "Q0", shortTitle: "双社区公平基准", part: "主干规范与深宽比控制" },
    { qid: "Q1", shortTitle: "拓扑与共享粒度", part: "前后置切分与逐轮参数" },
    { qid: "Q2", shortTitle: "隐状态迭代动力学", part: "步长、阻尼门控与锚点重注" },
    { qid: "Q3", shortTitle: "深度分布与中间监督", part: "中间读出、轨迹与截断反传" },
    { qid: "Q4", shortTitle: "内外双循环算力耦合", part: "外层去噪步 NFE 与分噪声 K(t)" },
    { qid: "Q5", shortTitle: "稀疏容量与多模态", part: "核心内嵌 MoE 与双塔 MoT" },
  ];

  const PRESET_COMPARISONS = [
    { label: "同宽等算力：BASE-D12 对 LOOP-S2", ref: "BASE-D12", cand: "LOOP-S2" },
    { label: "同宽等参数：BASE-D8 对 LOOP-S2", ref: "BASE-D8", cand: "LOOP-S2" },
    { label: "等深窄宽控制：BASE-TALL-D12 对 LOOP-S2", ref: "BASE-TALL-D12", cand: "LOOP-S2" },
    { label: "轨迹监督开销：Q2-ADAPT-GATE 对 Q3-TRAJ-SUP", ref: "Q2-ADAPT-GATE", cand: "Q3-TRAJ-SUP" },
    { label: "现代稳定主干：MODERN-D12 对 Q2-MODERN-LOOP", ref: "MODERN-D12", cand: "Q2-MODERN-LOOP" },
  ];

  const state = {
    data: null,
    armsById: {},
    questionsById: {},
    runsByArm: {},
    view: "overview",
    archMode: "loop", // "dense" | "loop"
    archK: 2, // 1 | 2 | 3 | 4 | "adaptive"
    animPlaying: true,
    traceTick: 0,
    visitTimer: null,
    hoveredHotspot: null,
    activeQuestion: "Q0",
    refId: "BASE-D12",
    candId: "LOOP-S2",
    atlasFilter: "ALL",
    atlasSearch: "",
    activeChart: "atlas-frontier",
  };

  const fmtM = (n) => (n == null ? "—" : `${(Number(n) / 1e6).toFixed(2)}M`);
  const fmtFlops = (n) => {
    if (n == null) return "—";
    const v = Number(n);
    if (v >= 1e12) return `${(v / 1e12).toFixed(2)} TFLOPs`;
    if (v >= 1e9) return `${(v / 1e9).toFixed(0)} GFLOPs`;
    return `${v.toExponential(2)}`;
  };

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function diffObjects(left, right, prefix = "") {
    const out = {};
    if (
      left &&
      right &&
      typeof left === "object" &&
      typeof right === "object" &&
      !Array.isArray(left) &&
      !Array.isArray(right)
    ) {
      const keys = Array.from(new Set([...Object.keys(left), ...Object.keys(right)])).sort();
      for (const k of keys) {
        const sub = prefix ? `${prefix}.${k}` : k;
        Object.assign(out, diffObjects(left[k], right[k], sub));
      }
    } else if (JSON.stringify(left) !== JSON.stringify(right)) {
      out[prefix] = { reference: left, candidate: right };
    }
    return out;
  }

  /* ---------------- Navigation & Theme ---------------- */
  function switchView(viewName) {
    state.view = viewName;
    document.querySelectorAll(".page-view").forEach((el) => {
      el.classList.toggle("is-active", el.id === `view-${viewName}`);
    });
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("is-active", btn.getAttribute("data-view") === viewName);
    });
    if (viewName === "insights" && state.data) {
      renderActiveChart();
    }
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function openQuestion(qid) {
    if (state.questionsById[qid]) {
      state.activeQuestion = qid;
    }
    renderQuestionTabs();
    renderQuestionArticle();
    switchView("questions");
  }

  function initTopControls() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
    });
    document.querySelectorAll("[data-view-link]").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        switchView(link.getAttribute("data-view-link"));
      });
    });
    document.querySelectorAll("[data-jump]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.getAttribute("data-jump")));
    });

    const savedTheme = localStorage.getItem("loopdit-theme") || "light";
    document.documentElement.setAttribute("data-theme", savedTheme);
    const themeBtn = document.getElementById("theme-toggle");
    themeBtn.textContent = savedTheme === "dark" ? "浅色外观" : "深色外观";
    themeBtn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("loopdit-theme", next);
      themeBtn.textContent = next === "dark" ? "浅色外观" : "深色外观";
      if (state.view === "insights" && state.data) renderActiveChart();
    });
  }

  /* ---------------- View 01: Interactive Dual-Loop Schematic ---------------- */
  function initSchematicControls() {
    document.querySelectorAll("[data-arch-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.archMode = btn.getAttribute("data-arch-mode");
        state.traceTick = 0;
        document.querySelectorAll("[data-arch-mode]").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
        });
        document.getElementById("arch-loop-controls").classList.toggle("is-disabled", state.archMode === "dense");
        renderSchematicReadout();
        renderSchematicSvg();
      });
    });

    document.querySelectorAll("[data-k]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const raw = btn.getAttribute("data-k");
        state.archK = raw === "adaptive" ? "adaptive" : Number(raw);
        state.traceTick = 0;
        document.querySelectorAll("[data-k]").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
        });
        renderSchematicReadout();
        renderSchematicSvg();
      });
    });

    const animBtn = document.getElementById("anim-toggle");
    animBtn.addEventListener("click", () => {
      state.animPlaying = !state.animPlaying;
      animBtn.textContent = state.animPlaying ? "暂停信号流" : "恢复信号流";
      document.getElementById("arch-canvas-wrap").classList.toggle("is-paused", !state.animPlaying);
    });

    const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!reduceMotion) {
      state.visitTimer = window.setInterval(() => {
        if (!state.animPlaying || state.view !== "overview") return;
        state.traceTick += 1;
        updateTracerInDom();
      }, 950);
    }
  }

  function getTraceSchedule() {
    const colLabels = ["t = 0.85", "t = 0.40", "t = 0.08"];
    if (state.archMode === "dense") {
      const steps = [];
      for (let c = 0; c < 3; c++) {
        for (let seg = 0; seg < 4; seg++) {
          steps.push({
            col: c,
            key: `dense-${c}-${seg}`,
            text: `当前信号：${colLabels[c]}，顺序前向 L${seg * 3 + 1}–L${seg * 3 + 3}`,
          });
        }
      }
      return steps;
    }
    const colKs = state.archK === "adaptive" ? [2, 4, 2] : [state.archK, state.archK, state.archK];
    const steps = [];
    for (let c = 0; c < 3; c++) {
      steps.push({ col: c, key: `pre-${c}`, text: `当前信号：${colLabels[c]}，前置缓冲 Prelude (P=2)` });
      for (let r = 1; r <= colKs[c]; r++) {
        steps.push({
          col: c,
          key: `core-${c}-${r}`,
          text: `当前信号：${colLabels[c]}，共享核心第 ${r} / ${colKs[c]} 轮`,
        });
      }
      steps.push({ col: c, key: `coda-${c}`, text: `当前信号：${colLabels[c]}，后置 Coda 与速度读出` });
    }
    return steps;
  }

  function updateTracerInDom() {
    const sched = getTraceSchedule();
    const cur = sched[state.traceTick % sched.length];
    if (!cur) return;
    const statusEl = document.getElementById("svg-trace-status");
    if (statusEl) statusEl.textContent = cur.text;
    document.querySelectorAll("[data-trace-key]").forEach((el) => {
      el.classList.toggle("is-active-step", el.getAttribute("data-trace-key") === cur.key);
    });
  }

  function renderSchematicReadout() {
    const d12 = state.armsById["BASE-D12"]?.profile;
    const s2 = state.armsById["LOOP-S2"]?.profile;
    const strip = document.getElementById("arch-metrics-strip");
    if (!strip) return;

    if (state.archMode === "dense") {
      const nonEmb = d12 ? fmtM(d12.unique_non_embedding_params) : "28.36M";
      const genF = d12 ? fmtFlops(d12.gen_flops_per_sample) : "605 GFLOPs";
      strip.innerHTML = `
        <div class="readout-cell">
          <span class="readout-label">纵轴块结构</span>
          <span class="readout-val">12 层独享块</span>
        </div>
        <div class="readout-cell">
          <span class="readout-label">物理层 / 等效执行层</span>
          <span class="readout-val">12 / 12</span>
        </div>
        <div class="readout-cell">
          <span class="readout-label">非嵌入骨干参数</span>
          <span class="readout-val">${nonEmb}</span>
        </div>
        <div class="readout-cell">
          <span class="readout-label">ODE-50 单图推理算力</span>
          <span class="readout-val">${genF}</span>
        </div>`;
    } else {
      const isAdaptive = state.archK === "adaptive";
      const meanK = isAdaptive ? (2 + 4 + 2) / 3 : Number(state.archK);
      const execBlocks = Math.round((2 + 4 * meanK + 2) * 10) / 10;
      const nonEmb = s2 ? fmtM(s2.unique_non_embedding_params) : "18.91M";
      const baseGen = s2 ? s2.gen_flops_per_sample * (execBlocks / 12.0) : 605e9 * (execBlocks / 12.0);
      const topoText = isAdaptive ? "P=2, Core=4×K(t), Q=2" : `P=2, Core=4×${state.archK}, Q=2`;
      const deltaText = isAdaptive ? "中噪加深至 K=4" : execBlocks === 12 ? "与 12 层等深" : `${execBlocks > 12 ? "+" : ""}${execBlocks - 12} 层`;
      strip.innerHTML = `
        <div class="readout-cell">
          <span class="readout-label">纵轴三明治拓扑</span>
          <span class="readout-val">${topoText}</span>
        </div>
        <div class="readout-cell">
          <span class="readout-label">物理层 / 平均执行层</span>
          <span class="readout-val">8 / ${execBlocks}</span><span class="readout-delta">${deltaText}</span>
        </div>
        <div class="readout-cell">
          <span class="readout-label">非嵌入骨干参数</span>
          <span class="readout-val">${nonEmb}</span><span class="readout-delta">-33.3%</span>
        </div>
        <div class="readout-cell">
          <span class="readout-label">ODE-50 单图推理算力</span>
          <span class="readout-val">${fmtFlops(baseGen)}</span>
        </div>`;
    }
  }

  function bindHotspotInteractions() {
    const syncHighlight = (qid) => {
      state.hoveredHotspot = qid;
      document.querySelectorAll("[data-hotspot-q]").forEach((el) => {
        el.classList.toggle("is-highlighted", qid && el.getAttribute("data-hotspot-q") === qid);
      });
    };

    document.querySelectorAll("[data-hotspot-q]").forEach((el) => {
      const qid = el.getAttribute("data-hotspot-q");
      el.addEventListener("mouseenter", () => syncHighlight(qid));
      el.addEventListener("mouseleave", () => syncHighlight(null));
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        openQuestion(qid);
      });
    });
  }

  function renderHotspotLegend() {
    const bar = document.getElementById("hotspot-bar");
    bar.innerHTML = HOTSPOT_DEFS.map(
      (h) => `
      <button class="legend-item" type="button" data-hotspot-q="${h.qid}">
        <span class="legend-code">${h.qid}</span>
        <span class="legend-title">${h.shortTitle}</span>
        <span class="legend-part">${h.part}</span>
      </button>`
    ).join("");
  }

  function renderLatentMosaic(x, y, stageIdx) {
    // 4x4 deterministic latent denoising progression: 0=noisy, 1=coarse, 2=structured, 3=clean
    const patterns = [
      [0.82, 0.15, 0.65, 0.22, 0.28, 0.78, 0.12, 0.71, 0.68, 0.24, 0.85, 0.18, 0.16, 0.62, 0.30, 0.75],
      [0.24, 0.48, 0.44, 0.20, 0.38, 0.76, 0.72, 0.34, 0.35, 0.74, 0.80, 0.30, 0.22, 0.42, 0.46, 0.25],
      [0.14, 0.36, 0.36, 0.14, 0.32, 0.86, 0.86, 0.32, 0.32, 0.86, 0.86, 0.32, 0.14, 0.36, 0.36, 0.14],
      [0.08, 0.24, 0.24, 0.08, 0.24, 0.94, 0.94, 0.24, 0.24, 0.94, 0.94, 0.24, 0.08, 0.24, 0.24, 0.08],
    ];
    const pat = patterns[stageIdx] || patterns[0];
    const cell = 6.5;
    let out = `<rect x="${x - 2}" y="${y - 2}" width="${cell * 4 + 4}" height="${cell * 4 + 4}" rx="3" fill="var(--surface)" stroke="var(--line-strong)" />`;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const op = pat[r * 4 + c];
        const fill = stageIdx === 3 ? "var(--cyan)" : "var(--cobalt)";
        out += `<rect x="${(x + c * cell).toFixed(1)}" y="${(y + r * cell).toFixed(1)}" width="${cell - 0.8}" height="${cell - 0.8}" rx="1" fill="${fill}" fill-opacity="${op}" />`;
      }
    }
    return out;
  }

  function renderBlockAnatomyInset(isLoop) {
    const x0 = 696;
    const w = 266;
    return `
      <!-- 右侧放大插图：单个 DiT / Looped-DiT Block 内部解剖 -->
      <g>
        <rect x="${x0}" y="22" width="${w}" height="388" rx="6" fill="var(--panel)" stroke="var(--line-strong)" stroke-width="1.2" />
        <text x="${x0 + 14}" y="44" fill="var(--carbon)" font-size="12.5" font-weight="600">${isLoop ? "共享核心 Block 内部结构" : "标准 DiT Block 内部结构"}</text>
        <text x="${x0 + 14}" y="60" fill="var(--muted)" font-size="11">点击模块可跳转至对应研究问题</text>

        <!-- 底部输入 h_{k-1} -->
        <text x="${x0 + 170}" y="395" text-anchor="middle" fill="var(--carbon)" font-family="var(--font-mono)" font-size="11.5" font-weight="600">${isLoop ? "h_{k-1}" : "h_{l-1}"}</text>
        <line x1="${x0 + 170}" y1="380" x2="${x0 + 170}" y2="352" stroke="var(--cobalt)" stroke-width="1.5" marker-end="url(#arr-cobalt)" />

        ${
          isLoop
            ? `
          <!-- Q2 前置锚点重注 + h0 -->
          <g class="svg-hotspot" data-hotspot-q="Q2">
            <rect x="${x0 + 12}" y="352" width="114" height="36" rx="4" fill="var(--surface)" stroke="var(--cyan)" stroke-width="1.2" class="hs-frame" />
            <text x="${x0 + 69}" y="368" text-anchor="middle" fill="var(--cyan)" font-size="10.5" font-weight="600">Q2 锚点重注</text>
            <text x="${x0 + 69}" y="382" text-anchor="middle" fill="var(--muted)" font-family="var(--font-mono)" font-size="10">+ proj(h₀)</text>
            <line x1="${x0 + 126}" y1="370" x2="${x0 + 162}" y2="370" stroke="var(--cyan)" stroke-width="1.3" stroke-dasharray="3 2" marker-end="url(#arr-cyan)" />
          </g>`
            : ""
        }

        <!-- 左侧 adaLN-Zero 条件调制柱 (Q1) -->
        <g class="svg-hotspot" data-hotspot-q="Q1">
          <rect x="${x0 + 12}" y="138" width="76" height="178" rx="4" fill="var(--surface)" stroke="var(--cobalt)" stroke-width="1.2" class="hs-frame" />
          <text x="${x0 + 50}" y="198" text-anchor="middle" fill="var(--cobalt)" font-family="var(--font-mono)" font-size="11" font-weight="600">adaLN</text>
          <text x="${x0 + 50}" y="215" text-anchor="middle" fill="var(--carbon)" font-size="10.5">t, y 条件</text>
          <text x="${x0 + 50}" y="232" text-anchor="middle" fill="var(--muted)" font-size="10">${isLoop ? "Q1 逐轮调制" : "Q0 标配"}</text>
          <text x="${x0 + 50}" y="247" text-anchor="middle" fill="var(--muted)" font-size="10">${isLoop ? "或轮次编码" : "γ, β, α"}</text>
          <line x1="${x0 + 88}" y1="184" x2="${x0 + 104}" y2="184" stroke="var(--cobalt)" stroke-width="1.2" marker-end="url(#arr-cobalt)" />
          <line x1="${x0 + 88}" y1="286" x2="${x0 + 104}" y2="286" stroke="var(--cobalt)" stroke-width="1.2" marker-end="url(#arr-cobalt)" />
        </g>

        <!-- Sublayer 1: Norm + Self-Attention (Q0/Q1) -->
        <g class="svg-hotspot" data-hotspot-q="Q0">
          <rect x="${x0 + 108}" y="274" width="144" height="72" rx="4" fill="var(--surface)" stroke="var(--cobalt)" stroke-width="1.3" class="hs-frame" />
          <text x="${x0 + 180}" y="294" text-anchor="middle" fill="var(--muted)" font-size="10">RMSNorm / Per-Visit Norm</text>
          <line x1="${x0 + 118}" y1="302" x2="${x0 + 242}" y2="302" stroke="var(--line)" />
          <text x="${x0 + 180}" y="320" text-anchor="middle" fill="var(--carbon)" font-size="12" font-weight="600">Self-Attention</text>
          <text x="${x0 + 180}" y="336" text-anchor="middle" fill="var(--cobalt)" font-family="var(--font-mono)" font-size="10">Q0: 2D-RoPE &amp; QK-Norm</text>
        </g>

        <!-- Q2 自适应残差阻尼门控 (Attention 出口) -->
        <g class="svg-hotspot" data-hotspot-q="Q2">
          <rect x="${x0 + 108}" y="236" width="144" height="28" rx="4" fill="${isLoop ? "var(--cyan-wash)" : "var(--surface)"}" stroke="${isLoop ? "var(--cyan)" : "var(--line-strong)"}" stroke-width="1.2" class="hs-frame" />
          <text x="${x0 + 180}" y="254" text-anchor="middle" fill="${isLoop ? "var(--cyan)" : "var(--graphite)"}" font-family="var(--font-mono)" font-size="10.5" font-weight="600">${isLoop ? "Q2: × α · g(h) 阻尼门控" : "残差相加 ⊕ (α=1.0)"}</text>
        </g>
        <line x1="${x0 + 180}" y1="274" x2="${x0 + 180}" y2="266" stroke="var(--cyan)" stroke-width="1.3" />
        <line x1="${x0 + 180}" y1="236" x2="${x0 + 180}" y2="222" stroke="var(--cyan)" stroke-width="1.3" marker-end="url(#arr-cyan)" />

        <!-- Sublayer 2: FFN / SwiGLU / MoE / MoT (Q5) -->
        <g class="svg-hotspot" data-hotspot-q="Q5">
          <rect x="${x0 + 108}" y="144" width="144" height="74" rx="4" fill="var(--surface)" stroke="var(--violet)" stroke-width="1.3" class="hs-frame" />
          <text x="${x0 + 180}" y="164" text-anchor="middle" fill="var(--muted)" font-size="10">Norm → Feed-Forward</text>
          <line x1="${x0 + 118}" y1="172" x2="${x0 + 242}" y2="172" stroke="var(--line)" />
          <text x="${x0 + 180}" y="191" text-anchor="middle" fill="var(--carbon)" font-size="12" font-weight="600">SwiGLU / MLP</text>
          <text x="${x0 + 180}" y="208" text-anchor="middle" fill="var(--violet)" font-size="10.5" font-weight="600">Q5: 稀疏 MoE / 双塔 MoT</text>
        </g>

        <!-- Q2 自适应残差阻尼门控 (FFN 出口) -->
        <g class="svg-hotspot" data-hotspot-q="Q2">
          <rect x="${x0 + 108}" y="106" width="144" height="28" rx="4" fill="${isLoop ? "var(--cyan-wash)" : "var(--surface)"}" stroke="${isLoop ? "var(--cyan)" : "var(--line-strong)"}" stroke-width="1.2" class="hs-frame" />
          <text x="${x0 + 180}" y="124" text-anchor="middle" fill="${isLoop ? "var(--cyan)" : "var(--graphite)"}" font-family="var(--font-mono)" font-size="10.5" font-weight="600">${isLoop ? "Q2: × α · g(h) 阻尼门控" : "残差相加 ⊕ (α=1.0)"}</text>
        </g>
        <line x1="${x0 + 180}" y1="144" x2="${x0 + 180}" y2="136" stroke="var(--cyan)" stroke-width="1.3" />
        <line x1="${x0 + 180}" y1="106" x2="${x0 + 180}" y2="86" stroke="var(--cobalt)" stroke-width="1.5" marker-end="url(#arr-cobalt)" />

        <!-- 顶部输出 h_k -->
        <text x="${x0 + 180}" y="78" text-anchor="middle" fill="var(--carbon)" font-family="var(--font-mono)" font-size="11.5" font-weight="600">${isLoop ? "h_k（返回下一轮或送入 Coda）" : "h_l（送入下一独享层）"}</text>
      </g>`;
  }

  function renderSchematicSvg() {
    const wrap = document.getElementById("arch-canvas-wrap");
    wrap.classList.toggle("is-paused", !state.animPlaying);

    const isLoop = state.archMode === "loop";
    const colXs = [148, 326, 504];
    const colLabels = [
      { t: "t = 0.85", stage: "高噪构图" },
      { t: "t = 0.40", stage: "中噪语义" },
      { t: "t = 0.08", stage: "低噪细节" },
    ];
    const colKs = state.archK === "adaptive" ? [2, 4, 2] : [Number(state.archK), Number(state.archK), Number(state.archK)];
    const sched = getTraceSchedule();
    const curTrace = sched[state.traceTick % sched.length];

    let columnsSvg = "";
    let stepArrowsSvg = "";
    let zoomAnchorY1 = 150;
    let zoomAnchorY2 = 240;

    if (!isLoop) {
      // Standard Dense DiT: 12 independent blocks stacked vertically in each timestep column
      const colW = 104;
      const blkH = 16;
      const blkGap = 3.2;
      const baseBottom = 324;
      const topY = baseBottom - 12 * (blkH + blkGap) - 24;

      colXs.forEach((cx, cIdx) => {
        const xLeft = cx - colW / 2;
        let blocksHtml = "";
        for (let b = 0; b < 12; b++) {
          const y = baseBottom - (b + 1) * (blkH + blkGap);
          const seg = Math.floor(b / 3);
          const fillAlpha = (0.04 + (b / 12) * 0.14).toFixed(2);
          blocksHtml += `
            <rect x="${xLeft}" y="${y.toFixed(1)}" width="${colW}" height="${blkH}" rx="2.5"
              fill="var(--cobalt)" fill-opacity="${fillAlpha}" stroke="var(--cobalt)" stroke-width="0.95"
              class="blk-cell blk-cell-dense hs-frame" data-trace-key="dense-${cIdx}-${seg}" />
            <text x="${cx}" y="${(y + 11.5).toFixed(1)}" text-anchor="middle" fill="var(--carbon)" font-family="var(--font-mono)" font-size="9.5">DiT Block L${b + 1}</text>`;
        }
        // Readout cap at top
        blocksHtml += `
          <rect x="${xLeft}" y="${topY.toFixed(1)}" width="${colW}" height="20" rx="3" fill="var(--surface)" stroke="var(--line-strong)" />
          <text x="${cx}" y="${(topY + 13.5).toFixed(1)}" text-anchor="middle" fill="var(--graphite)" font-family="var(--font-mono)" font-size="10">Readout v̂</text>`;

        columnsSvg += `
          <g class="svg-hotspot" data-hotspot-q="Q0">
            ${blocksHtml}
          </g>`;

        if (cIdx < 2) {
          const nextX = colXs[cIdx + 1] - colW / 2;
          stepArrowsSvg += `
            <path d="M ${xLeft + colW} ${(topY + 10).toFixed(1)} C ${cx + 96} ${(topY + 10).toFixed(1)}, ${colXs[cIdx + 1] - 96} ${baseBottom - 12}, ${nextX - 4} ${baseBottom - 12}"
              fill="none" stroke="var(--cobalt)" stroke-width="1.5" class="signal-line-outer" marker-end="url(#arr-cobalt)" />`;
        } else {
          // Final arrow to x_0
          stepArrowsSvg += `
            <path d="M ${xLeft + colW} ${(topY + 10).toFixed(1)} L 632 ${(topY + 10).toFixed(1)} L 632 344"
              fill="none" stroke="var(--cobalt)" stroke-width="1.5" class="signal-line-outer" marker-end="url(#arr-cobalt)" />`;
        }
      });
    } else {
      // Looped DiT: Prelude (P=2) + Shared Core (C=4) unrolled K times + Coda (Q=2) + Readout
      const colW = 108;
      const baseBottom = 326;
      const preH = 26;
      const roundH = 40;
      const roundGap = 6;
      const codaH = 26;

      colXs.forEach((cx, cIdx) => {
        const xLeft = cx - colW / 2;
        const k = colKs[cIdx];
        const preY = baseBottom - preH;

        // Prelude (Q1)
        let colHtml = `
          <g class="svg-hotspot" data-hotspot-q="Q1">
            <rect x="${xLeft}" y="${preY}" width="${colW}" height="${preH}" rx="3" fill="var(--surface)" stroke="var(--cobalt)" stroke-width="1.2" class="blk-cell hs-frame" data-trace-key="pre-${cIdx}" />
            <text x="${cx}" y="${preY + 16.5}" text-anchor="middle" fill="var(--carbon)" font-family="var(--font-mono)" font-size="10" font-weight="600">Prelude (P=2)</text>
          </g>`;

        // Shared Core unrolled K times vertically along the Block Depth axis
        const coreBottomY = preY - 6;
        let lastRoundTop = coreBottomY;
        for (let r = 1; r <= k; r++) {
          const ry = coreBottomY - r * roundH - (r - 1) * roundGap;
          lastRoundTop = ry;
          // 4 subtle internal bars showing C=4 shared Transformer blocks
          const microBars = [0, 1, 2, 3]
            .map(
              (m) =>
                `<rect x="${xLeft + 7}" y="${(ry + 18 + m * 4.6).toFixed(1)}" width="${colW - 14}" height="3" rx="1" fill="var(--cyan)" fill-opacity="0.28" />`
            )
            .join("");
          colHtml += `
            <g class="svg-hotspot" data-hotspot-q="${r === 1 ? "Q1" : "Q2"}">
              <rect x="${xLeft}" y="${ry}" width="${colW}" height="${roundH}" rx="3.5" fill="var(--surface)" stroke="var(--cyan)" stroke-width="1.4" class="blk-cell hs-frame" data-trace-key="core-${cIdx}-${r}" />
              <text x="${cx}" y="${ry + 13}" text-anchor="middle" fill="var(--cyan)" font-family="var(--font-mono)" font-size="10" font-weight="600">Shared Core #${r}</text>
              ${microBars}
            </g>`;
          if (r < k) {
            // Vertical upward connector between rounds
            colHtml += `<line x1="${cx}" y1="${ry}" x2="${cx}" y2="${ry - roundGap}" stroke="var(--cyan)" stroke-width="1.4" />`;
          }
          // Intermediate supervision tap (Q3) on column 1
          if (cIdx === 1 && r < k) {
            colHtml += `
              <g class="svg-hotspot" data-hotspot-q="Q3">
                <line x1="${xLeft + colW}" y1="${ry + roundH / 2}" x2="${xLeft + colW + 20}" y2="${ry + roundH / 2}" stroke="var(--emerald)" stroke-width="1.2" stroke-dasharray="3 2" />
                <circle cx="${xLeft + colW + 22}" cy="${ry + roundH / 2}" r="3" fill="var(--emerald)" />
              </g>`;
          }
        }

        // Curved recurrent loop-back arc on the left side of the Core stack
        const coreTopY = lastRoundTop;
        const arcX = xLeft - 14;
        colHtml += `
          <g class="svg-hotspot" data-hotspot-q="Q2">
            <path d="M ${xLeft} ${coreTopY + 14} C ${arcX - 10} ${coreTopY + 14}, ${arcX - 10} ${coreBottomY - 14}, ${xLeft} ${coreBottomY - 14}"
              fill="none" stroke="var(--cyan)" stroke-width="1.5" class="signal-line hs-frame" marker-end="url(#arr-cyan)" />
            <text x="${arcX - 6}" y="${(coreTopY + coreBottomY) / 2 + 3}" text-anchor="end" fill="var(--cyan)" font-family="var(--font-mono)" font-size="10" font-weight="600">×${k}</text>
          </g>`;

        // Coda + Readout on top of the unrolled Core stack (Q3)
        const codaY = coreTopY - 6 - codaH;
        colHtml += `
          <g class="svg-hotspot" data-hotspot-q="Q3">
            <rect x="${xLeft}" y="${codaY}" width="${colW}" height="${codaH}" rx="3" fill="var(--surface)" stroke="var(--emerald)" stroke-width="1.3" class="blk-cell hs-frame" data-trace-key="coda-${cIdx}" />
            <text x="${cx}" y="${codaY + 16.5}" text-anchor="middle" fill="var(--emerald)" font-family="var(--font-mono)" font-size="10" font-weight="600">Coda + v̂_${k}</text>
          </g>`;

        if (cIdx === 1 && k >= 2) {
          colHtml += `
            <g class="svg-hotspot" data-hotspot-q="Q3">
              <text x="${xLeft + colW + 28}" y="${(coreTopY + coreBottomY) / 2 + 4}" fill="var(--emerald)" font-size="10.5" font-weight="600">Q3 监督</text>
            </g>`;
        }

        if (cIdx === 2) {
          zoomAnchorY1 = coreTopY;
          zoomAnchorY2 = coreBottomY;
        }

        columnsSvg += colHtml;

        // Horizontal Euler / SDE step arrow from top of column c to bottom of column c+1
        if (cIdx < 2) {
          const nextLeft = colXs[cIdx + 1] - colW / 2;
          stepArrowsSvg += `
            <path d="M ${xLeft + colW} ${codaY + 13} C ${cx + 96} ${codaY + 13}, ${colXs[cIdx + 1] - 96} ${preY + 13}, ${nextLeft - 4} ${preY + 13}"
              fill="none" stroke="var(--cobalt)" stroke-width="1.5" class="signal-line-outer" marker-end="url(#arr-cobalt)" />`;
        } else {
          stepArrowsSvg += `
            <path d="M ${xLeft + colW} ${codaY + 13} L 632 ${codaY + 13} L 632 344"
              fill="none" stroke="var(--cobalt)" stroke-width="1.5" class="signal-line-outer" marker-end="url(#arr-cobalt)" />`;
        }
      });
    }

    wrap.innerHTML = `
      <svg viewBox="0 0 980 436" role="img" aria-label="二维时间步与网络深度 DiT 展开原理图">
        <defs>
          <marker id="arr-axis" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="var(--graphite)" />
          </marker>
          <marker id="arr-cobalt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="var(--cobalt)" />
          </marker>
          <marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="var(--cyan)" />
          </marker>
        </defs>

        <!-- 顶部实时信号状态条 -->
        <rect x="64" y="14" width="380" height="24" rx="4" fill="var(--panel)" stroke="var(--line)" />
        <text x="76" y="30" id="svg-trace-status" fill="var(--cobalt)" font-family="var(--font-mono)" font-size="11" font-weight="600">${escapeHtml(curTrace ? curTrace.text : "")}</text>

        <!-- 纵轴：Block 深度 -->
        <line x1="54" y1="340" x2="54" y2="26" stroke="var(--graphite)" stroke-width="1.5" marker-end="url(#arr-axis)" />
        <text x="20" y="186" text-anchor="middle" transform="rotate(-90 20 186)" fill="var(--graphite)" font-size="12" font-weight="600">纵轴：模型块深度（Block Depth）</text>

        <!-- 横轴：Timestep t (Q4 热点) -->
        <g class="svg-hotspot" data-hotspot-q="Q4">
          <line x1="54" y1="340" x2="664" y2="340" stroke="var(--graphite)" stroke-width="1.5" marker-end="url(#arr-axis)" />
          <text x="356" y="424" text-anchor="middle" fill="var(--cobalt)" font-size="12" font-weight="600">横轴：扩散去噪时间步（Timestep t: 1 → 0，Q4 步内 K 与外层 NFE 耦合）</text>
        </g>

        <!-- 三个时间步列下的潜变量演进缩略图 -->
        ${colXs
          .map(
            (cx, i) => `
          <g class="svg-hotspot" data-hotspot-q="Q4">
            ${renderLatentMosaic(cx - 13, 352, i)}
            <text x="${cx}" y="394" text-anchor="middle" fill="var(--carbon)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">${colLabels[i].t}</text>
            <text x="${cx}" y="407" text-anchor="middle" fill="var(--muted)" font-size="10">${colLabels[i].stage}</text>
          </g>`
          )
          .join("")}

        <!-- 最终干净输出 x_0 -->
        <g>
          ${renderLatentMosaic(619, 352, 3)}
          <text x="632" y="394" text-anchor="middle" fill="var(--cyan)" font-family="var(--font-mono)" font-size="10.5" font-weight="600">x₀</text>
          <text x="632" y="407" text-anchor="middle" fill="var(--muted)" font-size="10">干净输出</text>
        </g>

        <!-- 右侧 Block 解剖连接虚线 -->
        <line x1="${colXs[2] + 54}" y1="${zoomAnchorY1}" x2="696" y2="26" stroke="var(--line-strong)" stroke-width="1" stroke-dasharray="4 3" />
        <line x1="${colXs[2] + 54}" y1="${zoomAnchorY2}" x2="696" y2="406" stroke="var(--line-strong)" stroke-width="1" stroke-dasharray="4 3" />

        <!-- 跨时间步 ODE/SDE 跳转箭头 -->
        ${stepArrowsSvg}

        <!-- 三列垂直堆叠的 DiT Blocks -->
        ${columnsSvg}

        <!-- 右侧：单个 DiT Block 内部解剖插图 -->
        ${renderBlockAnatomyInset(isLoop)}
      </svg>`;

    updateTracerInDom();
    bindHotspotInteractions();
  }

  /* ---------------- View 01: Top-Down 3-Pillar Mindmap ---------------- */
  function renderMindmap() {
    const container = document.getElementById("mindmap-container");
    if (!container) return;

    container.innerHTML = `
      <div class="pillar-grid">
        ${RESEARCH_PILLARS.map((pillar) => {
          const itemsHtml = pillar.qids
            .map((qid) => {
              const q = state.questionsById[qid];
              if (!q) return "";
              const count = (q.arm_ids || []).length;
              return `
                <button class="pillar-q-item" type="button" data-open-q="${escapeHtml(qid)}">
                  <span class="pillar-q-main">
                    <span class="pillar-q-title"><code>${escapeHtml(qid)}</code>${escapeHtml(q.title)}</span>
                    <span class="pillar-q-brief">${escapeHtml(Q_SHORT_BRIEF[qid] || "")}</span>
                  </span>
                  <span class="pillar-q-meta">${count} 组</span>
                </button>`;
            })
            .join("");

          return `
            <div class="pillar-col" data-pillar="${pillar.id}">
              <div class="pillar-head">
                <h3>${escapeHtml(pillar.title)}</h3>
                <p>${escapeHtml(pillar.desc)}</p>
              </div>
              <div class="pillar-q-list">${itemsHtml}</div>
            </div>`;
        }).join("")}
      </div>`;

    container.querySelectorAll("[data-open-q]").forEach((btn) => {
      btn.addEventListener("click", () => openQuestion(btn.getAttribute("data-open-q")));
    });
  }

  /* ---------------- View 02: Progressive Question Explorer ---------------- */
  function renderQuestionTabs() {
    const strip = document.getElementById("q-tabs");
    if (!strip) return;

    strip.innerHTML = RESEARCH_PILLARS.map(
      (pillar) => `
      <div class="q-pillar-row">
        <span class="q-pillar-label">${escapeHtml(pillar.title.replace(/^[一二三]、/, ""))}</span>
        ${pillar.qids
          .map((qid) => {
            const q = state.questionsById[qid];
            if (!q) return "";
            return `
              <button class="q-switch-btn ${qid === state.activeQuestion ? "is-active" : ""}" type="button" data-q-tab="${escapeHtml(qid)}">
                <code>${escapeHtml(qid)}</code>${escapeHtml(q.title)}
              </button>`;
          })
          .join("")}
      </div>`
    ).join("");

    strip.querySelectorAll("[data-q-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeQuestion = btn.getAttribute("data-q-tab");
        renderQuestionTabs();
        renderQuestionArticle();
      });
    });
  }

  function formatDeltaBadges(arm) {
    const diff = arm.changed_from_parent || {};
    const keys = Object.keys(diff);
    if (!arm.parent) {
      return `<span class="inline-code">根基准配置（无父节点）</span>`;
    }
    if (keys.length === 0) {
      return `<span class="inline-code">复用 ${escapeHtml(arm.parent)} 权重，纯推理评测协议</span>`;
    }
    return keys
      .slice(0, 6)
      .map((k) => {
        const shortKey = k.replace(/^model\./, "").replace(/^objective\./, "");
        return `<span class="inline-code">${escapeHtml(shortKey)} = ${escapeHtml(JSON.stringify(diff[k].candidate))}</span>`;
      })
      .join("");
  }

  function defaultRefForArm(arm) {
    if (arm.id === "BASE-D12") return "LOOP-S2";
    if (arm.summary?.norm === "rmsnorm" && arm.id !== "MODERN-D12") return "MODERN-D12";
    if (arm.parent && state.armsById[arm.parent]) return arm.parent;
    return "BASE-D12";
  }

  function renderRunResultSlot(arm, depths) {
    const runs = state.runsByArm[arm.id] || [];
    if (!runs.length) {
      return `待上卡实测 · 完成后自动按测试深度 K ∈ {${escapeHtml(depths)}} 汇总 FID-50K、x₀-MSE 与吞吐曲线。`;
    }
    const latest = runs[runs.length - 1];
    const lm = latest.last_metrics || {};
    const evalRows = (latest.evaluations || []).flatMap((ev) =>
      (ev.records || []).map((rec) => ({
        step: ev.checkpoint_step,
        preset: rec.preset || ev.preset,
        k: rec.K,
        fid: rec.metrics?.fid,
        x0: rec.metrics?.val_x0_mse,
        sfid: rec.metrics?.sfid,
      }))
    );
    const header = `状态：<strong>${escapeHtml(latest.status || "recorded")}</strong>${
      lm.step != null ? ` ｜ 最新步数 <span class="inline-code">${lm.step}</span>` : ""
    }${lm.loss_total != null ? ` ｜ Loss <span class="inline-code">${Number(lm.loss_total).toFixed(4)}</span>` : ""}`;
    if (!evalRows.length) return header;
    const rowsTxt = evalRows
      .slice(-6)
      .map((r) => {
        const scoreStr =
          r.fid != null
            ? `FID ${Number(r.fid).toFixed(2)}`
            : r.x0 != null
            ? `x₀-MSE ${Number(r.x0).toFixed(4)}`
            : "—";
        return `<span class="inline-code">step ${r.step} · ${escapeHtml(r.preset)} · K=${r.k} → ${scoreStr}</span>`;
      })
      .join(" ");
    return `${header}<div class="delta-list" style="margin-top:8px">${rowsTxt}</div>`;
  }

  function renderQuestionArticle() {
    const stage = document.getElementById("question-detail-stage");
    const q = state.questionsById[state.activeQuestion];
    if (!stage || !q) return;

    const refsRows = (q.references || [])
      .map(
        (r) => `
        <tr>
          <td><strong>${escapeHtml(r.name)}</strong></td>
          <td class="mono-note">${escapeHtml(r.venue)}</td>
          <td>${escapeHtml(r.stance)}</td>
        </tr>`
      )
      .join("");

    const groups = SUB_QUESTIONS[q.id] || [
      { title: "本组控制变量实验", desc: "", arms: q.arm_ids || [] },
    ];

    const groupsHtml = groups
      .map((grp) => {
        const rowsHtml = grp.arms
          .map((aid) => {
            const arm = state.armsById[aid];
            if (!arm) return "";
            const tier = TIER_META[arm.tier] || TIER_META.runnable;
            const prof = arm.profile || {};
            const refTarget = defaultRefForArm(arm);
            const depths = (arm.summary?.candidate_depths || []).join(", ");
            return `
            <details class="exp-item">
              <summary>
                <span class="arm-code">${escapeHtml(arm.id)}</span>
                <span class="exp-sum-title">${escapeHtml(arm.title)}</span>
                <span class="exp-sum-nums">${fmtM(prof.unique_non_embedding_params)} · ${fmtFlops(prof.train_flops_per_update)}</span>
                <span class="exp-sum-status">查看设定 ▾</span>
              </summary>
              <div class="exp-drawer">
                <div class="exp-drawer-block">
                  <h4>实验假说</h4>
                  <p>${escapeHtml(arm.hypothesis)}</p>
                  <h4>核心变量设定（对照 ${escapeHtml(arm.parent || "独立基线")}）</h4>
                  <div class="delta-list" style="margin-bottom:12px">${formatDeltaBadges(arm)}</div>
                  <h4>实验结果记录</h4>
                  <div class="result-slot">
                    ${renderRunResultSlot(arm, depths)}
                  </div>
                </div>
                <div class="arm-metrics-box">
                  <div class="arm-metrics-grid">
                    <div class="metric-kv">
                      <span>定位层级</span>
                      <strong><span class="badge ${tier.cls}">${tier.label}</span></strong>
                    </div>
                    <div class="metric-kv">
                      <span>物理层 / 执行层</span>
                      <strong>${arm.physical_blocks} / ${arm.expected_mean_executed_blocks}</strong>
                    </div>
                    <div class="metric-kv">
                      <span>非嵌入骨干参数</span>
                      <strong>${fmtM(prof.unique_non_embedding_params)}</strong>
                    </div>
                    <div class="metric-kv">
                      <span>模型总参数</span>
                      <strong>${fmtM(prof.unique_params)}</strong>
                    </div>
                    <div class="metric-kv">
                      <span>单步训练算力</span>
                      <strong>${fmtFlops(prof.train_flops_per_update)}</strong>
                    </div>
                    <div class="metric-kv">
                      <span>ODE-50 推理算力</span>
                      <strong>${fmtFlops(prof.gen_flops_per_sample)}</strong>
                    </div>
                  </div>
                </div>
              </div>
            </details>`;
          })
          .join("");

        return `
        <section class="subq-group">
          <div class="subq-head">
            <h2>${escapeHtml(grp.title)}</h2>
            <span class="mono-note">${grp.arms.length} 组实验</span>
          </div>
          ${grp.desc ? `<p class="subq-desc">${escapeHtml(grp.desc)}</p>` : ""}
          <div class="exp-accordion">${rowsHtml}</div>
        </section>`;
      })
      .join("");

    stage.innerHTML = `
      <header class="q-header-block">
        <h1>${escapeHtml(q.id)}：${escapeHtml(q.title)}</h1>
        <p class="q-tension-lead">${escapeHtml(q.core_tension)}</p>

        <details class="q-fold-box">
          <summary>
            <span>展开统一实验设定与相关文献对照（${(q.references || []).length} 篇代表工作）</span>
            <span class="mono-note">默认折叠</span>
          </summary>
          <div class="q-fold-body">
            <p class="q-setting-note"><strong>控制变量设定：</strong>${escapeHtml(q.setting_summary)}</p>
            <div class="table-scroll">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>代表工作</th>
                    <th>发表出处</th>
                    <th>核心立场与待检验点</th>
                  </tr>
                </thead>
                <tbody>${refsRows}</tbody>
              </table>
            </div>
          </div>
        </details>
      </header>

      ${groupsHtml}`;
  }

  /* ---------------- View 03: Dual-Community Comparator & Master Table ---------------- */
  function syncComparatorSelects() {
    const rSel = document.getElementById("ref-select");
    const cSel = document.getElementById("cand-select");
    if (rSel) rSel.value = state.refId;
    if (cSel) cSel.value = state.candId;
  }

  function initAtlasView() {
    const arms = state.data?.atlas?.arms || [];
    const questions = state.data?.atlas?.questions || [];

    const jumpBtn = document.getElementById("jump-atlas-btn");
    if (jumpBtn) jumpBtn.textContent = `查看完整 ${arms.length} 组实验清单`;

    const optsHtml = arms
      .map((a) => `<option value="${escapeHtml(a.id)}">${escapeHtml(a.id)} — ${escapeHtml(a.title)}</option>`)
      .join("");
    const rSel = document.getElementById("ref-select");
    const cSel = document.getElementById("cand-select");
    rSel.innerHTML = optsHtml;
    cSel.innerHTML = optsHtml;
    syncComparatorSelects();

    rSel.addEventListener("change", () => {
      state.refId = rSel.value;
      renderComparison();
    });
    cSel.addEventListener("change", () => {
      state.candId = cSel.value;
      renderComparison();
    });
    document.getElementById("swap-btn").addEventListener("click", () => {
      [state.refId, state.candId] = [state.candId, state.refId];
      syncComparatorSelects();
      renderComparison();
    });

    const presetEl = document.getElementById("preset-pairs");
    presetEl.innerHTML = PRESET_COMPARISONS.map(
      (p) => `<button class="preset-btn" type="button" data-p-ref="${p.ref}" data-p-cand="${p.cand}">${escapeHtml(p.label)}</button>`
    ).join("");
    presetEl.querySelectorAll("[data-p-ref]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.refId = btn.getAttribute("data-p-ref");
        state.candId = btn.getAttribute("data-p-cand");
        syncComparatorSelects();
        renderComparison();
      });
    });

    const filterBar = document.getElementById("atlas-filter-pills");
    filterBar.innerHTML = [
      `<button class="filter-chip is-active" type="button" data-q-filter="ALL">全部 (${arms.length})</button>`,
      ...questions.map(
        (q) => `<button class="filter-chip" type="button" data-q-filter="${escapeHtml(q.id)}">${escapeHtml(q.id)} (${(q.arm_ids || []).length})</button>`
      ),
    ].join("");
    filterBar.querySelectorAll("[data-q-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.atlasFilter = btn.getAttribute("data-q-filter");
        filterBar.querySelectorAll(".filter-chip").forEach((b) => b.classList.toggle("is-active", b === btn));
        renderAtlasTable();
      });
    });

    const searchInput = document.getElementById("atlas-search");
    searchInput.addEventListener("input", () => {
      state.atlasSearch = searchInput.value.trim().toLowerCase();
      renderAtlasTable();
    });

    renderComparison();
    renderAtlasTable();
  }

  function renderComparison() {
    const barsEl = document.getElementById("budget-bars");
    const tbody = document.getElementById("diff-tbody");
    const countEl = document.getElementById("diff-count");
    const refArm = state.armsById[state.refId];
    const candArm = state.armsById[state.candId];
    if (!refArm || !candArm) return;

    if (state.refId === state.candId) {
      barsEl.innerHTML = `<div class="budget-item">请选择两个不同的实验编号进行对比。</div>`;
      tbody.innerHTML = "";
      countEl.textContent = "0 项差异";
      return;
    }

    const rp = refArm.profile;
    const cp = candArm.profile;
    const rows = [
      {
        label: "非嵌入骨干参数量（Loop 社区主准则）",
        lv: rp.unique_non_embedding_params,
        rv: cp.unique_non_embedding_params,
        fmt: fmtM,
      },
      {
        label: "模型总参数量（DiT 社区惯例）",
        lv: rp.unique_params,
        rv: cp.unique_params,
        fmt: fmtM,
      },
      {
        label: "单步期望训练算力",
        lv: rp.train_flops_per_update,
        rv: cp.train_flops_per_update,
        fmt: fmtFlops,
        extra: `P95 峰值 ${fmtFlops(cp.train_flops_p95)}`,
      },
      {
        label: "单图标准采样算力（ODE-50）",
        lv: rp.gen_flops_per_sample,
        rv: cp.gen_flops_per_sample,
        fmt: fmtFlops,
      },
    ];

    barsEl.innerHTML = rows
      .map((m) => {
        const rel = m.lv > 0 ? (m.rv - m.lv) / m.lv : 0;
        const matched = Math.abs(rel) <= 0.05;
        const sign = rel > 0 ? "+" : "";
        const pct = `${sign}${(rel * 100).toFixed(1)}%`;
        const widthPct = Math.min(100, Math.max(8, (m.rv / Math.max(m.lv, m.rv)) * 100));
        return `
        <div class="budget-item">
          <div class="budget-item-head">
            <span>${m.label}</span>
            <span class="badge ${matched ? "badge-emerald" : "badge-amber"}">${matched ? "±5% 已对齐" : "有意变化"} (${pct})</span>
          </div>
          <div class="meter-track">
            <div class="meter-fill" style="width:${widthPct.toFixed(1)}%;background:${matched ? "var(--emerald)" : "var(--cobalt)"}"></div>
          </div>
          <div class="budget-pair-nums">
            <span>${escapeHtml(state.refId)}: ${m.fmt(m.lv)}</span>
            <span>${escapeHtml(state.candId)}: ${m.fmt(m.rv)}${m.extra ? ` (${m.extra})` : ""}</span>
          </div>
        </div>`;
      })
      .join("");

    const diffs = Object.entries(diffObjects(refArm.effective_config, candArm.effective_config));
    countEl.textContent = `${diffs.length} 项差异`;
    tbody.innerHTML = diffs
      .map(
        ([k, v]) => `
        <tr>
          <td>${escapeHtml(k)}</td>
          <td class="val-ref">${escapeHtml(JSON.stringify(v.reference))}</td>
          <td class="val-cand">${escapeHtml(JSON.stringify(v.candidate))}</td>
        </tr>`
      )
      .join("");
  }

  function summarizeMechanism(arm) {
    const s = arm.summary || {};
    const top = s.topology || {};
    const topoStr =
      top.kind === "dense"
        ? `Dense ${top.depth}L (${s.hidden_size}d)`
        : `Sandwich ${top.prelude}/${top.core}/${top.coda}`;
    const res = s.residual || {};
    const resStr =
      res.rule === "inv_total_rounds"
        ? `${res.scope}: 1/R`
        : `${res.scope}: α=${res.alpha}${res.adaptive_gate ? " + 自适应门控" : ""}`;
    const extras = [];
    if (s.norm === "rmsnorm") extras.push("Modern(RoPE/SwiGLU)");
    if (s.sharing?.norm_per_visit) extras.push("Per-Visit Norm");
    if (s.sharing?.adaln_per_visit) extras.push("Per-Visit adaLN");
    if (s.loop_condition?.kind && s.loop_condition.kind !== "none") extras.push(s.loop_condition.kind);
    if (s.state?.input_reinjection && s.state.input_reinjection !== "none") extras.push(`重注:${s.state.input_reinjection}`);
    if (s.prefix_objective?.kind && s.prefix_objective.kind !== "none") extras.push(`监督:${s.prefix_objective.kind}`);
    if (s.loop_train?.grad_visits != null) extras.push(`TBPTT=${s.loop_train.grad_visits}`);
    return [topoStr, resStr, ...extras].join(" | ");
  }

  function renderAtlasTable() {
    const arms = state.data?.atlas?.arms || [];
    const tbody = document.getElementById("atlas-tbody");
    const filtered = arms.filter((a) => {
      if (state.atlasFilter !== "ALL" && a.question !== state.atlasFilter) return false;
      if (!state.atlasSearch) return true;
      const hay = `${a.id} ${a.title} ${a.hypothesis} ${summarizeMechanism(a)}`.toLowerCase();
      return hay.includes(state.atlasSearch);
    });

    tbody.innerHTML = filtered
      .map((a) => {
        const tier = TIER_META[a.tier] || TIER_META.runnable;
        const prof = a.profile || {};
        const depths = (a.summary?.candidate_depths || []).join(", ");
        return `
        <tr>
          <td>
            <div><strong class="arm-code">${escapeHtml(a.id)}</strong> <span class="badge ${tier.cls}">${tier.label}</span></div>
            <div class="mono-note">${escapeHtml(a.title)}</div>
          </td>
          <td><button class="text-action" type="button" data-table-q="${escapeHtml(a.question)}">${escapeHtml(a.question)}</button></td>
          <td>${escapeHtml(summarizeMechanism(a))}</td>
          <td class="num-col">${fmtM(prof.unique_non_embedding_params)}</td>
          <td class="num-col">${fmtFlops(prof.train_flops_per_update)}</td>
          <td class="mono-note">K ∈ {${escapeHtml(depths)}}</td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-table-q]").forEach((btn) => {
      btn.addEventListener("click", () => openQuestion(btn.getAttribute("data-table-q")));
    });
  }

  /* ---------------- View 04: Empirical Findings & Quantitative Charts ---------------- */
  function initInsightsView() {
    const prior = state.data?.atlas?.prior_findings || {};
    const armsCount = (state.data?.atlas?.arms || []).length;
    const tabLabel = document.getElementById("tab-frontier-label");
    if (tabLabel) tabLabel.textContent = `${armsCount} 组实验：非嵌入参数与训练算力`;

    if (prior.context_note) {
      document.getElementById("prior-context-lead").textContent = prior.context_note;
    }
    const grid = document.getElementById("prior-highlights-grid");
    grid.innerHTML = (prior.highlights || [])
      .map(
        (h) => `
        <article class="finding-item">
          <span class="finding-scope">${escapeHtml(h.tag)}</span>
          <h3>${escapeHtml(h.title)}</h3>
          <p>${escapeHtml(h.summary)}</p>
        </article>`
      )
      .join("");

    document.querySelectorAll(".fig-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeChart = btn.getAttribute("data-tab");
        document.querySelectorAll(".fig-tab").forEach((b) => b.classList.toggle("is-active", b === btn));
        renderActiveChart();
      });
    });
  }

  function renderActiveChart() {
    const stage = document.getElementById("chart-stage");
    const titleEl = document.getElementById("chart-title");
    const statusEl = document.getElementById("chart-status");
    const footEl = document.getElementById("chart-footnote");
    if (!stage || !state.data) return;

    if (state.activeChart === "atlas-frontier") {
      const arms = state.data.atlas.arms || [];
      titleEl.textContent = "全景实验：非嵌入骨干参数量与单步期望训练算力";
      statusEl.textContent = "CPU 精确解析账本";

      const W = 840, H = 330, padL = 68, padR = 36, padT = 26, padB = 46;
      const xs = arms.map((a) => a.profile.unique_non_embedding_params / 1e6);
      const ys = arms.map((a) => a.profile.train_flops_per_update / 1e12);
      const minX = Math.floor(Math.min(...xs) - 2.5);
      const maxX = Math.ceil(Math.max(...xs) + 3.5);
      const minY = Math.max(0.4, Math.floor((Math.min(...ys) - 0.15) * 10) / 10);
      const maxY = Math.ceil((Math.max(...ys) + 0.15) * 10) / 10;

      const sx = (x) => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
      const sy = (y) => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);

      const d12 = state.armsById["BASE-D12"]?.profile;
      const d8 = state.armsById["BASE-D8"]?.profile;

      const bucketCount = {};
      const labelTargets = new Set([
        "BASE-D12",
        "BASE-D8",
        "BASE-TALL-D12",
        "MODERN-D12",
        "Q1-PURE-080",
        "Q1-SAND-161",
        "LOOP-S2",
        "Q1-VISIT-ADALN",
        "Q2-MODERN-LOOP",
        "Q3-TRAJ-SUP",
        "Q3-TBPTT-G2",
      ]);

      const pointsSvg = arms
        .map((a) => {
          const px = a.profile.unique_non_embedding_params / 1e6;
          const py = a.profile.train_flops_per_update / 1e12;
          const key = `${px.toFixed(1)}_${py.toFixed(2)}`;
          const idx = bucketCount[key] || 0;
          bucketCount[key] = idx + 1;
          const cx = sx(px) + (idx % 3) * 5;
          const cy = sy(py) - Math.floor(idx / 3) * 5;
          const isDense = a.profile.topology === "dense";
          const color = isDense ? "var(--cobalt)" : "var(--cyan)";
          const showLbl = labelTargets.has(a.id);
          return `
            <g>
              <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5" fill="${color}" stroke="var(--surface)" stroke-width="1.5">
                <title>${escapeHtml(a.id)}: ${px.toFixed(2)}M 非嵌入参数, ${py.toFixed(2)} TFLOPs/步</title>
              </circle>
              ${
                showLbl
                  ? `<text x="${(cx + 8).toFixed(1)}" y="${(cy + 4 - (idx % 2) * 11).toFixed(1)}" fill="var(--carbon)" font-family="var(--font-mono)" font-size="10.5">${escapeHtml(a.id)}</text>`
                  : ""
              }
            </g>`;
        })
        .join("");

      const yTicks = [minY, (minY + maxY) / 2, maxY];
      const xTicks = [minX, (minX + maxX) / 2, maxX];

      stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          ${yTicks
            .map(
              (v) => `
            <line x1="${padL}" y1="${sy(v)}" x2="${W - padR}" y2="${sy(v)}" stroke="var(--line)" />
            <text x="${padL - 10}" y="${sy(v) + 4}" text-anchor="end" fill="var(--muted)" font-family="var(--font-mono)" font-size="11">${v.toFixed(2)}</text>`
            )
            .join("")}
          ${xTicks
            .map(
              (v) => `
            <line x1="${sx(v)}" y1="${padT}" x2="${sx(v)}" y2="${H - padB}" stroke="var(--line)" />
            <text x="${sx(v)}" y="${H - padB + 18}" text-anchor="middle" fill="var(--muted)" font-family="var(--font-mono)" font-size="11">${v.toFixed(0)}M</text>`
            )
            .join("")}
          ${
            d12
              ? `<line x1="${padL}" y1="${sy(d12.train_flops_per_update / 1e12)}" x2="${W - padR}" y2="${sy(d12.train_flops_per_update / 1e12)}" stroke="var(--cobalt)" stroke-dasharray="5 4" />
                 <text x="${W - padR - 4}" y="${sy(d12.train_flops_per_update / 1e12) - 6}" text-anchor="end" fill="var(--cobalt)" font-size="11">12 层等训练算力基准线</text>`
              : ""
          }
          ${
            d8
              ? `<line x1="${sx(d8.unique_non_embedding_params / 1e6)}" y1="${padT}" x2="${sx(d8.unique_non_embedding_params / 1e6)}" y2="${H - padB}" stroke="var(--cyan)" stroke-dasharray="4 4" />
                 <text x="${sx(d8.unique_non_embedding_params / 1e6) + 6}" y="${padT + 12}" fill="var(--cyan)" font-size="11">8 块等非嵌入参数轴 (~18.9M)</text>`
              : ""
          }
          <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--line-strong)" />
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--line-strong)" />
          ${pointsSvg}
          <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--graphite)" font-size="12">非嵌入骨干参数量（百万）</text>
          <text x="16" y="${(padT + H - padB) / 2}" text-anchor="middle" transform="rotate(-90 16 ${(padT + H - padB) / 2})" fill="var(--graphite)" font-size="12">单步训练算力（TFLOPs）</text>
        </svg>`;
      footEl.textContent =
        "深蓝色点为四个 Q0 非循环参照基准（BASE-D12、BASE-D8、BASE-TALL-D12、MODERN-D12），青色点为 Q1–Q5 循环实验臂。可以看到 BASE-TALL-D12 与核心循环簇精确落在同一非嵌入参数与同一训练算力交点上。";
      return;
    }

    if (state.activeChart === "stage1-extrap") {
      const curveData = state.data.atlas.prior_findings?.stage1_x0_mse_curves;
      titleEl.textContent = "先验实证：等算力续训（600k TFLOPs）在未见深度 R=1..16 上的干净图像 x₀-MSE";
      statusEl.textContent = "DyLoMo-DiT-B 实测 (val-1024)";

      const depths = curveData.depths;
      const series = curveData.series;
      const colors = { A: "var(--muted)", D: "var(--amber)", B: "var(--cobalt)", G: "var(--cyan)" };
      const W = 840, H = 320, padL = 68, padR = 36, padT = 28, padB = 46;
      const minY = 0.193, maxY = 0.245; // clip R=1 A=0.2618 cleanly at top with label
      const sx = (idx) => padL + (idx / (depths.length - 1)) * (W - padL - padR);
      const sy = (v) => H - padB - ((Math.min(maxY, v) - minY) / (maxY - minY)) * (H - padT - padB);

      const yTicks = [0.195, 0.210, 0.225, 0.240];
      stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          <rect x="${sx(2)}" y="${padT}" width="${W - padR - sx(2)}" height="${H - padT - padB}" fill="var(--panel)" opacity="0.7" />
          <text x="${sx(2) + 8}" y="${padT + 16}" fill="var(--muted)" font-size="11">训练未见外推区间 (R > 4)</text>

          ${yTicks
            .map(
              (v) => `
            <line x1="${padL}" y1="${sy(v)}" x2="${W - padR}" y2="${sy(v)}" stroke="var(--line)" />
            <text x="${padL - 10}" y="${sy(v) + 4}" text-anchor="end" fill="var(--muted)" font-family="var(--font-mono)" font-size="11">${v.toFixed(3)}</text>`
            )
            .join("")}
          ${depths
            .map(
              (d, i) => `
            <line x1="${sx(i)}" y1="${padT}" x2="${sx(i)}" y2="${H - padB}" stroke="var(--line)" stroke-dasharray="2 3" />
            <text x="${sx(i)}" y="${H - padB + 18}" text-anchor="middle" fill="var(--carbon)" font-family="var(--font-mono)" font-size="11.5">R=${d}</text>`
            )
            .join("")}

          ${series
            .map((s) => {
              const col = colors[s.id] || "var(--carbon)";
              const pts = s.values.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
              return `
              <g>
                <polyline fill="none" stroke="${col}" stroke-width="${s.id === "G" ? "2.6" : "1.8"}" points="${pts}" />
                ${s.values
                  .map(
                    (v, i) =>
                      `<circle cx="${sx(i).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="3.8" fill="${col}"><title>${escapeHtml(s.label)} @ R=${depths[i]}: ${v.toFixed(4)}</title></circle>`
                  )
                  .join("")}
              </g>`;
            })
            .join("")}

          <!-- 图例 -->
          ${series
            .map((s, idx) => {
              const lx = padL + 12 + (idx % 2) * 340;
              const ly = padT + 34 + Math.floor(idx / 2) * 20;
              return `
              <g>
                <line x1="${lx}" y1="${ly - 4}" x2="${lx + 18}" y2="${ly - 4}" stroke="${colors[s.id]}" stroke-width="2.4" />
                <text x="${lx + 24}" y="${ly}" fill="var(--carbon)" font-size="11.5">${escapeHtml(s.label)}</text>
              </g>`;
            })
            .join("")}

          <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--line-strong)" />
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--line-strong)" />
          <text x="${(padL + W - padR) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--graphite)" font-size="12">推理循环轮数 R（越低越优）</text>
          <text x="15" y="${(padT + H - padB) / 2}" text-anchor="middle" transform="rotate(-90 15 ${(padT + H - padB) / 2})" fill="var(--graphite)" font-size="12">干净图像 x₀-MSE</text>
        </svg>`;
      footEl.textContent =
        "固定步长方案 D 在未见超深区间 R=12, 16 发生明显过冲；引入零初始化自适应残差门控（G）后，R=16 误差大幅回落，并在 R=1、6、8 同时取得最优——但所有预训练续训曲线在 R≥6 仍趋于平台而非单调下降，这正是我们在 LoopDiT-Lab 从头训练验证 Q2–Q3 的直接动因。";
      return;
    }

    // gate-and-snr
    const damp = state.data.atlas.prior_findings?.adaptive_gate_damping;
    const tGain = state.data.atlas.prior_findings?.timestep_x0_gain || [];
    titleEl.textContent = "先验实证：自适应门控跨轮收缩乘子（左）与分噪声时间步 x₀-MSE 净收益（右）";
    statusEl.textContent = "Stage 0.5 & Stage 1 实测";

    const W1 = 400, H1 = 270, pL = 52, pR = 24, pT = 24, pB = 42;
    const sx1 = (i) => pL + (i / (damp.depths.length - 1)) * (W1 - pL - pR);
    const sy1 = (v) => H1 - pB - ((v - 0.55) / (1.05 - 0.55)) * (H1 - pT - pB);

    const maxGain = 0.018;
    const sy2 = (v) => H1 - pB - (v / maxGain) * (H1 - pT - pB);

    stage.innerHTML = `
      <div class="dual-figure-grid">
        <svg viewBox="0 0 ${W1} ${H1}">
          ${[0.6, 0.8, 1.0]
            .map(
              (v) => `
            <line x1="${pL}" y1="${sy1(v)}" x2="${W1 - pR}" y2="${sy1(v)}" stroke="var(--line)" />
            <text x="${pL - 8}" y="${sy1(v) + 4}" text-anchor="end" fill="var(--muted)" font-family="var(--font-mono)" font-size="10.5">${v.toFixed(1)}</text>`
            )
            .join("")}
          <polyline fill="none" stroke="var(--cobalt)" stroke-width="2.2" points="${damp.attn_gate.map((v, i) => `${sx1(i)},${sy1(v)}`).join(" ")}" />
          <polyline fill="none" stroke="var(--cyan)" stroke-width="2.2" points="${damp.mlp_gate.map((v, i) => `${sx1(i)},${sy1(v)}`).join(" ")}" />
          ${damp.depths
            .map(
              (d, i) => `
            <circle cx="${sx1(i)}" cy="${sy1(damp.attn_gate[i])}" r="4" fill="var(--cobalt)" />
            <circle cx="${sx1(i)}" cy="${sy1(damp.mlp_gate[i])}" r="4" fill="var(--cyan)" />
            <text x="${sx1(i)}" y="${H1 - pB + 18}" text-anchor="middle" fill="var(--carbon)" font-family="var(--font-mono)" font-size="11">R=${d}</text>`
            )
            .join("")}
          <text x="${W1 - pR}" y="${pT + 14}" text-anchor="end" fill="var(--cobalt)" font-size="11">Attention 门控 (1.01 → 0.67)</text>
          <text x="${W1 - pR}" y="${pT + 30}" text-anchor="end" fill="var(--cyan)" font-size="11">FFN 门控 (0.96 → 0.60)</text>
          <line x1="${pL}" y1="${H1 - pB}" x2="${W1 - pR}" y2="${H1 - pB}" stroke="var(--line-strong)" />
          <line x1="${pL}" y1="${pT}" x2="${pL}" y2="${H1 - pB}" stroke="var(--line-strong)" />
          <text x="${(pL + W1 - pR) / 2}" y="${H1 - 6}" text-anchor="middle" fill="var(--graphite)" font-size="11.5">自发学出的平均残差门控乘子</text>
        </svg>

        <svg viewBox="0 0 ${W1} ${H1}">
          ${[0.0, 0.008, 0.016]
            .map(
              (v) => `
            <line x1="${pL + 6}" y1="${sy2(v)}" x2="${W1 - pR}" y2="${sy2(v)}" stroke="var(--line)" />
            <text x="${pL}" y="${sy2(v) + 4}" text-anchor="end" fill="var(--muted)" font-family="var(--font-mono)" font-size="10.5">${v.toFixed(3)}</text>`
            )
            .join("")}
          ${tGain
            .map((item, i) => {
              const bw = 58;
              const bx = pL + 38 + i * 98;
              const by = sy2(item.x0_mse_gain);
              const bh = H1 - pB - by;
              return `
              <g>
                <rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="3" fill="${i === 1 ? "var(--cyan)" : "var(--cobalt)"}" opacity="0.88" />
                <text x="${bx + bw / 2}" y="${by - 6}" text-anchor="middle" fill="var(--carbon)" font-family="var(--font-mono)" font-size="10.5">+${item.x0_mse_gain.toFixed(4)}</text>
                <text x="${bx + bw / 2}" y="${H1 - pB + 18}" text-anchor="middle" fill="var(--carbon)" font-family="var(--font-mono)" font-size="11">t=${item.t}</text>
              </g>`;
            })
            .join("")}
          <line x1="${pL + 6}" y1="${H1 - pB}" x2="${W1 - pR}" y2="${H1 - pB}" stroke="var(--line-strong)" />
          <line x1="${pL + 6}" y1="${pT}" x2="${pL + 6}" y2="${H1 - pB}" stroke="var(--line-strong)" />
          <text x="${(pL + W1 - pR) / 2}" y="${H1 - 6}" text-anchor="middle" fill="var(--graphite)" font-size="11.5">循环 R: 1→3 干净图像 x₀-MSE 改善量 (N=1024)</text>
        </svg>
      </div>`;
    footEl.textContent =
      "左图显示模型无需显式轮次编号，仅凭隐状态演化即可在超深循环中自动压低步长乘子以维持不动点稳定；右图证实循环去噪在中段语义成形期（t=250, 450）贡献了最大的干净图像误差改善，直接支撑 Q4 全时间步动态分配方案。";
  }

  /* ---------------- Boot ---------------- */
  async function boot() {
    initTopControls();
    initSchematicControls();
    renderHotspotLegend();

    try {
      const resp = await fetch("data/dashboard.json", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.data = data;

      (data.atlas?.arms || []).forEach((a) => {
        state.armsById[a.id] = a;
      });
      (data.atlas?.questions || []).forEach((q) => {
        state.questionsById[q.id] = q;
      });
      state.runsByArm = {};
      (data.runs || []).forEach((r) => {
        for (const key of new Set([r.arm_id, r.atlas_arm, r.config_id].filter(Boolean))) {
          if (!state.runsByArm[key]) state.runsByArm[key] = [];
          state.runsByArm[key].push(r);
        }
      });

      renderSchematicReadout();
      renderSchematicSvg();
      renderMindmap();
      renderQuestionTabs();
      renderQuestionArticle();
      initAtlasView();
      initInsightsView();
      renderActiveChart();
    } catch (err) {
      const wrap = document.getElementById("arch-canvas-wrap");
      if (wrap) {
        wrap.innerHTML = `<p style="padding:16px;color:var(--graphite)">无法加载实验图谱数据（${escapeHtml(err.message)}）。请运行 <code>python scripts/export_site_data.py</code> 生成 <code>docs/site/data/dashboard.json</code> 后刷新页面。</p>`;
      }
    }
  }

  boot();
})();
