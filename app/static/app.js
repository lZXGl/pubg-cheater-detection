/* ==========================================================================
   PUBG Anti-Cheat ML — Client Controller
   Tabs: Live Scanner | Model Arena | Threshold Lab | Beat the Model
   Zero static cartoon images — 100% live interactive SVG telemetry & real ML
   ========================================================================== */

(() => {
  "use strict";

  const PRESETS = {
    clean_pro: {
      key: "clean_pro",
      label: "Clean Pro",
      stats: {
        kills: 18,
        headshotKills: 6,
        damageDealt: 1900,
        longestKill: 250,
        walkDistance: 2800,
        rideDistance: 1200,
        swimDistance: 0,
        weaponsAcquired: 6,
        heals: 4,
        boosts: 5,
        matchDuration: 1650,
        killPlace: 1,
        winPlacePerc: 1.0,
        DBNOs: 10,
        killStreaks: 3,
        matchType: "squad-fpp",
      },
    },
    aimbot: {
      key: "aimbot",
      label: "Aimbot",
      stats: {
        kills: 14,
        headshotKills: 14,
        damageDealt: 1500,
        longestKill: 180,
        walkDistance: 2500,
        rideDistance: 0,
        swimDistance: 0,
        weaponsAcquired: 5,
        heals: 2,
        boosts: 3,
        matchDuration: 1500,
        killPlace: 1,
        winPlacePerc: 0.95,
        DBNOs: 8,
        killStreaks: 4,
        matchType: "squad-fpp",
      },
    },
    teleport: {
      key: "teleport",
      label: "Teleport",
      stats: {
        kills: 3,
        headshotKills: 1,
        damageDealt: 310,
        longestKill: 45,
        walkDistance: 0,
        rideDistance: 0,
        swimDistance: 0,
        weaponsAcquired: 1,
        heals: 0,
        boosts: 0,
        matchDuration: 1350,
        killPlace: 12,
        winPlacePerc: 0.35,
        DBNOs: 2,
        killStreaks: 2,
        matchType: "squad-fpp",
      },
    },
    speedhack: {
      key: "speedhack",
      label: "Speedhack",
      stats: {
        kills: 2,
        headshotKills: 0,
        damageDealt: 273.3,
        longestKill: 136.8,
        walkDistance: 16000,
        rideDistance: 1575,
        swimDistance: 59.05,
        weaponsAcquired: 3,
        heals: 1,
        boosts: 3,
        matchDuration: 1200,
        killPlace: 11,
        winPlacePerc: 1.0,
        killPoints: 1300,
        killStreaks: 1,
        maxPlace: 97,
        numGroups: 93,
        rankPoints: -1,
        winPoints: 1583,
        matchType: "solo-fpp",
      },
    },
  };

  // All 15 exact physical anomaly rules from src/data_prep.py
  const PHYSICAL_RULES = [
    { key: "aimbot_headshot", label: "100% Headshot Lock" },
    { key: "aimbot_high_kill_hs", label: "High-Kill HS Rate" },
    { key: "excessive_kills", label: "Excessive Kills" },
    { key: "lobby_wipe_80pct", label: "Lobby Wipe (≥80%)" },
    { key: "impossible_longest_kill", label: "Impossible Kill Range" },
    { key: "zero_dist_kills", label: "Zero-Distance Kills" },
    { key: "impossible_walk_dist", label: "Walk Distance Cap" },
    { key: "impossible_ride_dist", label: "Ride Distance Cap" },
    { key: "impossible_swim_dist", label: "Swim Distance Cap" },
    { key: "impossible_walk_speed", label: "Speedhack Velocity" },
    { key: "excessive_weapons", label: "Weapon Loot Cap" },
    { key: "excessive_heals", label: "Heal Item Cap" },
    { key: "excessive_boosts", label: "Boost Item Cap" },
    { key: "excessive_damage", label: "Damage Output Cap" },
    { key: "excessive_road_kills", label: "Road Kill Cap" },
  ];

  const RULE_LABELS = Object.fromEntries(PHYSICAL_RULES.map((r) => [r.key, r.label]));

  // 6 Radar Axes with gentle power-curve scaling so Match Avg and spikes are both readable
  const RADAR_AXES = [
    { key: "kills", label: "Kills", max: 28, power: 0.55, avg: 0.91, fmt: (v) => `${Math.round(v)}` },
    { key: "hsRate", label: "Headshot %", max: 100, power: 0.85, avg: 24.5, fmt: (v) => `${v.toFixed(0)}%` },
    { key: "damage", label: "Damage", max: 3000, power: 0.55, avg: 129.3, fmt: (v) => `${Math.round(v)}` },
    { key: "walkSpeed", label: "Walk Speed", max: 8.5, power: 0.65, avg: 0.77, fmt: (v) => `${v.toFixed(1)}m/s` },
    { key: "longestKill", label: "Longest Kill", max: 800, power: 0.55, avg: 23.0, fmt: (v) => `${Math.round(v)}m` },
    { key: "lootHeals", label: "Heals / Loot", max: 28, power: 0.68, avg: 6.2, fmt: (v) => `${Math.round(v)}` },
  ];

  const RADAR_CX = 160;
  const RADAR_CY = 124;
  const RADAR_R = 82;
  const GAUGE_ARC_LEN = Math.PI * 92; // 289.0265

  const state = {
    activeTab: "scanner",
    activePreset: "clean_pro",
    customBaseStats: null,
    useBehavioralOnly: false,
    fullThreshold: 0.50,
    behavioralThreshold: 0.94,
    globalKillsMean: 0.911843,
    scanToken: 0,
    scanAbort: null,
    overview: null,
    arenaFilter: "all",
    thresholdAbort: null,
    prevCm: null,
    rulesExpanded: true,
    sfxEnabled: true,
    odometerRaf: 0,
    lastProbPct: 0,
    challenge: {
      current: null,
      revealed: false,
      loading: false,
      rounds: 0,
      userScore: 0,
      modelScore: 0,
      streak: 0,
      abort: null,
    },
  };

  // ---------------------------------------------------------------------------
  // 0. Web Audio API Tactical SFX (Pure Oscillators, Zero External Files)
  // ---------------------------------------------------------------------------
  const sfx = (() => {
    let ctx = null;

    async function ensureReadyCtx() {
      if (!state.sfxEnabled) return null;
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      if (!ctx) {
        try {
          ctx = new AudioCtx();
        } catch {
          return null;
        }
      }
      if (ctx.state === "suspended") {
        try {
          await ctx.resume();
        } catch {
          return null;
        }
      }
      return ctx.state === "running" ? ctx : null;
    }

    async function unlock() {
      await ensureReadyCtx();
    }

    async function playScanSweep() {
      const c = await ensureReadyCtx();
      if (!c) return;
      const now = c.currentTime;
      const osc = c.createOscillator();
      const gain = c.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(320, now);
      osc.frequency.exponentialRampToValueAtTime(880, now + 0.22);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.25, now + 0.025);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.22);

      osc.connect(gain);
      gain.connect(c.destination);
      osc.start(now);
      osc.stop(now + 0.23);
    }

    async function playCleanChime() {
      const c = await ensureReadyCtx();
      if (!c) return;
      const now = c.currentTime;
      const notes = [523.25, 659.25]; // C5 -> E5 crisp emerald chime
      notes.forEach((freq, i) => {
        const t = now + i * 0.095;
        const osc = c.createOscillator();
        const gain = c.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, t);

        gain.gain.setValueAtTime(0.0001, t);
        gain.gain.linearRampToValueAtTime(0.25, t + 0.018);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.26);

        osc.connect(gain);
        gain.connect(c.destination);
        osc.start(t);
        osc.stop(t + 0.28);
      });
    }

    async function playAlertPing() {
      const c = await ensureReadyCtx();
      if (!c) return;
      const now = c.currentTime;
      const pings = [780, 585]; // crisp tactical double-ping
      pings.forEach((freq, i) => {
        const t = now + i * 0.11;
        const osc = c.createOscillator();
        const gain = c.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(freq, t);

        gain.gain.setValueAtTime(0.0001, t);
        gain.gain.linearRampToValueAtTime(0.25, t + 0.012);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.13);

        osc.connect(gain);
        gain.connect(c.destination);
        osc.start(t);
        osc.stop(t + 0.14);
      });
    }

    return { unlock, playScanSweep, playCleanChime, playAlertPing };
  })();

  function updateSfxButtonUI() {
    const btn = $("#btn-sfx-toggle");
    const icon = $("#sfx-toggle-icon");
    const lbl = $("#sfx-toggle-label");
    if (!btn || !icon || !lbl) return;
    btn.classList.toggle("muted", !state.sfxEnabled);
    btn.setAttribute("aria-pressed", String(state.sfxEnabled));
    icon.textContent = state.sfxEnabled ? "🔊" : "🔇";
    lbl.textContent = state.sfxEnabled ? "SFX" : "Muted";
  }

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));
  const reducedMotionMQ = window.matchMedia("(prefers-reduced-motion: reduce)");
  const isReducedMotion = () => reducedMotionMQ.matches;

  function escHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  // ---------------------------------------------------------------------------
  // 1. Sliding Pill Helpers (GPU clip-path)
  // ---------------------------------------------------------------------------
  function syncClipPill(container, activeEl, pill, instant = false, radius = 7) {
    if (!container || !activeEl || !pill) return;
    const cRect = container.getBoundingClientRect();
    const bRect = activeEl.getBoundingClientRect();
    if (cRect.width < 10 || bRect.width < 10) return;

    const t = Math.max(0, bRect.top - cRect.top);
    const r = Math.max(0, cRect.right - bRect.right);
    const b = Math.max(0, cRect.bottom - bRect.bottom);
    const l = Math.max(0, bRect.left - cRect.left);

    if (instant) pill.style.transition = "none";
    pill.style.clipPath = `inset(${t.toFixed(1)}px ${r.toFixed(1)}px ${b.toFixed(1)}px ${l.toFixed(1)}px round ${radius}px)`;
    container.classList.add("pill-ready");

    if (instant) {
      requestAnimationFrame(() => {
        pill.style.transition = "";
      });
    }
  }

  function syncTabIndicator(instant = false) {
    const nav = $("#primary-tabs");
    syncClipPill(nav, nav && nav.querySelector(".tab-btn.active"), $("#tab-slide-pill"), instant, 7);
  }

  function syncModelToggleIndicator(instant = false) {
    const wrap = $("#model-mode-switch");
    syncClipPill(wrap, wrap && wrap.querySelector(".model-toggle-btn.active"), $("#model-mode-pill"), instant, 6);
  }

  // ---------------------------------------------------------------------------
  // 2. Tab Switching
  // ---------------------------------------------------------------------------
  function switchTab(tabName) {
    const changed = state.activeTab !== tabName;
    state.activeTab = tabName;

    $$(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    $$(".tab-panel").forEach((panel) => {
      const active = panel.id === `tab-${tabName}`;
      panel.classList.toggle("active", active);
      panel.hidden = !active;
      if (active && changed) {
        panel.classList.remove("tab-entering");
        void panel.offsetWidth;
        panel.classList.add("tab-entering");
      }
    });

    syncTabIndicator(false);

    if (tabName === "scanner") {
      requestAnimationFrame(() => syncModelToggleIndicator(true));
    } else if (tabName === "arena" && changed) {
      renderArenaTable(true);
      replayAblationBars();
    } else if (tabName === "challenge") {
      if (!state.challenge.current && !state.challenge.loading) {
        loadMysteryPlayer(false);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 3. Live 6-Axis Radar / Spider Chart (Reusable Pure Animated SVG Engine)
  // ---------------------------------------------------------------------------
  function radarPoint(axisIdx, normVal, radiusScale = RADAR_R) {
    const angle = -Math.PI / 2 + (axisIdx * 2 * Math.PI) / RADAR_AXES.length;
    const r = Math.max(0.06, Math.min(1, normVal)) * radiusScale;
    return [RADAR_CX + r * Math.cos(angle), RADAR_CY + r * Math.sin(angle)];
  }

  function normAxisVal(raw, axis) {
    const clamped = Math.max(0, Math.min(axis.max, Number(raw) || 0));
    if (clamped <= 0) return 0.06;
    return Math.max(0.06, Math.min(1, Math.pow(clamped / axis.max, axis.power)));
  }

  function triggerRadarSweep(overlaySelector) {
    if (isReducedMotion()) return;
    const el = $(overlaySelector);
    if (!el) return;
    el.classList.remove("sweeping");
    void el.offsetWidth;
    el.classList.add("sweeping");
  }

  function createRadarController(prefix = "") {
    const id = (suffix) => `#${prefix}${suffix}`;
    let currentNorms = [0.2, 0.2, 0.2, 0.2, 0.2, 0.2];
    let rawVals = [0, 0, 0, 0, 0, 0];
    let rafId = 0;

    function initStatic() {
      const gridLayer = $(id("radar-grid-layer"));
      const labelsLayer = $(id("radar-labels-layer"));
      const avgPoly = $(id("radar-avg-poly"));
      if (!gridLayer || !labelsLayer || !avgPoly) return;

      const ringLevels = [0.33, 0.66, 1.0];
      let gridMarkup = "";
      ringLevels.forEach((lvl) => {
        const pts = RADAR_AXES.map((_, i) => radarPoint(i, lvl).map((n) => n.toFixed(1)).join(",")).join(" ");
        gridMarkup += `<polygon class="radar-grid-ring" points="${pts}" />`;
      });

      RADAR_AXES.forEach((_, i) => {
        const [x, y] = radarPoint(i, 1.0);
        gridMarkup += `<line class="radar-axis-line" x1="${RADAR_CX}" y1="${RADAR_CY}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" />`;
      });
      gridLayer.innerHTML = gridMarkup;

      const avgPts = RADAR_AXES.map((ax, i) =>
        radarPoint(i, normAxisVal(ax.avg, ax)).map((n) => n.toFixed(1)).join(",")
      ).join(" ");
      avgPoly.setAttribute("points", avgPts);

      labelsLayer.innerHTML = RADAR_AXES.map((ax, i) => {
        const angle = -Math.PI / 2 + (i * 2 * Math.PI) / RADAR_AXES.length;
        const lx = RADAR_CX + (RADAR_R + 22) * Math.cos(angle);
        const ly = RADAR_CY + (RADAR_R + 20) * Math.sin(angle);
        const anchor = Math.abs(Math.cos(angle)) < 0.2 ? "middle" : Math.cos(angle) > 0 ? "start" : "end";
        const dy = Math.sin(angle) < -0.7 ? -4 : Math.sin(angle) > 0.7 ? 10 : 3;
        return `
          <text class="radar-axis-label" x="${lx.toFixed(1)}" y="${(ly + dy).toFixed(1)}" text-anchor="${anchor}">${ax.label}</text>
          <text class="radar-axis-val" id="${prefix}radar-val-${i}" x="${lx.toFixed(1)}" y="${(ly + dy + 12).toFixed(1)}" text-anchor="${anchor}">—</text>
        `;
      }).join("");
    }

    function setColorByRisk(risk) {
      const poly = $(id("radar-player-poly"));
      const legendDot = $(id("radar-legend-dot"));
      const dots = $$(`${id("radar-dots-layer")} circle`);
      if (!poly) return;

      const palette = {
        idle: { stroke: "#38BDF8", fill: "rgba(56, 189, 248, 0.17)" },
        low: { stroke: "#10B981", fill: "rgba(16, 185, 129, 0.17)" },
        medium: { stroke: "#F59E0B", fill: "rgba(245, 158, 11, 0.18)" },
        high: { stroke: "#EF4444", fill: "rgba(239, 68, 68, 0.2)" },
      };
      const c = palette[risk] || palette.idle;
      poly.style.stroke = c.stroke;
      poly.style.fill = c.fill;
      if (legendDot) {
        legendDot.style.background = c.stroke;
        legendDot.style.boxShadow = `0 0 8px ${c.stroke}`;
      }
      dots.forEach((d) => d.setAttribute("fill", c.stroke));
    }

    function paintVertices(norms) {
      const poly = $(id("radar-player-poly"));
      const dotsLayer = $(id("radar-dots-layer"));
      if (!poly || !dotsLayer) return;

      const coords = norms.map((n, i) => radarPoint(i, n));
      poly.setAttribute("points", coords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" "));

      const stroke = poly.style.stroke || "#38BDF8";
      dotsLayer.innerHTML = coords
        .map(
          ([x, y], i) =>
            `<circle class="radar-vertex-dot" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.4" fill="${stroke}" stroke="#09090B" stroke-width="1.2"><title>${RADAR_AXES[i].label}: ${RADAR_AXES[i].fmt(rawVals[i])}</title></circle>`
        )
        .join("");
    }

    function update(payload, instant = false) {
      const kills = Number(payload.kills) || 0;
      const hsKills = Number(payload.headshotKills) || 0;
      const dur = Number(payload.matchDuration) || 0;
      const hsPct = kills > 0 ? Math.min(100, (hsKills / kills) * 100) : 0;
      const walkSpeed = dur > 0 ? (Number(payload.walkDistance) || 0) / dur : 0;
      const lootHeals = (Number(payload.heals) || 0) + (Number(payload.boosts) || 0) + (Number(payload.weaponsAcquired) || 0);

      rawVals = [
        Math.max(0, kills),
        Math.max(0, hsPct),
        Math.max(0, Number(payload.damageDealt) || 0),
        Math.max(0, walkSpeed),
        Math.max(0, Number(payload.longestKill) || 0),
        Math.max(0, lootHeals),
      ];

      rawVals.forEach((v, i) => {
        const lbl = $(`#${prefix}radar-val-${i}`);
        if (lbl) lbl.textContent = RADAR_AXES[i].fmt(v);
      });

      const targetNorms = rawVals.map((v, i) => normAxisVal(v, RADAR_AXES[i]));

      if (instant || isReducedMotion()) {
        if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
        currentNorms = [...targetNorms];
        paintVertices(currentNorms);
        return;
      }

      if (rafId) cancelAnimationFrame(rafId);
      const startNorms = [...currentNorms];
      const startTime = performance.now();
      const duration = 260;

      const tick = (now) => {
        const t = Math.min(1, (now - startTime) / duration);
        const ease = 1 - Math.pow(1 - t, 3);
        const interp = startNorms.map((s, i) => s + (targetNorms[i] - s) * ease);
        currentNorms = interp;
        paintVertices(interp);
        if (t < 1) {
          rafId = requestAnimationFrame(tick);
        } else {
          rafId = 0;
        }
      };
      rafId = requestAnimationFrame(tick);
    }

    return { initStatic, setColorByRisk, update };
  }

  const scannerRadar = createRadarController("");
  const challengeRadar = createRadarController("challenge-");

  // ---------------------------------------------------------------------------
  // 4. Risk Gauge & 15-Rule Audit Helpers
  // ---------------------------------------------------------------------------
  function positionGaugeCutoff(cutoff) {
    const clamped = Math.max(0.05, Math.min(0.98, Number(cutoff) || 0.5));
    const angleRad = Math.PI * (1 - clamped); // pi = left (0%), 0 = right (100%)
    const cx = 120;
    const cy = 116;
    const rInner = 83;
    const rOuter = 101;
    const rText = 111;

    const x1 = cx + rInner * Math.cos(angleRad);
    const y1 = cy - rInner * Math.sin(angleRad);
    const x2 = cx + rOuter * Math.cos(angleRad);
    const y2 = cy - rOuter * Math.sin(angleRad);
    const tx = cx + rText * Math.cos(angleRad);
    const ty = cy - rText * Math.sin(angleRad);

    const tick = $("#gauge-cutoff-tick");
    const lbl = $("#gauge-cutoff-lbl");
    if (tick) {
      tick.setAttribute("x1", x1.toFixed(1));
      tick.setAttribute("y1", y1.toFixed(1));
      tick.setAttribute("x2", x2.toFixed(1));
      tick.setAttribute("y2", y2.toFixed(1));
    }
    if (lbl) {
      lbl.setAttribute("x", tx.toFixed(1));
      lbl.setAttribute("y", Math.max(10, ty).toFixed(1));
      lbl.textContent = clamped.toFixed(2);
    }
  }

  function updateGaugeArc(prob, risk) {
    const arc = $("#gauge-arc-fill");
    if (!arc) return;
    const clamped = Math.max(0, Math.min(1, Number(prob) || 0));
    const offset = GAUGE_ARC_LEN * (1 - clamped);
    const colors = {
      idle: "#38BDF8",
      low: "#10B981",
      medium: "#F59E0B",
      high: "#EF4444",
    };
    arc.style.stroke = colors[risk] || colors.idle;
    arc.style.strokeDashoffset = offset.toFixed(2);
  }

  function animateProbabilityOdometer(targetPct) {
    const el = $("#prob-odometer");
    if (!el) return;
    if (state.odometerRaf) {
      cancelAnimationFrame(state.odometerRaf);
      state.odometerRaf = 0;
    }
    const fromPct = state.lastProbPct;
    state.lastProbPct = targetPct;

    if (isReducedMotion()) {
      el.textContent = `${targetPct.toFixed(2)}%`;
      return;
    }
    const start = performance.now();
    const dur = 420;
    const tick = (now) => {
      const t = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - t, 3);
      const val = fromPct + (targetPct - fromPct) * eased;
      el.textContent = `${val.toFixed(2)}%`;
      if (t < 1) {
        state.odometerRaf = requestAnimationFrame(tick);
      } else {
        state.odometerRaf = 0;
        el.textContent = `${targetPct.toFixed(2)}%`;
      }
    };
    state.odometerRaf = requestAnimationFrame(tick);
  }

  function renderPhysicalRulesGrid(triggeredRules = []) {
    const grid = $("#rules-grid");
    const countPill = $("#audit-count-pill");
    if (!grid || !countPill) return;

    const triggeredSet = new Set(Array.isArray(triggeredRules) ? triggeredRules : []);
    const hitCount = triggeredSet.size;

    const totalRules = PHYSICAL_RULES.length;
    countPill.className = `audit-count-pill ${hitCount > 0 ? "flagged" : "clear"}`;
    countPill.textContent =
      hitCount > 0 ? `${hitCount} / ${totalRules} Triggered` : `0 / ${totalRules} Triggered · All Clear`;

    // Sort triggered rules first so they immediately surface cleanly
    const sorted = [...PHYSICAL_RULES].sort((a, b) => {
      const aHit = triggeredSet.has(a.key) ? 0 : 1;
      const bHit = triggeredSet.has(b.key) ? 0 : 1;
      return aHit - bHit;
    });

    grid.innerHTML = sorted
      .map((rule) => {
        const hit = triggeredSet.has(rule.key);
        return `
          <div class="rule-pill${hit ? " triggered" : ""}" role="listitem" title="${escHtml(rule.key)}">
            <span class="rule-mark" aria-hidden="true">${hit ? "✕" : "✓"}</span>
            <span>${escHtml(rule.label)}</span>
          </div>
        `;
      })
      .join("");
  }

  function renderShapDrivers(contributions, selector = "#shap-list") {
    const list = $(selector);
    if (!list) return;

    const items = Array.isArray(contributions) ? contributions.slice(0, 5) : [];
    if (!items.length) {
      list.innerHTML = `<div class="shap-empty">No TreeSHAP attributions returned for this input.</div>`;
      return;
    }

    const maxAbs = Math.max(0.0001, ...items.map((c) => Math.abs(Number(c.impact) || 0)));
    const animCls = isReducedMotion() ? "" : " grow-anim";

    list.innerHTML = items
      .map((c, idx) => {
        const val = Number(c.impact) || 0;
        const isUp = c.direction === "increases_risk" || val > 0;
        const dirCls = isUp ? "up" : "down";
        const scale = Math.max(0.06, Math.min(1, Math.abs(val) / maxAbs)).toFixed(4);
        const signed = `${val >= 0 ? "+" : ""}${val.toFixed(3)}`;
        const feat = escHtml(c.feature || "Feature");
        return `
          <div class="shap-row">
            <div class="shap-row-meta">
              <span class="shap-feat" title="${feat}">${feat}</span>
              <span class="shap-impact ${dirCls}">${signed}</span>
            </div>
            <div class="shap-track">
              <div class="shap-fill ${dirCls}${animCls}" style="--shap-scale:${scale};animation-delay:${idx * 35}ms"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // ---------------------------------------------------------------------------
  // 5. Scanner Form, Validation, Inference & Batch CSV
  // ---------------------------------------------------------------------------
  function getFormPayload() {
    const base = PRESETS[state.activePreset]
      ? { ...PRESETS[state.activePreset].stats }
      : state.customBaseStats
      ? { ...state.customBaseStats }
      : {};
    return {
      ...base,
      kills: Number($("#inp-kills").value),
      headshotKills: Number($("#inp-headshotKills").value),
      damageDealt: Number($("#inp-damageDealt").value),
      longestKill: Number($("#inp-longestKill").value),
      walkDistance: Number($("#inp-walkDistance").value),
      rideDistance: Number($("#inp-rideDistance").value),
      weaponsAcquired: Number($("#inp-weaponsAcquired").value),
      heals: Number($("#inp-heals").value),
      boosts: Number($("#inp-boosts").value),
      matchDuration: Number($("#inp-matchDuration").value),
      matchType: $("#inp-matchType").value,
      use_behavioral_only: state.useBehavioralOnly,
    };
  }

  function updateLiveRatios(payload, engineeredSummary = null) {
    if (engineeredSummary) {
      $("#calc-hs-rate").textContent =
        payload.kills > 0 ? `${(engineeredSummary.headshotRate * 100).toFixed(1)}%` : "0.0%";
      $("#calc-walk-speed").textContent = `${engineeredSummary.walkSpeed.toFixed(2)} m/s`;
      $("#calc-kpm").textContent = engineeredSummary.killsPerMin.toFixed(2);
      const kv = Number(engineeredSummary.killsVsMatchMean);
      $("#calc-kills-vs-avg").textContent = Number.isFinite(kv)
        ? `${kv >= 0 ? "+" : ""}${kv.toFixed(1)}`
        : "—";
      return;
    }

    $("#calc-hs-rate").textContent =
      payload.kills > 0 ? `${((payload.headshotKills / payload.kills) * 100).toFixed(1)}%` : "0.0%";
    $("#calc-walk-speed").textContent =
      payload.matchDuration > 0 ? `${(payload.walkDistance / payload.matchDuration).toFixed(2)} m/s` : "—";
    $("#calc-kpm").textContent =
      payload.matchDuration > 0 ? (payload.kills / (payload.matchDuration / 60)).toFixed(2) : "—";
    const diff = (Number(payload.kills) || 0) - state.globalKillsMean;
    $("#calc-kills-vs-avg").textContent = Number.isFinite(diff)
      ? `${diff >= 0 ? "+" : ""}${diff.toFixed(1)}`
      : "—";
  }

  function validateFormAndLiveSync(instantRadar = false) {
    const p = getFormPayload();
    const errBox = $("#validation-alert");
    const hsField = $("#field-headshots");
    const analyzeBtn = $("#btn-analyze");

    updateLiveRatios(p);
    scannerRadar.update(p, instantRadar);

    let err = "";
    if (!Number.isFinite(p.kills) || p.kills < 0 || p.kills > 99) {
      err = "Kills must be between 0 and 99 (max PUBG lobby size is 100).";
    } else if (!Number.isFinite(p.headshotKills) || p.headshotKills < 0 || p.headshotKills > 99) {
      err = "Headshot Kills must be between 0 and 99.";
    } else if (p.headshotKills > p.kills) {
      err = `Headshot Kills (${p.headshotKills}) cannot exceed Kills (${p.kills}).`;
    } else if (!Number.isFinite(p.damageDealt) || p.damageDealt < 0 || p.damageDealt > 15000) {
      err = "Damage Dealt must be between 0 and 15,000.";
    } else if (!Number.isFinite(p.longestKill) || p.longestKill < 0 || p.longestKill > 2000) {
      err = "Longest Kill must be between 0 and 2,000 m.";
    } else if (!Number.isFinite(p.walkDistance) || p.walkDistance < 0 || p.walkDistance > 30000) {
      err = "Walk Distance must be between 0 and 30,000 m.";
    } else if (!Number.isFinite(p.rideDistance) || p.rideDistance < 0 || p.rideDistance > 60000) {
      err = "Ride Distance must be between 0 and 60,000 m.";
    } else if (!Number.isFinite(p.weaponsAcquired) || p.weaponsAcquired < 0 || p.weaponsAcquired > 200) {
      err = "Weapons Acquired must be between 0 and 200.";
    } else if (!Number.isFinite(p.matchDuration) || p.matchDuration < 60 || p.matchDuration > 3600) {
      err = "Match Duration must be between 60 and 3,600 seconds.";
    } else if (!Number.isFinite(p.heals) || p.heals < 0 || p.heals > 100) {
      err = "Heals must be between 0 and 100.";
    } else if (!Number.isFinite(p.boosts) || p.boosts < 0 || p.boosts > 100) {
      err = "Boosts must be between 0 and 100.";
    }

    hsField.classList.toggle("invalid", p.headshotKills > p.kills);
    if (err) {
      errBox.textContent = err;
      errBox.classList.remove("hidden");
      analyzeBtn.disabled = true;
      return false;
    }
    errBox.classList.add("hidden");
    analyzeBtn.disabled = false;
    return true;
  }

  function updateModeLabels() {
    const activeCutoff = state.useBehavioralOnly ? state.behavioralThreshold : state.fullThreshold;
    const chip = $("#active-mode-chip");
    if (chip) {
      chip.textContent = state.useBehavioralOnly
        ? `Behavioral-Only · ${activeCutoff.toFixed(2)}`
        : `Full Model · ${activeCutoff.toFixed(2)}`;
    }
    positionGaugeCutoff(activeCutoff);
  }

  function loadPreset(key, autoScan = true, fromUser = true) {
    const preset = PRESETS[key];
    if (!preset) return;
    state.activePreset = key;
    state.customBaseStats = null;

    $$(".preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.preset === key));
    const ind = $("#preset-indicator");
    if (ind) ind.textContent = preset.label;

    const s = preset.stats;
    $("#inp-kills").value = s.kills;
    $("#inp-headshotKills").value = s.headshotKills;
    $("#inp-damageDealt").value = s.damageDealt;
    $("#inp-longestKill").value = s.longestKill;
    $("#inp-walkDistance").value = s.walkDistance;
    $("#inp-rideDistance").value = s.rideDistance;
    $("#inp-weaponsAcquired").value = s.weaponsAcquired;
    $("#inp-heals").value = s.heals;
    $("#inp-boosts").value = s.boosts;
    $("#inp-matchDuration").value = s.matchDuration;
    $("#inp-matchType").value = s.matchType;

    validateFormAndLiveSync(false);
    if (autoScan) executeScan(fromUser);
  }

  function applyVerdictUI(data, payload, fromUser = false) {
    const card = $("#verdict-card");
    const badge = $("#verdict-badge");
    const canvas = $("#telemetry-canvas");

    let risk = "low";
    let badgeText = "LEGITIMATE (0)";
    if (data.is_cheater || data.risk_tier === "Critical" || data.risk_tier === "High") {
      risk = "high";
      badgeText = "CHEATER (1) · FLAGGED FOR REVIEW";
    } else if (data.risk_tier === "Medium") {
      risk = "medium";
      badgeText = "ELEVATED REVIEW";
    }

    card.classList.remove("risk-idle", "risk-low", "risk-medium", "risk-high", "is-scanning");
    card.classList.add(`risk-${risk}`);
    canvas.dataset.risk = risk;

    badge.className = `verdict-badge ${risk}`;
    badge.textContent = badgeText;
    if (!isReducedMotion()) {
      void badge.offsetWidth;
      badge.classList.add("badge-pop");
    }

    const prob = Math.max(0, Math.min(1, Number(data.probability) || 0));
    const thr = Number(data.threshold || (state.useBehavioralOnly ? state.behavioralThreshold : state.fullThreshold));

    positionGaugeCutoff(thr);
    updateGaugeArc(prob, risk);
    animateProbabilityOdometer(prob * 100);
    scannerRadar.setColorByRisk(risk);

    if (data.engineered_summary) {
      updateLiveRatios(payload, data.engineered_summary);
    }

    renderShapDrivers(data.top_contributions, "#shap-list");
    renderPhysicalRulesGrid(data.triggered_rules || []);

    if (fromUser) {
      if (risk === "high" || risk === "medium") {
        sfx.playAlertPing();
      } else {
        sfx.playCleanChime();
      }
    }
  }

  async function executeScan(fromUser = false) {
    if (!validateFormAndLiveSync(false)) return;

    const token = ++state.scanToken;
    if (state.scanAbort) state.scanAbort.abort();
    const ctrl = new AbortController();
    state.scanAbort = ctrl;

    const payload = getFormPayload();
    const btn = $("#btn-analyze");
    const btnLbl = $("#btn-analyze-label");
    const card = $("#verdict-card");

    btn.classList.add("is-busy");
    btnLbl.textContent = "Analyzing...";
    card.classList.add("is-scanning");

    triggerRadarSweep("#scanner-radar-sweep");
    if (fromUser) {
      sfx.playScanSweep();
    }

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      });
      if (token !== state.scanToken) return;

      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        const detail = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail || resp.status);
        $("#validation-alert").textContent = `Validation rejected: ${detail}`;
        $("#validation-alert").classList.remove("hidden");
        return;
      }

      const data = await resp.json();
      if (token !== state.scanToken) return;
      applyVerdictUI(data, payload, fromUser);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      $("#validation-alert").textContent = "Analysis request failed. Check local FastAPI server.";
      $("#validation-alert").classList.remove("hidden");
    } finally {
      if (token === state.scanToken) {
        btn.classList.remove("is-busy");
        btnLbl.textContent = "Analyze Player";
        card.classList.remove("is-scanning");
      }
    }
  }

  async function handleBatchCsvUpload(file) {
    if (!file) return;
    const btn = $("#btn-batch-csv");
    const btnLbl = $("#btn-csv-label");
    const panel = $("#csv-panel");
    const meta = $("#csv-summary-text");
    const errEl = $("#csv-error-msg");
    const tableWrap = $("#csv-table-wrap");
    const tbody = $("#csv-tbody");

    btn.disabled = true;
    btnLbl.textContent = "Scanning...";
    panel.classList.remove("hidden");
    errEl.classList.add("hidden");
    tableWrap.classList.add("hidden");
    meta.textContent = `Scoring ${file.name}...`;

    try {
      const fd = new FormData();
      fd.append("file", file);
      const resp = await fetch(`/api/predict_csv?use_behavioral_only=${state.useBehavioralOnly}`, {
        method: "POST",
        body: fd,
      });

      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        const detail = typeof err.detail === "string" ? err.detail : `HTTP ${resp.status}`;
        meta.innerHTML = `<strong>${escHtml(file.name)}</strong> · Upload rejected (${resp.status})`;
        errEl.textContent = detail;
        errEl.classList.remove("hidden");
        return;
      }

      const d = await resp.json();
      meta.innerHTML = `<strong>${escHtml(d.filename)}</strong> · ${d.total_rows.toLocaleString()} rows · <strong style="color:${d.cheaters_flagged > 0 ? "var(--crimson)" : "var(--emerald)"}">${d.cheaters_flagged} flagged (${d.flag_rate_pct.toFixed(2)}%)</strong> · ${d.legit_players.toLocaleString()} clean`;

      const rows = Array.isArray(d.top_rows) ? d.top_rows.slice(0, 15) : [];
      if (rows.length > 0) {
        tbody.innerHTML = rows
          .map((r) => {
            const cls = r.is_cheater ? "flagged" : "clean";
            const status = r.is_cheater ? "FLAGGED" : "CLEAN";
            const rulesText =
              Array.isArray(r.triggered_rules) && r.triggered_rules.length
                ? r.triggered_rules.join(", ")
                : "—";
            return `
              <tr>
                <td title="${escHtml(r.Id)}">${escHtml(r.Id)}</td>
                <td>${Number(r.score_100).toFixed(1)}%</td>
                <td><span class="csv-tag ${cls}">${status}</span></td>
                <td>${r.kills} / ${r.headshotKills}</td>
                <td title="${escHtml(rulesText)}">${escHtml(rulesText)}</td>
              </tr>
            `;
          })
          .join("");
        tableWrap.classList.remove("hidden");
      }
    } catch {
      meta.innerHTML = `<strong>${escHtml(file.name)}</strong> · Network error`;
      errEl.textContent = "Batch CSV request failed. Check local FastAPI server.";
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btnLbl.textContent = "Batch CSV";
      $("#inp-csv-file").value = "";
    }
  }

  // ---------------------------------------------------------------------------
  // 6. Tab 2: Model Arena (/api/overview — 8 Real Models)
  // ---------------------------------------------------------------------------
  function replayAblationBars() {
    $$("#ablation-bars .abl-fill").forEach((bar, idx) => {
      bar.classList.remove("grow-anim");
      void bar.offsetWidth;
      bar.style.animationDelay = `${idx * 35}ms`;
      bar.classList.add("grow-anim");
    });
  }

  function renderArenaTable(animate = true) {
    if (!state.overview) return;
    const rows = state.overview.model_comparison || [];
    const winner = state.overview.winner_model_name || "DecisionTree (Entropy)";
    const f = state.arenaFilter;

    const filtered = rows.filter((r) => {
      if (f === "studied") return r.category === "studied";
      if (f === "bonus") return r.category === "bonus";
      return true;
    });

    const anim = animate && !isReducedMotion();
    $("#arena-tbody").innerHTML = filtered
      .map((r, idx) => {
        const isWinner = r.model_name === winner;
        const rowCls = `${isWinner ? "winner-row " : ""}${anim ? "row-anim" : ""}`.trim();
        const barCls = anim ? "m-fill grow-anim" : "m-fill";
        const delay = idx * 18;

        const f1S = Math.max(0.02, Math.min(1, Number(r.f1) || 0)).toFixed(4);
        const rocS = Math.max(0.02, Math.min(1, Number(r.roc_auc) || 0)).toFixed(4);
        const prS = Math.max(0.02, Math.min(1, Number(r.pr_auc) || 0)).toFixed(4);
        const winBadge = isWinner ? `<span class="track-badge winner">CV WINNER</span>` : "";

        const fpColor =
          r.fp <= 5 ? "var(--emerald)" : r.fp > 50 ? "var(--crimson)" : "var(--text-1)";

        return `
          <tr class="${rowCls}"${anim ? ` style="animation-delay:${delay}ms"` : ""}>
            <td>${idx + 1}</td>
            <td class="model-name-cell">${escHtml(r.model_name)}${winBadge}</td>
            <td><span class="track-badge ${escHtml(r.category)}">${escHtml(r.category)}</span></td>
            <td>
              <div class="metric-bar-cell">
                <div class="m-track"><div class="${barCls} f1" style="--bar-scale:${f1S};animation-delay:${delay}ms"></div></div>
                <strong>${(Number(r.f1) * 100).toFixed(2)}%</strong>
              </div>
            </td>
            <td>
              <div class="metric-bar-cell">
                <div class="m-track"><div class="${barCls} roc" style="--bar-scale:${rocS};animation-delay:${delay + 20}ms"></div></div>
                <span>${Number(r.roc_auc).toFixed(4)}</span>
              </div>
            </td>
            <td>
              <div class="metric-bar-cell">
                <div class="m-track"><div class="${barCls} pr" style="--bar-scale:${prS};animation-delay:${delay + 40}ms"></div></div>
                <span>${Number(r.pr_auc).toFixed(4)}</span>
              </div>
            </td>
            <td>${(Number(r.precision) * 100).toFixed(2)}%</td>
            <td>${(Number(r.recall) * 100).toFixed(2)}%</td>
            <td style="color:${fpColor};font-family:var(--font-mono);font-weight:600">${Number(r.fp).toLocaleString()}</td>
            <td style="font-family:var(--font-mono)">${Number(r.train_time_sec).toFixed(1)}s</td>
          </tr>
        `;
      })
      .join("");
  }

  async function loadOverview() {
    try {
      const resp = await fetch("/api/overview");
      if (!resp.ok) return;
      const data = await resp.json();
      state.overview = data;

      const models = data.model_comparison || [];
      const byName = Object.fromEntries(models.map((m) => [m.model_name, m]));
      const meta = data.model_metadata || {};

      if (data.winner_model_name) {
        $("#header-winner").textContent = data.winner_model_name;
        $("#arena-winner-title").textContent = data.winner_model_name;
      }

      if (meta.global_match_means && Number.isFinite(Number(meta.global_match_means.kills))) {
        state.globalKillsMean = Number(meta.global_match_means.kills);
      }

      if (Number.isFinite(Number(meta.shared_match_ids_between_train_test))) {
        $("#leakage-badge").textContent = `${meta.shared_match_ids_between_train_test} Shared Matches`;
      }

      if (Number.isFinite(Number(meta.tuned_threshold))) {
        state.fullThreshold = Number(meta.tuned_threshold);
        $("#lbl-full-cutoff").textContent = state.fullThreshold.toFixed(2);
        $("#btn-thresh-opt").textContent = `OOF Optimal ${state.fullThreshold.toFixed(2)}`;
      }

      // Filter pill counts
      const studiedN = models.filter((m) => m.category === "studied").length;
      const bonusN = models.filter((m) => m.category === "bonus").length;
      const pillAll = $('[data-arena-filter="all"]');
      const pillStudied = $('[data-arena-filter="studied"]');
      const pillBonus = $('[data-arena-filter="bonus"]');
      if (pillAll) pillAll.textContent = `All (${models.length})`;
      if (pillStudied) pillStudied.textContent = `Studied (${studiedN})`;
      if (pillBonus) pillBonus.textContent = `Bonus (${bonusN})`;

      // Ablation callout + behavioral cutoff
      const ablRoot = data.ablation_results || {};
      const ablModels = ablRoot.models || {};
      const ablPrimaryName =
        ablRoot.primary_behavioral_model ||
        meta.behavioral_model_name ||
        "XGBClassifier (Behavioral Ablation)";
      const ablPrimary = ablModels[ablPrimaryName] || Object.values(ablModels)[0];
      if (ablPrimary) {
        if (Number.isFinite(Number(ablPrimary.oof_f1_optimal_threshold))) {
          state.behavioralThreshold = Number(ablPrimary.oof_f1_optimal_threshold);
          $("#lbl-behav-cutoff").textContent = state.behavioralThreshold.toFixed(2);
        }
        if (ablPrimary.test_metrics_default_threshold) {
          const ablAuc = Number(ablPrimary.test_metrics_default_threshold.roc_auc);
          $("#ablation-auc-val").textContent = ablAuc.toFixed(4);
        }
        const featCount =
          (ablRoot.behavioral_numeric_features ? ablRoot.behavioral_numeric_features.length : 13) +
          (ablRoot.categorical_features ? ablRoot.categorical_features.length : 1);
        $("#ablation-feat-count").textContent = String(featCount);

        const top = (ablPrimary.top_10_feature_importances || []).slice(0, 5);
        const maxVal = top.length ? top[0].importance_normalized : 1;
        $("#ablation-bars").innerHTML = top
          .map((f, idx) => {
            const s = Math.max(0.05, Math.min(1, f.importance_normalized / maxVal)).toFixed(4);
            return `
              <div class="abl-row">
                <span class="abl-name" title="${escHtml(f.feature)}">${escHtml(f.feature)}</span>
                <div class="abl-track"><div class="abl-fill grow-anim" style="--bar-scale:${s};animation-delay:${idx * 35}ms"></div></div>
                <span>${(f.importance_normalized * 100).toFixed(0)}%</span>
              </div>
            `;
          })
          .join("");
      }

      // 8-Model highlights & Winner summary
      const rf = byName["RandomForestClassifier"];
      if (rf && $("#mini-stat-rf")) {
        $("#mini-stat-rf").textContent = `PR-AUC ${Number(rf.pr_auc).toFixed(4)}`;
      }
      const lgbm = byName["LGBMClassifier"];
      if (lgbm && $("#mini-stat-lgbm")) {
        $("#mini-stat-lgbm").textContent = `PR-AUC ${Number(lgbm.pr_auc).toFixed(4)}`;
      }
      const xgb = byName["XGBClassifier"];
      if (xgb && $("#mini-stat-xgb")) {
        $("#mini-stat-xgb").textContent = `ROC-AUC ${Number(xgb.roc_auc).toFixed(4)}`;
      }

      const winnerRow = byName[data.winner_model_name];
      if (winnerRow) {
        const tunedMetrics = meta.winner_test_metrics_tuned_threshold || winnerRow;
        const testClean = Number((meta.dataset_split && meta.dataset_split.test_legitimate) || 99703);
        const cvF1Txt = Number.isFinite(Number(meta.winner_best_cv_f1))
          ? `3-fold CV F1 ${Number(meta.winner_best_cv_f1).toFixed(4)} → `
          : "";
        $("#arena-winner-note").textContent =
          `StratifiedGroupKFold split (0 shared matchIds). ${cvF1Txt}Test F1 ${Number(tunedMetrics.f1).toFixed(4)} with ${Number(tunedMetrics.fp)} FP / ${testClean.toLocaleString()} clean players at ${state.fullThreshold.toFixed(2)}.`;
        const calNote = $("#calibration-note");
        if (calNote) {
          calNote.innerHTML =
            `<strong>Calibration Note:</strong> CV-selected winner <code>${escHtml(data.winner_model_name)}</code> achieves <code>${Number(tunedMetrics.tp)} TP</code>, <code>${Number(tunedMetrics.fp)} FP</code>, and <code>${(Number(tunedMetrics.precision) * 100).toFixed(2)}%</code> precision at OOF-calibrated cutoff <code>${state.fullThreshold.toFixed(2)}</code>. Continuous boosted bonus ensembles (<code>LGBMClassifier</code>, <code>XGBClassifier</code>) and <code>RandomForestClassifier</code> also provide smooth probability gradients for graded triage queues.`;
        }
      }

      updateModeLabels();
      renderArenaTable(false);
    } catch (err) {
      console.error("Failed to load /api/overview", err);
    }
  }

  // ---------------------------------------------------------------------------
  // 7. Tab 3: Threshold Lab (/api/threshold — 100K Reserved Test Set)
  // ---------------------------------------------------------------------------
  const pulseTimers = new WeakMap();

  function pulseCell(el) {
    if (!el || isReducedMotion()) return;
    el.classList.add("is-pulsing");
    const prev = pulseTimers.get(el);
    if (prev) clearTimeout(prev);
    pulseTimers.set(el, setTimeout(() => el.classList.remove("is-pulsing"), 160));
  }

  async function updateThreshold(val) {
    const optThr = state.fullThreshold || 0.50;
    const clamped = Math.max(0.05, Math.min(0.98, Number(val) || optThr));
    $("#threshold-slider").value = clamped.toFixed(2);
    $("#thresh-readout").textContent = clamped.toFixed(2);

    $("#btn-thresh-050").classList.toggle("active", Math.abs(clamped - 0.5) < 0.005);
    $("#btn-thresh-opt").classList.toggle("active", Math.abs(clamped - optThr) < 0.005);

    if (state.thresholdAbort) state.thresholdAbort.abort();
    state.thresholdAbort = new AbortController();

    try {
      const resp = await fetch(`/api/threshold?value=${clamped.toFixed(2)}`, {
        signal: state.thresholdAbort.signal,
      });
      if (!resp.ok) return;
      const d = await resp.json();

      if (state.prevCm) {
        if (state.prevCm.tp !== d.tp) pulseCell($("#cm-cell-tp"));
        if (state.prevCm.fp !== d.fp) pulseCell($("#cm-cell-fp"));
        if (state.prevCm.fn !== d.fn) pulseCell($("#cm-cell-fn"));
        if (state.prevCm.tn !== d.tn) pulseCell($("#cm-cell-tn"));
      }
      state.prevCm = { tp: d.tp, fp: d.fp, fn: d.fn, tn: d.tn };

      $("#kpi-precision").textContent = `${(d.precision * 100).toFixed(2)}%`;
      $("#kpi-recall").textContent = `${(d.recall * 100).toFixed(2)}%`;
      $("#kpi-f1").textContent = `${(d.f1 * 100).toFixed(2)}%`;
      $("#kpi-fp-count").textContent = d.fp.toLocaleString();
      $("#kpi-fp-denom").textContent = d.total_legit.toLocaleString();
      $("#kpi-fpr").textContent = `FPR: ${(d.fpr * 100).toFixed(4)}%`;

      $("#bar-kpi-precision").style.transform = `scaleX(${Math.max(0, Math.min(1, d.precision)).toFixed(4)})`;
      $("#bar-kpi-recall").style.transform = `scaleX(${Math.max(0, Math.min(1, d.recall)).toFixed(4)})`;
      $("#bar-kpi-f1").style.transform = `scaleX(${Math.max(0, Math.min(1, d.f1)).toFixed(4)})`;

      $("#cm-tp").textContent = d.tp.toLocaleString();
      $("#cm-fp").textContent = d.fp.toLocaleString();
      $("#cm-fn").textContent = d.fn.toLocaleString();
      $("#cm-tn").textContent = d.tn.toLocaleString();
      $("#cm-tp-sub").textContent = `Caught of ${d.total_cheaters.toLocaleString()} rule-flagged`;
      $("#footer-test-rows").textContent = d.total_test.toLocaleString();
    } catch (err) {
      if (err && err.name !== "AbortError") console.error(err);
    }
  }

  // ---------------------------------------------------------------------------
  // 8. Tab 4: Beat the Model (Real Anonymized Mystery Player Challenge)
  // ---------------------------------------------------------------------------
  function formatDurationMMSS(seconds) {
    const s = Math.max(0, Math.round(Number(seconds) || 0));
    const mins = Math.floor(s / 60);
    const rem = s % 60;
    return `${mins}m ${String(rem).padStart(2, "0")}s`;
  }

  function updateChallengeScoreboard() {
    const ch = state.challenge;
    $("#score-user").textContent = `${ch.userScore} / ${ch.rounds}`;
    $("#score-model").textContent = `${ch.modelScore} / ${ch.rounds}`;
    $("#score-rounds").textContent = String(ch.rounds);
    $("#score-streak").textContent = String(ch.streak);
    $("#score-user-pct").textContent =
      ch.rounds > 0 ? `${((ch.userScore / ch.rounds) * 100).toFixed(0)}%` : "—";
    $("#score-model-pct").textContent =
      ch.rounds > 0 ? `${((ch.modelScore / ch.rounds) * 100).toFixed(0)}%` : "—";
  }

  function renderMysteryStats(stats) {
    const kills = Number(stats.kills) || 0;
    const hs = Number(stats.headshotKills) || 0;
    const dur = Number(stats.matchDuration) || 0;
    const hsRate = kills > 0 ? `${((hs / kills) * 100).toFixed(1)}%` : "0.0%";
    const walkSpeed = dur > 0 ? `${((Number(stats.walkDistance) || 0) / dur).toFixed(2)} m/s` : "—";

    $("#ms-kills").textContent = String(kills);
    $("#ms-headshots").textContent = String(hs);
    $("#ms-hsrate").textContent = hsRate;
    $("#ms-damage").textContent = `${Math.round(Number(stats.damageDealt) || 0).toLocaleString()}`;
    $("#ms-longest").textContent = `${Math.round(Number(stats.longestKill) || 0)} m`;
    $("#ms-speed").textContent = walkSpeed;
    $("#ms-heals").textContent = `${Number(stats.heals) || 0} / ${Number(stats.boosts) || 0}b`;
    $("#ms-weapons").textContent = String(Number(stats.weaponsAcquired) || 0);
    $("#ms-duration").textContent = formatDurationMMSS(dur);
    $("#ms-mode").textContent = String(stats.matchType || "squad-fpp");
  }

  async function loadMysteryPlayer(fromUser = false) {
    const ch = state.challenge;
    if (ch.abort) ch.abort.abort();
    const ctrl = new AbortController();
    ch.abort = ctrl;
    ch.loading = true;
    ch.revealed = false;

    const btnLegit = $("#btn-guess-legit");
    const btnCheater = $("#btn-guess-cheater");
    const btnNextTop = $("#btn-mystery-next-top");
    if (btnLegit) btnLegit.disabled = true;
    if (btnCheater) btnCheater.disabled = true;
    if (btnNextTop) btnNextTop.disabled = true;

    $("#challenge-guess-card").classList.remove("hidden");
    $("#challenge-reveal-card").classList.add("hidden");
    $("#mystery-case-code").textContent = "LOADING...";

    if (fromUser) {
      sfx.playScanSweep();
    }

    try {
      const resp = await fetch("/api/mystery_player", { signal: ctrl.signal });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();

      ch.current = data;
      $("#mystery-case-code").textContent = data.case_code || "CASE-0000";
      renderMysteryStats(data.stats);
      challengeRadar.setColorByRisk("idle");
      challengeRadar.update(data.stats, false);
      triggerRadarSweep("#challenge-radar-sweep");
    } catch (err) {
      if (err && err.name === "AbortError") return;
      $("#mystery-case-code").textContent = "OFFLINE";
    } finally {
      ch.loading = false;
      if (btnLegit) btnLegit.disabled = !ch.current;
      if (btnCheater) btnCheater.disabled = !ch.current;
      if (btnNextTop) btnNextTop.disabled = false;
    }
  }

  function submitMysteryGuess(userGuessedCheater) {
    const ch = state.challenge;
    if (!ch.current || ch.revealed || ch.loading) return;

    ch.revealed = true;
    const item = ch.current;
    const truthIsCheater = Boolean(item.ground_truth_is_cheater);
    const verdict = item.model_verdict || {};
    const modelIsCheater = Boolean(verdict.is_cheater);

    const userCorrect = userGuessedCheater === truthIsCheater;
    const modelCorrect = modelIsCheater === truthIsCheater;

    ch.rounds += 1;
    if (userCorrect) {
      ch.userScore += 1;
      ch.streak += 1;
    } else {
      ch.streak = 0;
    }
    if (modelCorrect) {
      ch.modelScore += 1;
    }
    updateChallengeScoreboard();

    // Audio & Radar Reveal Juice
    sfx.playScanSweep();
    setTimeout(() => {
      if (userCorrect) sfx.playCleanChime();
      else sfx.playAlertPing();
    }, 130);

    challengeRadar.setColorByRisk(truthIsCheater ? "high" : "low");
    triggerRadarSweep("#challenge-radar-sweep");

    // Populate Reveal Card
    const banner = $("#reveal-banner");
    banner.className = `reveal-banner ${userCorrect ? "win" : "loss"}`;
    if (!isReducedMotion()) {
      void banner.offsetWidth;
      banner.classList.add("banner-pop");
    }

    $("#reveal-banner-title").textContent = userCorrect ? "YOU NAILED IT!" : "FOOLED YOU!";
    $("#reveal-banner-badge").textContent = userCorrect
      ? ch.streak >= 2
        ? `${ch.streak}x STREAK`
        : "EXACT CALL"
      : "STREAK RESET";

    let subMsg = "";
    if (userCorrect && !modelCorrect) {
      subMsg = "You beat the ML model on this round! Check the TreeSHAP drivers to see why the model missed.";
    } else if (userCorrect && modelCorrect) {
      subMsg = "Sharp eyes — both you and the ML model nailed the ground-truth label.";
    } else if (!userCorrect && modelCorrect) {
      subMsg = "The ML model got this one right. Inspect the TreeSHAP drivers and rule flags below.";
    } else {
      subMsg = "Tricky edge case — this player fooled both you and the ML model!";
    }
    $("#reveal-banner-sub").textContent = subMsg;

    const userCallEl = $("#rev-user-call");
    userCallEl.textContent = userGuessedCheater ? "Cheater (1)" : "Legitimate (0)";
    userCallEl.className = `reveal-tile-val ${userGuessedCheater ? "crimson" : "emerald"}`;
    $("#rev-user-meta").textContent = userCorrect ? "✓ Matched ground truth" : "✕ Missed ground truth";

    const modelCallEl = $("#rev-model-call");
    modelCallEl.textContent = modelIsCheater ? "Cheater (1)" : "Legitimate (0)";
    modelCallEl.className = `reveal-tile-val ${modelIsCheater ? "crimson" : "emerald"}`;
    const probPct = Number.isFinite(Number(verdict.score_100))
      ? Number(verdict.score_100)
      : (Number(verdict.probability) || 0) * 100;
    $("#rev-model-prob").textContent = `${probPct.toFixed(1)}% risk · ${modelCorrect ? "✓ Correct" : "✕ Missed"}`;

    const truthCallEl = $("#rev-truth-call");
    truthCallEl.textContent = truthIsCheater ? "Rule-Flagged Cheater (1)" : "Legitimate Player (0)";
    truthCallEl.className = `reveal-tile-val ${truthIsCheater ? "crimson" : "emerald"}`;

    const rules = Array.isArray(item.triggered_rules) ? item.triggered_rules : [];
    $("#rev-truth-rules").innerHTML = rules.length
      ? rules
          .map(
            (r) =>
              `<span class="truth-rule-chip flagged" title="${escHtml(r)}">✕ ${escHtml(RULE_LABELS[r] || r)}</span>`
          )
          .join("")
      : `<span class="truth-rule-chip clear">✓ 0 Physical Rules Triggered</span>`;

    renderShapDrivers(verdict.top_contributions || [], "#challenge-shap-list");

    const guessCard = $("#challenge-guess-card");
    const revealCard = $("#challenge-reveal-card");
    guessCard.classList.add("hidden");
    revealCard.classList.remove("hidden", "reveal-entering");
    if (!isReducedMotion()) {
      void revealCard.offsetWidth;
      revealCard.classList.add("reveal-entering");
    }
  }

  function loadMysteryIntoScanner() {
    const item = state.challenge.current;
    if (!item || !item.stats) return;

    const s = item.stats;
    state.activePreset = null;
    state.customBaseStats = { ...s };
    $$(".preset-btn").forEach((b) => b.classList.remove("active"));
    const ind = $("#preset-indicator");
    if (ind) ind.textContent = item.case_code || "Mystery";

    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const killsClamped = clamp(Math.round(Number(s.kills) || 0), 0, 99);
    const hsClamped = clamp(Math.round(Number(s.headshotKills) || 0), 0, killsClamped);
    $("#inp-kills").value = killsClamped;
    $("#inp-headshotKills").value = hsClamped;
    $("#inp-damageDealt").value = clamp(Math.round(Number(s.damageDealt) || 0), 0, 15000);
    $("#inp-longestKill").value = clamp(Math.round(Number(s.longestKill) || 0), 0, 2000);
    $("#inp-walkDistance").value = clamp(Math.round(Number(s.walkDistance) || 0), 0, 30000);
    $("#inp-rideDistance").value = clamp(Math.round(Number(s.rideDistance) || 0), 0, 60000);
    $("#inp-weaponsAcquired").value = clamp(Math.round(Number(s.weaponsAcquired) || 0), 0, 200);
    $("#inp-heals").value = clamp(Math.round(Number(s.heals) || 0), 0, 100);
    $("#inp-boosts").value = clamp(Math.round(Number(s.boosts) || 0), 0, 100);
    $("#inp-matchDuration").value = clamp(Math.round(Number(s.matchDuration) || 1500), 60, 3600);

    const matchSelect = $("#inp-matchType");
    const mt = String(s.matchType || "squad-fpp");
    if (Array.from(matchSelect.options).some((opt) => opt.value === mt)) {
      matchSelect.value = mt;
    }

    switchTab("scanner");
    validateFormAndLiveSync(false);
    executeScan(true);
  }

  // ---------------------------------------------------------------------------
  // 9. Boot & Event Listeners
  // ---------------------------------------------------------------------------
  function init() {
    scannerRadar.initStatic();
    challengeRadar.initStatic();
    renderPhysicalRulesGrid([]);
    updateSfxButtonUI();
    updateChallengeScoreboard();

    // Unlock Web Audio context smoothly on first user interaction
    const unlockOnce = () => {
      sfx.unlock();
      document.removeEventListener("pointerdown", unlockOnce);
      document.removeEventListener("keydown", unlockOnce);
    };
    document.addEventListener("pointerdown", unlockOnce, { passive: true });
    document.addEventListener("keydown", unlockOnce, { passive: true });

    const sfxBtn = $("#btn-sfx-toggle");
    if (sfxBtn) {
      sfxBtn.addEventListener("click", () => {
        state.sfxEnabled = !state.sfxEnabled;
        updateSfxButtonUI();
        if (state.sfxEnabled) {
          sfx.playCleanChime();
        }
      });
    }

    $$(".tab-btn").forEach((btn) =>
      btn.addEventListener("click", () => switchTab(btn.dataset.tab))
    );

    $$(".preset-btn").forEach((btn) =>
      btn.addEventListener("click", () => loadPreset(btn.dataset.preset, true, true))
    );

    $$(".model-toggle-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.useBehavioralOnly = btn.dataset.behavioral === "true";
        $$(".model-toggle-btn").forEach((b) => b.classList.toggle("active", b === btn));
        syncModelToggleIndicator(false);
        updateModeLabels();
        executeScan(true);
      });
    });

    $$("#scanner-form input, #scanner-form select").forEach((inp) => {
      inp.addEventListener("input", () => {
        state.activePreset = null;
        $$(".preset-btn").forEach((b) => b.classList.remove("active"));
        const ind = $("#preset-indicator");
        if (ind) ind.textContent = "Custom";
        validateFormAndLiveSync(false);
      });
    });

    $("#scanner-form").addEventListener("submit", (e) => {
      e.preventDefault();
      executeScan(true);
    });

    // Beat the Model listeners
    $("#btn-guess-legit").addEventListener("click", () => submitMysteryGuess(false));
    $("#btn-guess-cheater").addEventListener("click", () => submitMysteryGuess(true));
    $("#btn-mystery-next").addEventListener("click", () => loadMysteryPlayer(true));
    $("#btn-mystery-next-top").addEventListener("click", () => loadMysteryPlayer(true));
    $("#btn-mystery-load-scanner-pre").addEventListener("click", loadMysteryIntoScanner);
    $("#btn-mystery-load-scanner-post").addEventListener("click", loadMysteryIntoScanner);

    $("#btn-toggle-rules").addEventListener("click", () => {
      state.rulesExpanded = !state.rulesExpanded;
      const grid = $("#rules-grid");
      const btn = $("#btn-toggle-rules");
      grid.classList.toggle("collapsed", !state.rulesExpanded);
      btn.setAttribute("aria-expanded", String(state.rulesExpanded));
      btn.textContent = state.rulesExpanded ? "Hide rules" : `Show all ${PHYSICAL_RULES.length}`;
    });

    $("#btn-batch-csv").addEventListener("click", () => $("#inp-csv-file").click());
    $("#inp-csv-file").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleBatchCsvUpload(file);
    });
    $("#btn-csv-clear").addEventListener("click", () => {
      $("#csv-panel").classList.add("hidden");
    });

    $$("[data-arena-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.arenaFilter = btn.dataset.arenaFilter;
        $$("[data-arena-filter]").forEach((b) => b.classList.toggle("active", b === btn));
        renderArenaTable(true);
      });
    });

    $("#threshold-slider").addEventListener("input", (e) => updateThreshold(e.target.value));
    $("#btn-thresh-050").addEventListener("click", () => updateThreshold(0.5));
    $("#btn-thresh-opt").addEventListener("click", () => updateThreshold(state.fullThreshold || 0.5));

    const resyncAll = () => {
      syncTabIndicator(true);
      if (state.activeTab === "scanner") syncModelToggleIndicator(true);
    };
    requestAnimationFrame(resyncAll);
    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(resyncAll);
      if ($("#primary-tabs")) ro.observe($("#primary-tabs"));
      if ($("#model-mode-switch")) ro.observe($("#model-mode-switch"));
    } else {
      window.addEventListener("resize", resyncAll);
    }
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(resyncAll);
    }

    // Boot: render Clean Pro radar immediately + fetch live API overview, threshold, and initial scan
    updateModeLabels();
    validateFormAndLiveSync(true);
    loadOverview();
    updateThreshold(state.fullThreshold);
    executeScan();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
