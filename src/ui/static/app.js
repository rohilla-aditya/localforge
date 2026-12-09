/* localforge zero-build UI controller — Playground, LLM Arena, Leaderboard, Observability, Model Manager */

const state = {
  availableModels: [],
  pulledCount: 0,
  defaultModel: "gemma4:12b",
  aliases: {},
  loadedModels: [],
  selectedCandidates: new Set(),
  rubric: [],
  logsOffset: 0,
  logsLimit: 25,
  logsTotal: 0,
  autoRefreshTimer: null,
  arenaAbort: null,
  pgAbort: null,
  pgHistory: [],
  liveCards: new Map(),
  activeSnippet: "python",
};

const MODE_DESCRIPTIONS = {
  auto: "Best for your hardware",
  smart: "Auto-route fast vs. deep",
  verified: "Self-checked higher accuracy",
  "code-verified": "Syntax-checked coding",
  general: "Everyday chat",
  code: "Coding & review",
  fast: "Fastest replies",
  reasoning: "Deep thinking",
};

const SAMPLES = {
  kv: "Explain how KV-cache speeds up autoregressive LLM decoding in 3 concise bullet points.",
  code: "Review this Python function for bugs and edge cases:\n\ndef average(nums=[]):\n    return sum(nums) / len(nums)",
  indic: "नमस्ते! KV-cache क्या होता है? कृपया सरल हिंदी में 3 वाक्यों में समझाएं।",
  json: "Return a JSON object describing 3 open-source LLM runtimes (name, best_hardware, strength).",
};

// ── Utilities ───────────────────────────────────────────────────────────────

function esc(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderInlineMarkdown(escapedLine) {
  return escapedLine
    .replace(/`([^`]+)`/g, '<code class="md-inline-code">$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

function renderMarkdown(rawText) {
  const text = String(rawText ?? "");
  if (!text.trim()) return "";

  const segments = text.split(/(```[\s\S]*?```)/g);
  const htmlParts = [];

  for (const seg of segments) {
    if (seg.startsWith("```") && seg.endsWith("```") && seg.length >= 6) {
      const inner = seg.slice(3, -3);
      const nl = inner.indexOf("\n");
      const lang = nl >= 0 ? inner.slice(0, nl).trim() : "";
      const code = nl >= 0 ? inner.slice(nl + 1).replace(/\n$/, "") : inner;
      htmlParts.push(
        `<div class="md-code-block">` +
          `<div class="md-code-head"><span>${esc(lang || "code")}</span>` +
          `<button type="button" class="chip-btn md-copy-btn">Copy</button></div>` +
          `<pre><code>${esc(code)}</code></pre>` +
        `</div>`
      );
      continue;
    }

    const lines = seg.split("\n");
    let listTag = null;
    let para = [];
    const flushPara = () => {
      if (para.length) {
        htmlParts.push(`<p>${para.map((l) => renderInlineMarkdown(esc(l))).join("<br>")}</p>`);
        para = [];
      }
    };
    const closeList = () => {
      if (listTag) {
        htmlParts.push(`</${listTag}>`);
        listTag = null;
      }
    };

    for (const line of lines) {
      const heading = line.match(/^\s*#{1,4}\s+(.*)$/);
      const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
      const ordered = line.match(/^\s*\d+\.\s+(.*)$/);
      if (heading) {
        flushPara();
        closeList();
        htmlParts.push(`<h4 class="md-h">${renderInlineMarkdown(esc(heading[1]))}</h4>`);
      } else if (bullet) {
        flushPara();
        if (listTag !== "ul") {
          closeList();
          htmlParts.push("<ul>");
          listTag = "ul";
        }
        htmlParts.push(`<li>${renderInlineMarkdown(esc(bullet[1]))}</li>`);
      } else if (ordered) {
        flushPara();
        if (listTag !== "ol") {
          closeList();
          htmlParts.push("<ol>");
          listTag = "ol";
        }
        htmlParts.push(`<li>${renderInlineMarkdown(esc(ordered[1]))}</li>`);
      } else if (!line.trim()) {
        flushPara();
        closeList();
      } else {
        closeList();
        para.push(line);
      }
    }
    flushPara();
    closeList();
  }

  return htmlParts.join("");
}

function bindCodeCopyButtons(rootEl) {
  rootEl.querySelectorAll(".md-copy-btn").forEach((btn) => {
    if (btn.dataset.bound) return;
    btn.dataset.bound = "1";
    btn.addEventListener("click", async () => {
      const code = btn.closest(".md-code-block")?.querySelector("code")?.textContent || "";
      try {
        await navigator.clipboard.writeText(code);
        btn.textContent = "✓ Copied";
        setTimeout(() => (btn.textContent = "Copy"), 1400);
      } catch {
        btn.textContent = "Select";
      }
    });
  });
}

function setMarkdownContent(el, text) {
  el.classList.add("md-body");
  el.innerHTML = renderMarkdown(text);
  bindCodeCopyButtons(el);
}

function fmtMs(ms) {
  if (ms === null || ms === undefined) return "—";
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
}

function fmtNum(n) {
  if (n === null || n === undefined) return "—";
  return Number(n).toLocaleString();
}

function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso.endsWith("Z") ? iso : `${iso}Z`);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

async function apiJson(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || err.error?.message || msg;
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

// ── Theme, Tabs & Modals ────────────────────────────────────────────────────

function initTheme() {
  const saved = localStorage.getItem("localforge_theme") || "dark";
  document.documentElement.dataset.theme = saved;
  updateThemeButton();
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("localforge_theme", next);
    updateThemeButton();
  });
}

function updateThemeButton() {
  const btn = document.getElementById("theme-toggle");
  const isDark = document.documentElement.dataset.theme === "dark";
  btn.textContent = isDark ? "☀ Light" : "☾ Dark";
}

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((t) => {
        t.classList.toggle("active", t === btn);
        t.setAttribute("aria-selected", String(t === btn));
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `panel-${target}`);
      });
      if (target === "observability") refreshObservability();
      if (target === "arena") loadArenaHistory();
      if (target === "leaderboard") refreshLeaderboard();
    });
  });
}

function openModal(id) {
  document.getElementById(id).classList.remove("hidden");
}

function closeModal(id) {
  document.getElementById(id).classList.add("hidden");
}

function initModals() {
  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => closeModal(btn.dataset.closeModal));
  });
  document.querySelectorAll(".modal-backdrop").forEach((bg) => {
    bg.addEventListener("click", (e) => {
      if (e.target === bg) bg.classList.add("hidden");
    });
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.querySelectorAll(".modal-backdrop").forEach((m) => m.classList.add("hidden"));
    }
  });

  document.getElementById("open-models-btn").addEventListener("click", () => {
    openModal("models-modal");
    refreshModelManager();
  });
  document.getElementById("arena-open-models-btn").addEventListener("click", () => {
    openModal("models-modal");
    refreshModelManager();
  });
  document.getElementById("open-connect-btn").addEventListener("click", () => {
    renderConnectSnippet();
    openModal("connect-modal");
  });
}

// ── System Strip & Models ───────────────────────────────────────────────────

async function refreshSystem() {
  try {
    const sys = await apiJson("/v1/system");
    document.getElementById("app-version").textContent = `v${sys.version || "0.1.0"}`;
    if (sys.default_model) {
      state.defaultModel = sys.default_model;
    }

    const healthPill = document.getElementById("health-pill");
    const ok = sys.status === "ok";
    const activeCount = Object.values(sys.backends || {}).filter(Boolean).length;
    healthPill.innerHTML = `<span class="dot ${ok ? "dot-ok" : "dot-err"}"></span>${ok ? "Ready" : "Degraded"} (${activeCount}/${Object.keys(sys.backends || {}).length})`;

    const h = sys.host || {};
    const chipPrefix = h.chip ? `${h.chip} · ` : "";
    document.getElementById("ram-pill").textContent =
      `${chipPrefix}${h.available_ram_gb ?? "?"}/${h.total_ram_gb ?? "?"} GB RAM`;

    const modelsBtn = document.getElementById("open-models-btn");
    const upgCount = sys.upgrades_available || 0;
    modelsBtn.textContent = upgCount > 0 ? `⬇ Models (${upgCount} ↑)` : "⬇ Models";

    state.loadedModels = sys.loaded_models || [];
    const loadedEl = document.getElementById("loaded-models");
    if (!state.loadedModels.length) {
      loadedEl.innerHTML = `<span class="pill pill-mono muted">VRAM: idle</span>`;
    } else {
      loadedEl.innerHTML = state.loadedModels
        .map((m) => {
          const onGpu = m.gpu_percent >= 50;
          return `<span class="pill pill-mono ${onGpu ? "pill-gpu" : "pill-cpu"}" title="${esc(m.size_gb)} GB total · ${esc(m.vram_gb)} GB VRAM">${esc(m.name)} · ${m.gpu_percent}% GPU</span>`;
        })
        .join("");
    }
  } catch {
    document.getElementById("health-pill").innerHTML = `<span class="dot dot-err"></span>Offline`;
  }
}

function populateModelSelect(selectEl, customEl, defaultVal) {
  const prev = selectEl.value || defaultVal;
  const pulledSet = new Set(state.pulledCount > 0 ? state.availableModels : []);
  const aliasOptions = Object.entries(MODE_DESCRIPTIONS).map(([mode, desc]) => {
    const target = mode === "auto" ? state.defaultModel : state.aliases[mode];
    const notPulled = target && state.pulledCount > 0 && !pulledSet.has(target) ? " · not pulled" : "";
    const suffix =
      mode === "smart"
        ? " (fast / code / reasoning)"
        : mode === "verified"
          ? " (2-pass critique & refine)"
          : mode === "code-verified"
            ? " (AST syntax check + auto-fix)"
            : target
              ? ` (→ ${target}${notPulled})`
              : "";
    return `<option value="${esc(mode)}">${esc(mode)} — ${esc(desc)}${esc(suffix)}</option>`;
  });

  const installedOptions = state.availableModels.map(
    (m) => `<option value="${esc(m)}">${esc(m)}</option>`
  );

  selectEl.innerHTML = `
    <optgroup label="Modes (Role Aliases)">
      ${aliasOptions.join("")}
    </optgroup>
    <optgroup label="Installed Models">
      ${installedOptions.join("")}
    </optgroup>
    <option value="__custom__">Custom model name…</option>
  `;

  const validValues = new Set([...Object.keys(MODE_DESCRIPTIONS), ...state.availableModels, "__custom__"]);
  if (validValues.has(prev)) {
    selectEl.value = prev;
  } else {
    selectEl.value = defaultVal;
  }
  if (customEl) {
    customEl.classList.toggle("hidden", selectEl.value !== "__custom__");
  }
}

function getSelectedModel(selectId, customId) {
  const sel = document.getElementById(selectId);
  if (sel.value === "__custom__") {
    return document.getElementById(customId).value.trim() || "auto";
  }
  return sel.value || "auto";
}

async function refreshModels() {
  try {
    const [data, aliasData] = await Promise.all([
      apiJson("/v1/models"),
      apiJson("/v1/models/aliases").catch(() => ({ effective: {} })),
    ]);
    const ids = (data.models || []).map((m) => m.id);
    state.pulledCount = ids.length;
    state.availableModels = ids.length ? ids : ["gemma4:e4b", "gemma4:12b", "ollama/qwen3:8b"];
    state.aliases = aliasData.effective || {};
  } catch {
    state.pulledCount = 0;
    state.availableModels = ["gemma4:e4b", "gemma4:12b", "ollama/qwen3:8b"];
    state.aliases = {};
  }

  populateModelSelect(
    document.getElementById("pg-model"),
    document.getElementById("pg-model-custom"),
    "auto"
  );
  populateModelSelect(
    document.getElementById("arena-judge"),
    document.getElementById("arena-judge-custom"),
    state.pulledCount > 0 ? state.defaultModel : "auto"
  );

  // Toggle "need 2 models" callout in Arena
  document.getElementById("arena-need-models").classList.toggle("hidden", state.pulledCount >= 2);

  if (state.selectedCandidates.size === 0) {
    state.availableModels.slice(0, 2).forEach((m) => state.selectedCandidates.add(m));
  }

  renderCandidateChips();
  await renderFirstRunCard();
}

async function renderFirstRunCard() {
  const el = document.getElementById("pg-first-run");
  if (!el) return;
  if (state.pulledCount > 0) {
    el.classList.add("hidden");
    el.innerHTML = "";
    return;
  }
  try {
    const rec = await apiJson("/v1/models/recommended");
    const stack = (rec.starter_stack || []).filter((m) => !m.pulled);
    if (!stack.length) {
      el.classList.add("hidden");
      return;
    }
    const hw = rec.hardware || {};
    const totalGb = stack.reduce((acc, m) => acc + (m.disk_gb || 0), 0).toFixed(1);
    el.classList.remove("hidden");
    el.innerHTML = `
      <div class="card-header" style="margin-bottom:0">
        <h4>Welcome! No local models downloaded yet</h4>
        <button type="button" class="btn btn-ghost btn-sm" id="fr-dismiss">Dismiss</button>
      </div>
      <div class="text-sm muted">
        Detected <strong>${esc(hw.chip || hw.arch || "your machine")}</strong> · ${esc(hw.total_ram_gb)} GB RAM · ${esc(hw.free_disk_gb)} GB free disk.
        Select starter models below — nothing downloads without your permission:
      </div>
      <div class="first-run-checks">
        ${stack
          .map(
            (m) => `
          <label class="first-run-item">
            <input type="checkbox" class="fr-check" value="${esc(m.id)}" data-gb="${m.disk_gb}" ${m.fits_disk ? "checked" : ""} />
            <span class="mono" style="font-weight:600">${esc(m.id)}</span>
            <span class="badge badge-muted">${esc(m.size_label)}</span>
            <span class="muted">${esc(m.description)}</span>
          </label>
        `
          )
          .join("")}
      </div>
      <div class="toolbar-group">
        <button type="button" class="btn btn-primary btn-sm" id="fr-download-btn">⬇ Download Selected (~${totalGb} GB)</button>
        <button type="button" class="btn btn-secondary btn-sm" id="fr-browse-btn">Browse All Models</button>
      </div>
    `;

    el.querySelector("#fr-dismiss").addEventListener("click", () => el.classList.add("hidden"));
    el.querySelector("#fr-browse-btn").addEventListener("click", () => {
      openModal("models-modal");
      refreshModelManager();
    });
    el.querySelectorAll(".fr-check").forEach((cb) => {
      cb.addEventListener("change", () => {
        const checked = Array.from(el.querySelectorAll(".fr-check:checked"));
        const gb = checked.reduce((acc, c) => acc + Number(c.dataset.gb || 0), 0).toFixed(1);
        const btn = el.querySelector("#fr-download-btn");
        btn.disabled = checked.length === 0;
        btn.textContent = `⬇ Download Selected (~${gb} GB)`;
      });
    });
    el.querySelector("#fr-download-btn").addEventListener("click", async () => {
      const selected = Array.from(el.querySelectorAll(".fr-check:checked")).map((c) => c.value);
      if (!selected.length) return;
      openModal("models-modal");
      await refreshModelManager();
      for (const m of selected) {
        await startModelPull(m);
      }
    });
  } catch {
    el.classList.add("hidden");
  }
}

// ── Tab 1: Playground ───────────────────────────────────────────────────────

function appendChatMessage(role, content, meta = null, thinking = "") {
  const container = document.getElementById("pg-messages");
  const hero = container.querySelector(".empty-hero");
  if (hero) hero.remove();

  const wrap = document.createElement("div");
  wrap.className = `chat-msg ${role}`;

  if (role === "assistant") {
    wrap.innerHTML = `
      <details class="thinking-box ${thinking ? "" : "hidden"}">
        <summary>Reasoning / Thinking</summary>
        <div class="thinking-content">${esc(thinking)}</div>
      </details>
      <div class="chat-bubble">${esc(content)}</div>
      <div class="chat-meta">${meta ? esc(meta) : ""}</div>
    `;
  } else {
    wrap.innerHTML = `<div class="chat-bubble">${esc(content)}</div>`;
  }
  container.appendChild(wrap);
  container.scrollTop = container.scrollHeight;
  return wrap;
}

async function sendPlaygroundMessage(e) {
  e.preventDefault();
  const inputEl = document.getElementById("pg-input");
  const text = inputEl.value.trim();
  if (!text) return;

  const model = getSelectedModel("pg-model", "pg-model-custom");
  const system = document.getElementById("pg-system").value.trim();
  const thinkVal = document.getElementById("pg-think").value;
  const temperature = Number(document.getElementById("pg-temp").value);

  inputEl.value = "";
  appendChatMessage("user", text);
  state.pgHistory.push({ role: "user", content: text });

  const messages = [];
  if (system) messages.push({ role: "system", content: system });
  messages.push(...state.pgHistory);

  const payload = {
    model,
    messages,
    temperature,
    stream: true,
    stream_options: { include_usage: true },
  };
  if (thinkVal !== "") payload.think = thinkVal === "true";

  const sendBtn = document.getElementById("pg-send-btn");
  const stopBtn = document.getElementById("pg-stop-btn");
  sendBtn.disabled = true;
  stopBtn.classList.remove("hidden");

  const msgEl = appendChatMessage("assistant", "", "Connecting…");
  const bubble = msgEl.querySelector(".chat-bubble");
  const thinkBox = msgEl.querySelector(".thinking-box");
  const thinkContent = msgEl.querySelector(".thinking-content");
  const metaEl = msgEl.querySelector(".chat-meta");
  const scroller = document.getElementById("pg-messages");

  state.pgAbort = new AbortController();
  const start = performance.now();
  let ttftMs = null;
  let answer = "";
  let thinking = "";
  let resolvedModel = model;
  let usage = null;

  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: state.pgAbort.signal,
    });
    if (!res.ok) {
      let errMsg = `HTTP ${res.status}`;
      let errCode = null;
      try {
        const j = await res.json();
        errMsg = j.error?.message || j.detail || errMsg;
        errCode = j.error?.code || null;
      } catch {}
      const err = new Error(errMsg);
      err.status = res.status;
      err.code = errCode;
      throw err;
    }

    const verifyHeader = res.headers.get("X-Localforge-Verification");
    const routeHeader = res.headers.get("X-Localforge-Route");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (!raw || raw === "[DONE]") continue;
        const chunk = JSON.parse(raw);
        if (chunk.error) throw new Error(chunk.error.message || "Stream error");
        if (chunk.model) resolvedModel = chunk.model;
        if (chunk.usage) usage = chunk.usage;

        const delta = chunk.choices?.[0]?.delta;
        if (delta) {
          if (delta.reasoning_content) {
            if (ttftMs === null) ttftMs = performance.now() - start;
            thinking += delta.reasoning_content;
            thinkBox.classList.remove("hidden");
            thinkContent.textContent = thinking;
          }
          if (delta.content) {
            if (ttftMs === null) ttftMs = performance.now() - start;
            answer += delta.content;
            bubble.textContent = answer;
          }
          scroller.scrollTop = scroller.scrollHeight;
        }
      }
    }

    const elapsedMs = performance.now() - start;
    if (answer) {
      setMarkdownContent(bubble, answer);
      state.pgHistory.push({ role: "assistant", content: answer });
    }
    const parts = [resolvedModel];
    if (verifyHeader) parts.push(`✓ ${verifyHeader}`);
    if (routeHeader) parts.push(`⚡ ${routeHeader}`);
    if (ttftMs !== null) parts.push(`TTFT ${fmtMs(ttftMs)}`);
    if (usage) {
      parts.push(`${usage.completion_tokens} tok`);
      const decodeMs = ttftMs !== null && elapsedMs > ttftMs ? elapsedMs - ttftMs : elapsedMs;
      const tps = decodeMs > 0 ? (usage.completion_tokens / (decodeMs / 1000)).toFixed(1) : null;
      if (tps) parts.push(`~${tps} tok/s`);
    }
    parts.push(`Total ${fmtMs(elapsedMs)}`);
    metaEl.textContent = parts.join(" · ");
    refreshSystem();
  } catch (err) {
    if (err.name === "AbortError") {
      metaEl.textContent = "Cancelled";
    } else {
      bubble.style.color = "var(--red)";
      const missingTarget = err.status === 404 || err.code === "model_not_found"
        ? (state.aliases[model] || (model !== "auto" ? model : state.defaultModel))
        : null;
      if (missingTarget) {
        bubble.innerHTML =
          `<div>${esc(err.message)}</div>` +
          `<div class="inline-pull-cta">` +
            `<button type="button" class="btn btn-primary btn-sm quick-pull-btn">⬇ Pull ${esc(missingTarget)} now</button>` +
            `<button type="button" class="btn btn-secondary btn-sm open-mm-btn">Open Model Manager</button>` +
          `</div>`;
        bubble.querySelector(".quick-pull-btn").addEventListener("click", async () => {
          openModal("models-modal");
          await refreshModelManager();
          await startModelPull(missingTarget);
        });
        bubble.querySelector(".open-mm-btn").addEventListener("click", () => {
          openModal("models-modal");
          refreshModelManager();
        });
      } else {
        bubble.textContent = `Error: ${err.message}`;
      }
      metaEl.textContent = "Failed";
      state.pgHistory.pop(); // remove failed user turn from history
    }
  } finally {
    sendBtn.disabled = false;
    stopBtn.classList.add("hidden");
    state.pgAbort = null;
  }
}

function initPlaygroundControls() {
  const form = document.getElementById("pg-form");
  const input = document.getElementById("pg-input");
  const pgSelect = document.getElementById("pg-model");
  const pgCustom = document.getElementById("pg-model-custom");
  pgSelect.addEventListener("change", () => {
    pgCustom.classList.toggle("hidden", pgSelect.value !== "__custom__");
    if (pgSelect.value === "__custom__") pgCustom.focus();
  });
  form.addEventListener("submit", sendPlaygroundMessage);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
  document.getElementById("pg-stop-btn").addEventListener("click", () => state.pgAbort?.abort());
  document.getElementById("pg-clear-btn").addEventListener("click", () => {
    state.pgHistory = [];
    document.getElementById("pg-messages").innerHTML = `
      <div class="empty-hero">
        <h3>Chat privately with your local models</h3>
        <p class="muted">Every message streams via <code>POST /v1/chat/completions</code> and logs real metrics to Observability.</p>
      </div>
    `;
  });
  document.querySelectorAll("[data-pg-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      input.value = SAMPLES[btn.dataset.pgSample] || "";
      input.focus();
    });
  });
}

// ── Model Manager Modal ─────────────────────────────────────────────────────

async function refreshModelManager() {
  await refreshSystem();
  const vramSec = document.getElementById("vram-loaded-section");
  const vramList = document.getElementById("vram-loaded-list");

  if (state.loadedModels.length) {
    vramSec.classList.remove("hidden");
    vramList.innerHTML = state.loadedModels
      .map(
        (m) => `
        <div class="model-rec-row">
          <div class="model-rec-info">
            <div class="model-rec-title">
              <span>${esc(m.name)}</span>
              <span class="badge ${m.gpu_percent >= 50 ? "badge-ok" : "badge-warn"}">${m.gpu_percent}% GPU</span>
              <span class="badge badge-muted">${m.vram_gb}/${m.size_gb} GB VRAM</span>
            </div>
          </div>
          <button type="button" class="btn btn-ghost btn-sm unload-btn" data-model="${esc(m.name)}">Unload</button>
        </div>
      `
      )
      .join("");
    vramList.querySelectorAll(".unload-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        btn.textContent = "Unloading…";
        try {
          await apiJson("/v1/models/unload", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: btn.dataset.model }),
          });
          await refreshModelManager();
        } catch (err) {
          btn.textContent = `Error: ${err.message}`;
        }
      });
    });
  } else {
    vramSec.classList.add("hidden");
  }

  const recList = document.getElementById("recommended-models-list");
  const upgSec = document.getElementById("upgrades-section");
  const upgList = document.getElementById("upgrades-list");
  const aliasesGrid = document.getElementById("aliases-grid");
  try {
    const data = await apiJson("/v1/models/recommended");
    const hw = data.hardware || {};
    document.getElementById("models-ram-subtitle").textContent =
      `${hw.chip || hw.arch || "Host"} · ${data.total_ram_gb} GB RAM · ${data.free_disk_gb ?? "?"} GB free disk · catalog v${data.catalog_version || "1"}`;

    // Render available upgrades
    const upgrades = data.upgrades || [];
    if (upgrades.length) {
      upgSec.classList.remove("hidden");
      upgList.innerHTML = upgrades
        .map(
          (u) => `
          <div class="model-rec-row upgrade-row">
            <div class="model-rec-info">
              <div class="model-rec-title">
                <span>${esc(u.current_model)} → ${esc(u.suggested_model)}</span>
                <span class="badge badge-accent">${esc(u.size_label)}</span>
              </div>
              <div class="model-rec-desc">${esc(u.reason)}</div>
            </div>
            <div class="model-rec-actions">
              <button type="button" class="btn btn-primary btn-sm pull-btn" data-model="${esc(u.suggested_model)}">⬇ Pull Upgrade</button>
              <button type="button" class="btn btn-secondary btn-sm compare-upg-btn" data-old="${esc(u.current_model)}" data-new="${esc(u.suggested_model)}" title="Pre-load old vs. new in LLM Arena">⚔ Compare</button>
            </div>
          </div>
        `
        )
        .join("");
      upgList.querySelectorAll(".pull-btn").forEach((btn) => {
        btn.addEventListener("click", () => startModelPull(btn.dataset.model));
      });
      upgList.querySelectorAll(".compare-upg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.selectedCandidates = new Set([btn.dataset.old, btn.dataset.new]);
          renderCandidateChips();
          closeModal("models-modal");
          document.querySelector('.tab[data-tab="arena"]')?.click();
        });
      });
    } else {
      upgSec.classList.add("hidden");
    }

    // Render interactive Role Aliases
    const aliases = data.aliases || {};
    const catalogIds = (data.models || []).map((m) => m.id);
    const aliasChoices = Array.from(new Set([...state.availableModels, ...catalogIds]));
    aliasesGrid.className = "alias-edit-grid";
    aliasesGrid.innerHTML = Object.entries(aliases)
      .map(([role, target]) => {
        const opts = Array.from(new Set([target, ...aliasChoices]))
          .map((id) => `<option value="${esc(id)}" ${id === target ? "selected" : ""}>${esc(id)}</option>`)
          .join("");
        return `
          <div class="alias-edit-item">
            <label for="alias-sel-${esc(role)}">${esc(role)}</label>
            <select id="alias-sel-${esc(role)}" class="alias-select" data-role="${esc(role)}">${opts}</select>
          </div>
        `;
      })
      .join("");
    aliasesGrid.querySelectorAll(".alias-select").forEach((sel) => {
      sel.addEventListener("change", async () => {
        const updated = {};
        aliasesGrid.querySelectorAll(".alias-select").forEach((s) => {
          updated[s.dataset.role] = s.value;
        });
        try {
          await apiJson("/v1/models/aliases", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ aliases: updated }),
          });
          await refreshModels();
        } catch (err) {
          alert(`Failed to update alias: ${err.message}`);
        }
      });
    });

    recList.innerHTML = (data.models || [])
      .map((m) => {
        const fitBadge = !m.fits_ram
          ? `<span class="badge badge-warn">Needs ${m.min_ram_gb} GB+</span>`
          : !m.fits_disk && !m.pulled
            ? `<span class="badge badge-warn">Low Disk</span>`
            : `<span class="badge badge-ok">Fits Hardware</span>`;
        const recBadge = m.recommended ? `<span class="badge badge-accent">Starter Pick</span>` : "";
        const action = m.pulled
          ? `<div class="model-rec-actions">
               <span class="badge badge-ok">✓ Pulled</span>
               <button type="button" class="btn btn-ghost btn-sm del-model-btn" data-model="${esc(m.id)}" title="Delete from Ollama to reclaim disk">🗑</button>
             </div>`
          : `<button type="button" class="btn btn-secondary btn-sm pull-btn" data-model="${esc(m.id)}">⬇ Pull</button>`;
        return `
          <div class="model-rec-row">
            <div class="model-rec-info">
              <div class="model-rec-title">
                <span>${esc(m.id)}</span>
                <span class="badge badge-muted">${esc(m.size_label)}</span>
                ${fitBadge}
                ${recBadge}
              </div>
              <div class="model-rec-desc">${esc(m.description)}</div>
            </div>
            ${action}
          </div>
        `;
      })
      .join("");

    recList.querySelectorAll(".pull-btn").forEach((btn) => {
      btn.addEventListener("click", () => startModelPull(btn.dataset.model));
    });
    recList.querySelectorAll(".del-model-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const model = btn.dataset.model;
        if (!window.confirm(`Remove ${model} from local Ollama storage to reclaim disk space?`)) return;
        btn.disabled = true;
        try {
          await apiJson(`/v1/models/${encodeURIComponent(model)}`, { method: "DELETE" });
          await Promise.all([refreshModels(), refreshModelManager()]);
        } catch (err) {
          alert(`Failed to delete ${model}: ${err.message}`);
          btn.disabled = false;
        }
      });
    });
  } catch (err) {
    recList.innerHTML = `<div class="form-error">Failed to load recommendations: ${esc(err.message)}</div>`;
  }
}

async function startModelPull(model) {
  const box = document.getElementById("pull-progress-box");
  const text = document.getElementById("pull-progress-text");
  const fill = document.getElementById("pull-progress-fill");
  box.classList.remove("hidden");
  text.textContent = `Pulling ${model}…`;
  fill.style.width = "5%";

  try {
    const res = await fetch("/v1/models/pull", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (!raw || raw === "[DONE]") continue;
        const ev = JSON.parse(raw);
        if (ev.error) throw new Error(ev.error);
        if (ev.done) {
          text.textContent = `✓ Pulled ${model}`;
          fill.style.width = "100%";
        } else if (ev.status) {
          text.textContent =
            ev.percent !== null && ev.percent !== undefined
              ? `${model}: ${ev.status} (${ev.percent}%)`
              : `${model}: ${ev.status}`;
          if (ev.percent !== null && ev.percent !== undefined) {
            fill.style.width = `${ev.percent}%`;
          }
        }
      }
    }

    await Promise.all([refreshModels(), refreshModelManager()]);
  } catch (err) {
    text.textContent = `Pull failed: ${err.message}`;
    fill.style.width = "0%";
  }
}

function initModelManagerControls() {
  document.getElementById("custom-pull-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = document.getElementById("custom-pull-input");
    const val = input.value.trim();
    if (!val) return;
    input.value = "";
    startModelPull(val);
  });

  document.getElementById("refresh-catalog-btn").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = "Checking…";
    try {
      const res = await apiJson("/v1/models/catalog/refresh", { method: "POST" });
      btn.textContent = `✓ v${res.catalog_version}`;
      await refreshModelManager();
      setTimeout(() => {
        btn.textContent = "↻ Check Newer Models";
        btn.disabled = false;
      }, 2000);
    } catch (err) {
      btn.textContent = "Offline / Failed";
      setTimeout(() => {
        btn.textContent = "↻ Check Newer Models";
        btn.disabled = false;
      }, 2000);
    }
  });
}

// ── Connect Your Tools Modal ────────────────────────────────────────────────

function buildConnectSnippet(kind) {
  const origin = window.location.origin;
  const model = state.defaultModel || state.availableModels[0] || "gemma4:12b";
  if (kind === "python") {
    return `from openai import OpenAI

client = OpenAI(base_url="${origin}/v1", api_key="unused")

reply = client.chat.completions.create(
    model="${model}",
    messages=[{"role": "user", "content": "Explain KV-cache in one sentence."}],
)
print(reply.choices[0].message.content)`;
  }
  if (kind === "curl") {
    return `curl -s ${origin}/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{
    "model": "${model}",
    "messages": [{"role": "user", "content": "Hello from localforge!"}]
  }' | jq -r '.choices[0].message.content'`;
  }
  if (kind === "continue") {
    return `// Continue / Cline — OpenAI-compatible provider config
{
  "provider": "openai",
  "apiBase": "${origin}/v1",
  "apiKey": "localforge",
  "model": "${model}"
}`;
  }
  return `# Open WebUI — Settings → Connections → OpenAI API
Base URL : ${origin}/v1
API Key  : localforge
Models   : auto-discovered from ${origin}/v1/models`;
}

function renderConnectSnippet() {
  document.getElementById("connect-code").textContent = buildConnectSnippet(state.activeSnippet);
}

function initConnectControls() {
  document.querySelectorAll("#connect-tabs .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeSnippet = btn.dataset.snippet;
      document.querySelectorAll("#connect-tabs .chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderConnectSnippet();
    });
  });
  document.getElementById("connect-copy-btn").addEventListener("click", async () => {
    const code = document.getElementById("connect-code").textContent;
    const btn = document.getElementById("connect-copy-btn");
    try {
      await navigator.clipboard.writeText(code);
      btn.textContent = "✓ Copied";
      setTimeout(() => (btn.textContent = "Copy"), 1500);
    } catch {
      btn.textContent = "Select & Copy";
    }
  });
}

// ── Tab 4: Observability ────────────────────────────────────────────────────

async function refreshObservability() {
  await Promise.all([refreshSystem(), loadStatsSummary(), loadRequestLogs()]);
}

async function loadStatsSummary() {
  const hours = document.getElementById("stats-window").value;
  try {
    const s = await apiJson(`/v1/stats/summary?hours=${encodeURIComponent(hours)}`);
    document.getElementById("kpi-requests").textContent = fmtNum(s.total_requests);
    const pct = s.total_requests ? `${(s.success_rate * 100).toFixed(1)}% success` : "No traffic yet";
    document.getElementById("kpi-success-sub").textContent =
      `${pct} · ${s.error_count} err · ${s.cancelled_count} cancelled`;

    document.getElementById("kpi-tps").textContent =
      s.avg_decode_tps !== null ? `${s.avg_decode_tps} t/s` : "—";

    const ttftText =
      s.p50_ttft_ms !== null ? `${fmtMs(s.p50_ttft_ms)} / ${fmtMs(s.p95_ttft_ms)}` : "—";
    document.getElementById("kpi-ttft").textContent = ttftText;
    document.getElementById("kpi-latency-sub").textContent =
      s.p50_latency_ms !== null
        ? `End-to-end p50 ${fmtMs(s.p50_latency_ms)} · p95 ${fmtMs(s.p95_latency_ms)}`
        : "No timing samples";

    const totalTok = (s.total_prompt_tokens || 0) + (s.total_completion_tokens || 0);
    document.getElementById("kpi-tokens").textContent = fmtNum(totalTok);
    document.getElementById("kpi-tokens-sub").textContent =
      `${fmtNum(s.total_prompt_tokens)} prompt · ${fmtNum(s.total_completion_tokens)} completion`;

    const filterEl = document.getElementById("log-filter-model");
    const currentVal = filterEl.value;
    filterEl.innerHTML =
      `<option value="">All models</option>` +
      (s.by_model || []).map((m) => `<option value="${esc(m.model)}">${esc(m.model)} (${m.requests})</option>`).join("");
    filterEl.value = currentVal;

    renderModelPerfChart(s.by_model || []);
    renderThroughputChart(s.recent_series || []);
  } catch (e) {
    console.error("Failed to load stats summary:", e);
  }
}

function renderModelPerfChart(models) {
  const el = document.getElementById("model-perf-chart");
  if (!models.length) {
    el.className = "chart-area empty-state";
    el.textContent = "No requests logged in this window yet.";
    return;
  }
  el.className = "chart-area perf-list";
  el.innerHTML = models
    .map((m) => {
      const load = m.avg_load_ms || 0;
      const prefill = m.avg_prompt_eval_ms || 0;
      const decode = m.avg_eval_ms || 0;
      const sum = load + prefill + decode;
      const lPct = sum ? (load / sum) * 100 : 0;
      const pPct = sum ? (prefill / sum) * 100 : 0;
      const dPct = sum ? (decode / sum) * 100 : 100;
      return `
        <div class="perf-row">
          <div class="perf-row-head">
            <span class="perf-model">${esc(m.model)} <span class="muted">(${m.requests})</span></span>
            <span class="perf-metrics">
              ${m.avg_decode_tps !== null ? `${m.avg_decode_tps} tok/s` : "—"} ·
              TTFT ${fmtMs(m.avg_ttft_ms)} ·
              Avg ${fmtMs(m.avg_latency_ms)}
            </span>
          </div>
          <div class="stacked-bar" title="Load ${fmtMs(load)} · Prefill ${fmtMs(prefill)} · Decode ${fmtMs(decode)}">
            <div class="seg-load" style="width:${lPct.toFixed(1)}%"></div>
            <div class="seg-prefill" style="width:${pPct.toFixed(1)}%"></div>
            <div class="seg-decode" style="width:${dPct.toFixed(1)}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderThroughputChart(series) {
  const el = document.getElementById("throughput-chart");
  const pts = series.filter((p) => p.decode_tps !== null && p.decode_tps !== undefined);
  if (!pts.length) {
    el.className = "chart-area empty-state";
    el.textContent = "Send a message in Playground to see live throughput.";
    return;
  }
  el.className = "chart-area";
  const w = 520;
  const h = 180;
  const pad = { top: 14, right: 16, bottom: 26, left: 42 };
  const maxTps = Math.max(...pts.map((p) => p.decode_tps), 1);
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;
  const barW = Math.max(6, Math.min(24, innerW / pts.length - 3));

  const bars = pts
    .map((p, i) => {
      const x = pad.left + (pts.length === 1 ? innerW / 2 - barW / 2 : (i / pts.length) * innerW);
      const bh = (p.decode_tps / maxTps) * innerH;
      const y = pad.top + innerH - bh;
      const tip = `${p.model} · ${p.decode_tps} tok/s · ${fmtMs(p.latency_ms)}`;
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="var(--accent)"><title>${esc(tip)}</title></rect>`;
    })
    .join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="180" role="img" aria-label="Decode throughput bar chart">
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${h - pad.bottom}" stroke="var(--border)"/>
      <line x1="${pad.left}" y1="${h - pad.bottom}" x2="${w - pad.right}" y2="${h - pad.bottom}" stroke="var(--border)"/>
      <text x="${pad.left - 6}" y="${pad.top + 8}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">${maxTps.toFixed(0)}</text>
      <text x="${pad.left - 6}" y="${h - pad.bottom}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">0</text>
      ${bars}
      <text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10">Oldest → Newest (${pts.length} requests)</text>
    </svg>
  `;
}

async function loadRequestLogs() {
  const params = new URLSearchParams({
    limit: String(state.logsLimit),
    offset: String(state.logsOffset),
  });
  const model = document.getElementById("log-filter-model").value;
  const endpoint = document.getElementById("log-filter-endpoint").value;
  const status = document.getElementById("log-filter-status").value;
  if (model) params.set("model", model);
  if (endpoint) params.set("endpoint", endpoint);
  if (status) params.set("status", status);

  const tbody = document.getElementById("logs-tbody");
  try {
    const res = await apiJson(`/v1/stats/logs?${params}`);
    state.logsTotal = res.total;
    const rows = res.logs || [];
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="10" class="empty-cell">No matching requests.</td></tr>`;
    } else {
      tbody.innerHTML = rows
        .map((r) => {
          let badgeClass = "badge-ok";
          let label = r.finish_reason || "ok";
          if (r.finish_reason === "cancelled") {
            badgeClass = "badge-warn";
          } else if (!r.success) {
            badgeClass = "badge-err";
            label = r.status_code ? `${r.status_code} err` : "error";
          } else if (r.finish_reason === "length") {
            badgeClass = "badge-warn";
          }
          const errAttr = r.error ? ` title="${esc(r.error)}"` : "";
          return `
            <tr>
              <td class="mono muted">${esc(fmtTime(r.timestamp))}</td>
              <td class="mono">${esc(r.endpoint || "—")}</td>
              <td class="mono">${esc(r.model)}</td>
              <td><span class="badge badge-muted">${r.stream ? "SSE" : "JSON"}</span></td>
              <td><span class="badge ${badgeClass}"${errAttr}>${esc(label)}</span></td>
              <td class="num">${r.prompt_tokens} → ${r.completion_tokens}</td>
              <td class="num">${fmtMs(r.ttft_ms)}</td>
              <td class="num">${fmtMs(r.load_ms)}</td>
              <td class="num">${r.decode_tps !== null ? r.decode_tps : "—"}</td>
              <td class="num">${fmtMs(r.latency_ms)}</td>
            </tr>
          `;
        })
        .join("");
    }

    const start = state.logsTotal === 0 ? 0 : state.logsOffset + 1;
    const end = Math.min(state.logsOffset + rows.length, state.logsTotal);
    document.getElementById("logs-page-info").textContent = `Showing ${start}–${end} of ${state.logsTotal}`;
    document.getElementById("logs-prev").disabled = state.logsOffset <= 0;
    document.getElementById("logs-next").disabled = state.logsOffset + state.logsLimit >= state.logsTotal;
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="10" class="empty-cell">Error loading logs: ${esc(e.message)}</td></tr>`;
  }
}

function initObservabilityControls() {
  document.getElementById("stats-window").addEventListener("change", loadStatsSummary);
  document.getElementById("stats-refresh").addEventListener("click", refreshObservability);
  ["log-filter-model", "log-filter-endpoint", "log-filter-status"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      state.logsOffset = 0;
      loadRequestLogs();
    });
  });
  document.getElementById("logs-prev").addEventListener("click", () => {
    state.logsOffset = Math.max(0, state.logsOffset - state.logsLimit);
    loadRequestLogs();
  });
  document.getElementById("logs-next").addEventListener("click", () => {
    if (state.logsOffset + state.logsLimit < state.logsTotal) {
      state.logsOffset += state.logsLimit;
      loadRequestLogs();
    }
  });
  document.getElementById("auto-refresh").addEventListener("change", (e) => {
    if (state.autoRefreshTimer) {
      clearInterval(state.autoRefreshTimer);
      state.autoRefreshTimer = null;
    }
    if (e.target.checked) {
      state.autoRefreshTimer = setInterval(refreshObservability, 10000);
    }
  });
}

// ── Tab 2: LLM-as-a-Judge Arena ─────────────────────────────────────────────

function renderCandidateChips() {
  const container = document.getElementById("candidate-chips");
  const all = Array.from(new Set([...state.availableModels, ...state.selectedCandidates]));
  container.innerHTML = all
    .map((m) => {
      const sel = state.selectedCandidates.has(m);
      return `<button type="button" class="model-chip ${sel ? "selected" : ""}" data-model="${esc(m)}">${sel ? "✓ " : ""}${esc(m)}</button>`;
    })
    .join("");
  container.querySelectorAll(".model-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = btn.dataset.model;
      if (state.selectedCandidates.has(m)) state.selectedCandidates.delete(m);
      else state.selectedCandidates.add(m);
      renderCandidateChips();
    });
  });
}

async function loadDefaultRubric() {
  try {
    state.rubric = await apiJson("/v1/arena/rubric");
  } catch {
    state.rubric = [
      { name: "accuracy", description: "Factual correctness" },
      { name: "clarity", description: "Structure and conciseness" },
    ];
  }
  renderRubricEditor();
}

function renderRubricEditor() {
  const el = document.getElementById("rubric-editor");
  el.innerHTML = state.rubric
    .map(
      (c, i) => `
      <div class="rubric-row" data-idx="${i}">
        <input type="text" class="rubric-name" value="${esc(c.name)}" placeholder="name" />
        <input type="text" class="rubric-desc" value="${esc(c.description)}" placeholder="description" />
        <button type="button" class="btn btn-ghost btn-sm rubric-del" title="Remove">×</button>
      </div>
    `
    )
    .join("");
  el.querySelectorAll(".rubric-row").forEach((row) => {
    const idx = Number(row.dataset.idx);
    row.querySelector(".rubric-name").addEventListener("input", (e) => (state.rubric[idx].name = e.target.value));
    row.querySelector(".rubric-desc").addEventListener("input", (e) => (state.rubric[idx].description = e.target.value));
    row.querySelector(".rubric-del").addEventListener("click", () => {
      if (state.rubric.length > 1) {
        state.rubric.splice(idx, 1);
        renderRubricEditor();
      }
    });
  });
}

function showArenaError(msg) {
  const el = document.getElementById("arena-form-error");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function createLiveCard(model) {
  const card = document.createElement("div");
  card.className = "card candidate-card";
  card.innerHTML = `
    <div class="cand-header">
      <span class="cand-title">${esc(model)}</span>
      <div class="cand-badges"><span class="badge badge-muted cand-status">Queued</span></div>
    </div>
    <div class="cand-metrics"></div>
    <details class="thinking-box hidden">
      <summary>Reasoning / Thinking</summary>
      <div class="thinking-content"></div>
    </details>
    <div class="response-box muted">Waiting for turn…</div>
    <div class="scores-block hidden"></div>
  `;
  return card;
}

function renderCompletedCandidateCard(c, winnerModel) {
  const isWinner = winnerModel && c.model === winnerModel;
  const card = document.createElement("div");
  card.className = `card candidate-card ${isWinner ? "winner" : ""} ${c.error ? "errored" : ""}`;

  const badges = [];
  if (isWinner) badges.push(`<span class="badge badge-ok">★ #1 Winner</span>`);
  else if (c.rank) badges.push(`<span class="badge badge-muted">#${c.rank}</span>`);
  if (c.overall_score !== null && c.overall_score !== undefined) {
    badges.push(`<span class="badge badge-accent">${c.overall_score}/10</span>`);
  }
  if (c.blind_label && c.blind_label !== "-") {
    badges.push(`<span class="badge badge-muted" title="Anonymized label shown to judge">Blind ${esc(c.blind_label)}</span>`);
  }
  if (c.error) badges.push(`<span class="badge badge-err">Failed</span>`);

  const tps = c.timings?.decode_tps;
  const loadMs = c.timings?.load_ms;
  const metrics = [
    tps !== null && tps !== undefined ? `${tps} tok/s` : null,
    c.ttft_ms !== null && c.ttft_ms !== undefined ? `TTFT ${fmtMs(c.ttft_ms)}` : null,
    loadMs !== null && loadMs !== undefined ? `Load ${fmtMs(loadMs)}` : null,
    c.usage ? `${c.usage.completion_tokens} tok` : null,
    `Total ${fmtMs(c.latency_ms)}`,
  ]
    .filter(Boolean)
    .map((m) => `<span>${esc(m)}</span>`)
    .join(" · ");

  const thinkingHtml = c.thinking_text
    ? `<details class="thinking-box"><summary>Reasoning / Thinking (${c.thinking_text.length} chars)</summary><div class="thinking-content">${esc(c.thinking_text)}</div></details>`
    : "";

  const bodyHtml = c.error
    ? `<div class="response-box" style="color:var(--red)">Error: ${esc(c.error)}</div>`
    : `<div class="response-box md-body">${c.response_text ? renderMarkdown(c.response_text) : "(empty response)"}</div>`;

  const scoreKeys = Object.keys(c.scores || {});
  let scoresHtml = "";
  if (scoreKeys.length || c.judge_feedback) {
    const rows = scoreKeys
      .map((k) => {
        const val = c.scores[k];
        const pct = Math.max(0, Math.min(100, (val / 10) * 100));
        return `
          <div class="score-row">
            <span class="mono">${esc(k)}</span>
            <div class="score-bar-track"><div class="score-bar-fill" style="width:${pct}%"></div></div>
            <span class="mono">${val}</span>
          </div>
        `;
      })
      .join("");
    const fb = c.judge_feedback ? `<div class="judge-feedback">“${esc(c.judge_feedback)}”</div>` : "";
    scoresHtml = `<div class="scores-block">${rows}${fb}</div>`;
  }

  card.innerHTML = `
    <div class="cand-header">
      <span class="cand-title">${esc(c.model)}</span>
      <div class="cand-badges">${badges.join("")}</div>
    </div>
    <div class="cand-metrics">${metrics}</div>
    ${thinkingHtml}
    ${bodyHtml}
    ${scoresHtml}
  `;
  bindCodeCopyButtons(card);
  return card;
}

function renderVerdict(run) {
  const el = document.getElementById("arena-verdict");
  el.classList.remove("hidden");
  const winnerText = run.winner_model
    ? `Winner: <span class="mono">${esc(run.winner_model)}</span>`
    : "No winner determined";
  const errHtml = run.judge_error
    ? `<div class="form-error" style="margin-top:8px">Judge error: ${esc(run.judge_error)}</div>`
    : "";
  const thinkHtml = run.judge_thinking
    ? `<details class="thinking-box" style="margin-top:10px"><summary>Judge Reasoning</summary><div class="thinking-content">${esc(run.judge_thinking)}</div></details>`
    : "";

  el.innerHTML = `
    <div class="verdict-head">
      <div class="verdict-winner">🏆 ${winnerText}</div>
      <div class="toolbar-group">
        <span class="badge badge-muted">Judge: ${esc(run.judge_model)}</span>
        <span class="badge badge-muted">Seed: ${esc(run.shuffle_seed)}</span>
        <span class="badge badge-muted">${fmtMs(run.total_latency_ms)}</span>
      </div>
    </div>
    ${run.judge_summary ? `<p class="verdict-summary">${esc(run.judge_summary)}</p>` : ""}
    ${errHtml}
    ${thinkHtml}
  `;
}

function renderFullArenaRun(run) {
  document.getElementById("arena-progress").classList.add("hidden");
  renderVerdict(run);
  const grid = document.getElementById("arena-cards");
  grid.innerHTML = "";
  (run.candidates || []).forEach((c) => grid.appendChild(renderCompletedCandidateCard(c, run.winner_model)));
}

async function runArenaStream(e) {
  e.preventDefault();
  showArenaError("");

  const prompt = document.getElementById("arena-prompt").value.trim();
  const candidates = Array.from(state.selectedCandidates);
  const judgeModel = getSelectedModel("arena-judge", "arena-judge-custom");

  if (candidates.length < 2) {
    showArenaError("Select at least 2 candidate models to compare.");
    return;
  }

  const thinkRaw = document.getElementById("arena-think").value;
  const payload = {
    prompt,
    candidates,
    judge_model: judgeModel,
    system: document.getElementById("arena-system").value.trim() || null,
    expected_answer: document.getElementById("arena-expected").value.trim() || null,
    temperature: Number(document.getElementById("arena-temp").value),
    max_tokens: Number(document.getElementById("arena-max-tokens").value),
    think: thinkRaw === "" ? null : thinkRaw === "true",
    judge_think: document.getElementById("arena-judge-think").value === "true",
    rubric: state.rubric.filter((r) => r.name.trim() && r.description.trim()),
  };

  const runBtn = document.getElementById("arena-run-btn");
  const cancelBtn = document.getElementById("arena-cancel-btn");
  const progress = document.getElementById("arena-progress");
  const progressText = document.getElementById("arena-progress-text");
  const progressFill = document.getElementById("arena-progress-fill");
  const verdict = document.getElementById("arena-verdict");
  const grid = document.getElementById("arena-cards");

  runBtn.disabled = true;
  cancelBtn.classList.remove("hidden");
  verdict.classList.add("hidden");
  progress.classList.remove("hidden");
  progressText.textContent = `Initializing Arena with ${candidates.length} candidates…`;
  progressFill.style.width = "5%";

  state.liveCards.clear();
  grid.innerHTML = "";
  candidates.forEach((m) => {
    const card = createLiveCard(m);
    state.liveCards.set(m, { card, text: "", thinking: "" });
    grid.appendChild(card);
  });

  state.arenaAbort = new AbortController();
  const totalSteps = candidates.length + 1;

  try {
    const res = await fetch("/v1/arena/runs/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: state.arenaAbort.signal,
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        msg = err.detail || msg;
      } catch {}
      throw new Error(msg);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (!raw || raw === "[DONE]") continue;
        const ev = JSON.parse(raw);

        if (ev.event === "candidate_start") {
          progressText.textContent = `Streaming candidate ${ev.index + 1}/${ev.total}: ${ev.model}…`;
          progressFill.style.width = `${Math.round(((ev.index + 0.2) / totalSteps) * 100)}%`;
          const entry = state.liveCards.get(ev.model);
          if (entry) {
            entry.card.classList.add("streaming");
            const st = entry.card.querySelector(".cand-status");
            st.className = "badge badge-accent cand-status";
            st.textContent = "Generating…";
            const box = entry.card.querySelector(".response-box");
            box.classList.remove("muted");
            box.textContent = "";
          }
        } else if (ev.event === "candidate_chunk") {
          const entry = state.liveCards.get(ev.model);
          if (entry) {
            if (ev.thinking) {
              entry.thinking += ev.thinking;
              const tbox = entry.card.querySelector(".thinking-box");
              tbox.classList.remove("hidden");
              tbox.querySelector(".thinking-content").textContent = entry.thinking;
            }
            if (ev.text) {
              entry.text += ev.text;
              const box = entry.card.querySelector(".response-box");
              box.textContent = entry.text;
              box.scrollTop = box.scrollHeight;
            }
          }
        } else if (ev.event === "candidate_done") {
          const entry = state.liveCards.get(ev.model);
          if (entry && ev.candidate) {
            const replacement = renderCompletedCandidateCard(ev.candidate, null);
            entry.card.replaceWith(replacement);
            entry.card = replacement;
          }
        } else if (ev.event === "judge_start") {
          progressText.textContent = `Judge (${ev.judge_model}) blindly evaluating ${ev.evaluated_count} responses…`;
          progressFill.style.width = `${Math.round((candidates.length / totalSteps) * 100)}%`;
        } else if (ev.event === "run_complete" && ev.run) {
          progressFill.style.width = "100%";
          renderFullArenaRun(ev.run);
          loadArenaHistory();
        } else if (ev.event === "error") {
          showArenaError(ev.error || "Arena stream failed.");
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      progressText.textContent = "Arena run cancelled.";
    } else {
      showArenaError(err.message);
      progress.classList.add("hidden");
    }
  } finally {
    runBtn.disabled = false;
    cancelBtn.classList.add("hidden");
    state.arenaAbort = null;
  }
}

async function loadArenaHistory() {
  const el = document.getElementById("arena-history-list");
  try {
    const runs = await apiJson("/v1/arena/runs?limit=20");
    if (!runs.length) {
      el.className = "history-list empty-state";
      el.textContent = "No Arena runs yet.";
      return;
    }
    el.className = "history-list";
    el.innerHTML = runs
      .map(
        (r) => `
        <div class="history-item" data-id="${esc(r.id)}">
          <div class="history-item-top">
            <span class="badge ${r.winner_model ? "badge-ok" : "badge-warn"}">${esc(r.winner_model || r.status)}</span>
            <button type="button" class="btn btn-ghost btn-sm history-del" data-id="${esc(r.id)}" title="Delete run">×</button>
          </div>
          <div class="history-prompt" title="${esc(r.prompt)}">${esc(r.prompt)}</div>
          <div class="history-meta">
            <span>${r.candidate_models.length} models · ${fmtMs(r.total_latency_ms)}</span>
            <span>${esc(fmtTime(r.created_at))}</span>
          </div>
        </div>
      `
      )
      .join("");

    el.querySelectorAll(".history-item").forEach((item) => {
      item.addEventListener("click", async (ev) => {
        if (ev.target.closest(".history-del")) return;
        try {
          const detail = await apiJson(`/v1/arena/runs/${encodeURIComponent(item.dataset.id)}`);
          renderFullArenaRun(detail);
        } catch (err) {
          showArenaError(err.message);
        }
      });
    });

    el.querySelectorAll(".history-del").forEach((btn) => {
      btn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        await apiJson(`/v1/arena/runs/${encodeURIComponent(btn.dataset.id)}`, { method: "DELETE" });
        loadArenaHistory();
      });
    });
  } catch (e) {
    el.textContent = `Error: ${e.message}`;
  }
}

function initArenaControls() {
  const judgeSelect = document.getElementById("arena-judge");
  const judgeCustom = document.getElementById("arena-judge-custom");
  judgeSelect.addEventListener("change", () => {
    judgeCustom.classList.toggle("hidden", judgeSelect.value !== "__custom__");
    if (judgeSelect.value === "__custom__") judgeCustom.focus();
  });
  document.getElementById("arena-form").addEventListener("submit", runArenaStream);
  document.getElementById("arena-cancel-btn").addEventListener("click", () => state.arenaAbort?.abort());
  document.getElementById("arena-history-refresh").addEventListener("click", loadArenaHistory);

  document.querySelectorAll(".chip-btn[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("arena-prompt").value = SAMPLES[btn.dataset.sample] || "";
    });
  });

  document.getElementById("add-candidate-btn").addEventListener("click", () => {
    const input = document.getElementById("custom-candidate-input");
    const val = input.value.trim();
    if (!val) return;
    state.selectedCandidates.add(val);
    input.value = "";
    renderCandidateChips();
  });

  document.getElementById("add-rubric-btn").addEventListener("click", () => {
    state.rubric.push({ name: `criterion_${state.rubric.length + 1}`, description: "" });
    renderRubricEditor();
  });
}

// ── Tab 3: Leaderboard ──────────────────────────────────────────────────────

async function refreshLeaderboard() {
  const judgeSel = document.getElementById("lb-judge-filter");
  const judgeFilter = judgeSel.value;
  const query = judgeFilter ? `?judge_model=${encodeURIComponent(judgeFilter)}` : "";

  try {
    const [lb, runs] = await Promise.all([
      apiJson(`/v1/arena/leaderboard${query}`),
      apiJson("/v1/arena/runs?limit=100"),
    ]);

    const judges = Array.from(new Set(runs.map((r) => r.judge_model).filter(Boolean)));
    judgeSel.innerHTML =
      `<option value="">All judges</option>` +
      judges.map((j) => `<option value="${esc(j)}">${esc(j)}</option>`).join("");
    judgeSel.value = judgeFilter;

    document.getElementById("lb-total-runs").textContent =
      `${lb.total_runs} completed Arena ${lb.total_runs === 1 ? "run" : "runs"}`;

    renderLeaderboardScatter(lb.entries || []);
    renderLeaderboardTable(lb.entries || []);
  } catch (e) {
    console.error("Failed to load leaderboard:", e);
  }
}

function renderLeaderboardScatter(entries) {
  const el = document.getElementById("lb-scatter");
  const pts = entries.filter((e) => e.avg_decode_tps !== null && e.avg_decode_tps !== undefined);
  if (!pts.length) {
    el.className = "chart-area empty-state";
    el.textContent = "Run an Arena evaluation to see the Quality vs. Speed plot.";
    return;
  }
  el.className = "chart-area";
  const w = 680;
  const h = 230;
  const pad = { top: 20, right: 90, bottom: 34, left: 46 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;
  const maxTps = Math.max(...pts.map((p) => p.avg_decode_tps), 10) * 1.15;

  const circles = pts
    .map((p, idx) => {
      const cx = pad.left + (p.avg_decode_tps / maxTps) * innerW;
      const cy = pad.top + innerH - ((p.avg_score - 1) / 9) * innerH;
      const r = Math.min(16, 6 + Math.sqrt(p.runs) * 2.5);
      const color = idx === 0 ? "var(--green)" : "var(--accent)";
      const tip = `${p.model}: score ${p.avg_score}/10 · ${p.avg_decode_tps} tok/s · ${p.runs} runs`;
      return `
        <g>
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${color}" opacity="0.85"><title>${esc(tip)}</title></circle>
          <text x="${(cx + r + 5).toFixed(1)}" y="${(cy + 4).toFixed(1)}" fill="var(--text)" font-size="11" font-family="var(--mono)">${esc(p.model)}</text>
        </g>
      `;
    })
    .join("");

  el.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="230" role="img" aria-label="Model quality versus speed scatter plot">
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${h - pad.bottom}" stroke="var(--border)"/>
      <line x1="${pad.left}" y1="${h - pad.bottom}" x2="${w - pad.right}" y2="${h - pad.bottom}" stroke="var(--border)"/>
      <text x="${pad.left - 8}" y="${pad.top + 6}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">10</text>
      <text x="${pad.left - 8}" y="${pad.top + innerH / 2 + 4}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">5.5</text>
      <text x="${pad.left - 8}" y="${h - pad.bottom}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">1</text>
      <text x="${pad.left + innerW / 2}" y="${h - 8}" text-anchor="middle" fill="var(--muted)" font-size="11">Avg Decode Speed (tok/s) →</text>
      ${circles}
    </svg>
  `;
}

function renderLeaderboardTable(entries) {
  const tbody = document.getElementById("lb-tbody");
  if (!entries.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="empty-cell">No leaderboard data yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = entries
    .map((e, i) => {
      const pct = Math.round(e.win_rate * 100);
      const criteria = Object.entries(e.score_by_criterion || {})
        .map(([k, v]) => `<span class="badge badge-muted">${esc(k)}: ${v}</span>`)
        .join(" ");
      return `
        <tr>
          <td class="mono">${i === 0 ? "🏆 #1" : `#${i + 1}`}</td>
          <td class="mono" style="font-weight:600">${esc(e.model)}</td>
          <td class="num">${e.runs}</td>
          <td>
            <div class="winbar-wrap">
              <div class="winbar"><div class="winbar-fill" style="width:${pct}%"></div></div>
              <span class="mono text-sm">${pct}% (${e.wins})</span>
            </div>
          </td>
          <td class="num"><span class="badge badge-accent">${e.avg_score}/10</span></td>
          <td>${criteria || "—"}</td>
          <td class="num">${e.avg_decode_tps !== null ? e.avg_decode_tps : "—"}</td>
          <td class="num">${fmtMs(e.avg_ttft_ms)}</td>
          <td class="num">${fmtMs(e.avg_latency_ms)}</td>
        </tr>
      `;
    })
    .join("");
}

function initLeaderboardControls() {
  document.getElementById("lb-judge-filter").addEventListener("change", refreshLeaderboard);
  document.getElementById("lb-refresh").addEventListener("click", refreshLeaderboard);
}

// ── Bootstrap ───────────────────────────────────────────────────────────────

async function init() {
  initTheme();
  initTabs();
  initModals();
  initPlaygroundControls();
  initModelManagerControls();
  initConnectControls();
  initObservabilityControls();
  initArenaControls();
  initLeaderboardControls();

  await refreshSystem();
  await Promise.all([refreshModels(), loadDefaultRubric()]);
}

init();
