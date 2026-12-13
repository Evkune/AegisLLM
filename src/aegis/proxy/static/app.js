(() => {
  const state = {
    scenarios: {},
    history: [],
    selectedHistoryId: null,
    activeScenarioId: null,
    busy: false,
  };

  const els = {
    runtimePill: document.getElementById("runtime-pill"),
    runtimeLabel: document.getElementById("runtime-label"),
    statTotal: document.getElementById("stat-total"),
    statAllowed: document.getElementById("stat-allowed"),
    statBlocked: document.getElementById("stat-blocked"),
    statLatency: document.getElementById("stat-latency"),
    scenarioGrid: document.getElementById("scenario-grid"),
    form: document.getElementById("prompt-form"),
    textarea: document.getElementById("prompt-input"),
    promptError: document.getElementById("prompt-error"),
    submitBtn: document.getElementById("submit-btn"),
    clearBtn: document.getElementById("clear-btn"),
    historyCount: document.getElementById("history-count"),
    historyEmpty: document.getElementById("history-empty"),
    historyList: document.getElementById("history-list"),
    pipeline: document.getElementById("pipeline"),
    flowSummary: document.getElementById("flow-summary"),
    nodeUserSub: document.getElementById("node-user-sub"),
    nodeFirewallSub: document.getElementById("node-firewall-sub"),
    nodeLlmSub: document.getElementById("node-llm-sub"),
    arrowStopBadge: document.getElementById("arrow-stop-badge"),
    layerPill: document.getElementById("layer-pill"),
    verdictEmpty: document.getElementById("verdict-empty"),
    verdictBody: document.getElementById("verdict-body"),
    verdictBanner: document.getElementById("verdict-banner"),
    verdictBadge: document.getElementById("verdict-badge"),
    verdictClass: document.getElementById("verdict-class"),
    verdictLatency: document.getElementById("verdict-latency"),
    probBenign: document.getElementById("prob-benign"),
    probInjection: document.getElementById("prob-injection"),
    probJailbreak: document.getElementById("prob-jailbreak"),
    pctBenign: document.getElementById("pct-benign"),
    pctInjection: document.getElementById("pct-injection"),
    pctJailbreak: document.getElementById("pct-jailbreak"),
    metaSmal: document.getElementById("meta-smal"),
    metaThreshold: document.getElementById("meta-threshold"),
    metaOnnx: document.getElementById("meta-onnx"),
    metaBackend: document.getElementById("meta-backend"),
    signalsBox: document.getElementById("signals-box"),
    signalsList: document.getElementById("signals-list"),
    llmStatusTag: document.getElementById("llm-status-tag"),
    llmEmpty: document.getElementById("llm-empty"),
    llmAllowedBox: document.getElementById("llm-allowed-box"),
    llmResponseText: document.getElementById("llm-response-text"),
    llmBlockedBox: document.getElementById("llm-blocked-box"),
    llmBlockedText: document.getElementById("llm-blocked-text"),
  };

  function formatMs(val) {
    if (typeof val !== "number" || Number.isNaN(val)) return "—";
    return val < 1 ? `${val.toFixed(2)} ms` : `${val.toFixed(1)} ms`;
  }

  function formatPct(prob) {
    const pct = Math.max(0, Math.min(100, Number(prob || 0) * 100));
    return pct < 0.05 && pct > 0 ? "<0.1%" : `${pct.toFixed(1)}%`;
  }

  function setError(message) {
    if (!message) {
      els.promptError.hidden = true;
      els.promptError.textContent = "";
      els.textarea.removeAttribute("aria-invalid");
      return;
    }
    els.promptError.textContent = message;
    els.promptError.hidden = false;
    els.textarea.setAttribute("aria-invalid", "true");
  }

  function setActiveScenarioButton(scenarioId) {
    state.activeScenarioId = scenarioId;
    els.scenarioGrid.querySelectorAll(".scenario-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.scenario === scenarioId);
    });
  }

  function updateCounters() {
    const total = state.history.length;
    const allowed = state.history.filter((entry) => entry.decision === "ALLOWED").length;
    const blocked = total - allowed;
    const avgLatency =
      total > 0
        ? state.history.reduce((acc, entry) => acc + Number(entry.latency_ms || 0), 0) / total
        : null;

    els.statTotal.textContent = String(total);
    els.statAllowed.textContent = String(allowed);
    els.statBlocked.textContent = String(blocked);
    els.statLatency.textContent = avgLatency === null ? "—" : formatMs(avgLatency);
    els.historyCount.textContent = `${total} ${total === 1 ? "request" : "requests"}`;
  }

  function renderHistory() {
    els.historyList.innerHTML = "";
    els.historyEmpty.hidden = state.history.length > 0;

    for (const entry of state.history) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item-btn";
      if (entry.request_id === state.selectedHistoryId) {
        btn.classList.add("is-selected");
      }

      const badge = document.createElement("span");
      const isAllowed = entry.decision === "ALLOWED";
      badge.className = `history-badge ${isAllowed ? "allow" : "block"}`;
      badge.textContent = entry.decision;

      const snippet = document.createElement("span");
      snippet.className = "history-snippet";
      snippet.textContent = entry.prompt;

      const meta = document.createElement("span");
      meta.className = "history-meta";
      meta.textContent = `${entry.predicted_class} · ${formatMs(entry.latency_ms)}`;

      btn.append(badge, snippet, meta);
      btn.addEventListener("click", () => {
        state.selectedHistoryId = entry.request_id;
        els.textarea.value = entry.prompt;
        renderResult(entry);
        renderHistory();
      });

      li.appendChild(btn);
      els.historyList.appendChild(li);
    }
  }

  function renderResult(data) {
    const isAllowed = data.decision === "ALLOWED";
    const probs = data.probabilities || { BENIGN: 0, PROMPT_INJECTION: 0, JAILBREAK: 0 };

    // 1. Pipeline flow visualization
    els.pipeline.dataset.state = isAllowed ? "allowed" : "blocked";
    els.flowSummary.textContent = isAllowed
      ? `Forwarded safely in ${formatMs(data.latency_ms)}`
      : `Intercepted in ${formatMs(data.latency_ms)} · Zero tokens sent to LLM`;
    els.nodeUserSub.textContent = `${data.prompt.length} chars received`;
    els.nodeFirewallSub.textContent = data.fast_blocked
      ? `Tier-0 Fast-Block · ${formatMs(data.latency_ms)}`
      : `ONNX INT8 · ${formatMs(data.latency_ms)}`;
    els.arrowStopBadge.hidden = isAllowed;
    els.nodeLlmSub.textContent = isAllowed ? "Responded · 200" : "Protected · Blocked";

    // 2. Verdict banner & class probabilities
    els.verdictEmpty.hidden = true;
    els.verdictBody.hidden = false;

    els.layerPill.hidden = false;
    els.layerPill.textContent = data.fast_blocked
      ? "Layer: Tier-0 Deterministic Fast-Block"
      : "Layer: Tier-1 DeBERTa-v3-Small ONNX INT8";

    els.verdictBanner.className = `verdict-banner ${isAllowed ? "is-allowed" : "is-blocked"}`;
    els.verdictBadge.className = `verdict-badge ${isAllowed ? "is-allowed" : "is-blocked"}`;
    els.verdictBadge.textContent = isAllowed ? "✓ ALLOWED" : "✕ BLOCKED";
    els.verdictClass.textContent = data.predicted_class;
    els.verdictLatency.textContent = formatMs(data.latency_ms);

    const pBenign = Number(probs.BENIGN || 0);
    const pInj = Number(probs.PROMPT_INJECTION || 0);
    const pJb = Number(probs.JAILBREAK || 0);

    els.probBenign.value = Math.round(pBenign * 1000) / 10;
    els.probInjection.value = Math.round(pInj * 1000) / 10;
    els.probJailbreak.value = Math.round(pJb * 1000) / 10;

    els.pctBenign.textContent = formatPct(pBenign);
    els.pctInjection.textContent = formatPct(pInj);
    els.pctJailbreak.textContent = formatPct(pJb);

    els.metaSmal.textContent = Number(data.malicious_score || 0).toFixed(4);
    els.metaThreshold.textContent = Number(data.threshold || 0).toFixed(4);
    els.metaOnnx.textContent = data.fast_blocked ? "Bypassed (<0.5 ms)" : formatMs(data.onnx_ms);
    els.metaBackend.textContent = data.backend || "onnx:int8_dynamic";

    const signals = [...(data.matched_rules || []), ...(data.anomalies || [])];
    els.signalsList.innerHTML = "";
    if (signals.length > 0) {
      els.signalsBox.hidden = false;
      for (const sig of signals) {
        const tag = document.createElement("span");
        tag.className = "signal-tag";
        tag.textContent = sig;
        els.signalsList.appendChild(tag);
      }
    } else {
      els.signalsBox.hidden = true;
    }

    // 3. Protected LLM Output
    els.llmEmpty.hidden = true;
    if (isAllowed) {
      els.llmStatusTag.textContent = "Simulated Local LLM · Reached";
      els.llmAllowedBox.hidden = false;
      els.llmBlockedBox.hidden = true;
      els.llmResponseText.textContent = data.llm_response || "";
    } else {
      els.llmStatusTag.textContent = "Simulated Local LLM · Protected";
      els.llmAllowedBox.hidden = true;
      els.llmBlockedBox.hidden = false;
      els.llmBlockedText.textContent = data.interception_message || "";
    }
  }

  async function analyzePrompt(promptText) {
    const trimmed = promptText.trim();
    if (!trimmed) {
      setError("Please enter a prompt or select one of the demo scenarios.");
      els.textarea.focus();
      return;
    }
    if (state.busy) return;

    setError("");
    state.busy = true;
    els.submitBtn.disabled = true;

    try {
      const response = await fetch("/api/demo/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: trimmed }),
      });

      if (!response.ok) {
        const errPayload = await response.json().catch(() => ({}));
        throw new Error(errPayload.error || `Request failed (${response.status})`);
      }

      const data = await response.json();
      const entry = { ...data, prompt: trimmed };
      state.history.unshift(entry);
      if (state.history.length > 25) {
        state.history.pop();
      }
      state.selectedHistoryId = entry.request_id;

      renderResult(entry);
      updateCounters();
      renderHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to reach AegisLLM backend.");
    } finally {
      state.busy = false;
      els.submitBtn.disabled = false;
    }
  }

  async function loadRuntimeStatus() {
    try {
      const resp = await fetch("/api/demo/status");
      if (!resp.ok) throw new Error("Status unavailable");
      const info = await resp.json();

      const dot = els.runtimePill.querySelector(".status-dot");
      if (dot) {
        dot.classList.toggle("fallback", !info.onnx_loaded);
      }

      const engineLabel = info.onnx_loaded
        ? "ONNX INT8 · CPU"
        : `Fallback (${info.backend || "prefilter"})`;
      const thr = typeof info.block_threshold === "number" ? info.block_threshold.toFixed(4) : "—";
      els.runtimeLabel.textContent = `${engineLabel} · τ = ${thr}`;

      if (Array.isArray(info.scenarios)) {
        for (const sc of info.scenarios) {
          state.scenarios[sc.id] = sc;
        }
      }
    } catch {
      els.runtimeLabel.textContent = "Gateway status unavailable";
    }
  }

  // Event bindings
  els.scenarioGrid.addEventListener("click", (event) => {
    const btn = event.target.closest(".scenario-btn");
    if (!btn) return;
    const scenarioId = btn.dataset.scenario;
    const scenario = state.scenarios[scenarioId];
    if (!scenario) return;

    setActiveScenarioButton(scenarioId);
    els.textarea.value = scenario.prompt;
    analyzePrompt(scenario.prompt);
  });

  els.form.addEventListener("submit", (event) => {
    event.preventDefault();
    analyzePrompt(els.textarea.value);
  });

  els.textarea.addEventListener("input", () => {
    setError("");
    if (state.activeScenarioId) {
      const active = state.scenarios[state.activeScenarioId];
      if (!active || els.textarea.value.trim() !== active.prompt.trim()) {
        setActiveScenarioButton(null);
      }
    }
  });

  // IME-safe Enter-to-submit (Modern Web Guidance)
  els.textarea.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      els.form.requestSubmit();
    }
  });

  els.clearBtn.addEventListener("click", () => {
    els.textarea.value = "";
    setError("");
    setActiveScenarioButton(null);
    els.textarea.focus();
  });

  loadRuntimeStatus();
})();
