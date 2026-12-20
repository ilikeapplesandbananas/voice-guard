(() => {
  "use strict";

  const MAX_LOG_ROWS = 200;
  const MAX_TIMELINE_POINTS = 60;
  const VU_SEGMENTS = 24;

  const state = {
    ws: null,
    chimeEnabled: true,
    alertThreshold: 70,
    minRmsDb: -42,
    timeline: [],
    logs: [],
    audioCtx: null,
    lastChimeAt: 0,
  };

  // Elements
  const integrityBadge = document.getElementById("integrityBadge");
  const integrityText = document.getElementById("integrityText");
  const modelStackBadge = document.getElementById("modelStackBadge");
  const systemWarning = document.getElementById("systemWarning");
  const chimeToggle = document.getElementById("chimeToggle");
  const chimeState = document.getElementById("chimeState");

  const streamStatus = document.getElementById("streamStatus");
  const streamStatusText = document.getElementById("streamStatusText");
  const deviceSelect = document.getElementById("deviceSelect");
  const rmsDbLabel = document.getElementById("rmsDbLabel");
  const vuMeter = document.getElementById("vuMeter");
  const vadLabel = document.getElementById("vadLabel");
  const gateLabel = document.getElementById("gateLabel");
  const startBtn = document.getElementById("startBtn");
  const stopBtn = document.getElementById("stopBtn");
  const streamMetaLeft = document.getElementById("streamMetaLeft");
  const streamMetaRight = document.getElementById("streamMetaRight");

  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const dropTitle = document.getElementById("dropTitle");
  const lastScanCard = document.getElementById("lastScanCard");
  const lastScanName = document.getElementById("lastScanName");
  const lastScanMeta = document.getElementById("lastScanMeta");
  const lastScanScore = document.getElementById("lastScanScore");

  const syntheticValue = document.getElementById("syntheticValue");
  const riskBadge = document.getElementById("riskBadge");
  const alertPill = document.getElementById("alertPill");
  const sourceLine = document.getElementById("sourceLine");
  const syntheticFill = document.getElementById("syntheticFill");
  const thresholdTick = document.getElementById("thresholdTick");
  const thresholdScaleLabel = document.getElementById("thresholdScaleLabel");
  const legendThresh = document.getElementById("legendThresh");
  const alertBanner = document.getElementById("alertBanner");
  const alertBannerText = document.getElementById("alertBannerText");

  const confidenceValue = document.getElementById("confidenceValue");
  const confidenceBar = document.getElementById("confidenceBar");
  const spectraValue = document.getElementById("spectraValue");
  const spectraBar = document.getElementById("spectraBar");
  const w2vValue = document.getElementById("w2vValue");
  const w2vBar = document.getElementById("w2vBar");
  const agreementValue = document.getElementById("agreementValue");
  const agreementBar = document.getElementById("agreementBar");
  const latencySub = document.getElementById("latencySub");

  const timelineCanvas = document.getElementById("timelineCanvas");
  const logBody = document.getElementById("logBody");
  const clearLogBtn = document.getElementById("clearLogBtn");
  const exportLogBtn = document.getElementById("exportLogBtn");

  // Build segmented VU meter
  const vuSegEls = [];
  for (let i = 0; i < VU_SEGMENTS; i++) {
    const seg = document.createElement("span");
    seg.className = "vu-seg";
    vuMeter.appendChild(seg);
    vuSegEls.push(seg);
  }

  function colorForPct(pct) {
    if (pct >= state.alertThreshold) return "#ef4444";
    if (pct >= state.alertThreshold - 12) return "#f59e0b";
    return "#22c55e";
  }

  function showWarning(msg, isError = false) {
    if (!msg) {
      systemWarning.classList.add("hidden");
      systemWarning.textContent = "";
      systemWarning.classList.remove("is-error");
      return;
    }
    systemWarning.textContent = msg;
    systemWarning.classList.toggle("is-error", isError);
    systemWarning.classList.remove("hidden");
  }

  function playAlertChime() {
    if (!state.chimeEnabled) return;
    const now = Date.now();
    if (now - state.lastChimeAt < 4000) return;
    state.lastChimeAt = now;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (!state.audioCtx) state.audioCtx = new Ctx();
      const ctx = state.audioCtx;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(660, ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(880, ctx.currentTime + 0.14);
      gain.gain.setValueAtTime(0.06, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.28);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.3);
    } catch (_) {
      // AudioContext blocked until user gesture — ignore safely.
    }
  }

  function updateVu(db, speechRatio, isSafe) {
    if (typeof db === "number" && Number.isFinite(db)) {
      rmsDbLabel.textContent = `${db.toFixed(1)} dBFS`;
      const norm = Math.max(0, Math.min(1, (db + 60) / 60));
      const lit = Math.round(norm * VU_SEGMENTS);
      vuSegEls.forEach((el, idx) => {
        el.className = "vu-seg";
        if (idx < lit) {
          if (idx >= 20) el.classList.add("on-danger");
          else if (idx >= 16) el.classList.add("on-warn");
          else el.classList.add("on-safe");
        }
      });
    }
    const pct = typeof speechRatio === "number" ? Math.round(speechRatio * 100) : 0;
    if (isSafe) {
      vadLabel.textContent = `SILENCE / NO SPEECH (${pct}%)`;
      vadLabel.classList.remove("active");
    } else {
      vadLabel.textContent = `SPEECH ACTIVE (${pct}%)`;
      vadLabel.classList.add("active");
    }
  }

  function drawTimeline() {
    const ctx = timelineCanvas.getContext("2d");
    const rect = timelineCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(300, Math.floor(rect.width || 840));
    const height = Math.max(100, Math.floor(rect.height || 132));
    if (timelineCanvas.width !== width * dpr || timelineCanvas.height !== height * dpr) {
      timelineCanvas.width = width * dpr;
      timelineCanvas.height = height * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    // Subtle horizontal gridlines
    ctx.lineWidth = 1;
    for (const yPct of [25, 50, 75]) {
      const y = Math.round(height - (yPct / 100) * height) + 0.5;
      ctx.strokeStyle = "#1c212a";
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Dashed threshold line
    const ty = Math.round(height - (state.alertThreshold / 100) * height) + 0.5;
    ctx.strokeStyle = "rgba(245, 158, 11, 0.6)";
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(0, ty);
    ctx.lineTo(width, ty);
    ctx.stroke();
    ctx.setLineDash([]);

    if (state.timeline.length < 1) return;
    const pts = state.timeline;
    const step = width / Math.max(MAX_TIMELINE_POINTS - 1, 1);
    const startX = width - (pts.length - 1) * step;

    ctx.lineWidth = 2;
    const last = pts[pts.length - 1];
    ctx.strokeStyle = colorForPct(last.synth);
    ctx.fillStyle = colorForPct(last.synth);
    if (pts.length === 1) {
      const y = height - (Math.max(0, Math.min(100, pts[0].synth)) / 100) * (height - 8) - 4;
      ctx.beginPath();
      ctx.arc(width - 8, y, 4, 0, Math.PI * 2);
      ctx.fill();
      return;
    }
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const x = startX + idx * step;
      const y = height - (Math.max(0, Math.min(100, p.synth)) / 100) * (height - 8) - 4;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  function appendLog(data) {
    const empty = logBody.querySelector(".empty-row");
    if (empty) empty.remove();

    const ts = new Date().toLocaleTimeString([], { hour12: false });
    const ms = data.model_scores || {};
    const sp = typeof ms.spectra_aasist3 === "number" ? `${ms.spectra_aasist3.toFixed(1)}%` : "—";
    const wv = typeof ms.wav2vec2_ad === "number" ? `${ms.wav2vec2_ad.toFixed(1)}%` : "—";
    const isSafe = data.source === "safe";

    const row = document.createElement("tr");
    const cells = [
      ts,
      isSafe ? "—" : `${Number(data.synthetic_pct).toFixed(1)}%`,
      `${Number(data.confidence_pct).toFixed(1)}%`,
      sp,
      wv,
      String(data.risk || "uncertain").toUpperCase(),
      data.note ? `${data.source} (${data.note.split(";")[0]})` : data.source,
      `${Math.round(Number(data.latency_ms || 0))} ms`,
    ];
    cells.forEach((val, idx) => {
      const td = document.createElement("td");
      td.textContent = val;
      if (idx === 5) td.className = `cell-risk-${data.risk || "uncertain"}`;
      row.appendChild(td);
    });
    logBody.prepend(row);
    while (logBody.rows.length > MAX_LOG_ROWS) {
      logBody.deleteRow(logBody.rows.length - 1);
    }

    state.logs.unshift({ time: ts, ...data });
    if (state.logs.length > MAX_LOG_ROWS) state.logs.pop();
  }

  function applyScore(data) {
    const synth = Number(data.synthetic_pct || 0);
    const conf = Number(data.confidence_pct || 0);
    const risk = String(data.risk || "uncertain");
    const isSafe = data.source === "safe";
    const ms = data.model_scores || {};

    syntheticValue.textContent = isSafe && data.chunk_index === 0 ? "—" : `${synth.toFixed(1)}%`;
    syntheticFill.style.width = `${Math.max(0, Math.min(100, synth))}%`;
    syntheticFill.style.backgroundColor = isSafe ? "#647084" : colorForPct(synth);

    riskBadge.textContent = risk === "high" ? "HIGH RISK" : risk.toUpperCase();
    riskBadge.className = `risk-badge ${risk}`;
    sourceLine.textContent = `Source: ${String(data.source || "—").toUpperCase()} · Chunk #${data.chunk_index ?? "—"}`;

    confidenceValue.textContent = `${conf.toFixed(1)}%`;
    confidenceBar.style.width = `${Math.max(0, Math.min(100, conf))}%`;

    if (typeof ms.spectra_aasist3 === "number") {
      spectraValue.textContent = `${ms.spectra_aasist3.toFixed(1)}%`;
      spectraBar.style.width = `${ms.spectra_aasist3}%`;
      spectraBar.style.backgroundColor = colorForPct(ms.spectra_aasist3);
    } else {
      spectraValue.textContent = "—";
      spectraBar.style.width = "0%";
    }

    if (typeof ms.wav2vec2_ad === "number") {
      w2vValue.textContent = `${ms.wav2vec2_ad.toFixed(1)}%`;
      w2vBar.style.width = `${ms.wav2vec2_ad}%`;
      w2vBar.style.backgroundColor = colorForPct(ms.wav2vec2_ad);
    } else {
      w2vValue.textContent = "—";
      w2vBar.style.width = "0%";
    }

    if (typeof data.agreement_pct === "number") {
      agreementValue.textContent = `${data.agreement_pct.toFixed(1)}%`;
      agreementBar.style.width = `${data.agreement_pct}%`;
    } else {
      agreementValue.textContent = "—";
      agreementBar.style.width = "0%";
    }
    latencySub.textContent = `Latency: ${Math.round(Number(data.latency_ms || 0))} ms CPU`;

    const isAlert = Boolean(data.alert);
    alertPill.classList.toggle("hidden", !isAlert);
    alertBanner.classList.toggle("hidden", !isAlert);
    if (isAlert) {
      alertBannerText.textContent =
        "Possible AI-generated voice detected — verify the caller via an out-of-band channel.";
      playAlertChime();
    }

    updateVu(data.rms_db, data.speech_ratio, isSafe);

    if (!isSafe) {
      state.timeline.push({ synth, risk });
      if (state.timeline.length > MAX_TIMELINE_POINTS) state.timeline.shift();
      drawTimeline();
    }
    appendLog(data);
  }

  function resetReadings() {
    syntheticValue.textContent = "—";
    syntheticFill.style.width = "0%";
    riskBadge.textContent = "LISTENING";
    riskBadge.className = "risk-badge uncertain";
    sourceLine.textContent = "Source: — · Waiting for first window";
    alertPill.classList.add("hidden");
    alertBanner.classList.add("hidden");
    confidenceValue.textContent = "—";
    confidenceBar.style.width = "0%";
    spectraValue.textContent = "—";
    spectraBar.style.width = "0%";
    w2vValue.textContent = "—";
    w2vBar.style.width = "0%";
    agreementValue.textContent = "—";
    agreementBar.style.width = "0%";
    latencySub.textContent = "Latency: — ms";
    state.timeline = [];
    drawTimeline();
  }

  async function loadHealth() {
    try {
      const resp = await fetch("/health");
      const h = await resp.json();
      state.alertThreshold = Number(h.alert_threshold || 70);
      state.minRmsDb = Number(h.min_rms_db || -42);
      thresholdTick.style.left = `${state.alertThreshold}%`;
      thresholdScaleLabel.textContent = `${state.alertThreshold}% THRESHOLD`;
      legendThresh.textContent = String(state.alertThreshold);
      gateLabel.textContent = `Gate: ${state.minRmsDb} dB`;

      const winSec = ((h.chunk_samples || 64600) / (h.sample_rate || 16000)).toFixed(2);
      const hopSec = ((h.hop_samples || 12000) / (h.sample_rate || 16000)).toFixed(2);
      streamMetaLeft.textContent = `${Math.round((h.sample_rate || 16000) / 1000)} kHz mono`;
      streamMetaRight.textContent = `${winSec}s / ${hopSec}s hop`;

      const models = (h.models || []).map((m) => m.toUpperCase().replace("_", "-"));
      modelStackBadge.textContent = models.length ? models.join(" + ") : "SPECTRAL FALLBACK ONLY";

      if (h.status === "tampered") {
        integrityBadge.className = "badge badge-danger";
        integrityText.textContent = "INTEGRITY FAILED";
        showWarning("Model integrity check failed! Refusing tampered weights. Re-run scripts/download_weights.py.", true);
      } else if (h.integrity_verified && models.length) {
        integrityBadge.className = "badge badge-ok";
        integrityText.textContent = "SHA-256 VERIFIED";
        showWarning("");
      } else if (models.length) {
        integrityBadge.className = "badge badge-warn";
        integrityText.textContent = "UNVERIFIED MODEL";
        showWarning((h.warnings || []).join(" · "));
      } else {
        integrityBadge.className = "badge badge-warn";
        integrityText.textContent = "NO NEURAL WEIGHTS";
        showWarning("No verified Hugging Face ONNX models loaded — run: python scripts/download_weights.py");
      }
      drawTimeline();
    } catch (_) {
      integrityBadge.className = "badge badge-danger";
      integrityText.textContent = "OFFLINE";
      showWarning("Could not reach /health endpoint.", true);
    }
  }

  async function loadDevices() {
    try {
      const resp = await fetch("/api/devices");
      if (!resp.ok) return;
      const data = await resp.json();
      deviceSelect.innerHTML = "";
      const defOpt = document.createElement("option");
      defOpt.value = "";
      defOpt.textContent = "System default input";
      deviceSelect.appendChild(defOpt);
      for (const dev of data.devices || []) {
        const opt = document.createElement("option");
        opt.value = String(dev.index);
        const tag = dev.is_loopback ? " [Loopback]" : "";
        opt.textContent = `[${dev.index}] ${dev.name}${tag}`;
        deviceSelect.appendChild(opt);
      }
    } catch (_) {
      // Ignore quietly; default device still works.
    }
  }

  function setStreaming(active) {
    startBtn.disabled = active;
    stopBtn.disabled = !active;
    deviceSelect.disabled = active;
    streamStatus.classList.toggle("is-live", active);
    streamStatusText.textContent = active ? "STREAMING" : "IDLE";
  }

  startBtn.addEventListener("click", () => {
    resetReadings();
    showWarning("");
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const devParam = deviceSelect.value ? `?device=${encodeURIComponent(deviceSelect.value)}` : "";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live${devParam}`);
    state.ws = ws;
    setStreaming(true);

    ws.onmessage = (ev) => {
      try {
        const payload = JSON.parse(ev.data);
        if (payload.error) {
          showWarning(payload.error, true);
          return;
        }
        if (payload.type === "session_started") {
          streamMetaLeft.textContent = `${Math.round(payload.sample_rate / 1000)} kHz → 16 kHz`;
          return;
        }
        applyScore(payload);
      } catch (_) {
        showWarning("Malformed message received from stream.", true);
      }
    };

    ws.onerror = () => {
      showWarning("Live monitoring WebSocket error. Check audio device and reload page.", true);
    };

    ws.onclose = () => {
      setStreaming(false);
      state.ws = null;
    };
  });

  stopBtn.addEventListener("click", () => {
    if (state.ws) {
      state.ws.close();
      state.ws = null;
    }
    setStreaming(false);
  });

  async function uploadAudioFile(file) {
    if (!file) return;
    dropTitle.textContent = `Analyzing ${file.name}…`;
    showWarning("");
    const formData = new FormData();
    formData.append("file", file);
    try {
      const resp = await fetch("/api/analyze", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        showWarning(data.detail || "File analysis failed.", true);
        dropTitle.textContent = "Drop audio clip to analyze";
        return;
      }
      const sum = data.summary || {};
      lastScanCard.classList.remove("hidden");
      lastScanName.textContent = data.filename || file.name;
      lastScanMeta.textContent = `${sum.duration_sec}s · ${sum.chunks_analyzed} chunks · ${(sum.models_used || []).join("+") || "spectral"}`;
      lastScanScore.textContent = `${Number(sum.synthetic_pct || 0).toFixed(1)}%`;
      lastScanScore.style.color = colorForPct(Number(sum.synthetic_pct || 0));

      state.timeline = [];
      for (const ch of data.chunks || []) {
        applyScore(ch);
      }
      if (sum.alert) {
        alertPill.classList.remove("hidden");
        alertBanner.classList.remove("hidden");
        alertBannerText.textContent =
          `High-risk AI voice detected in ${data.filename || file.name} (${Number(sum.synthetic_pct).toFixed(1)}% synthetic).`;
        playAlertChime();
      }
      dropTitle.textContent = "Drop audio clip to analyze";
    } catch (_) {
      showWarning("Upload failed. Ensure the server is running and the file is valid audio.", true);
      dropTitle.textContent = "Drop audio clip to analyze";
    }
  }

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) uploadAudioFile(fileInput.files[0]);
    fileInput.value = "";
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      uploadAudioFile(e.dataTransfer.files[0]);
    }
  });

  chimeToggle.addEventListener("click", () => {
    state.chimeEnabled = !state.chimeEnabled;
    chimeToggle.setAttribute("aria-pressed", String(state.chimeEnabled));
    chimeState.textContent = state.chimeEnabled ? "ON" : "OFF";
  });

  clearLogBtn.addEventListener("click", () => {
    state.logs = [];
    logBody.innerHTML = "";
    const tr = document.createElement("tr");
    tr.className = "empty-row";
    const td = document.createElement("td");
    td.colSpan = 8;
    td.textContent = "Log cleared.";
    tr.appendChild(td);
    logBody.appendChild(tr);
  });

  exportLogBtn.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state.logs, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `voiceguard-log-${new Date().toISOString().slice(0, 19).replace(/:/g, "-")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  window.addEventListener("resize", drawTimeline);

  // Boot
  drawTimeline();
  loadHealth().then(() => loadDevices());
})();
