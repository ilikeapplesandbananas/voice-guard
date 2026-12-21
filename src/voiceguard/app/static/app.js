(() => {
  "use strict";

  const METER_SEGMENTS = 22;
  const MAX_HISTORY = 150;
  const MAX_POINTS = 18;

  const state = {
    ws: null,
    soundOn: true,
    alertThreshold: 70,
    curve: [],
    history: [],
    currentRisk: "uncertain",
    audioCtx: null,
    lastChimeAt: 0,
  };

  const chimeToggle = document.getElementById("chimeToggle");
  const systemWarning = document.getElementById("systemWarning");
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const chooseBtn = document.getElementById("chooseBtn");
  const micStatus = document.getElementById("micStatus");
  const deviceSelect = document.getElementById("deviceSelect");
  const vuMeter = document.getElementById("vuMeter");
  const startMicBtn = document.getElementById("startMicBtn");
  const stopMicBtn = document.getElementById("stopMicBtn");
  const micError = document.getElementById("micError");

  const sourcePill = document.getElementById("sourcePill");
  const sampleTitle = document.getElementById("sampleTitle");
  const sampleFile = document.getElementById("sampleFile");
  const bigScore = document.getElementById("bigScore");
  const interpSub = document.getElementById("interpSub");
  const gaugeFill = document.getElementById("gaugeFill");
  const verdictNote = document.getElementById("verdictNote");
  const legendThreshText = document.getElementById("legendThreshText");

  const m1Value = document.getElementById("m1Value");
  const m2Value = document.getElementById("m2Value");
  const m3Value = document.getElementById("m3Value");
  const m4Value = document.getElementById("m4Value");

  const chartTitle = document.getElementById("chartTitle");
  const readingsCanvas = document.getElementById("readingsCanvas");
  const historyBody = document.getElementById("historyBody");
  const clearLogBtn = document.getElementById("clearLogBtn");
  const exportLogBtn = document.getElementById("exportLogBtn");

  const meterSegs = [];
  for (let i = 0; i < METER_SEGMENTS; i++) {
    const seg = document.createElement("span");
    seg.className = "meter-seg";
    vuMeter.appendChild(seg);
    meterSegs.push(seg);
  }

  function colorForRisk(risk) {
    if (risk === "high") return "#922C25";
    if (risk === "medium") return "#78551F";
    if (risk === "low") return "#234B47";
    return "#515957";
  }

  function riskClass(risk) {
    if (risk === "high") return "tone-high";
    if (risk === "medium") return "tone-med";
    if (risk === "low") return "tone-low";
    return "tone-muted";
  }

  function interpText(risk, pct) {
    if (risk === "high") return `High risk · Above the ${state.alertThreshold}% alert threshold`;
    if (risk === "medium") return `Moderate risk · Below the ${state.alertThreshold}% alert threshold`;
    if (risk === "uncertain") return "Uncertain · Low speech activity or confidence";
    return `Low risk · ${pct.toFixed(1)}% synthetic likelihood`;
  }

  function playAlertTone() {
    if (!state.soundOn) return;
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
      osc.frequency.setValueAtTime(580, ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(740, ctx.currentTime + 0.14);
      gain.gain.setValueAtTime(0.04, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.28);
    } catch (_) {
      // Blocked until user gesture
    }
  }

  function updateMeter(db) {
    if (typeof db !== "number" || !Number.isFinite(db)) {
      meterSegs.forEach((s) => { s.className = "meter-seg"; });
      return;
    }
    const norm = Math.max(0, Math.min(1, (db + 58) / 56));
    const lit = Math.round(norm * METER_SEGMENTS);
    meterSegs.forEach((el, idx) => {
      el.className = "meter-seg";
      if (idx < lit) {
        if (idx >= 18) el.classList.add("on-high");
        else if (idx >= 14) el.classList.add("on-med");
        else el.classList.add("on-low");
      }
    });
  }

  function drawChart(points, risk) {
    const ctx = readingsCanvas.getContext("2d");
    const rect = readingsCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(300, Math.floor(rect.width || 880));
    const height = 195;
    if (readingsCanvas.width !== width * dpr || readingsCanvas.height !== height * dpr) {
      readingsCanvas.width = width * dpr;
      readingsCanvas.height = height * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const padLeft = 49;
    const padRight = 14;
    const padTop = 8;
    const padBottom = 17;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;
    const yFor = (val) => padTop + (1 - Math.max(0, Math.min(100, val)) / 100) * plotH;

    ctx.strokeStyle = "#D7D8CF";
    ctx.lineWidth = 1;
    ctx.setLineDash([]);
    for (const v of [100, 0]) {
      const y = Math.round(yFor(v)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(width - padRight, y);
      ctx.stroke();
    }

    const yt = Math.round(yFor(state.alertThreshold)) + 0.5;
    ctx.strokeStyle = "#78551F";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(padLeft, yt);
    ctx.lineTo(width - padRight, yt);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = '400 11px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillStyle = "#515957";
    ctx.fillText("100%", 0, yFor(100));
    ctx.fillText("0%", 0, yFor(0));
    ctx.fillStyle = "#78551F";
    ctx.fillText(`${state.alertThreshold}%`, 0, yFor(state.alertThreshold));

    if (!points.length) return;

    const n = points.length;
    const xFor = (i) => (n === 1 ? padLeft + plotW / 2 : padLeft + (i / (n - 1)) * plotW);

    ctx.fillStyle = "#515957";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    for (let i = 0; i < n; i++) {
      ctx.fillText(String(i + 1), xFor(i), height);
    }

    const strokeCol = colorForRisk(risk);
    ctx.strokeStyle = strokeCol;
    ctx.fillStyle = strokeCol;
    ctx.lineWidth = 2;
    if (n > 1) {
      ctx.beginPath();
      points.forEach((val, idx) => {
        const x = xFor(idx);
        const y = yFor(val);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    points.forEach((val, idx) => {
      ctx.beginPath();
      ctx.arc(xFor(idx), yFor(val), 3.2, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function addHistoryRow(entry) {
    const empty = historyBody.querySelector(".empty-row");
    if (empty) empty.remove();
    const ts = new Date().toLocaleTimeString([], { hour12: false });
    const tr = document.createElement("tr");
    const riskText = entry.risk.charAt(0).toUpperCase() + entry.risk.slice(1);
    const cols = [
      { text: ts, cls: "mono" },
      { text: entry.file, cls: "mono" },
      { text: entry.source, cls: "" },
      { text: `${entry.synthetic.toFixed(1)}%`, cls: "mono" },
      { text: `${entry.confidence.toFixed(1)}%`, cls: "mono" },
      { text: riskText, cls: `risk-${entry.risk}` },
    ];
    cols.forEach((c) => {
      const td = document.createElement("td");
      td.textContent = c.text;
      if (c.cls) td.className = c.cls;
      tr.appendChild(td);
    });
    historyBody.prepend(tr);
    while (historyBody.rows.length > MAX_HISTORY) {
      historyBody.deleteRow(historyBody.rows.length - 1);
    }
    state.history.unshift({ time: ts, ...entry });
    if (state.history.length > MAX_HISTORY) state.history.pop();
  }

  function applyScore(data, labelTitle, labelFile, sourceLabel) {
    const synth = Number(data.synthetic_pct || 0);
    const conf = Number(data.confidence_pct || 0);
    const risk = String(data.risk || "uncertain");
    const ms = data.model_scores || {};
    state.currentRisk = risk;

    sourcePill.textContent = sourceLabel;
    sampleTitle.textContent = labelTitle;
    sampleFile.textContent = labelFile;

    bigScore.textContent = `${synth.toFixed(1)}%`;
    bigScore.className = `big-score ${riskClass(risk)}`;
    interpSub.textContent = interpText(risk, synth);
    interpSub.className = `interp-sub ${riskClass(risk)}`;

    gaugeFill.style.width = `${Math.max(0, Math.min(100, synth))}%`;
    gaugeFill.style.backgroundColor = colorForRisk(risk);

    m1Value.textContent = `${conf.toFixed(1)}%`;
    m2Value.textContent = typeof ms.spectra_aasist3 === "number" ? `${ms.spectra_aasist3.toFixed(1)}%` : "0.0%";
    m3Value.textContent = typeof ms.wav2vec2_ad === "number" ? `${ms.wav2vec2_ad.toFixed(1)}%` : "0.0%";
    m4Value.textContent = typeof data.agreement_pct === "number" ? `${data.agreement_pct.toFixed(1)}%` : "N/A";

    if (data.source !== "safe") {
      state.curve.push(synth);
      if (state.curve.length > MAX_POINTS) state.curve.shift();
      drawChart(state.curve, risk);
    }
    updateMeter(data.rms_db);

    if (data.alert) {
      playAlertTone();
    }

    addHistoryRow({
      file: labelFile,
      source: sourceLabel,
      synthetic: synth,
      confidence: conf,
      risk,
    });
  }

  async function loadHealth() {
    try {
      const resp = await fetch("/health");
      const h = await resp.json();
      state.alertThreshold = Math.round(Number(h.alert_threshold || 70));
      legendThreshText.textContent = `${state.alertThreshold}% alert threshold`;
      const marker = document.querySelector(".gauge-marker");
      if (marker) marker.style.left = `${state.alertThreshold}%`;
      if (h.status === "tampered") {
        systemWarning.textContent = "Model verification failed. Re-run scripts/download_weights.py to restore verified weights.";
        systemWarning.classList.remove("hidden");
      } else if (!(h.models || []).length) {
        systemWarning.textContent = "Neural weights are not loaded. Run scripts/download_weights.py for full detection accuracy.";
        systemWarning.classList.remove("hidden");
      }
    } catch (_) {
      systemWarning.textContent = "Could not connect to the local VoiceGuard server.";
      systemWarning.classList.remove("hidden");
    }
  }

  async function loadDevices() {
    try {
      const resp = await fetch("/api/devices");
      if (!resp.ok) return;
      const data = await resp.json();
      deviceSelect.innerHTML = "";
      const def = document.createElement("option");
      def.value = "";
      def.textContent = "System default input";
      deviceSelect.appendChild(def);
      for (const dev of data.devices || []) {
        const opt = document.createElement("option");
        opt.value = String(dev.index);
        opt.textContent = dev.is_loopback ? `[${dev.index}] ${dev.name} (Loopback)` : `[${dev.index}] ${dev.name}`;
        deviceSelect.appendChild(opt);
      }
    } catch (_) {
      // Default input remains available
    }
  }

  function setLive(active) {
    startMicBtn.disabled = active;
    stopMicBtn.disabled = !active;
    deviceSelect.disabled = active;
    micStatus.textContent = active ? "Live" : "Off";
    micStatus.classList.toggle("is-live", active);
  }

  startMicBtn.addEventListener("click", () => {
    micError.classList.add("hidden");
    state.curve = [];
    chartTitle.textContent = "Live readings";
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const devParam = deviceSelect.value ? `?device=${encodeURIComponent(deviceSelect.value)}` : "";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live${devParam}`);
    state.ws = ws;
    setLive(true);

    ws.onmessage = (ev) => {
      try {
        const payload = JSON.parse(ev.data);
        if (payload.error) {
          micError.textContent = payload.error;
          micError.classList.remove("hidden");
          return;
        }
        if (payload.type === "session_started") {
          verdictNote.textContent = `Listening at ${payload.sample_rate} Hz.`;
          return;
        }
        applyScore(payload, "Live microphone", `Chunk #${payload.chunk_index ?? 0}`, "Live monitor");
      } catch (_) {
        micError.textContent = "Received an invalid message from the audio stream.";
        micError.classList.remove("hidden");
      }
    };
    ws.onerror = () => {
      micError.textContent = "Live monitor connection failed.";
      micError.classList.remove("hidden");
    };
    ws.onclose = () => {
      setLive(false);
      state.ws = null;
      updateMeter(-Infinity);
    };
  });

  stopMicBtn.addEventListener("click", () => {
    if (state.ws) {
      state.ws.close();
      state.ws = null;
    }
    setLive(false);
    updateMeter(-Infinity);
  });

  async function uploadFile(file) {
    if (!file) return;
    chooseBtn.textContent = "Analyzing...";
    const formData = new FormData();
    formData.append("file", file);
    try {
      const resp = await fetch("/api/analyze", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        verdictNote.textContent = data.detail || "File analysis failed.";
        return;
      }
      state.curve = [];
      chartTitle.textContent = "File readings";
      const sum = data.summary || {};
      const chunks = data.chunks || [];
      for (const ch of chunks) {
        applyScore(ch, "Audio recording", data.filename || file.name, "File analysis");
      }
      verdictNote.textContent = `Analyzed ${sum.duration_sec}s across ${sum.chunks_analyzed} window${sum.chunks_analyzed === 1 ? "" : "s"}.`;
      if (sum.alert) playAlertTone();
    } catch (_) {
      verdictNote.textContent = "Upload failed. Check that the file is valid audio.";
    } finally {
      chooseBtn.textContent = "Choose audio file";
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
    if (fileInput.files && fileInput.files[0]) uploadFile(fileInput.files[0]);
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
      uploadFile(e.dataTransfer.files[0]);
    }
  });

  chimeToggle.addEventListener("click", () => {
    state.soundOn = !state.soundOn;
    chimeToggle.setAttribute("aria-pressed", String(state.soundOn));
    chimeToggle.textContent = state.soundOn ? "On" : "Off";
  });

  clearLogBtn.addEventListener("click", () => {
    state.history = [];
    historyBody.innerHTML = "";
    const tr = document.createElement("tr");
    tr.className = "empty-row";
    const td = document.createElement("td");
    td.colSpan = 6;
    td.textContent = "No entries yet.";
    tr.appendChild(td);
    historyBody.appendChild(tr);
  });

  exportLogBtn.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state.history, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `voiceguard-history-${new Date().toISOString().slice(0, 19).replace(/:/g, "-")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  window.addEventListener("resize", () => drawChart(state.curve, state.currentRisk));

  drawChart([], "uncertain");
  loadHealth().then(() => loadDevices());
})();
