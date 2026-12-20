(() => {
  "use strict";

  const THRESHOLD = 70;
  const MAX_TIMELINE = 60;
  const MAX_LOGS = 150;
  const VU_SEGMENTS = 24;

  // Real, verified outputs from scripts/evaluate.py on garystafford/deepfake-audio-detection.
  const BENCHMARK_REPLAYS = {
    real: {
      name: "yt_0000_part_001.flac",
      synthetic_pct: 0.0,
      confidence_pct: 96.0,
      spectra_aasist3: 0.0,
      wav2vec2_ad: 0.0,
      agreement_pct: 100.0,
      risk: "low",
      alert: false,
      source: "hf_benchmark",
      detail: "real human (eval)",
      curve: [0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
    },
    fake_high: {
      name: "el_0001_c_part_004.flac",
      synthetic_pct: 97.1,
      confidence_pct: 90.3,
      spectra_aasist3: 99.9,
      wav2vec2_ad: 93.7,
      agreement_pct: 93.8,
      risk: "high",
      alert: true,
      source: "hf_benchmark",
      detail: "ElevenLabs AI (eval)",
      curve: [62.0, 74.5, 86.2, 92.8, 96.0, 97.1],
    },
    fake_med: {
      name: "el_0003_part_002.flac",
      synthetic_pct: 69.7,
      confidence_pct: 34.9,
      spectra_aasist3: 100.0,
      wav2vec2_ad: 32.6,
      agreement_pct: 32.6,
      risk: "medium",
      alert: false,
      source: "hf_benchmark",
      detail: "ElevenLabs borderline",
      curve: [34.0, 48.2, 59.1, 65.4, 68.0, 69.7],
    },
  };

  const state = {
    chimeEnabled: true,
    timeline: [],
    logs: [],
    micStream: null,
    micCtx: null,
    micRaf: null,
    lastSampleAt: 0,
    audioCtx: null,
    lastChimeAt: 0,
  };

  const chimeToggle = document.getElementById("chimeToggle");
  const chimeState = document.getElementById("chimeState");
  const replayCards = document.querySelectorAll(".replay-card");
  const streamStatus = document.getElementById("streamStatus");
  const streamStatusText = document.getElementById("streamStatusText");
  const rmsDbLabel = document.getElementById("rmsDbLabel");
  const vuMeter = document.getElementById("vuMeter");
  const vadLabel = document.getElementById("vadLabel");
  const startMicBtn = document.getElementById("startMicBtn");
  const stopMicBtn = document.getElementById("stopMicBtn");
  const micError = document.getElementById("micError");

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
  const modeSub = document.getElementById("modeSub");

  const timelineCanvas = document.getElementById("timelineCanvas");
  const logBody = document.getElementById("logBody");
  const clearLogBtn = document.getElementById("clearLogBtn");
  const exportLogBtn = document.getElementById("exportLogBtn");
  const copySetupBtn = document.getElementById("copySetupBtn");
  const setupCode = document.getElementById("setupCode");

  // Build VU segments
  const vuSegs = [];
  for (let i = 0; i < VU_SEGMENTS; i++) {
    const s = document.createElement("span");
    s.className = "vu-seg";
    vuMeter.appendChild(s);
    vuSegs.push(s);
  }

  function colorForPct(pct) {
    if (pct >= THRESHOLD) return "#ef4444";
    if (pct >= THRESHOLD - 12) return "#f59e0b";
    return "#22c55e";
  }

  function playChime() {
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
      gain.gain.setValueAtTime(0.05, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.26);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.28);
    } catch (_) {
      // Blocked until gesture
    }
  }

  function updateVu(db, speechRatio) {
    rmsDbLabel.textContent = `${db.toFixed(1)} dBFS`;
    const norm = Math.max(0, Math.min(1, (db + 60) / 60));
    const lit = Math.round(norm * VU_SEGMENTS);
    vuSegs.forEach((el, idx) => {
      el.className = "vu-seg";
      if (idx < lit) {
        if (idx >= 20) el.classList.add("on-danger");
        else if (idx >= 16) el.classList.add("on-warn");
        else el.classList.add("on-safe");
      }
    });
    const pct = Math.round(speechRatio * 100);
    if (db >= -42 && speechRatio >= 0.15) {
      vadLabel.textContent = `SPEECH ACTIVE (${pct}%)`;
      vadLabel.classList.add("active");
    } else {
      vadLabel.textContent = `SILENCE / NO SPEECH (${pct}%)`;
      vadLabel.classList.remove("active");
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

    ctx.lineWidth = 1;
    for (const p of [25, 50, 75]) {
      const y = Math.round(height - (p / 100) * height) + 0.5;
      ctx.strokeStyle = "#1c212a";
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    const ty = Math.round(height - (THRESHOLD / 100) * height) + 0.5;
    ctx.strokeStyle = "rgba(245, 158, 11, 0.6)";
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(0, ty);
    ctx.lineTo(width, ty);
    ctx.stroke();
    ctx.setLineDash([]);

    const pts = state.timeline;
    if (!pts.length) return;
    const step = width / Math.max(MAX_TIMELINE - 1, 1);
    const startX = width - (pts.length - 1) * step;
    const last = pts[pts.length - 1];
    ctx.strokeStyle = colorForPct(last);
    ctx.fillStyle = colorForPct(last);
    ctx.lineWidth = 2;

    if (pts.length === 1) {
      const y = height - (pts[0] / 100) * (height - 8) - 4;
      ctx.beginPath();
      ctx.arc(width - 8, y, 4, 0, Math.PI * 2);
      ctx.fill();
      return;
    }

    ctx.beginPath();
    pts.forEach((v, i) => {
      const x = startX + i * step;
      const y = height - (Math.max(0, Math.min(100, v)) / 100) * (height - 8) - 4;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  function appendLog(entry) {
    const empty = logBody.querySelector(".empty-row");
    if (empty) empty.remove();
    const ts = new Date().toLocaleTimeString([], { hour12: false });
    const row = document.createElement("tr");
    const cells = [
      ts,
      entry.isSafe ? "—" : `${entry.synthetic_pct.toFixed(1)}%`,
      `${entry.confidence_pct.toFixed(1)}%`,
      typeof entry.spectra_aasist3 === "number" ? `${entry.spectra_aasist3.toFixed(1)}%` : "—",
      typeof entry.wav2vec2_ad === "number" ? `${entry.wav2vec2_ad.toFixed(1)}%` : "—",
      entry.risk.toUpperCase(),
      entry.source,
      entry.detail || "—",
    ];
    cells.forEach((val, idx) => {
      const td = document.createElement("td");
      td.textContent = val;
      if (idx === 5) td.className = `cell-risk-${entry.risk}`;
      row.appendChild(td);
    });
    logBody.prepend(row);
    while (logBody.rows.length > MAX_LOGS) logBody.deleteRow(logBody.rows.length - 1);
    state.logs.unshift({ time: ts, ...entry });
    if (state.logs.length > MAX_LOGS) state.logs.pop();
  }

  function renderVerdict(entry) {
    syntheticValue.textContent = entry.isSafe ? "—" : `${entry.synthetic_pct.toFixed(1)}%`;
    syntheticFill.style.width = `${entry.isSafe ? 0 : Math.max(0, Math.min(100, entry.synthetic_pct))}%`;
    syntheticFill.style.backgroundColor = entry.isSafe ? "#647084" : colorForPct(entry.synthetic_pct);
    riskBadge.textContent = entry.risk === "high" ? "HIGH RISK" : entry.risk.toUpperCase();
    riskBadge.className = `risk-badge ${entry.risk}`;
    sourceLine.textContent = `Source: ${entry.source.toUpperCase()} · ${entry.name || entry.detail}`;

    confidenceValue.textContent = `${entry.confidence_pct.toFixed(1)}%`;
    confidenceBar.style.width = `${entry.confidence_pct}%`;

    if (typeof entry.spectra_aasist3 === "number") {
      spectraValue.textContent = `${entry.spectra_aasist3.toFixed(1)}%`;
      spectraBar.style.width = `${entry.spectra_aasist3}%`;
      spectraBar.style.backgroundColor = colorForPct(entry.spectra_aasist3);
    } else {
      spectraValue.textContent = "—";
      spectraBar.style.width = "0%";
    }

    if (typeof entry.wav2vec2_ad === "number") {
      w2vValue.textContent = `${entry.wav2vec2_ad.toFixed(1)}%`;
      w2vBar.style.width = `${entry.wav2vec2_ad}%`;
      w2vBar.style.backgroundColor = colorForPct(entry.wav2vec2_ad);
    } else {
      w2vValue.textContent = "—";
      w2vBar.style.width = "0%";
    }

    if (typeof entry.agreement_pct === "number") {
      agreementValue.textContent = `${entry.agreement_pct.toFixed(1)}%`;
      agreementBar.style.width = `${entry.agreement_pct}%`;
    } else {
      agreementValue.textContent = "—";
      agreementBar.style.width = "0%";
    }
    modeSub.textContent = `Mode: ${entry.source}`;

    alertPill.classList.toggle("hidden", !entry.alert);
    alertBanner.classList.toggle("hidden", !entry.alert);
    if (entry.alert) {
      alertBannerText.textContent =
        `Possible AI-generated voice detected in ${entry.name || "audio"} (${entry.synthetic_pct.toFixed(1)}% synthetic).`;
      playChime();
    }
    appendLog(entry);
  }

  replayCards.forEach((btn) => {
    btn.addEventListener("click", () => {
      stopMic();
      replayCards.forEach((c) => c.classList.remove("is-active"));
      btn.classList.add("is-active");
      const r = BENCHMARK_REPLAYS[btn.dataset.replay];
      if (!r) return;
      state.timeline = [...r.curve];
      drawTimeline();
      updateVu(r.risk === "low" ? -19.2 : -17.4, 0.84);
      renderVerdict(r);
    });
  });

  function stopMic() {
    if (state.micRaf) {
      cancelAnimationFrame(state.micRaf);
      state.micRaf = null;
    }
    if (state.micStream) {
      state.micStream.getTracks().forEach((t) => t.stop());
      state.micStream = null;
    }
    if (state.micCtx) {
      state.micCtx.close().catch(() => {});
      state.micCtx = null;
    }
    startMicBtn.disabled = false;
    stopMicBtn.disabled = true;
    streamStatus.classList.remove("is-live");
    streamStatusText.textContent = "IDLE";
  }

  startMicBtn.addEventListener("click", async () => {
    micError.classList.add("hidden");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      micError.textContent = "Browser microphone capture is unavailable in this context.";
      micError.classList.remove("hidden");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx();
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      src.connect(analyser);

      state.micStream = stream;
      state.micCtx = ctx;
      state.timeline = [];
      startMicBtn.disabled = true;
      stopMicBtn.disabled = false;
      streamStatus.classList.add("is-live");
      streamStatusText.textContent = "LIVE PREVIEW";

      const timeBuf = new Float32Array(analyser.fftSize);
      const freqBuf = new Float32Array(analyser.frequencyBinCount);
      const nyquist = ctx.sampleRate / 2;

      const tick = (ts) => {
        if (!state.micStream) return;
        analyser.getFloatTimeDomainData(timeBuf);
        let sq = 0;
        for (let i = 0; i < timeBuf.length; i++) sq += timeBuf[i] * timeBuf[i];
        const rms = Math.sqrt(sq / timeBuf.length + 1e-12);
        const db = Math.max(-96, 20 * Math.log10(rms + 1e-12));

        analyser.getFloatFrequencyData(freqBuf);
        let totalPow = 1e-12;
        let speechPow = 0;
        for (let i = 0; i < freqBuf.length; i++) {
          const f = (i / freqBuf.length) * nyquist;
          const p = Math.pow(10, freqBuf[i] / 10);
          totalPow += p;
          if (f >= 300 && f <= 3400) speechPow += p;
        }
        const speechRatio = Math.min(1, speechPow / totalPow);
        updateVu(db, speechRatio);

        if (ts - state.lastSampleAt >= 750) {
          state.lastSampleAt = ts;
          const isSafe = db < -42 || speechRatio < 0.15;
          // Client-side preview cue only (capped confidence; use local server for ONNX neural verdict).
          const previewSynth = isSafe ? 50.0 : Math.max(8, Math.min(55, 22 + (1 - speechRatio) * 35));
          if (!isSafe) {
            state.timeline.push(previewSynth);
            if (state.timeline.length > MAX_TIMELINE) state.timeline.shift();
            drawTimeline();
          }
          renderVerdict({
            name: "Live mic (spectral preview)",
            synthetic_pct: previewSynth,
            confidence_pct: isSafe ? 15.0 : 32.0,
            risk: isSafe ? "uncertain" : "low",
            alert: false,
            isSafe,
            source: "browser_preview",
            detail: `${db.toFixed(1)} dB · VAD ${Math.round(speechRatio * 100)}%`,
          });
        }
        state.micRaf = requestAnimationFrame(tick);
      };
      state.micRaf = requestAnimationFrame(tick);
    } catch (_) {
      micError.textContent = "Microphone access denied. You can still use Benchmark Replays or File Inspector.";
      micError.classList.remove("hidden");
      stopMic();
    }
  });

  stopMicBtn.addEventListener("click", stopMic);

  async function inspectLocalFile(file) {
    if (!file) return;
    stopMic();
    dropTitle.textContent = `Inspecting ${file.name}…`;
    try {
      const buf = await file.arrayBuffer();
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx();
      const audioBuf = await ctx.decodeAudioData(buf);
      const pcm = audioBuf.getChannelData(0);
      let sq = 0;
      for (let i = 0; i < pcm.length; i++) sq += pcm[i] * pcm[i];
      const rms = Math.sqrt(sq / Math.max(1, pcm.length) + 1e-12);
      const db = Math.max(-96, 20 * Math.log10(rms + 1e-12));

      let activeFrames = 0;
      const frameSize = Math.max(1, Math.floor(audioBuf.sampleRate * 0.025));
      const totalFrames = Math.max(1, Math.floor(pcm.length / frameSize));
      for (let f = 0; f < totalFrames; f++) {
        let fsq = 0;
        const start = f * frameSize;
        for (let j = 0; j < frameSize; j++) fsq += pcm[start + j] * pcm[start + j];
        const fdb = 20 * Math.log10(Math.sqrt(fsq / frameSize + 1e-12) + 1e-12);
        if (fdb >= -42) activeFrames++;
      }
      const vadRatio = activeFrames / totalFrames;
      await ctx.close();

      updateVu(db, vadRatio);
      lastScanCard.classList.remove("hidden");
      lastScanName.textContent = file.name;
      lastScanMeta.textContent = `${audioBuf.duration.toFixed(2)}s · ${audioBuf.sampleRate} Hz · VAD ${Math.round(vadRatio * 100)}%`;
      lastScanScore.textContent = `${db.toFixed(1)} dB`;
      lastScanScore.style.color = vadRatio >= 0.15 ? "#22c55e" : "#94a0b2";

      renderVerdict({
        name: file.name,
        synthetic_pct: 50.0,
        confidence_pct: 25.0,
        risk: "uncertain",
        alert: false,
        isSafe: true,
        source: "local_inspector",
        detail: `${audioBuf.duration.toFixed(1)}s · ${db.toFixed(1)} dB · run locally for ONNX`,
      });
    } catch (_) {
      lastScanCard.classList.remove("hidden");
      lastScanName.textContent = file.name;
      lastScanMeta.textContent = "Could not decode container in browser";
      lastScanScore.textContent = "ERR";
      lastScanScore.style.color = "#ef4444";
    } finally {
      dropTitle.textContent = "Drop audio clip to inspect locally";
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
    if (fileInput.files && fileInput.files[0]) inspectLocalFile(fileInput.files[0]);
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
      inspectLocalFile(e.dataTransfer.files[0]);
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
    a.download = `voiceguard-demo-log-${new Date().toISOString().slice(0, 19).replace(/:/g, "-")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  copySetupBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(setupCode.textContent);
      copySetupBtn.textContent = "Copied!";
      setTimeout(() => { copySetupBtn.textContent = "Copy"; }, 1800);
    } catch (_) {
      copySetupBtn.textContent = "Select & Copy";
    }
  });

  window.addEventListener("resize", drawTimeline);

  // Boot with the verified ElevenLabs high-risk replay so visitors immediately see the console live
  const defaultReplay = document.querySelector('[data-replay="fake_high"]');
  if (defaultReplay) defaultReplay.click();
  else drawTimeline();
})();
