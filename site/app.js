(() => {
  "use strict";

  const THRESHOLD = 70;
  const METER_SEGMENTS = 22;
  const MAX_HISTORY = 120;
  const MAX_MIC_POINTS = 12;

  const SAMPLES = {
    real: {
      title: "Human speech",
      file: "yt_0000_part_001.flac",
      source: "Sample result",
      synthetic: 0.0,
      confidence: 96.0,
      risk: "low",
      note: "This is a saved model result for the selected sample, not a live detection.",
      metrics: [
        ["Confidence", "96.0%"],
        ["Spectra-AASIST3", "0.0%"],
        ["Wav2Vec2-AD", "0.0%"],
        ["Model agreement", "100.0%"],
      ],
      curve: [0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
    },
    fake_high: {
      title: "ElevenLabs voice clone",
      file: "el_0001_c_part_004.flac",
      source: "Sample result",
      synthetic: 99.4,
      confidence: 94.7,
      risk: "high",
      note: "This is a saved model result for the selected sample, not a live detection.",
      metrics: [
        ["Confidence", "94.7%"],
        ["Spectra-AASIST3", "99.9%"],
        ["Wav2Vec2-AD", "98.5%"],
        ["Model agreement", "98.6%"],
      ],
      curve: [68.0, 81.4, 91.2, 96.5, 98.4, 99.4],
    },
    fake_med: {
      title: "Borderline sample",
      file: "el_0004_c_part_002.flac",
      source: "Sample result",
      synthetic: 62.7,
      confidence: 20.0,
      risk: "medium",
      note: "This is a saved model result for the selected sample, not a live detection.",
      metrics: [
        ["Confidence", "20.0%"],
        ["Spectra-AASIST3", "99.9%"],
        ["Wav2Vec2-AD", "7.0%"],
        ["Model agreement", "7.1%"],
      ],
      curve: [32.0, 44.5, 51.2, 57.8, 60.4, 62.7],
    },
  };

  const state = {
    soundOn: true,
    curve: [],
    history: [],
    currentRisk: "high",
    micStream: null,
    micCtx: null,
    micRaf: null,
    lastSampleAt: 0,
    audioCtx: null,
    lastChimeAt: 0,
  };

  const chimeToggle = document.getElementById("chimeToggle");
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const chooseBtn = document.getElementById("chooseBtn");
  const micStatus = document.getElementById("micStatus");
  const vuMeter = document.getElementById("vuMeter");
  const startMicBtn = document.getElementById("startMicBtn");
  const stopMicBtn = document.getElementById("stopMicBtn");
  const micError = document.getElementById("micError");
  const replayRows = document.querySelectorAll(".replay-row");

  const sourcePill = document.getElementById("sourcePill");
  const sampleTitle = document.getElementById("sampleTitle");
  const sampleFile = document.getElementById("sampleFile");
  const bigScore = document.getElementById("bigScore");
  const interpSub = document.getElementById("interpSub");
  const gaugeFill = document.getElementById("gaugeFill");
  const verdictNote = document.getElementById("verdictNote");

  const metricEls = [
    [document.getElementById("m1Label"), document.getElementById("m1Value")],
    [document.getElementById("m2Label"), document.getElementById("m2Value")],
    [document.getElementById("m3Label"), document.getElementById("m3Value")],
    [document.getElementById("m4Label"), document.getElementById("m4Value")],
  ];

  const chartTitle = document.getElementById("chartTitle");
  const readingsCanvas = document.getElementById("readingsCanvas");
  const historyBody = document.getElementById("historyBody");
  const clearLogBtn = document.getElementById("clearLogBtn");
  const exportLogBtn = document.getElementById("exportLogBtn");

  // Build 22 meter segments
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
    return "tone-low";
  }

  function interpText(risk, pct) {
    if (risk === "high") return "High risk · Above the 70% alert threshold";
    if (risk === "medium") return "Moderate risk · Below the 70% alert threshold";
    if (risk === "uncertain") return "Uncertain · Low speech activity or low confidence";
    return `Low risk · ${pct.toFixed(1)}% synthetic estimate`;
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
    if (!Number.isFinite(db)) {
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

    // Grid lines: 100% and 0%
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

    // 70% threshold dashed line
    const y70 = Math.round(yFor(THRESHOLD)) + 0.5;
    ctx.strokeStyle = "#78551F";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(padLeft, y70);
    ctx.lineTo(width - padRight, y70);
    ctx.stroke();
    ctx.setLineDash([]);

    // Y axis labels
    ctx.font = '400 11px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillStyle = "#515957";
    ctx.fillText("100%", 0, yFor(100));
    ctx.fillText("0%", 0, yFor(0));
    ctx.fillStyle = "#78551F";
    ctx.fillText("70%", 0, yFor(THRESHOLD));

    if (!points.length) return;

    const n = points.length;
    const xFor = (i) => (n === 1 ? padLeft + plotW / 2 : padLeft + (i / (n - 1)) * plotW);

    // X axis labels
    ctx.fillStyle = "#515957";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    for (let i = 0; i < n; i++) {
      ctx.fillText(String(i + 1), xFor(i), height);
    }

    // Line series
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

    // Circular markers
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

  function renderResult(data, recordHistory = true) {
    state.curve = [...data.curve];
    state.currentRisk = data.risk;
    const tone = riskClass(data.risk);

    sourcePill.textContent = data.source;
    sampleTitle.textContent = data.title;
    sampleFile.textContent = data.file;
    bigScore.textContent = `${data.synthetic.toFixed(1)}%`;
    bigScore.className = `big-score ${tone}`;
    interpSub.textContent = interpText(data.risk, data.synthetic);
    interpSub.className = `interp-sub ${tone}`;

    gaugeFill.style.width = `${Math.max(0, Math.min(100, data.synthetic))}%`;
    gaugeFill.style.backgroundColor = colorForRisk(data.risk);
    verdictNote.textContent = data.note;

    data.metrics.forEach(([lbl, val], idx) => {
      if (metricEls[idx]) {
        metricEls[idx][0].textContent = lbl;
        metricEls[idx][1].textContent = val;
      }
    });

    chartTitle.textContent = data.chartTitle || "Sample readings";
    drawChart(state.curve, data.risk);

    if (data.risk === "high" && data.source !== "Sample result") {
      playAlertTone();
    }
    if (recordHistory) {
      addHistoryRow({
        file: data.file,
        source: data.source,
        synthetic: data.synthetic,
        confidence: data.confidence,
        risk: data.risk,
      });
    }
  }

  replayRows.forEach((row) => {
    row.addEventListener("click", () => {
      stopMic();
      replayRows.forEach((r) => r.classList.remove("is-selected"));
      row.classList.add("is-selected");
      const sample = SAMPLES[row.dataset.replay];
      if (!sample) return;
      updateMeter(-Infinity);
      renderResult({ ...sample, chartTitle: "Sample readings" }, true);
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
    micStatus.textContent = "Off";
    micStatus.classList.remove("is-live");
    updateMeter(-Infinity);
  }

  startMicBtn.addEventListener("click", async () => {
    micError.classList.add("hidden");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      micError.textContent = "Microphone access is not available in this browser context.";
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
      state.curve = [];
      replayRows.forEach((r) => r.classList.remove("is-selected"));
      startMicBtn.disabled = true;
      stopMicBtn.disabled = false;
      micStatus.textContent = "Live";
      micStatus.classList.add("is-live");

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
        let geoLogSum = 0;
        let activeBins = 0;
        for (let i = 1; i < freqBuf.length; i++) {
          const f = (i / freqBuf.length) * nyquist;
          const p = Math.max(1e-12, Math.pow(10, freqBuf[i] / 10));
          totalPow += p;
          if (f >= 300 && f <= 3400) {
            speechPow += p;
            geoLogSum += Math.log(p);
            activeBins++;
          }
        }
        const speechRatio = Math.min(1, speechPow / totalPow);
        updateMeter(db);

        if (ts - state.lastSampleAt >= 750) {
          state.lastSampleAt = ts;
          const isSpeech = db >= -42 && speechRatio >= 0.15;
          const meanLin = speechPow / Math.max(activeBins, 1);
          const flatness = Math.min(1, Math.exp(geoLogSum / Math.max(activeBins, 1)) / Math.max(meanLin, 1e-12));
          const heuristic = isSpeech ? Math.max(5, Math.min(62, flatness * 120 + (1 - speechRatio) * 28)) : 50.0;
          if (isSpeech) {
            state.curve.push(heuristic);
            if (state.curve.length > MAX_MIC_POINTS) state.curve.shift();
          }
          renderResult(
            {
              title: "Live microphone",
              file: `${db.toFixed(1)} dBFS`,
              source: "Live preview",
              synthetic: isSpeech ? heuristic : 0.0,
              confidence: isSpeech ? 38.0 : 15.0,
              risk: isSpeech ? (heuristic >= 58 ? "medium" : "low") : "uncertain",
              note: "Browser preview estimates speech activity and spectral balance locally.",
              chartTitle: "Live readings",
              metrics: [
                ["Confidence", isSpeech ? "38.0%" : "15.0%"],
                ["Speech activity", `${Math.round(speechRatio * 100)}%`],
                ["Input level", `${db.toFixed(1)} dB`],
                ["Flatness", flatness.toFixed(3)],
              ],
              curve: state.curve.length ? state.curve : [0],
            },
            isSpeech
          );
        }
        state.micRaf = requestAnimationFrame(tick);
      };
      state.micRaf = requestAnimationFrame(tick);
    } catch (_) {
      micError.textContent = "Microphone access was denied. Try inspecting a file or a sample result.";
      micError.classList.remove("hidden");
      stopMic();
    }
  });

  stopMicBtn.addEventListener("click", stopMic);

  function computeSegmentMetrics(samples, sr) {
    let sq = 0;
    let zc = 0;
    for (let i = 0; i < samples.length; i++) {
      sq += samples[i] * samples[i];
      if (i > 0 && (samples[i] >= 0) !== (samples[i - 1] >= 0)) zc++;
    }
    const rms = Math.sqrt(sq / Math.max(samples.length, 1) + 1e-12);
    const db = Math.max(-96, 20 * Math.log10(rms + 1e-12));
    const zcr = zc / Math.max(samples.length - 1, 1);
    const frameLen = Math.max(1, Math.floor(sr * 0.025));
    const frames = Math.max(1, Math.floor(samples.length / frameLen));
    let active = 0;
    for (let f = 0; f < frames; f++) {
      let fsq = 0;
      const off = f * frameLen;
      for (let j = 0; j < frameLen; j++) fsq += samples[off + j] * samples[off + j];
      const fdb = 20 * Math.log10(Math.sqrt(fsq / frameLen + 1e-12) + 1e-12);
      if (fdb >= -42) active++;
    }
    const activity = active / frames;
    // Heuristic tonal smoothness proxy (browser preview only, capped below alarm threshold).
    const zcrDev = Math.min(1, Math.abs(zcr - 0.09) / 0.14);
    const score = Math.max(6, Math.min(58, (1 - activity) * 20 + zcrDev * 38));
    return { db, activity, zcr, score };
  }

  async function inspectFile(file) {
    if (!file) return;
    stopMic();
    replayRows.forEach((r) => r.classList.remove("is-selected"));
    chooseBtn.textContent = "Inspecting...";
    try {
      const buf = await file.arrayBuffer();
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx();
      const audioBuf = await ctx.decodeAudioData(buf);
      const pcm = audioBuf.getChannelData(0);
      const sr = audioBuf.sampleRate;
      const segCount = Math.min(6, Math.max(2, Math.floor(audioBuf.duration)));
      const segLen = Math.floor(pcm.length / segCount);
      const segScores = [];
      let sumDb = 0;
      let sumAct = 0;
      let sumZcr = 0;

      for (let i = 0; i < segCount; i++) {
        const slice = pcm.subarray(i * segLen, (i + 1) * segLen);
        const m = computeSegmentMetrics(slice, sr);
        segScores.push(Number(m.score.toFixed(1)));
        sumDb += m.db;
        sumAct += m.activity;
        sumZcr += m.zcr;
      }
      await ctx.close();

      const avgDb = sumDb / segCount;
      const avgAct = sumAct / segCount;
      const avgZcr = sumZcr / segCount;
      const avgScore = segScores.reduce((a, b) => a + b, 0) / segScores.length;
      const isSpeech = avgDb >= -42 && avgAct >= 0.15;
      const risk = !isSpeech ? "uncertain" : avgScore >= 52 ? "medium" : "low";

      updateMeter(avgDb);
      renderResult(
        {
          title: "Local file inspection",
          file: file.name,
          source: "File analysis",
          synthetic: isSpeech ? avgScore : 0.0,
          confidence: isSpeech ? 42.0 : 15.0,
          risk,
          note: `Decoded ${audioBuf.duration.toFixed(2)}s at ${sr} Hz in your browser using basic acoustic heuristics.`,
          chartTitle: "Segment readings",
          metrics: [
            ["Confidence", isSpeech ? "42.0%" : "15.0%"],
            ["Speech activity", `${Math.round(avgAct * 100)}%`],
            ["Input level", `${avgDb.toFixed(1)} dB`],
            ["Zero crossing", avgZcr.toFixed(3)],
          ],
          curve: segScores,
        },
        true
      );
    } catch (_) {
      verdictNote.textContent = `Could not decode ${file.name} in this browser.`;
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
    if (fileInput.files && fileInput.files[0]) inspectFile(fileInput.files[0]);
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
      inspectFile(e.dataTransfer.files[0]);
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

  // Initial state matches the selected ElevenLabs sample result cleanly
  renderResult({ ...SAMPLES.fake_high, chartTitle: "Sample readings" }, true);
})();
