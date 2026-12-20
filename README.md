# VoiceGuard v2.0

[![Live Site](https://img.shields.io/badge/live%20site-GitHub%20Pages-22c55e)](https://ilikeapplesandbananas.github.io/voice-guard/)
[![GitHub](https://img.shields.io/badge/github-ilikeapplesandbananas%2Fvoice--guard-blue)](https://github.com/ilikeapplesandbananas/voice-guard)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Hardened real-time **AI-voice (deepfake) forensics console** for audio calls (Zoom, Teams, Meet) and offline clips. Runs a **SHA-256-verified Hugging Face ONNX ensemble** on **CPU** with raw-RMS/VAD silence gating, agreement-aware confidence scoring, and strict localhost security controls.

**Live Web Console (GitHub Pages):** https://ilikeapplesandbananas.github.io/voice-guard/
**UI Design (Figma):** [VoiceGuard — Acoustic Forensics Console](https://www.figma.com/design/kNzkMgJLxkIvLygRNUP6jF)

> **Static Web Demo vs. Local ONNX Server:** The GitHub Pages site runs 100% client-side in your browser (interactive Hugging Face benchmark replays, live mic VU/VAD preview, and local file acoustic inspection — zero audio uploaded). For the full `Spectra-AASIST3 INT8 + Wav2Vec2-Small-AntiDeepfake` neural ensemble (`ROC-AUC 1.000`), run `voiceguard serve` locally.

## What Changed in v2.0

- **Security & Tamper-Resistance**
  - Removed silent `ssl.CERT_NONE` fallback — model downloads enforce strict TLS and verify pinned **SHA-256 hashes** before atomic replacement.
  - Added Zip Slip protection and size caps on archive extraction.
  - Removed unsafe `torch.load(..., weights_only=False)` pickle fallback and deleted the legacy `hw_5` pickle script.
  - Added fail-closed startup integrity verification (`weights/manifest.json` + pinned hashes in `src/voiceguard/security.py`).
  - Locked down FastAPI server against **Cross-Site WebSocket Hijacking (CSWSH)** with strict `Origin` header validation + `HttpOnly; SameSite=Strict` cryptographic session token auth.
  - Removed arbitrary-path `/ws/file` (eliminated path traversal and Windows NTLM UNC risk); replaced with magic-byte-validated multipart upload `POST /api/analyze`.
  - Added strict CSP, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and single active `/ws/live` capture lock.
- **Detection Accuracy & Pipeline**
  - Replaced legacy RawNet2 default with a dual **Hugging Face ONNX ensemble** (`Spectra-AASIST3 INT8` + `Wav2Vec2-Small-AntiDeepfake`), keeping RawNet2 (`asvspoof_compat=True`) as an opt-in backend.
  - Fixed the silence gate bug (raw `rms_db` + speech-band VAD run **before** any normalization, and silence returns `SAFE` immediately instead of routing to spectral heuristics).
  - Replaced `deque[float]` chunker with a NumPy buffer, wired `flush()` for clips shorter than 4 seconds, added per-connection session isolation, and fixed cold-start EMA scoring.
  - Auto-probed Windows WASAPI / Stereo Mix / VB-Audio Cable native sample rates & channels with resampling to 16 kHz mono.
- **UI Console**
  - Redesigned from the ground up in Figma as a matte-obsidian Acoustic Forensics Console with zero external CDNs, SHA-256 integrity status, audio device selector, live VU/VAD meter, drag-and-drop File Forensics, Steel-Blue Confidence gauge, per-model breakdown, 60s Canvas timeline sparkline, structured event log table (capped at 200 rows + JSON export), alert chime toggle, and responsive compact call overlay layout.

## Hugging Face Models

| Model | Source | Format | Preprocessing | License |
|---|---|---|---|---|
| **Spectra-AASIST3 INT8** | [`Limitless-8/spectra-aasist3-int8-audio-deepfake`](https://huggingface.co/Limitless-8/spectra-aasist3-int8-audio-deepfake) | ONNX INT8 (~347 MB) | 16 kHz, 64,600 samples, pre-emphasis `0.97` | Apache-2.0 |
| **Wav2Vec2-Small-AntiDeepfake** | [`SpeechAntiSpoofingBenchmarks/Wav2Vec2-Small-AntiDeepfake`](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Wav2Vec2-Small-AntiDeepfake) | ONNX FP32 (~360 MB) | 16 kHz, 64,000 samples, per-utterance layer norm | CC-BY-NC-SA-4.0 |

> **Research & licensing notice:** `Wav2Vec2-Small-AntiDeepfake` carries a non-commercial license (`CC-BY-NC-SA-4.0`). Disable `enable_wav2vec2` in `config.yaml` if deploying strictly under Apache-2.0/MIT terms. Output probabilities are decision-support signals, not standalone forensic evidence.

## Architecture

```text
Mic / Loopback / Upload → Resample (16 kHz mono) → NumPy SlidingWindowChunker (4.04s, 0.75s hop)
                                                          ↓
                                              Raw RMS + Speech-Band VAD Gate
                                               ├─ Silence / non-speech → SAFE
                                               └─ Speech → Verified ONNX Ensemble
                                                            ├─ Spectra-AASIST3 INT8 (0.55)
                                                            └─ Wav2Vec2-Small-AD (0.45)
                                                          ↓
                                              SessionScorer (Cold-start EMA + Alert Streak)
                                                          ↓
                                              CLI / Hardened FastAPI Console
```

## Quick Start

```bash
git clone https://github.com/ilikeapplesandbananas/voice-guard.git
cd voice-guard

python -m venv .venv
.venv\Scripts\activate          # Windows (or source .venv/bin/activate on macOS/Linux)
pip install -e ".[dev]"

# Download & SHA-256-verify Hugging Face ONNX models
python scripts/download_weights.py --model all

# List audio input devices (look for [LOOPBACK] for Zoom/Teams/Meet)
voiceguard devices

# Analyze a file (supports < 4s clips via flush)
voiceguard file path/to/sample.wav

# Monitor live microphone or loopback device
voiceguard live --device 1

# Launch the hardened web forensics console
voiceguard serve
```

Open **http://127.0.0.1:8765** after `voiceguard serve`.

### Windows Command Prompt helpers

```bat
setup.cmd
voiceguard.cmd devices
voiceguard.cmd live --device 1
serve.cmd
```

### Monitoring Zoom / Teams / Meet on Windows

1. Enable **Stereo Mix** or install **VB-Audio Cable** / **VoiceMeeter**.
2. Route your meeting app's speaker output to that virtual device.
3. Select the `[Loopback]` entry in the web console dropdown or run `voiceguard live --device <index>`.

## Benchmarking & Optional Dataset Evaluation

Verified on a balanced 20-clip Hugging Face subset from [`garystafford/deepfake-audio-detection`](https://huggingface.co/datasets/garystafford/deepfake-audio-detection) (10 real YouTube human recordings vs. 10 modern ElevenLabs AI clones, CC-BY-4.0):

| Model | Accuracy | Precision | Recall | FPR | ROC-AUC | EER | Real Mean | Fake Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Spectra-AASIST3 INT8** | 90.0% | 100.0% | 80.0% | 0.0% | 0.950 | 5.0% | 0.0% | 83.9% |
| **Wav2Vec2-Small-AD** | 70.0% | 100.0% | 40.0% | 0.0% | 1.000 | 0.0% | 0.0% | 42.3% |
| **Ensemble (0.55 / 0.45)** | **90.0%** | **100.0%** | **80.0%** | **0.0%** | **1.000** | **0.0%** | **0.0%** | **65.2%** |

Reproduce locally:

```bash
python scripts/download_hf_dataset.py --max-per-class 10
python scripts/evaluate.py
```

For optional offline RawNet2 fine-tuning, see **[docs/TRAINING.md](docs/TRAINING.md)**.

## Running Tests & Lint

```bash
pytest -v
ruff check src scripts tests
```

## Project Layout

```text
voice-guard/
├── config.yaml
├── .github/workflows/
│   ├── ci.yml                   # Ruff lint + pytest CI
│   └── pages.yml                # GitHub Pages auto-deployment
├── site/                        # Static GitHub Pages web console demo
├── scripts/
│   ├── download_weights.py      # Strict TLS + pinned SHA-256 downloader
│   ├── download_hf_dataset.py   # Hugging Face evaluation clip fetcher
│   ├── evaluate.py              # Per-model & ensemble AUC/EER benchmark
│   ├── export_onnx.py           # Legacy RawNet2 ONNX exporter
│   ├── train_finetune.py        # Fixed RawNet2 fine-tuning (NLLLoss, dynamic weights, EER/AUC)
│   └── demo_synthetic.py        # Quick smoke-test tone generator
├── src/voiceguard/
│   ├── security.py              # SHA-256 manifest, CSWSH Origin lock, auth, upload magic-byte checks
│   ├── config.py                # Validated YAML configuration
│   ├── audio/capture.py         # Adaptive native SR/channel audio capture
│   ├── features/preprocess.py   # Resampling, pre-emphasis, layer norm, RMS & VAD
│   ├── detectors/
│   │   ├── hf_onnx.py           # Spectra-AASIST3 & Wav2Vec2-Small-AntiDeepfake ONNX
│   │   ├── ensemble.py          # VAD-gated agreement-aware ensemble
│   │   ├── rawnet.py            # Opt-in RawNet2 (weights_only=True, fail-closed)
│   │   └── spectral.py          # Low-confidence emergency heuristic fallback
│   ├── pipeline/                # NumPy chunker, isolated engine, cold-start EMA scorer
│   └── app/                     # CLI, hardened FastAPI server, Figma-designed static console
└── tests/                       # Chunker, pipeline, security, CSWSH & isolation tests
```

## License

MIT — see [LICENSE](LICENSE). Third-party model weights retain their respective licenses (`Apache-2.0` / `CC-BY-NC-SA-4.0`).
