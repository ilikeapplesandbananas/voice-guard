# VoiceGuard

[![Live Site](https://img.shields.io/badge/live%20site-GitHub%20Pages-234B47)](https://ilikeapplesandbananas.github.io/voice-guard/)
[![License: MIT](https://img.shields.io/badge/license-MIT-234B47)](LICENSE)

Real-time AI-voice detection for audio calls and offline recordings. Runs a SHA-256-verified Hugging Face ONNX ensemble on CPU with raw-RMS/VAD silence gating, agreement-aware confidence scoring, and strict localhost security controls.

**Live site:** https://ilikeapplesandbananas.github.io/voice-guard/

## Models & Benchmark

Evaluated on a balanced 40-clip Hugging Face subset from [`garystafford/deepfake-audio-detection`](https://huggingface.co/datasets/garystafford/deepfake-audio-detection) (20 real human recordings vs. 20 ElevenLabs AI clones, CC-BY-4.0):

| Model | Accuracy | Precision | Recall | FPR | ROC-AUC | EER | Real Mean | Fake Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Spectra-AASIST3 INT8** | 95.0% | 100.0% | 90.0% | 0.0% | 0.975 | 2.5% | 0.0% | 91.8% |
| **Wav2Vec2-Small-AD** (`logit_bias=1.5`) | 92.5% | 100.0% | 85.0% | 0.0% | 0.997 | 5.0% | 0.3% | 66.4% |
| **Ensemble (0.60 / 0.40)** | **97.5%** | **100.0%** | **95.0%** | **0.0%** | **0.997** | **5.0%** | **0.1%** | **81.7%** |

Average CPU inference time: ~3.05s per 4.04s window.

| Model | Source | Format | License |
|---|---|---|---|
| **Spectra-AASIST3 INT8** | [`Limitless-8/spectra-aasist3-int8-audio-deepfake`](https://huggingface.co/Limitless-8/spectra-aasist3-int8-audio-deepfake) | ONNX INT8 (~347 MB) | Apache-2.0 |
| **Wav2Vec2-Small-AntiDeepfake** | [`SpeechAntiSpoofingBenchmarks/Wav2Vec2-Small-AntiDeepfake`](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Wav2Vec2-Small-AntiDeepfake) | ONNX FP32 (~360 MB) | CC-BY-NC-SA-4.0 |

> **Licensing notice:** `Wav2Vec2-Small-AntiDeepfake` carries a non-commercial license (`CC-BY-NC-SA-4.0`). Disable `enable_wav2vec2` in `config.yaml` for commercial Apache-2.0/MIT deployment. Output scores are decision-support estimates, not standalone forensic evidence.

## Quick Start

```bash
git clone https://github.com/ilikeapplesandbananas/voice-guard.git
cd voice-guard

python -m venv .venv
.venv\Scripts\activate          # Windows (or source .venv/bin/activate on macOS/Linux)
pip install -e ".[dev]"

# Download and SHA-256-verify Hugging Face ONNX models
python scripts/download_weights.py --model all

# List audio input devices (look for [LOOPBACK] for Zoom/Teams/Meet)
voiceguard devices

# Analyze a file (supports clips shorter than 4s)
voiceguard file path/to/sample.wav

# Monitor live microphone or loopback device
voiceguard live --device 1

# Launch the local web console at http://127.0.0.1:8765
voiceguard serve
```

## Security Controls

- Strict TLS model downloads with pinned SHA-256 verification and Zip Slip protection.
- No unsafe pickle deserialization (`weights_only=True` enforced; fails closed on mismatch or missing weights).
- Same-origin validation and `HttpOnly; SameSite=Strict` session token auth on API and WebSocket endpoints.
- Multipart file uploads validated by extension, size limit (25 MB), and container magic bytes (no user-supplied filesystem paths).
- Strict Content Security Policy, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and single active live-capture lock.

## Reproducing the Benchmark

```bash
python scripts/download_hf_dataset.py --max-per-class 20
python scripts/evaluate.py
```

For optional offline RawNet2 fine-tuning, see **[docs/TRAINING.md](docs/TRAINING.md)**.

## Tests & Lint

```bash
pytest -v
ruff check src scripts tests
```

## License

MIT. See [LICENSE](LICENSE). Third-party model weights retain their own licenses.
