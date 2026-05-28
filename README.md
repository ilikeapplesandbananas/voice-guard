# VoiceGuard

[![GitHub](https://img.shields.io/badge/github-ilikeapplesandbananas%2Fvoice--guard-blue)](https://github.com/ilikeapplesandbananas/voice-guard)

Real-time **AI-voice (deepfake) detector** for audio calls (Zoom, Teams, Meet). Runs **RawNet2** anti-spoofing on **CPU** with explicit **chunking**, **fallback detectors**, and **0–100% confidence scoring**.

## Threat model

| Scenario | Mitigation |
|----------|------------|
| TTS / voice-clone on a live call | RawNet2 trained on ASVspoof spoof attacks |
| Compressed VoIP audio | 16 kHz mono + overlapping chunks |
| Model load failure / edge silence | Spectral fallback → safe uncertain mode |
| False alarms on short glitches | EMA smoothing + consecutive-chunk alert gate |

## Architecture

```
Mic / Loopback → Chunker (4s window, 0.75s hop)
                      ↓
              FallbackDetectorChain
                 ├─ RawNet2 (PyTorch / ONNX CPU)
                 ├─ Spectral heuristics (phase, LFCC, HF ratio)
                 └─ Safe gate (silence)
                      ↓
              SessionScorer (EMA + alert)
                      ↓
           CLI / WebSocket dashboard
```

## Quick start

### Windows Command Prompt (cmd.exe) — easiest

```bat
cd C:\Users\tleph\.cursor\projects\C-Users-tleph-AppData-Local-Temp-475aeaa3-240a-4d2e-ac93-6dc9d5cb982d\voiceguard

python scripts\download_weights.py
python scripts\export_onnx.py

demo.cmd
voiceguard.cmd devices
voiceguard.cmd file samples\test_voice.wav
voiceguard.cmd live --device 1
serve.cmd
```

Use `voiceguard.cmd` instead of `python -m voiceguard...` — it sets `PYTHONPATH` for you.

Optional one-time install (then `python -m voiceguard.app.cli` works without `.cmd`):

```bat
setup.cmd
```

**Do not paste PowerShell lines into cmd.exe:** `$env:PYTHONPATH="src"` and lines starting with `#` will fail in cmd.

### PowerShell

```powershell
cd voiceguard
$env:PYTHONPATH = "src"
python -m voiceguard.app.cli devices
```

### All platforms (venv + pip)

```bash
cd voiceguard
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e .

python scripts/download_weights.py
python scripts/export_onnx.py
python -m voiceguard.app.cli devices
python -m voiceguard.app.cli live --device 1
python -m voiceguard.app.cli file path\to\sample.wav
python -m voiceguard.app.cli serve
```

Open http://127.0.0.1:8765 after `serve`.

### Monitoring Zoom / Teams on Windows

1. Enable **Stereo Mix** or install **VB-Audio Cable** / **VoiceMeeter**.
2. Set the meeting app output to that device.
3. Run `voiceguard devices` and pass `--device <index>` for the loopback input.

## Scores explained

| Field | Meaning |
|-------|---------|
| **Synthetic %** | 0–100 — estimated probability the voice is AI-generated |
| **Confidence %** | 0–100 — how trustworthy this reading is (drops on silence, fallback, partial windows) |
| **Risk** | `low` / `medium` / `high` / `uncertain` |
| **Alert** | Fires after N consecutive high-risk chunks (configurable) |

Edit thresholds in `config.yaml`.

## Improving the model (training)

Live mode **does not train** the network — it only runs frozen weights. To get better detection, collect labeled clips and **fine-tune offline**. See **[docs/TRAINING.md](docs/TRAINING.md)**.

Quick fine-tune (PowerShell):

```powershell
$env:PYTHONPATH = "src"
# Add WAVs: data/real/ = human, data/fake/ = AI
python scripts/train_finetune.py --epochs 15
copy weights\finetuned\rawnet2_finetuned.pth weights\rawnet2_asvspoof.pth
python scripts/export_onnx.py
```

Or run `train.cmd` in Command Prompt.

## Fallback chain (by design)

1. **Primary** — RawNet2 (ONNX if `weights/rawnet2.onnx` exists, else PyTorch).
2. **Blend** — If primary confidence &lt; 55%, mix with spectral cues.
3. **Spectral** — Phase derivative, spectral flatness, cepstral shape, HF energy.
4. **Safe** — 50% synthetic, 15% confidence on silence / total failure.

This mirrors production systems: never trust a single model path blindly.

## Project layout

```
voiceguard/
├── config.yaml
├── scripts/download_weights.py
├── scripts/export_onnx.py
└── src/voiceguard/
    ├── models/rawnet2.py
    ├── detectors/
    ├── pipeline/
    ├── audio/capture.py
    └── app/
```

## References

- Tak et al., *End-to-end anti-spoofing with RawNet2*, ICASSP 2021
- [ASVspoof 2021 RawNet2 baseline](https://github.com/asvspoof-challenge/2021/tree/main/LA/Baseline-RawNet2)

## License

MIT — model weights are third-party checkpoints for research; verify license before commercial deployment.
