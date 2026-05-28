# Training & improving VoiceGuard

VoiceGuard **does not learn while you run `live` or `serve`**. Real-time mode only runs inference (frozen weights). To get better, you **collect labeled audio**, **train or fine-tune offline**, then **replace** `weights/rawnet2_asvspoof.pth` and re-export ONNX.

## The improvement loop

```text
1. Run detector → note mistakes (false alarm / missed fake)
2. Save audio clips + labels (real vs synthetic)
3. Fine-tune RawNet2 on those clips (+ optional ASVspoof data)
4. Evaluate on a held-out set (never train on test clips you judge by ear)
5. Copy new .pth → weights/rawnet2_asvspoof.pth
6. python scripts/export_onnx.py
7. Run live again
```

## What you need (data)

Each training example is a **~4 second** (or longer) WAV/FLAC, **16 kHz mono** preferred:

| Label | Folder | Meaning |
|-------|--------|---------|
| Real (bonafide) | `data/real/` | Human voice, not AI |
| Fake (spoof) | `data/fake/` | TTS, voice clone, replay, etc. |

**Quality beats quantity for fine-tuning:** 50–200 clips that match your real use case (Zoom, your mic, languages you care about) often help more than thousands of mismatched files.

### Gold-standard public dataset (full training from scratch)

- [ASVspoof 2019 LA](https://datashare.is.ed.ac.uk/handle/10283/3336) — what the shipped checkpoint was trained on.
- Official training code: [ASVspoof 2021 RawNet2 baseline](https://github.com/asvspoof-challenge/2021/tree/main/LA/Baseline-RawNet2)

Use that if you want to **retrain from zero** (needs ~50+ GB, GPU recommended, many hours).

## Fine-tune (recommended for VoiceGuard users)

From the project root (PowerShell):

```powershell
cd voiceguard
$env:PYTHONPATH = "src"

# Put clips in data/real and data/fake, then:
python scripts/train_finetune.py --epochs 15 --batch-size 16

python scripts/export_onnx.py
```

Outputs:

- `weights/finetuned/rawnet2_finetuned.pth` — best validation checkpoint
- Copy to `weights/rawnet2_asvspoof.pth` when satisfied, then export ONNX

### Tips

- **80/20 split:** script holds out 20% for validation automatically.
- **Class balance:** similar counts in `real/` and `fake/`.
- **Match deployment:** include compressed VoIP, your headset, room noise.
- **Avoid leakage:** don’t put the same speaker in both train and val if you can avoid it.
- **CPU training is slow;** GPU (`--device cuda`) is much faster if available.
- **Don’t expect magic:** fine-tuning on 10 files won’t fix everything; iterate the loop above.

## What you can tune without retraining

In `config.yaml` (no GPU needed):

- `alert_threshold` — higher = fewer alerts, more misses
- `ema_alpha` — lower = smoother, slower to react
- `consecutive_alert_chunks` — require more proof before ALERT
- `fallback.enable_spectral` — backup when the model is unsure

## Continuous improvement in production

1. **Log flagged calls** (audio + score + your label later).
2. **Review weekly** → move confirmed examples into `data/real` or `data/fake`.
3. **Fine-tune again** from the *current* best weights (not from scratch each time).
4. **Track metrics:** accuracy on your val set, false alarm rate on real meetings.

## Legal & ethics

Only train on audio you have permission to use. Inform participants if you record calls for model improvement.
