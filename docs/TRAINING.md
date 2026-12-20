# Training & Benchmarking VoiceGuard

VoiceGuard **does not train during live calls** — real-time monitoring runs frozen, SHA-256-verified ONNX weights.

## Recommended Path: Evaluate the Hugging Face ONNX Ensemble

Before fine-tuning anything, benchmark the default ensemble (`Spectra-AASIST3 INT8` + `Wav2Vec2-Small-AntiDeepfake`) against real human speech and modern AI voice clones:

```bash
python scripts/download_weights.py --model all
python scripts/download_hf_dataset.py --max-per-class 10
python scripts/evaluate.py
```

`scripts/evaluate.py` reports **Accuracy, Precision, Recall, FPR, ROC-AUC, EER**, and CPU latency (ms/chunk) per model and for the fused ensemble.

## Optional: Fine-Tune Legacy RawNet2 Offline

If you want to fine-tune the opt-in `RawNet2` model on your own labeled recordings:

1. Place human recordings in `data/real/` and AI/spoof clips in `data/fake/` (`.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`).
2. Run:

```bash
python scripts/train_finetune.py --epochs 15 --batch-size 16
```

Key improvements in v2.0:
- Computes **dynamic inverse-frequency class weights** automatically (fixes the biased `[0.1, 0.9]` weighting for balanced user folders).
- Uses **`nn.NLLLoss`** matching `RawNet2`'s `LogSoftmax` output.
- Applies random 4-second cropping plus mild gain/noise augmentation during training.
- Reports validation **Accuracy, ROC-AUC, and EER** and selects the best checkpoint by ROC-AUC.
- Loads checkpoints strictly with `weights_only=True` (no unsafe pickle execution).

3. Enable `enable_rawnet2: true` in `config.yaml` and export ONNX if desired:

```bash
python scripts/export_onnx.py
```

## Legal & Ethics

Only collect and train on audio you have explicit permission to use. Inform call participants before recording audio for evaluation or training.
