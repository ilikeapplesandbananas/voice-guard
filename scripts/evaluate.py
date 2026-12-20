#!/usr/bin/env python3
"""Evaluate VoiceGuard neural models and ensemble on data/real and data/fake."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceguard.config import load_config  # noqa: E402
from voiceguard.detectors.ensemble import FallbackDetectorChain  # noqa: E402
from voiceguard.features.preprocess import resample_mono  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def _load_audio(path: Path, target_sr: int) -> np.ndarray:
  try:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
      audio = np.mean(audio, axis=1, dtype=np.float32)
    return resample_mono(audio, int(sr), target_sr)
  except Exception:
    import librosa

    audio, _ = librosa.load(path, sr=target_sr, mono=True)
    return np.asarray(audio, dtype=np.float32)


def _eer(y_true: np.ndarray, scores: np.ndarray) -> float:
  if len(np.unique(y_true)) < 2:
    return float("nan")
  fpr, tpr, _ = roc_curve(y_true, scores, pos_label=1)
  fnr = 1.0 - tpr
  idx = int(np.nanargmin(np.abs(fnr - fpr)))
  return float((fpr[idx] + fnr[idx]) / 2.0) * 100.0


def _report(name: str, y_true: np.ndarray, scores: np.ndarray, latencies: list[float]) -> None:
  preds = (scores >= 50.0).astype(np.int32)
  acc = float(np.mean(preds == y_true)) * 100.0
  tp = int(np.sum((preds == 1) & (y_true == 1)))
  fp = int(np.sum((preds == 1) & (y_true == 0)))
  tn = int(np.sum((preds == 0) & (y_true == 0)))
  fn = int(np.sum((preds == 0) & (y_true == 1)))
  prec = (tp / (tp + fp) * 100.0) if (tp + fp) else 0.0
  rec = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
  fpr = (fp / (fp + tn) * 100.0) if (fp + tn) else 0.0
  auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else float("nan")
  eer = _eer(y_true, scores)
  real_m = float(np.mean(scores[y_true == 0])) if np.any(y_true == 0) else float("nan")
  fake_m = float(np.mean(scores[y_true == 1])) if np.any(y_true == 1) else float("nan")
  avg_ms = float(np.mean(latencies)) if latencies else 0.0
  print(
    f"{name:18s} | acc={acc:5.1f}%  prec={prec:5.1f}%  rec={rec:5.1f}%  fpr={fpr:5.1f}% | "
    f"auc={auc:.3f}  eer={eer:5.1f}% | real={real_m:5.1f}% fake={fake_m:5.1f}% | {avg_ms:6.0f} ms"
  )


def main() -> None:
  parser = argparse.ArgumentParser(description="Benchmark VoiceGuard models on data/real & data/fake")
  parser.add_argument("--data", type=Path, default=ROOT / "data")
  args = parser.parse_args()

  real_files = sorted(p for p in (args.data / "real").rglob("*") if p.suffix.lower() in AUDIO_EXT)
  fake_files = sorted(p for p in (args.data / "fake").rglob("*") if p.suffix.lower() in AUDIO_EXT)
  if not real_files or not fake_files:
    raise SystemExit("Need files in both data/real/ and data/fake/ — run scripts/download_hf_dataset.py")

  cfg = load_config()
  chain = FallbackDetectorChain(cfg)
  st = chain.status()
  print(f"Loaded models: {st['models']} | SHA-256 verified: {st['integrity_verified']}")
  if st["warnings"]:
    print("Warnings:", st["warnings"])
  print(f"Evaluating {len(real_files)} real + {len(fake_files)} fake clips...\n")

  y_true: list[int] = []
  ensemble_scores: list[float] = []
  per_model_scores: dict[str, list[float]] = {}
  latencies: list[float] = []

  for label, files in ((0, real_files), (1, fake_files)):
    for path in files:
      audio = _load_audio(path, cfg.audio.sample_rate)
      t0 = time.perf_counter()
      verdict = chain.score(audio, cfg.audio.sample_rate)
      ms = (time.perf_counter() - t0) * 1000.0
      latencies.append(ms)
      y_true.append(label)
      ensemble_scores.append(verdict.synthetic_pct)
      for mk, mv in verdict.model_scores.items():
        per_model_scores.setdefault(mk, []).append(mv)
      tag = "REAL" if label == 0 else "FAKE"
      print(
        f"  [{tag}] {path.name:28s} -> synth={verdict.synthetic_pct:5.1f}%  "
        f"conf={verdict.confidence_pct:5.1f}%  src={verdict.source.value:15s}  "
        f"models={verdict.model_scores}  ({ms:.0f} ms)"
      )

  y_arr = np.array(y_true, dtype=np.int32)
  print("\n--- Summary ---")
  for mk, vals in per_model_scores.items():
    if len(vals) == len(y_arr):
      _report(mk, y_arr, np.array(vals, dtype=np.float32), latencies)
  _report("ENSEMBLE", y_arr, np.array(ensemble_scores, dtype=np.float32), latencies)


if __name__ == "__main__":
  main()
