"""Audio preprocessing for anti-spoofing models."""

from __future__ import annotations

import numpy as np

try:
  import librosa
except ImportError:  # pragma: no cover
  librosa = None


def pad_or_trim(x: np.ndarray, max_len: int) -> np.ndarray:
  x = np.asarray(x, dtype=np.float32).reshape(-1)
  if x.shape[0] >= max_len:
    return x[:max_len]
  if x.shape[0] == 0:
    return np.zeros(max_len, dtype=np.float32)
  repeats = int(max_len / x.shape[0]) + 1
  return np.tile(x, repeats)[:max_len]


def resample_mono(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
  if orig_sr == target_sr:
    return np.asarray(audio, dtype=np.float32).reshape(-1)
  if librosa is None:
    raise RuntimeError("librosa is required for resampling")
  return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def rms_db(audio: np.ndarray) -> float:
  rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
  return 20.0 * np.log10(rms + 1e-12)


def normalize_peak(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
  m = float(np.max(np.abs(audio)) + 1e-12)
  if m < 1e-6:
    return audio
  return (audio / m) * peak
