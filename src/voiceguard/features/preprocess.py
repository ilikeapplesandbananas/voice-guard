"""Audio preprocessing and lightweight Voice Activity Detection (VAD)."""

from __future__ import annotations

import numpy as np

try:
  import librosa
except ImportError:  # pragma: no cover
  librosa = None


def pad_or_trim(x: np.ndarray, max_len: int) -> np.ndarray:
  """Deterministically tile-pad or truncate a 1D waveform to `max_len` samples."""
  x = np.asarray(x, dtype=np.float32).reshape(-1)
  if x.shape[0] >= max_len:
    return x[:max_len]
  if x.shape[0] == 0:
    return np.zeros(max_len, dtype=np.float32)
  repeats = int(np.ceil(max_len / x.shape[0]))
  return np.tile(x, repeats)[:max_len].astype(np.float32)


def resample_mono(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
  """Ensure 1D float32 mono waveform at `target_sr`."""
  arr = np.asarray(audio, dtype=np.float32)
  if arr.ndim > 1:
    arr = np.mean(arr, axis=-1).astype(np.float32)
  else:
    arr = arr.reshape(-1)
  if orig_sr == target_sr or arr.size == 0:
    return arr
  if librosa is None:
    raise RuntimeError("librosa is required for resampling")
  return librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def rms_db(audio: np.ndarray) -> float:
  """Compute raw RMS level in dBFS (call BEFORE any normalization)."""
  arr = np.asarray(audio, dtype=np.float32)
  if arr.size == 0:
    return -120.0
  rms = float(np.sqrt(np.mean(np.square(arr)) + 1e-12))
  return float(max(-120.0, 20.0 * np.log10(rms + 1e-12)))


def normalize_peak(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
  """Peak-normalize audio (do not call before silence gating)."""
  m = float(np.max(np.abs(audio)) + 1e-12)
  if m < 1e-6:
    return np.asarray(audio, dtype=np.float32)
  return (np.asarray(audio, dtype=np.float32) / m) * peak


def normalize_wav2vec2(audio: np.ndarray) -> np.ndarray:
  """Zero-mean, unit-variance normalization matching Wav2Vec2FeatureExtractor."""
  arr = np.asarray(audio, dtype=np.float32).reshape(-1)
  if arr.size == 0:
    return arr
  mean = float(np.mean(arr))
  var = float(np.var(arr))
  return ((arr - mean) / np.sqrt(var + 1e-7)).astype(np.float32)


def pre_emphasis(audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
  """Apply first-order pre-emphasis filter required by Spectra-AASIST3."""
  arr = np.asarray(audio, dtype=np.float32).reshape(-1)
  if arr.size == 0:
    return arr
  out = np.empty_like(arr)
  out[0] = arr[0]
  out[1:] = arr[1:] - coeff * arr[:-1]
  return out


def layer_norm_1d(audio: np.ndarray, eps: float = 1e-5) -> np.ndarray:
  """Per-utterance layer normalization matching Wav2Vec2-Small-AntiDeepfake."""
  arr = np.asarray(audio, dtype=np.float32).reshape(-1)
  if arr.size == 0:
    return arr
  mean = float(np.mean(arr))
  var = float(np.var(arr))
  return ((arr - mean) / np.sqrt(var + eps)).astype(np.float32)


def speech_activity_score(
  audio: np.ndarray,
  sample_rate: int = 16000,
  min_rms_db: float = -42.0,
  min_speech_ratio: float = 0.15,
) -> tuple[float, bool]:
  """Lightweight spectral + energy VAD operating on RAW (unnormalized) audio.

  Distinguishes real speech from silence, steady low-frequency hum, and brief
  impulse clicks by requiring sufficient active frames with energy in the
  human speech band (300–3400 Hz) and plausible zero-crossing rate.

  Returns `(speech_ratio, is_speech)`.
  """
  arr = np.asarray(audio, dtype=np.float32).reshape(-1)
  if arr.size < sample_rate // 10:
    return 0.0, False

  frame_len = max(1, int(sample_rate * 0.025))  # 25 ms
  hop_len = max(1, int(sample_rate * 0.010))    # 10 ms
  if arr.size < frame_len:
    return 0.0, False

  n_frames = 1 + (arr.size - frame_len) // hop_len
  # Stride-based framing without copying full array.
  strides = (arr.strides[0] * hop_len, arr.strides[0])
  frames = np.lib.stride_tricks.as_strided(arr, shape=(n_frames, frame_len), strides=strides)

  frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
  frame_db = 20.0 * np.log10(frame_rms + 1e-12)
  energy_active = frame_db >= min_rms_db

  if not np.any(energy_active):
    return 0.0, False

  # Speech-band (300–3400 Hz) energy ratio per frame.
  win = np.hanning(frame_len).astype(np.float32)
  spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
  freqs = np.fft.rfftfreq(frame_len, d=1.0 / sample_rate)
  speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
  total_power = np.sum(spec, axis=1) + 1e-12
  speech_power = np.sum(spec[:, speech_mask], axis=1)
  band_ratio = speech_power / total_power

  # Zero-crossing rate per frame (rejects DC / extreme high-freq hiss).
  signs = np.signbit(frames)
  zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

  speech_frames = energy_active & (band_ratio >= 0.25) & (zcr >= 0.005) & (zcr <= 0.45)
  speech_ratio = float(np.mean(speech_frames))

  overall_db = rms_db(arr)
  is_speech = (overall_db >= min_rms_db) and (speech_ratio >= min_speech_ratio)
  return speech_ratio, is_speech
