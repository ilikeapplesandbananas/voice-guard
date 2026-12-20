"""Lightweight spectral heuristic fallback (ONLY when neural models are unavailable)."""

from __future__ import annotations

import numpy as np
from scipy.fftpack import dct

from voiceguard.detectors.base import ChunkVerdict, DetectorSource
from voiceguard.features.preprocess import resample_mono, rms_db

try:
  import librosa
except ImportError:  # pragma: no cover
  librosa = None


class SpectralFallbackDetector:
  """Heuristic anti-spoofing cues used strictly as a low-confidence emergency fallback.

  Recalibrated for normal human/VoIP speech (majority of energy < 4 kHz).
  Confidence is intentionally capped at 45% because spectral heuristics alone
  cannot reliably detect modern neural TTS/voice clones.
  """

  name = "spectral"
  available = True

  def score(self, audio: np.ndarray, sample_rate: int) -> ChunkVerdict:
    audio = resample_mono(audio, sample_rate, 16000)
    db = rms_db(audio)
    if librosa is None or audio.size < 4000:
      return ChunkVerdict(
        synthetic_pct=50.0,
        confidence_pct=15.0,
        source=DetectorSource.SPECTRAL,
        rms_db=db,
        note="librosa_missing_or_short",
      )

    n_fft = 1024
    hop = 256
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
    mag = np.abs(stft) + 1e-8
    power = np.mean(mag ** 2, axis=1)
    freqs = librosa.fft_frequencies(sr=16000, n_fft=n_fft)

    # 1. Phase coherence across consecutive frames (vocoders can show overly
    # uniform or unusually jittery phase progression).
    phase = np.angle(stft)
    inst_freq_diff = np.diff(np.unwrap(phase, axis=1), axis=1)
    phase_std = float(np.std(inst_freq_diff))
    # Typical speech phase_std is ~1.6-2.3 rad; penalize extreme deviation softly.
    phase_score = float(np.clip(abs(phase_std - 1.95) / 1.2, 0.0, 1.0))

    # 2. Spectral flatness (normal speech ~0.01-0.06; flat white/buzz noise higher).
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=mag)))
    flat_score = float(np.clip((flatness - 0.06) / 0.20, 0.0, 1.0))

    # 3. Linear-frequency cepstral coefficient (LFCC) variance ratio.
    log_pow = np.log(mag ** 2 + 1e-10)
    lfcc = dct(log_pow, type=2, axis=0, norm="ortho")[1:20, :]
    lfcc_delta = np.diff(lfcc, axis=1)
    # Overly smooth TTS trajectories produce lower temporal delta energy.
    delta_ratio = float(np.std(lfcc_delta) / (np.std(lfcc) + 1e-6))
    ceps_score = float(np.clip((0.45 - delta_ratio) / 0.35, 0.0, 1.0))

    # 4. High-frequency (> 4 kHz) energy ratio sanity check:
    # Real human speech typically has ~2%-15% energy above 4 kHz.
    # Flag only extreme brick-wall cutoffs (< 0.002) or harsh synthetic buzz (> 0.30).
    hf_mask = freqs >= 4000.0
    hf_ratio = float(np.sum(power[hf_mask]) / (np.sum(power) + 1e-12))
    if hf_ratio < 0.002:
      hf_score = float(np.clip((0.002 - hf_ratio) / 0.002, 0.0, 1.0))
    elif hf_ratio > 0.30:
      hf_score = float(np.clip((hf_ratio - 0.30) / 0.25, 0.0, 1.0))
    else:
      hf_score = 0.0

    combined = 0.30 * phase_score + 0.20 * flat_score + 0.30 * ceps_score + 0.20 * hf_score
    synthetic_pct = float(np.clip(20.0 + combined * 60.0, 15.0, 85.0))
    # Cap confidence: heuristic fallback must never trigger high-certainty alarms alone.
    confidence_pct = float(np.clip(20.0 + 25.0 * abs(combined - 0.5) * 2.0, 18.0, 45.0))

    return ChunkVerdict(
      synthetic_pct=synthetic_pct,
      confidence_pct=confidence_pct,
      source=DetectorSource.SPECTRAL,
      rms_db=db,
      note="spectral_heuristic_fallback",
      model_scores={"spectral": round(synthetic_pct, 1)},
    )
