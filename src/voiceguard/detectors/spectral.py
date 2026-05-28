"""Lightweight spectral fallback when the neural model is unavailable or low-SNR."""

from __future__ import annotations

import numpy as np

from voiceguard.detectors.base import ChunkVerdict, DetectorSource
from voiceguard.features.preprocess import rms_db

try:
  import librosa
except ImportError:  # pragma: no cover
  librosa = None


class SpectralFallbackDetector:
  """Heuristic cues common in TTS/VC (phase, cepstral smoothness, HF rolloff)."""

  name = "spectral"

  def score(self, audio: np.ndarray, sample_rate: int) -> ChunkVerdict:
    db = rms_db(audio)
    if librosa is None or audio.size < sample_rate // 4:
      return ChunkVerdict(50.0, 20.0, DetectorSource.SPECTRAL, db, "librosa_missing_or_short")

    audio = audio.astype(np.float32)
    n_fft = 1024
    hop = 256
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
    mag = np.abs(stft) + 1e-8
    phase = np.angle(stft)

    # Phase derivative variance (synthetic speech often overly smooth)
    phase_diff = np.diff(np.unwrap(phase, axis=1), axis=1)
    phase_score = float(np.clip(1.0 - np.std(phase_diff) * 2.5, 0.0, 1.0))

    # Spectral flatness (tonal TTS can be flatter)
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=mag)))
    flat_score = float(np.clip((flatness - 0.08) * 4.0, 0.0, 1.0))

    # LFCC-like cepstral peakiness
    mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=40)
    logmel = np.log(mel + 1e-6)
    ceps = np.fft.rfft(logmel, axis=0)
    ceps_mag = np.abs(ceps[1:15])
    ceps_score = float(np.clip(np.std(ceps_mag) * 3.0 - 0.2, 0.0, 1.0))

    # High-frequency energy ratio
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    power = np.mean(mag ** 2, axis=1)
    hf_mask = freqs >= 4000
    hf_ratio = float(np.sum(power[hf_mask]) / (np.sum(power) + 1e-8))
    hf_score = float(np.clip(0.55 - hf_ratio, 0.0, 1.0) * 2.0)

    combined = 0.3 * phase_score + 0.25 * flat_score + 0.25 * ceps_score + 0.2 * hf_score
    synthetic_pct = float(np.clip(combined * 100.0, 5.0, 95.0))
    confidence_pct = float(np.clip(35.0 + 40.0 * abs(combined - 0.5), 25.0, 75.0))

    return ChunkVerdict(
      synthetic_pct=synthetic_pct,
      confidence_pct=confidence_pct,
      source=DetectorSource.SPECTRAL,
      rms_db=db,
    )
