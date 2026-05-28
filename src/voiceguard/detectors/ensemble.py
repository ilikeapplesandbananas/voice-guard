"""Primary + fallback detector chain with explicit degradation."""

from __future__ import annotations

import logging

import numpy as np

from voiceguard.config import AppConfig
from voiceguard.detectors.base import ChunkVerdict, DetectorSource
from voiceguard.detectors.rawnet import RawNet2Detector
from voiceguard.detectors.spectral import SpectralFallbackDetector

logger = logging.getLogger(__name__)


class FallbackDetectorChain:
  """
  Detection order:
  1. RawNet2 (PyTorch or ONNX on CPU)
  2. Spectral heuristics if primary fails or confidence is low
  3. Safe 50/50 with low confidence on silence
  """

  def __init__(self, cfg: AppConfig) -> None:
    self.cfg = cfg
    self.primary = RawNet2Detector(cfg)
    self.spectral = SpectralFallbackDetector()

  def score(self, audio: np.ndarray, sample_rate: int) -> ChunkVerdict:
    primary_error: str | None = None
    try:
      primary = self.primary.score(audio, sample_rate)
    except Exception as exc:  # noqa: BLE001
      primary_error = str(exc)
      logger.warning("Primary detector failed: %s", exc)
      primary = None

    if primary is not None and primary.source != DetectorSource.SAFE:
      conf = primary.confidence_pct / 100.0
      if conf >= self.cfg.fallback.primary_min_confidence or not self.cfg.fallback.enable_spectral:
        return primary

      # Blend with spectral when primary is uncertain
      if self.cfg.fallback.enable_spectral:
        secondary = self.spectral.score(audio, sample_rate)
        w1 = conf
        w2 = 1.0 - w1
        synth = w1 * primary.synthetic_pct + w2 * secondary.synthetic_pct
        conf_pct = max(primary.confidence_pct, secondary.confidence_pct) * 0.85
        return ChunkVerdict(
          synthetic_pct=synth,
          confidence_pct=conf_pct,
          source=DetectorSource.ENSEMBLE,
          rms_db=primary.rms_db,
          note="primary_uncertain_blend",
        )
      return primary

    if self.cfg.fallback.enable_spectral:
      fb = self.spectral.score(audio, sample_rate)
      note = f"fallback_spectral; primary_error={primary_error}"
      return ChunkVerdict(
        synthetic_pct=fb.synthetic_pct,
        confidence_pct=fb.confidence_pct * 0.9,
        source=DetectorSource.SPECTRAL,
        rms_db=fb.rms_db,
        note=note,
      )

    return ChunkVerdict(
      synthetic_pct=50.0,
      confidence_pct=10.0,
      source=DetectorSource.SAFE,
      rms_db=primary.rms_db if primary else -80.0,
      note=primary_error or "no_detector",
    )
