"""Session-level scoring with EMA smoothing and alert logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from time import time

from voiceguard.config import AppConfig
from voiceguard.detectors.base import ChunkVerdict, DetectorSource


class RiskLevel(str, Enum):
  LOW = "low"
  MEDIUM = "medium"
  HIGH = "high"
  UNCERTAIN = "uncertain"


@dataclass
class SessionScore:
  synthetic_pct: float
  confidence_pct: float
  risk: RiskLevel
  source: DetectorSource
  alert: bool
  chunk_index: int
  latency_ms: float
  note: str = ""
  timestamp: float = field(default_factory=time)


class SessionScorer:
  def __init__(self, cfg: AppConfig) -> None:
    self.cfg = cfg
    self._ema_synthetic = 50.0
    self._ema_confidence = 0.0
    self._suspicious_streak = 0

  def update(self, verdict: ChunkVerdict, chunk_index: int, latency_ms: float) -> SessionScore:
    alpha = self.cfg.detection.ema_alpha
    self._ema_synthetic = alpha * verdict.synthetic_pct + (1 - alpha) * self._ema_synthetic
    self._ema_confidence = alpha * verdict.confidence_pct + (1 - alpha) * self._ema_confidence

    det = self.cfg.detection
    threshold = det.alert_threshold
    band = det.uncertain_band

    if self._ema_confidence < 30:
      risk = RiskLevel.UNCERTAIN
    elif self._ema_synthetic >= threshold:
      risk = RiskLevel.HIGH
    elif self._ema_synthetic >= threshold - band:
      risk = RiskLevel.MEDIUM
    else:
      risk = RiskLevel.LOW

    if self._ema_synthetic >= threshold:
      self._suspicious_streak += 1
    else:
      self._suspicious_streak = 0

    alert = self._suspicious_streak >= det.consecutive_alert_chunks and risk == RiskLevel.HIGH

    return SessionScore(
      synthetic_pct=round(self._ema_synthetic, 1),
      confidence_pct=round(self._ema_confidence, 1),
      risk=risk,
      source=verdict.source,
      alert=alert,
      chunk_index=chunk_index,
      latency_ms=latency_ms,
      note=verdict.note,
    )
