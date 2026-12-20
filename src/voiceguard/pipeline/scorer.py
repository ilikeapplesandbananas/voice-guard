"""Session-level scoring with cold-start-aware EMA smoothing and alert logic."""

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
  rms_db: float = -80.0
  speech_ratio: float = 0.0
  model_scores: dict[str, float] = field(default_factory=dict)
  agreement_pct: float | None = None
  note: str = ""
  timestamp: float = field(default_factory=time)


class SessionScorer:
  def __init__(self, cfg: AppConfig) -> None:
    self.cfg = cfg
    self._initialized = False
    self._ema_synthetic = 50.0
    self._ema_confidence = 0.0
    self._suspicious_streak = 0

  def reset(self) -> None:
    self._initialized = False
    self._ema_synthetic = 50.0
    self._ema_confidence = 0.0
    self._suspicious_streak = 0

  def update(self, verdict: ChunkVerdict, chunk_index: int, latency_ms: float) -> SessionScore:
    det = self.cfg.detection
    alpha = det.ema_alpha
    threshold = det.alert_threshold
    band = det.uncertain_band

    if verdict.source == DetectorSource.SAFE:
      # Silence / non-speech pauses: do NOT pull synthetic score toward 50%
      # and do NOT advance suspicious alert streak.
      if self._initialized:
        self._ema_confidence = max(10.0, self._ema_confidence * 0.85)
      else:
        self._ema_synthetic = verdict.synthetic_pct
        self._ema_confidence = verdict.confidence_pct
      return SessionScore(
        synthetic_pct=round(self._ema_synthetic, 1),
        confidence_pct=round(self._ema_confidence, 1),
        risk=RiskLevel.UNCERTAIN,
        source=verdict.source,
        alert=False,
        chunk_index=chunk_index,
        latency_ms=round(latency_ms, 1),
        rms_db=round(verdict.rms_db, 1),
        speech_ratio=round(verdict.speech_ratio, 3),
        model_scores=dict(verdict.model_scores),
        agreement_pct=verdict.agreement_pct,
        note=verdict.note,
      )

    if not self._initialized:
      # Seed EMA directly from the first real speech verdict to avoid sluggish cold-start.
      self._ema_synthetic = verdict.synthetic_pct
      self._ema_confidence = verdict.confidence_pct
      self._initialized = True
    else:
      self._ema_synthetic = alpha * verdict.synthetic_pct + (1.0 - alpha) * self._ema_synthetic
      self._ema_confidence = alpha * verdict.confidence_pct + (1.0 - alpha) * self._ema_confidence

    if self._ema_confidence < 30.0:
      risk = RiskLevel.UNCERTAIN
    elif self._ema_synthetic >= threshold:
      risk = RiskLevel.HIGH
    elif self._ema_synthetic >= threshold - band:
      risk = RiskLevel.MEDIUM
    else:
      risk = RiskLevel.LOW

    if risk == RiskLevel.HIGH:
      self._suspicious_streak += 1
    elif risk == RiskLevel.UNCERTAIN:
      # Do not increment or falsely trigger on uncertain readings.
      self._suspicious_streak = 0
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
      latency_ms=round(latency_ms, 1),
      rms_db=round(verdict.rms_db, 1),
      speech_ratio=round(verdict.speech_ratio, 3),
      model_scores=dict(verdict.model_scores),
      agreement_pct=verdict.agreement_pct,
      note=verdict.note,
    )
