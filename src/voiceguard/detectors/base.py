"""Common detector interfaces and verdict types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

import numpy as np


class DetectorSource(str, Enum):
  SPECTRA_AASIST3 = "spectra_aasist3"
  WAV2VEC2_AD = "wav2vec2_ad"
  RAWNET2 = "rawnet2"
  ONNX = "onnx"
  SPECTRAL = "spectral"
  ENSEMBLE = "ensemble"
  SAFE = "safe"


@dataclass(frozen=True)
class ChunkVerdict:
  """Per-chunk anti-spoofing verdict."""

  synthetic_pct: float  # 0-100: estimated likelihood audio is AI/synthetic
  confidence_pct: float  # 0-100: calibrated trust in this reading
  source: DetectorSource
  rms_db: float
  note: str = ""
  model_scores: dict[str, float] = field(default_factory=dict)
  speech_ratio: float = 1.0
  agreement_pct: float | None = None


class Detector(Protocol):
  name: str
  available: bool

  def score(self, audio: np.ndarray, sample_rate: int) -> ChunkVerdict: ...
