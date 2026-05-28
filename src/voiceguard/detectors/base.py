from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np


class DetectorSource(str, Enum):
  RAWNET2 = "rawnet2"
  ONNX = "onnx"
  SPECTRAL = "spectral"
  ENSEMBLE = "ensemble"
  SAFE = "safe"


@dataclass(frozen=True)
class ChunkVerdict:
  """Per-chunk detection output."""

  synthetic_pct: float  # 0-100: likelihood audio is AI/synthetic
  confidence_pct: float  # 0-100: trust in this reading
  source: DetectorSource
  rms_db: float
  note: str = ""


class Detector(Protocol):
  name: str

  def score(self, audio: np.ndarray, sample_rate: int) -> ChunkVerdict: ...
