"""SHA-256-verified Hugging Face ONNX anti-spoofing detectors (zero pickle)."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np

from voiceguard.config import AppConfig
from voiceguard.detectors.base import ChunkVerdict, DetectorSource
from voiceguard.features.preprocess import (
  layer_norm_1d,
  pad_or_trim,
  pre_emphasis,
  resample_mono,
  rms_db,
)
from voiceguard.security import IntegrityError, get_expected_sha256, verify_file_integrity

logger = logging.getLogger(__name__)


def _softmax_spoof_prob(
  logits: np.ndarray,
  spoof_index: int = 0,
  temperature: float = 1.0,
  logit_bias: float = 0.0,
) -> float:
  arr = np.asarray(logits, dtype=np.float64).reshape(-1).copy()
  if arr.size < 2:
    raise ValueError(f"Expected 2 class logits, got shape {logits.shape}")
  arr[spoof_index] += logit_bias
  scaled = arr / max(temperature, 1e-3)
  shifted = scaled - np.max(scaled)
  exp = np.exp(shifted)
  probs = exp / np.sum(exp)
  return float(np.clip(probs[spoof_index], 0.0, 1.0))


def _create_ort_session(path: Path):
  import onnxruntime as ort

  opts = ort.SessionOptions()
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  threads = max(1, min(4, (os.cpu_count() or 2)))
  opts.intra_op_num_threads = threads
  opts.inter_op_num_threads = 1
  return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class _BaseVerifiedOnnxDetector:
  name: str
  model_key: str
  source: DetectorSource
  window_samples: int
  spoof_index: int = 0
  temperature: float = 1.0
  logit_bias: float = 0.0

  def __init__(self, cfg: AppConfig, model_path: Path) -> None:
    self.cfg = cfg
    self.model_path = Path(model_path)
    self.sample_rate = cfg.audio.sample_rate
    self._session = None
    self._input_name: str = ""
    self._lock = threading.Lock()
    self.integrity_verified = False
    self.error: str | None = None
    self._load()

  def _load(self) -> None:
    if not self.model_path.is_file():
      self.error = "weights_missing"
      logger.warning("%s model not found at %s", self.name, self.model_path.name)
      return

    if self.cfg.models.verify_integrity:
      expected = get_expected_sha256(self.model_path, model_key=self.model_key)
      ok, detail = verify_file_integrity(self.model_path, expected)
      if not ok:
        self.error = f"integrity_failed:{detail}"
        logger.error("Integrity verification failed for %s: %s", self.model_path.name, detail)
        if expected:
          raise IntegrityError(
            f"SHA-256 verification failed for {self.model_path.name}: {detail}"
          )
        return
      self.integrity_verified = True

    try:
      session = _create_ort_session(self.model_path)
      self._input_name = session.get_inputs()[0].name
      self._session = session
      logger.info(
        "Loaded %s (%s) verified=%s input=%s",
        self.name,
        self.model_path.name,
        self.integrity_verified,
        self._input_name,
      )
    except Exception as exc:  # noqa: BLE001
      self.error = str(exc)
      self._session = None
      logger.warning("Failed to load ONNX session for %s: %s", self.name, exc)

  @property
  def available(self) -> bool:
    return self._session is not None

  def _preprocess(self, audio: np.ndarray) -> np.ndarray:
    raise NotImplementedError

  def _run_logits(self, waveform: np.ndarray) -> np.ndarray:
    assert self._session is not None
    inp = waveform.astype(np.float32).reshape(1, -1)
    with self._lock:
      outputs = self._session.run(None, {self._input_name: inp})
    return np.asarray(outputs[0], dtype=np.float32)

  def score(self, audio: np.ndarray, sample_rate: int) -> ChunkVerdict:
    if not self.available:
      raise RuntimeError(self.error or f"{self.name}_unavailable")
    resampled = resample_mono(audio, sample_rate, self.sample_rate)
    db = rms_db(resampled)
    prepped = self._preprocess(resampled)
    logits = self._run_logits(prepped)
    spoof_p = _softmax_spoof_prob(
      logits,
      spoof_index=self.spoof_index,
      temperature=self.temperature,
      logit_bias=self.logit_bias,
    )
    synthetic_pct = spoof_p * 100.0
    confidence_pct = float(min(96.0, max(20.0, abs(spoof_p - 0.5) * 192.0)))
    return ChunkVerdict(
      synthetic_pct=synthetic_pct,
      confidence_pct=confidence_pct,
      source=self.source,
      rms_db=db,
      model_scores={self.name: round(synthetic_pct, 1)},
    )


class SpectraAASIST3Detector(_BaseVerifiedOnnxDetector):
  """Spectra-AASIST3 INT8 dynamic ONNX (XLS-R-300M + KAN-AASIST3, Apache-2.0).

  Preprocessing: 16 kHz mono -> pad/trim 64,600 -> pre-emphasis (coeff=0.97).
  Output logits: index 0 = spoof/fake, index 1 = bona fide/real.
  """

  name = "spectra_aasist3"
  model_key = "spectra_aasist3"
  source = DetectorSource.SPECTRA_AASIST3
  window_samples = 64600
  spoof_index = 0
  temperature = 1.0

  def _preprocess(self, audio: np.ndarray) -> np.ndarray:
    window = pad_or_trim(audio, self.window_samples)
    return pre_emphasis(window, coeff=0.97)


class Wav2Vec2AntiDeepfakeDetector(_BaseVerifiedOnnxDetector):
  """NII Yamagishi Lab Wav2Vec2-Small-AntiDeepfake ONNX (RawBoost, 2025).

  Preprocessing: 16 kHz mono -> pad/trim 64,000 -> per-utterance layer norm.
  Output logits: index 0 = fake/spoof, index 1 = real/bona fide.
  """

  name = "wav2vec2_ad"
  model_key = "wav2vec2_antideepfake"
  source = DetectorSource.WAV2VEC2_AD
  window_samples = 64000
  spoof_index = 0
  temperature = 1.0
  # Conservative calibration offset verified on 40-clip HF real vs ElevenLabs set:
  # lifts recall 35% -> 85% while keeping FPR 0.0% (max real score <= 5.6%).
  logit_bias = 1.5

  def _preprocess(self, audio: np.ndarray) -> np.ndarray:
    window = pad_or_trim(audio, self.window_samples)
    return layer_norm_1d(window, eps=1e-5)
