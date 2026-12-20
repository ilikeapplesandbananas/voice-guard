"""Hardened legacy RawNet2 detector (safe weights_only=True, fail-closed)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from voiceguard.config import AppConfig
from voiceguard.detectors.base import ChunkVerdict, DetectorSource
from voiceguard.features.preprocess import pad_or_trim, resample_mono, rms_db
from voiceguard.models.rawnet2 import RawNet2, build_rawnet2
from voiceguard.security import IntegrityError, get_expected_sha256, verify_file_integrity

logger = logging.getLogger(__name__)


class RawNet2Detector:
  name = "rawnet2"

  def __init__(self, cfg: AppConfig) -> None:
    self.cfg = cfg
    self.sample_rate = cfg.audio.sample_rate
    self.chunk_samples = cfg.audio.chunk_samples
    self.device = torch.device(cfg.models.device)
    self._model: RawNet2 | None = None
    self._onnx = None
    self.integrity_verified = False
    self.error: str | None = None
    self._load_backend()

  def _load_checkpoint(self, path: Path) -> dict:
    """Load state_dict safely (NEVER falls back to unsafe pickle deserialization)."""
    blob = torch.load(path, map_location=self.device, weights_only=True)
    if isinstance(blob, dict):
      if "state_dict" in blob and isinstance(blob["state_dict"], dict):
        return blob["state_dict"]
      if "model" in blob and isinstance(blob["model"], dict):
        return blob["model"]
      return blob
    raise ValueError(f"Unrecognized checkpoint format: {path.name}")

  def _verify_if_enabled(self, path: Path, model_key: str) -> None:
    if not self.cfg.models.verify_integrity:
      return
    expected = get_expected_sha256(path, model_key=model_key)
    if not expected:
      logger.warning("No pinned/manifest SHA-256 found for %s — skipping strict hash check.", path.name)
      return
    ok, detail = verify_file_integrity(path, expected)
    if not ok:
      raise IntegrityError(f"Integrity verification failed for {path.name}: {detail}")
    self.integrity_verified = True

  def _load_backend(self) -> None:
    onnx_path = Path(self.cfg.models.onnx_path)
    weights = Path(self.cfg.models.rawnet_weights)

    if self.cfg.models.prefer_onnx and onnx_path.is_file():
      try:
        self._verify_if_enabled(onnx_path, model_key="rawnet2_onnx")
        import onnxruntime as ort

        self._onnx = ort.InferenceSession(
          str(onnx_path),
          providers=["CPUExecutionProvider"],
        )
        logger.info("Loaded ONNX RawNet2 from %s", onnx_path.name)
        return
      except Exception as exc:  # noqa: BLE001
        self.error = str(exc)
        logger.warning("RawNet2 ONNX load failed: %s", exc)

    if not weights.is_file():
      self.error = "weights_missing"
      logger.info("Legacy RawNet2 weights not found at %s (fail-closed).", weights.name)
      return

    try:
      self._verify_if_enabled(weights, model_key="rawnet2")
      model = build_rawnet2(str(self.device), asvspoof_compat=True)
      state = self._load_checkpoint(weights)
      missing, unexpected = model.load_state_dict(state, strict=False)
      # Only SincConv precomputed buffer may be absent from older checkpoints.
      bad_missing = [k for k in missing if "Sinc_conv.filters" not in k]
      if bad_missing or unexpected:
        raise RuntimeError(
          f"RawNet2 checkpoint mismatch: missing={len(bad_missing)} unexpected={len(unexpected)}"
        )
      self._model = model.to(self.device).eval()
      logger.info("Loaded verified RawNet2 weights from %s", weights.name)
    except Exception as exc:  # noqa: BLE001
      self.error = str(exc)
      self._model = None
      logger.warning("Failed to load RawNet2 weights safely: %s", exc)

  @property
  def available(self) -> bool:
    return self._onnx is not None or self._model is not None

  def score(self, audio: np.ndarray, sample_rate: int) -> ChunkVerdict:
    if not self.available:
      raise RuntimeError(self.error or "rawnet2_unavailable")

    audio = resample_mono(audio, sample_rate, self.sample_rate)
    db = rms_db(audio)
    if db < self.cfg.audio.min_rms_db:
      return ChunkVerdict(
        synthetic_pct=50.0,
        confidence_pct=15.0,
        source=DetectorSource.SAFE,
        rms_db=db,
        note="silence_gate",
      )

    # Match ASVspoof training preprocessing: NO peak normalization.
    window = pad_or_trim(audio, self.chunk_samples)
    if self._onnx is not None:
      inp = window.reshape(1, -1).astype(np.float32)
      input_name = self._onnx.get_inputs()[0].name
      log_probs = self._onnx.run(None, {input_name: inp})[0]
      spoof_p = float(np.exp(log_probs)[0, 0])
      source = DetectorSource.ONNX
    else:
      assert self._model is not None
      tensor = torch.from_numpy(window).unsqueeze(0).to(self.device)
      spoof_p = self._model.spoof_probability(tensor)
      source = DetectorSource.RAWNET2

    spoof_p = float(np.clip(spoof_p, 0.0, 1.0))
    synthetic_pct = spoof_p * 100.0
    confidence_pct = float(min(92.0, abs(spoof_p - 0.5) * 184.0))
    return ChunkVerdict(
      synthetic_pct=synthetic_pct,
      confidence_pct=confidence_pct,
      source=source,
      rms_db=db,
      model_scores={"rawnet2": round(synthetic_pct, 1)},
    )
