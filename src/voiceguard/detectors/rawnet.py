from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from voiceguard.config import AppConfig
from voiceguard.detectors.base import ChunkVerdict, DetectorSource
from voiceguard.features.preprocess import normalize_peak, pad_or_trim, rms_db
from voiceguard.models.rawnet2 import RAWNET_MODEL_CONFIG, RawNet2, build_rawnet2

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
    self._load_backend()

  def _load_checkpoint(self, path: Path) -> dict:
    """Load state_dict from plain or training-checkpoint files."""
    try:
      blob = torch.load(path, map_location=self.device, weights_only=True)
    except Exception:
      blob = torch.load(path, map_location=self.device, weights_only=False)

    if isinstance(blob, dict):
      if "state_dict" in blob:
        return blob["state_dict"]
      if "model" in blob and isinstance(blob["model"], dict):
        return blob["model"]
      # Training checkpoint: keys like "model._model.Sinc_conv..."
      if any(k.startswith("model.") for k in blob):
        return {
          k.replace("model._model.", "", 1).replace("model.", "", 1): v
          for k, v in blob.items()
          if k.startswith("model.")
        }
      return blob
    raise ValueError(f"Unrecognized checkpoint format: {path}")

  def _load_backend(self) -> None:
    onnx_path = Path(self.cfg.models.onnx_path)
    weights = Path(self.cfg.models.rawnet_weights)

    if self.cfg.models.prefer_onnx and onnx_path.exists():
      try:
        import onnxruntime as ort

        self._onnx = ort.InferenceSession(
          str(onnx_path),
          providers=["CPUExecutionProvider"],
        )
        logger.info("Loaded ONNX RawNet2 from %s", onnx_path)
        return
      except Exception as exc:  # noqa: BLE001
        logger.warning("ONNX load failed: %s", exc)

    self._model = build_rawnet2(str(self.device))
    if weights.exists():
      state = self._load_checkpoint(weights)
      missing, unexpected = self._model.load_state_dict(state, strict=False)  # Sinc filters are built in __init__
      if missing:
        logger.warning("Weight load missing keys: %d", len(missing))
      if unexpected:
        logger.warning("Weight load unexpected keys: %d", len(unexpected))
      logger.info("Loaded RawNet2 weights from %s", weights)
    else:
      logger.warning(
        "No weights at %s — run: python scripts/download_weights.py",
        weights,
      )
    self._model.to(self.device)

  @property
  def available(self) -> bool:
    return self._onnx is not None or self._model is not None

  def score(self, audio: np.ndarray, sample_rate: int) -> ChunkVerdict:
    from voiceguard.features.preprocess import resample_mono

    audio = resample_mono(audio, sample_rate, self.sample_rate)
    audio = normalize_peak(audio)
    db = rms_db(audio)
    if db < self.cfg.audio.min_rms_db:
      return ChunkVerdict(
        synthetic_pct=50.0,
        confidence_pct=15.0,
        source=DetectorSource.SAFE,
        rms_db=db,
        note="silence_or_noise_gate",
      )

    window = pad_or_trim(audio, self.chunk_samples)
    tensor = torch.tensor(window, dtype=torch.float32, device=self.device).unsqueeze(0)

    if self._onnx is not None:
      inp = tensor.cpu().numpy()
      log_probs = self._onnx.run(None, {"audio": inp})[0]
      spoof_p = float(np.exp(log_probs)[0, 0])
      source = DetectorSource.ONNX
    else:
      assert self._model is not None
      spoof_p = self._model.spoof_probability(tensor)
      source = DetectorSource.RAWNET2

    # Map probability to 0-100; confidence higher near 0/1 extremes
    synthetic_pct = spoof_p * 100.0
    confidence_pct = min(100.0, abs(spoof_p - 0.5) * 200.0)
    if not Path(self.cfg.models.rawnet_weights).exists() and self._onnx is None:
      confidence_pct *= 0.35
    return ChunkVerdict(
      synthetic_pct=synthetic_pct,
      confidence_pct=confidence_pct,
      source=source,
      rms_db=db,
    )
