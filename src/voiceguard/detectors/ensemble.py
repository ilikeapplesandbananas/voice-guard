"""Multi-model verified Hugging Face ONNX ensemble with strict silence/VAD gating."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from voiceguard.config import AppConfig
from voiceguard.detectors.base import ChunkVerdict, DetectorSource
from voiceguard.detectors.hf_onnx import SpectraAASIST3Detector, Wav2Vec2AntiDeepfakeDetector
from voiceguard.detectors.rawnet import RawNet2Detector
from voiceguard.detectors.spectral import SpectralFallbackDetector
from voiceguard.features.preprocess import resample_mono, rms_db, speech_activity_score
from voiceguard.security import IntegrityError

logger = logging.getLogger(__name__)


class FallbackDetectorChain:
  """
  Detection order:
  1. Raw RMS silence gate + lightweight spectral VAD (returns SAFE immediately).
  2. Verified Hugging Face ONNX ensemble:
     - Spectra-AASIST3 INT8 (XLS-R-300M + KAN-AASIST3)
     - Wav2Vec2-Small-AntiDeepfake (NII Yamagishi Lab, RawBoost)
     - Optional legacy RawNet2 (opt-in only)
  3. Low-confidence SpectralFallbackDetector ONLY if zero neural models are available.
  """

  def __init__(self, cfg: AppConfig) -> None:
    self.cfg = cfg
    self.spectral = SpectralFallbackDetector()
    self._models: list[tuple[str, Any, float]] = []
    self._warnings: list[str] = []
    self._integrity_error: str | None = None
    self._load_models()

  def _load_models(self) -> None:
    mcfg = self.cfg.models
    if mcfg.enable_spectra:
      try:
        det = SpectraAASIST3Detector(self.cfg, mcfg.spectra_onnx)
        if det.available:
          self._models.append((det.name, det, max(mcfg.spectra_weight, 0.0)))
        else:
          self._warnings.append(f"spectra_aasist3 unavailable: {det.error}")
      except IntegrityError as exc:
        self._integrity_error = str(exc)
        self._warnings.append(str(exc))

    if mcfg.enable_wav2vec2:
      try:
        det = Wav2Vec2AntiDeepfakeDetector(self.cfg, mcfg.wav2vec2_onnx)
        if det.available:
          self._models.append((det.name, det, max(mcfg.wav2vec2_weight, 0.0)))
        else:
          self._warnings.append(f"wav2vec2_ad unavailable: {det.error}")
      except IntegrityError as exc:
        self._integrity_error = str(exc)
        self._warnings.append(str(exc))

    if mcfg.enable_rawnet2:
      try:
        det = RawNet2Detector(self.cfg)
        if det.available:
          self._models.append((det.name, det, 0.25))
        else:
          self._warnings.append(f"rawnet2 unavailable: {det.error}")
      except IntegrityError as exc:
        self._integrity_error = str(exc)
        self._warnings.append(str(exc))

    if not self._models:
      self._warnings.append("no_neural_models_loaded_running_spectral_fallback")
      logger.warning("No verified neural models loaded — run: python scripts/download_weights.py")

  @property
  def has_neural_models(self) -> bool:
    return len(self._models) > 0

  @property
  def integrity_verified(self) -> bool:
    if self._integrity_error:
      return False
    if not self._models:
      return False
    return all(getattr(det, "integrity_verified", False) for _, det, _ in self._models)

  def status(self) -> dict[str, Any]:
    active_models = [name for name, _, _ in self._models]
    if self._integrity_error:
      state = "tampered"
    elif self._models:
      state = "ok"
    else:
      state = "degraded"
    return {
      "status": state,
      "models": active_models,
      "integrity_verified": self.integrity_verified,
      "warnings": list(self._warnings),
    }

  def score(self, audio: np.ndarray, sample_rate: int) -> ChunkVerdict:
    # 1. Resample once and gate silence / non-speech on RAW unnormalized audio.
    resampled = resample_mono(audio, sample_rate, self.cfg.audio.sample_rate)
    db = rms_db(resampled)
    if db < self.cfg.audio.min_rms_db:
      return ChunkVerdict(
        synthetic_pct=50.0,
        confidence_pct=15.0,
        source=DetectorSource.SAFE,
        rms_db=db,
        speech_ratio=0.0,
        note="silence_gate",
      )

    speech_ratio, is_speech = speech_activity_score(
      resampled,
      sample_rate=self.cfg.audio.sample_rate,
      min_rms_db=self.cfg.audio.min_rms_db,
      min_speech_ratio=self.cfg.audio.vad_min_speech_ratio,
    )
    if not is_speech:
      return ChunkVerdict(
        synthetic_pct=50.0,
        confidence_pct=18.0,
        source=DetectorSource.SAFE,
        rms_db=db,
        speech_ratio=speech_ratio,
        note="no_speech_vad",
      )

    # 2. Run all active verified neural detectors.
    verdicts: list[tuple[str, ChunkVerdict, float]] = []
    errors: list[str] = []
    for name, det, weight in self._models:
      try:
        v = det.score(resampled, self.cfg.audio.sample_rate)
        verdicts.append((name, v, weight))
      except Exception as exc:  # noqa: BLE001
        logger.warning("Detector %s failed on chunk: %s", name, exc)
        errors.append(f"{name}:{type(exc).__name__}")

    if verdicts:
      total_w = sum(w for _, _, w in verdicts)
      if total_w <= 0.0:
        weights = [1.0 / len(verdicts)] * len(verdicts)
      else:
        weights = [w / total_w for _, _, w in verdicts]

      model_scores: dict[str, float] = {}
      fused_synth = 0.0
      for (name, v, _), w in zip(verdicts, weights, strict=True):
        model_scores[name] = round(v.synthetic_pct, 1)
        fused_synth += w * v.synthetic_pct

      if len(verdicts) == 1:
        only_name, only_v, _ = verdicts[0]
        return ChunkVerdict(
          synthetic_pct=fused_synth,
          confidence_pct=only_v.confidence_pct,
          source=only_v.source,
          rms_db=db,
          speech_ratio=speech_ratio,
          model_scores=model_scores,
          agreement_pct=None,
          note=";".join(errors) if errors else f"single:{only_name}",
        )

      # Agreement-aware confidence: high when models agree strongly near 0% or 100%;
      # drops gracefully when models disagree so false alarms are suppressed.
      pcts = [v.synthetic_pct for _, v, _ in verdicts]
      spread = max(pcts) - min(pcts)
      agreement_pct = float(np.clip(100.0 - spread, 0.0, 100.0))
      extremity = min(1.0, abs(fused_synth - 50.0) / 50.0)
      confidence_pct = float(
        np.clip((0.55 * extremity + 0.45 * (agreement_pct / 100.0)) * 96.0, 20.0, 96.0)
      )
      return ChunkVerdict(
        synthetic_pct=fused_synth,
        confidence_pct=confidence_pct,
        source=DetectorSource.ENSEMBLE,
        rms_db=db,
        speech_ratio=speech_ratio,
        model_scores=model_scores,
        agreement_pct=round(agreement_pct, 1),
        note=";".join(errors) if errors else "",
      )

    # 3. Emergency fallback ONLY when no neural model is available.
    if self.cfg.fallback.enable_spectral:
      fb = self.spectral.score(resampled, self.cfg.audio.sample_rate)
      note = "no_neural_weights_spectral_only"
      if errors:
        note += ";" + ";".join(errors)
      return ChunkVerdict(
        synthetic_pct=fb.synthetic_pct,
        confidence_pct=min(45.0, fb.confidence_pct),
        source=DetectorSource.SPECTRAL,
        rms_db=db,
        speech_ratio=speech_ratio,
        model_scores=fb.model_scores,
        note=note,
      )

    return ChunkVerdict(
      synthetic_pct=50.0,
      confidence_pct=10.0,
      source=DetectorSource.SAFE,
      rms_db=db,
      speech_ratio=speech_ratio,
      note="no_detector",
    )
