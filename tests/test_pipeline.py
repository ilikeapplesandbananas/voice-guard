import pickle

import numpy as np
import pytest
import torch

from voiceguard.config import AppConfig
from voiceguard.detectors.base import ChunkVerdict, DetectorSource
from voiceguard.detectors.ensemble import FallbackDetectorChain
from voiceguard.detectors.rawnet import RawNet2Detector
from voiceguard.features.preprocess import (
  layer_norm_1d,
  pre_emphasis,
  rms_db,
  speech_activity_score,
)
from voiceguard.models.rawnet2 import build_rawnet2
from voiceguard.pipeline.scorer import RiskLevel, SessionScorer


def _voiced_test_signal(sr: int = 16000, dur: float = 4.0, amp: float = 0.25) -> np.ndarray:
  t = np.linspace(0, dur, int(sr * dur), endpoint=False)
  sig = 0.5 * np.sin(2 * np.pi * 420 * t) + 0.3 * np.sin(2 * np.pi * 840 * t)
  sig += 0.2 * np.sin(2 * np.pi * 1260 * t)
  env = 0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)
  return (amp * sig * env).astype(np.float32)


def test_silence_gate_not_routed_to_spectral():
  cfg = AppConfig()
  cfg.models.enable_spectra = False
  cfg.models.enable_wav2vec2 = False
  cfg.models.enable_rawnet2 = False
  chain = FallbackDetectorChain(cfg)

  # Very quiet noise (-70 dBFS) — previously peak-norm boosted this and routed to spectral!
  rng = np.random.default_rng(7)
  quiet_noise = (rng.standard_normal(64600) * 1e-4).astype(np.float32)
  assert rms_db(quiet_noise) < cfg.audio.min_rms_db

  verdict = chain.score(quiet_noise, 16000)
  assert verdict.source == DetectorSource.SAFE
  assert verdict.note == "silence_gate"


def test_vad_rejects_low_hum_and_accepts_speech_band():
  t = np.linspace(0, 2.0, 32000, endpoint=False)
  hum = (0.2 * np.sin(2 * np.pi * 60 * t)).astype(np.float32)
  _, hum_speech = speech_activity_score(hum, 16000)
  assert hum_speech is False

  voiced = _voiced_test_signal(16000, 2.0, amp=0.2)
  ratio, is_speech = speech_activity_score(voiced, 16000)
  assert is_speech is True
  assert ratio > 0.5


def test_preprocess_pre_emphasis_and_layer_norm():
  x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
  pe = pre_emphasis(x, coeff=0.97)
  assert pe[0] == pytest.approx(1.0)
  assert pe[1] == pytest.approx(2.0 - 0.97 * 1.0)

  ln = layer_norm_1d(x)
  assert np.mean(ln) == pytest.approx(0.0, abs=1e-5)
  assert np.std(ln) == pytest.approx(1.0, abs=1e-3)


def test_scorer_cold_start_and_silence_hold():
  cfg = AppConfig()
  cfg.detection.alert_threshold = 70.0
  cfg.detection.consecutive_alert_chunks = 2
  scorer = SessionScorer(cfg)

  # First strong fake chunk seeds EMA immediately (no sluggish drag from 50%)
  s1 = scorer.update(
    ChunkVerdict(95.0, 90.0, DetectorSource.ENSEMBLE, -18.0), chunk_index=0, latency_ms=100
  )
  assert s1.synthetic_pct == 95.0
  assert s1.risk == RiskLevel.HIGH
  assert s1.alert is False  # Needs 2 consecutive HIGH chunks

  # Silence pause holds synthetic_pct instead of pulling it down toward 50%
  sp = scorer.update(
    ChunkVerdict(50.0, 15.0, DetectorSource.SAFE, -65.0), chunk_index=1, latency_ms=1
  )
  assert sp.synthetic_pct == 95.0
  assert sp.risk == RiskLevel.UNCERTAIN
  assert sp.alert is False

  # Second HIGH chunk triggers alert!
  s2 = scorer.update(
    ChunkVerdict(92.0, 88.0, DetectorSource.ENSEMBLE, -19.0), chunk_index=2, latency_ms=95
  )
  assert s2.risk == RiskLevel.HIGH
  assert s2.alert is True


def test_scorer_uncertain_never_triggers_alert():
  cfg = AppConfig()
  cfg.detection.consecutive_alert_chunks = 1
  scorer = SessionScorer(cfg)
  s = scorer.update(
    ChunkVerdict(95.0, 20.0, DetectorSource.SPECTRAL, -20.0), chunk_index=0, latency_ms=10
  )
  assert s.risk == RiskLevel.UNCERTAIN
  assert s.alert is False


def test_rawnet2_asvspoof_compat_forward_and_no_pickle_fallback(tmp_path):
  model = build_rawnet2("cpu", asvspoof_compat=True)
  x = torch.randn(1, 64600)
  out = model(x)
  assert out.shape == (1, 2)
  assert torch.isfinite(out).all()

  # Create a pickle payload that weights_only=True MUST refuse (never execute!)
  class Evil:
    def __reduce__(self):
      return (eval, ("1+1",))

  bad_pth = tmp_path / "bad.pth"
  bad_pth.write_bytes(pickle.dumps(Evil()))

  cfg = AppConfig()
  cfg.models.rawnet_weights = bad_pth
  cfg.models.onnx_path = tmp_path / "nonexistent.onnx"
  cfg.models.verify_integrity = False
  det = RawNet2Detector(cfg)
  assert det.available is False  # Failed closed, refused unsafe pickle!


def test_rawnet2_missing_weights_fails_closed(tmp_path):
  cfg = AppConfig()
  cfg.models.rawnet_weights = tmp_path / "missing.pth"
  cfg.models.onnx_path = tmp_path / "missing.onnx"
  det = RawNet2Detector(cfg)
  assert det.available is False
