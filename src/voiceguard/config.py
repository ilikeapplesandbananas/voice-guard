"""Validated configuration loader for VoiceGuard."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _resolve_root() -> Path:
  """Locate project root cleanly for editable, wheel, and CWD invocations."""
  env_cfg = os.environ.get("VOICEGUARD_CONFIG")
  if env_cfg:
    cfg_path = Path(env_cfg).resolve()
    if cfg_path.is_file():
      return cfg_path.parent
  cwd_cfg = Path.cwd() / "config.yaml"
  if cwd_cfg.is_file():
    return Path.cwd().resolve()
  pkg_root = Path(__file__).resolve().parents[2]
  if (pkg_root / "config.yaml").is_file() or (pkg_root / "pyproject.toml").is_file():
    return pkg_root
  return Path.cwd().resolve()


ROOT = _resolve_root()


@dataclass
class AudioConfig:
  sample_rate: int = 16000
  chunk_samples: int = 64600
  hop_samples: int = 12000
  min_rms_db: float = -42.0
  vad_min_speech_ratio: float = 0.15

  def __post_init__(self) -> None:
    if self.sample_rate < 8000 or self.sample_rate > 96000:
      raise ValueError(f"sample_rate out of range: {self.sample_rate}")
    if self.chunk_samples < self.sample_rate // 2:
      raise ValueError(f"chunk_samples too small: {self.chunk_samples}")
    if self.hop_samples <= 0 or self.hop_samples > self.chunk_samples:
      raise ValueError(
        f"hop_samples must be in (0, chunk_samples={self.chunk_samples}], got {self.hop_samples}"
      )
    if self.min_rms_db >= 0.0 or self.min_rms_db < -120.0:
      raise ValueError(f"min_rms_db must be in [-120, 0), got {self.min_rms_db}")
    if not (0.0 <= self.vad_min_speech_ratio <= 1.0):
      raise ValueError(f"vad_min_speech_ratio must be in [0, 1], got {self.vad_min_speech_ratio}")


@dataclass
class DetectionConfig:
  alert_threshold: float = 70.0
  uncertain_band: float = 12.0
  ema_alpha: float = 0.45
  consecutive_alert_chunks: int = 2

  def __post_init__(self) -> None:
    if not (1.0 <= self.alert_threshold <= 99.0):
      raise ValueError(f"alert_threshold must be in [1, 99], got {self.alert_threshold}")
    if not (0.0 <= self.uncertain_band <= 50.0):
      raise ValueError(f"uncertain_band must be in [0, 50], got {self.uncertain_band}")
    if not (0.0 < self.ema_alpha <= 1.0):
      raise ValueError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}")
    if self.consecutive_alert_chunks < 1:
      raise ValueError(f"consecutive_alert_chunks must be >= 1, got {self.consecutive_alert_chunks}")


@dataclass
class ModelsConfig:
  spectra_onnx: Path = field(default_factory=lambda: ROOT / "weights" / "spectra_aasist3_int8.onnx")
  wav2vec2_onnx: Path = field(default_factory=lambda: ROOT / "weights" / "wav2vec2_antideepfake.onnx")
  enable_spectra: bool = True
  enable_wav2vec2: bool = True
  spectra_weight: float = 0.60
  wav2vec2_weight: float = 0.40
  enable_rawnet2: bool = False
  rawnet_weights: Path = field(default_factory=lambda: ROOT / "weights" / "rawnet2_asvspoof.pth")
  onnx_path: Path = field(default_factory=lambda: ROOT / "weights" / "rawnet2.onnx")
  prefer_onnx: bool = True
  device: str = "cpu"
  verify_integrity: bool = True

  def __post_init__(self) -> None:
    self.spectra_onnx = Path(self.spectra_onnx)
    self.wav2vec2_onnx = Path(self.wav2vec2_onnx)
    self.rawnet_weights = Path(self.rawnet_weights)
    self.onnx_path = Path(self.onnx_path)
    if self.spectra_weight < 0.0 or self.wav2vec2_weight < 0.0:
      raise ValueError("Ensemble model weights must be non-negative")
    if self.device not in {"cpu", "cuda", "mps"}:
      raise ValueError(f"Unsupported device: {self.device}")


@dataclass
class FallbackConfig:
  enable_spectral: bool = True
  primary_min_confidence: float = 0.55

  def __post_init__(self) -> None:
    if not (0.0 <= self.primary_min_confidence <= 1.0):
      raise ValueError(f"primary_min_confidence must be in [0, 1], got {self.primary_min_confidence}")


@dataclass
class ServerConfig:
  host: str = "127.0.0.1"
  port: int = 8765
  max_upload_mb: int = 25

  def __post_init__(self) -> None:
    if not (1 <= self.port <= 65535):
      raise ValueError(f"port must be in [1, 65535], got {self.port}")
    if not (1 <= self.max_upload_mb <= 200):
      raise ValueError(f"max_upload_mb must be in [1, 200], got {self.max_upload_mb}")


@dataclass
class AppConfig:
  audio: AudioConfig = field(default_factory=AudioConfig)
  detection: DetectionConfig = field(default_factory=DetectionConfig)
  models: ModelsConfig = field(default_factory=ModelsConfig)
  fallback: FallbackConfig = field(default_factory=FallbackConfig)
  server: ServerConfig = field(default_factory=ServerConfig)


def load_config(path: Path | None = None) -> AppConfig:
  """Load and validate configuration from YAML."""
  if path is None:
    env_cfg = os.environ.get("VOICEGUARD_CONFIG")
    if env_cfg:
      path = Path(env_cfg).resolve()
    else:
      root = _resolve_root()
      path = root / "config.yaml"
  else:
    path = Path(path).resolve()

  base_dir = path.parent if path.is_file() else _resolve_root()
  data: dict[str, Any] = {}
  if path.is_file():
    with path.open(encoding="utf-8") as fh:
      loaded = yaml.safe_load(fh)
      if loaded is not None:
        if not isinstance(loaded, dict):
          raise ValueError(f"Config file must be a YAML mapping: {path}")
        data = loaded

  models = dict(data.get("models") or {})
  for key in ("spectra_onnx", "wav2vec2_onnx", "rawnet_weights", "onnx_path"):
    if key in models:
      p = Path(models[key])
      models[key] = p if p.is_absolute() else (base_dir / p)

  return AppConfig(
    audio=AudioConfig(**(data.get("audio") or {})),
    detection=DetectionConfig(**(data.get("detection") or {})),
    models=ModelsConfig(**models),
    fallback=FallbackConfig(**(data.get("fallback") or {})),
    server=ServerConfig(**(data.get("server") or {})),
  )
