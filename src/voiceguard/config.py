from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    chunk_samples: int = 64600
    hop_samples: int = 12000
    overlap_ratio: float = 0.5
    min_rms_db: float = -45.0


@dataclass
class DetectionConfig:
    alert_threshold: float = 72.0
    uncertain_band: float = 12.0
    ema_alpha: float = 0.35
    consecutive_alert_chunks: int = 2


@dataclass
class ModelsConfig:
    rawnet_weights: Path = field(default_factory=lambda: ROOT / "weights" / "rawnet2_asvspoof.pth")
    onnx_path: Path = field(default_factory=lambda: ROOT / "weights" / "rawnet2.onnx")
    prefer_onnx: bool = True
    device: str = "cpu"


@dataclass
class FallbackConfig:
    enable_spectral: bool = True
    primary_min_confidence: float = 0.55


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    fallback: FallbackConfig = field(default_factory=FallbackConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge_dict(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path | None = None) -> AppConfig:
    path = path or (ROOT / "config.yaml")
    data: dict[str, Any] = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

    models = data.get("models", {})
    for key in ("rawnet_weights", "onnx_path"):
        if key in models:
            models[key] = Path(models[key])
            if not models[key].is_absolute():
                models[key] = ROOT / models[key]

    return AppConfig(
        audio=AudioConfig(**data.get("audio", {})),
        detection=DetectionConfig(**data.get("detection", {})),
        models=ModelsConfig(**models),
        fallback=FallbackConfig(**data.get("fallback", {})),
        server=ServerConfig(**data.get("server", {})),
    )
