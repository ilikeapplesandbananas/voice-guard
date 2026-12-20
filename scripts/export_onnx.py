#!/usr/bin/env python3
"""Export RawNet2 to ONNX for faster CPU inference."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceguard.config import load_config  # noqa: E402
from voiceguard.models.rawnet2 import build_rawnet2  # noqa: E402

cfg = load_config()
weights = Path(cfg.models.rawnet_weights)
onnx_path = Path(cfg.models.onnx_path)
onnx_path.parent.mkdir(parents=True, exist_ok=True)

if not weights.exists():
  print("Run scripts/download_weights.py first")
  sys.exit(1)

model = build_rawnet2("cpu")
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)
model.eval()

dummy = torch.randn(1, cfg.audio.chunk_samples)
torch.onnx.export(
  model,
  dummy,
  str(onnx_path),
  input_names=["audio"],
  output_names=["log_probs"],
  dynamic_axes={"audio": {0: "batch"}, "log_probs": {0: "batch"}},
  opset_version=18,
  dynamo=False,
)
print(f"Exported ONNX to {onnx_path}")
