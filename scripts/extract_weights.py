#!/usr/bin/env python3
"""Convert training checkpoint (hw_5 format) to a plain state_dict for VoiceGuard."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

# Stub modules referenced by the HSE training checkpoint pickle
hw5 = types.ModuleType("hw_5")
hw5_utils = types.ModuleType("hw_5.utils")
hw5_parse = types.ModuleType("hw_5.utils.parse_config")


class ConfigParser:  # noqa: D101 - pickle stub
  pass


hw5_parse.ConfigParser = ConfigParser
hw5_utils.parse_config = hw5_parse
hw5.utils = hw5_utils
sys.modules["hw_5"] = hw5
sys.modules["hw_5.utils"] = hw5_utils
sys.modules["hw_5.utils.parse_config"] = hw5_parse

from voiceguard.models.rawnet2 import build_rawnet2  # noqa: E402

CKPT = ROOT / "weights" / "rawnet2_asvspoof.pth"
OUT = ROOT / "weights" / "rawnet2_state_dict.pth"


def extract_state(blob: object) -> dict:
  if isinstance(blob, dict):
    if "state_dict" in blob:
      return blob["state_dict"]
    if any(k.startswith("model.") for k in blob):
      return {
        k.split("model._model.")[-1].split("model.")[-1]: v
        for k, v in blob.items()
        if k.startswith("model.")
      }
  if hasattr(blob, "state_dict"):
    return blob.state_dict()
  raise TypeError("Cannot extract state_dict from checkpoint")


def main() -> None:
  if not CKPT.exists():
    print(f"Missing {CKPT} — run download_weights.py first")
    sys.exit(1)

  blob = torch.load(CKPT, map_location="cpu", weights_only=False)
  state = extract_state(blob)
  model = build_rawnet2("cpu")
  missing, unexpected = model.load_state_dict(state, strict=False)
  print(f"missing={len(missing)} unexpected={len(unexpected)}")
  torch.save(model.state_dict(), OUT)
  print(f"Saved clean weights → {OUT}")


if __name__ == "__main__":
  main()
