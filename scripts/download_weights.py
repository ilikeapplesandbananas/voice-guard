#!/usr/bin/env python3
"""Download official ASVspoof 2021 RawNet2 pretrained weights."""

from __future__ import annotations

import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights" / "rawnet2_asvspoof.pth"
ZIP_URL = "https://www.asvspoof.org/asvspoof2021/pre_trained_DF_RawNet2.zip"
ZIP_PATH = ROOT / "weights" / "pre_trained_DF_RawNet2.zip"


def main() -> None:
  WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
  if WEIGHTS.exists():
    print(f"Weights already exist: {WEIGHTS}")
    return

  print("Downloading official ASVspoof 2021 RawNet2 weights...")
  ctx = ssl.create_default_context()
  try:
    data = urllib.request.urlopen(ZIP_URL, context=ctx).read()
  except ssl.SSLError:
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    data = urllib.request.urlopen(ZIP_URL, context=ctx).read()

  ZIP_PATH.write_bytes(data)
  with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    zf.extractall(WEIGHTS.parent / "pre_trained_DF_RawNet2")

  src = WEIGHTS.parent / "pre_trained_DF_RawNet2" / "pre_trained_DF_RawNet2.pth"
  if not src.exists():
    print("Expected .pth inside zip; found:", list((WEIGHTS.parent / "pre_trained_DF_RawNet2").glob("*")))
    sys.exit(1)

  src.replace(WEIGHTS)
  print(f"Saved to {WEIGHTS}")
  print("Optional: python scripts/export_onnx.py")


if __name__ == "__main__":
  main()
