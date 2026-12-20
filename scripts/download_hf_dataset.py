#!/usr/bin/env python3
"""Download a balanced real vs AI-voice evaluation/fine-tuning set from Hugging Face.

Source dataset: garystafford/deepfake-audio-detection (CC-BY-4.0)
Strict TLS only; safe basename extraction into data/real/ and data/fake/.
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_REPO = "garystafford/deepfake-audio-detection"
TREE_API = f"https://huggingface.co/api/datasets/{DATASET_REPO}/tree/main"
RAW_BASE = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main"
ALLOWED_EXT = {".flac", ".wav", ".mp3", ".ogg"}


def _ssl_ctx() -> ssl.SSLContext:
  ctx = ssl.create_default_context()
  ctx.check_hostname = True
  ctx.verify_mode = ssl.CERT_REQUIRED
  return ctx


def _list_folder(folder: str, max_items: int) -> list[str]:
  url = f"{TREE_API}/{urllib.parse.quote(folder)}"
  req = urllib.request.Request(url, headers={"User-Agent": "VoiceGuard/2.0"})
  with urllib.request.urlopen(req, context=_ssl_ctx(), timeout=30) as resp:
    entries = json.loads(resp.read().decode("utf-8"))
  files = []
  for item in entries:
    path = str(item.get("path", ""))
    name = Path(path).name
    if item.get("type") == "file" and Path(name).suffix.lower() in ALLOWED_EXT:
      files.append(path)
    if len(files) >= max_items:
      break
  return files


def _download_file(repo_path: str, dest_dir: Path) -> Path:
  safe_name = Path(repo_path).name
  dest = dest_dir / safe_name
  if dest.is_file() and dest.stat().st_size > 1024:
    return dest
  url = f"{RAW_BASE}/{urllib.parse.quote(repo_path)}"
  req = urllib.request.Request(url, headers={"User-Agent": "VoiceGuard/2.0"})
  part = dest.with_suffix(dest.suffix + ".part")
  try:
    with urllib.request.urlopen(req, context=_ssl_ctx(), timeout=60) as resp:
      data = resp.read(20 * 1024 * 1024 + 1)
      if len(data) > 20 * 1024 * 1024:
        raise RuntimeError(f"Clip too large: {safe_name}")
    part.write_bytes(data)
    os.replace(part, dest)
  except Exception:
    if part.exists():
      part.unlink()
    raise
  return dest


def main() -> None:
  parser = argparse.ArgumentParser(description="Download HF deepfake audio benchmark subset.")
  parser.add_argument("--max-per-class", type=int, default=12)
  parser.add_argument("--out", type=Path, default=ROOT / "data")
  args = parser.parse_args()

  real_dir = args.out / "real"
  fake_dir = args.out / "fake"
  real_dir.mkdir(parents=True, exist_ok=True)
  fake_dir.mkdir(parents=True, exist_ok=True)

  print(f"Listing {DATASET_REPO} (max {args.max_per_class} per class)...")
  real_files = _list_folder("real", args.max_per_class)
  fake_files = _list_folder("fake", args.max_per_class)

  for label, files, dest_dir in (("real", real_files, real_dir), ("fake", fake_files, fake_dir)):
    print(f"Downloading {len(files)} {label} clips → {dest_dir}")
    for idx, rp in enumerate(files, 1):
      out = _download_file(rp, dest_dir)
      print(f"  [{idx}/{len(files)}] {out.name} ({out.stat().st_size / 1024:.0f} KB)")

  print("\nDone. Run: python scripts/evaluate.py")


if __name__ == "__main__":
  main()
