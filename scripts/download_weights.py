#!/usr/bin/env python3
"""Download and SHA-256-verify VoiceGuard anti-spoofing models (strict TLS only)."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceguard.security import (  # noqa: E402
  KNOWN_MODELS,
  IntegrityError,
  safe_zip_member_bytes,
  sha256_file,
  write_manifest,
)

RAWNET2_ZIP_URL = "https://www.asvspoof.org/asvspoof2021/pre_trained_DF_RawNet2.zip"
RAWNET2_MEMBER = "pre_trained_DF_RawNet2.pth"
WEIGHTS_DIR = ROOT / "weights"


def _strict_ssl_context() -> ssl.SSLContext:
  ctx = ssl.create_default_context()
  ctx.check_hostname = True
  ctx.verify_mode = ssl.CERT_REQUIRED
  return ctx


def _download_with_sha256(
  url: str,
  dest: Path,
  expected_sha256: str | None = None,
  timeout: int = 120,
) -> tuple[str, int]:
  """Stream-download URL over strict TLS into a temp file, verify hash, then replace."""
  dest.parent.mkdir(parents=True, exist_ok=True)
  part_path = dest.with_suffix(dest.suffix + ".part")
  req = urllib.request.Request(url, headers={"User-Agent": "VoiceGuard/2.0"})
  digest = hashlib.sha256()
  total = 0

  try:
    with urllib.request.urlopen(req, context=_strict_ssl_context(), timeout=timeout) as resp:
      expected_len = resp.headers.get("Content-Length")
      expected_bytes = int(expected_len) if expected_len and expected_len.isdigit() else None
      last_pct = -1
      with part_path.open("wb") as out:
        while True:
          chunk = resp.read(1024 * 1024)
          if not chunk:
            break
          out.write(chunk)
          digest.update(chunk)
          total += len(chunk)
          if expected_bytes:
            pct = int(total * 100 / expected_bytes)
            if pct >= last_pct + 10 or pct == 100:
              print(f"  {pct:3d}% ({total / (1024 * 1024):.1f} / {expected_bytes / (1024 * 1024):.1f} MB)")
              last_pct = pct
    actual_sha = digest.hexdigest().lower()
    if expected_sha256 and actual_sha != expected_sha256.lower():
      raise IntegrityError(
        f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}"
      )
    os.replace(part_path, dest)
    return actual_sha, total
  except Exception:
    if part_path.exists():
      part_path.unlink()
    raise


def download_hf_model(key: str, force: bool = False) -> dict:
  spec = KNOWN_MODELS[key]
  dest = ROOT / spec["local_path"]
  expected = spec["sha256"].lower()

  if dest.is_file() and not force:
    actual = sha256_file(dest)
    if actual.lower() == expected:
      print(f"[OK] {spec['display_name']} already present & SHA-256 verified: {dest.name}")
      return {
        "filename": dest.name,
        "repo": spec["repo"],
        "sha256": actual,
        "size_bytes": dest.stat().st_size,
        "license": spec["license"],
      }
    print(f"[WARN] Existing {dest.name} failed SHA-256 check — re-downloading cleanly.")

  print(f"Downloading {spec['display_name']} from Hugging Face ({spec['repo']})...")
  actual, size_bytes = _download_with_sha256(spec["url"], dest, expected_sha256=expected)
  print(f"[VERIFIED] {dest.name} ({size_bytes / (1024 * 1024):.2f} MB) sha256={actual[:16]}...")
  return {
    "filename": dest.name,
    "repo": spec["repo"],
    "sha256": actual,
    "size_bytes": size_bytes,
    "license": spec["license"],
  }


def download_legacy_rawnet2(force: bool = False) -> dict:
  dest = WEIGHTS_DIR / "rawnet2_asvspoof.pth"
  if dest.is_file() and not force:
    actual = sha256_file(dest)
    print(f"[OK] Legacy RawNet2 weights exist: {dest.name} sha256={actual[:16]}...")
    return {
      "filename": dest.name,
      "repo": "asvspoof-2021-df-baseline",
      "sha256": actual,
      "size_bytes": dest.stat().st_size,
      "license": "research-only",
    }

  print("Downloading legacy ASVspoof 2021 RawNet2 weights (strict TLS)...")
  req = urllib.request.Request(RAWNET2_ZIP_URL, headers={"User-Agent": "VoiceGuard/2.0"})
  with urllib.request.urlopen(req, context=_strict_ssl_context(), timeout=120) as resp:
    raw_zip = resp.read(250 * 1024 * 1024 + 1)
    if len(raw_zip) > 250 * 1024 * 1024:
      raise IntegrityError("Downloaded archive exceeds 250 MB safety limit.")

  with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
    member_bytes = safe_zip_member_bytes(zf, RAWNET2_MEMBER, WEIGHTS_DIR)

  part = dest.with_suffix(".pth.part")
  part.write_bytes(member_bytes)
  actual = sha256_file(part)
  os.replace(part, dest)
  print(f"[SAVED] {dest.name} ({len(member_bytes) / (1024 * 1024):.2f} MB) sha256={actual[:16]}...")
  return {
    "filename": dest.name,
    "repo": "asvspoof-2021-df-baseline",
    "sha256": actual,
    "size_bytes": len(member_bytes),
    "license": "research-only",
  }


def main() -> None:
  parser = argparse.ArgumentParser(description="Download verified VoiceGuard model weights.")
  parser.add_argument(
    "--model",
    choices=["all", "spectra", "wav2vec2", "rawnet2"],
    default="all",
    help="Model bundle to download (default: all HF ONNX models).",
  )
  parser.add_argument("--force", action="store_true", help="Re-download even if verified.")
  args = parser.parse_args()

  manifest_entries: dict[str, dict] = {}
  if args.model in ("all", "spectra"):
    manifest_entries["spectra_aasist3"] = download_hf_model("spectra_aasist3", force=args.force)
  if args.model in ("all", "wav2vec2"):
    manifest_entries["wav2vec2_antideepfake"] = download_hf_model("wav2vec2_antideepfake", force=args.force)
  if args.model == "rawnet2":
    manifest_entries["rawnet2"] = download_legacy_rawnet2(force=args.force)

  manifest_path = write_manifest(WEIGHTS_DIR, manifest_entries)
  print(f"\nUpdated integrity manifest: {manifest_path}")


if __name__ == "__main__":
  main()
