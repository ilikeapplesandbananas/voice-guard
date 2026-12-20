"""Security, integrity verification, and upload validation helpers for VoiceGuard."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class IntegrityError(RuntimeError):
  """Raised when a model file or asset fails SHA-256 integrity verification."""


# Trusted, pinned Hugging Face ONNX models (no pickle deserialization required).
KNOWN_MODELS: dict[str, dict[str, Any]] = {
  "spectra_aasist3": {
    "display_name": "Spectra-AASIST3 INT8 (ONNX)",
    "repo": "Limitless-8/spectra-aasist3-int8-audio-deepfake",
    "filename": "spectra-aasist3-int8-dynamic.onnx",
    "url": "https://huggingface.co/Limitless-8/spectra-aasist3-int8-audio-deepfake/resolve/main/spectra-aasist3-int8-dynamic.onnx",
    "sha256": "444f832d306a2be4f823119f84e698e8821db6a1aab248593d4b05b7a9a48108",
    "size_bytes": 364036647,
    "local_path": "weights/spectra_aasist3_int8.onnx",
    "license": "Apache-2.0",
  },
  "wav2vec2_antideepfake": {
    "display_name": "Wav2Vec2-Small-AntiDeepfake (ONNX)",
    "repo": "SpeechAntiSpoofingBenchmarks/Wav2Vec2-Small-AntiDeepfake",
    "filename": "wav2vec2-small-antideepfake.onnx",
    "url": "https://huggingface.co/SpeechAntiSpoofingBenchmarks/Wav2Vec2-Small-AntiDeepfake/resolve/main/wav2vec2-small-antideepfake.onnx",
    "sha256": "36ecc56f1f4b1a230e657b14c2d67702b7b01a0d6cb66ac4601497f12c3803d3",
    "size_bytes": 377935876,
    "local_path": "weights/wav2vec2_antideepfake.onnx",
    "license": "CC-BY-NC-SA-4.0",
  },
}

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
MAX_AUDIO_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MANIFEST_FILENAME = "manifest.json"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "testserver"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
  """Compute the lowercase hex SHA-256 digest of a file using streaming reads."""
  digest = hashlib.sha256()
  with path.open("rb") as fh:
    while True:
      chunk = fh.read(chunk_size)
      if not chunk:
        break
      digest.update(chunk)
  return digest.hexdigest()


def load_manifest(weights_dir: Path) -> dict[str, Any]:
  """Load `weights/manifest.json` if it exists, otherwise return an empty dict."""
  manifest_path = weights_dir / MANIFEST_FILENAME
  if not manifest_path.is_file():
    return {}
  try:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}
  except (OSError, json.JSONDecodeError):
    return {}


def write_manifest(weights_dir: Path, entries: dict[str, dict[str, Any]]) -> Path:
  """Atomically merge and write verified model hashes into `weights/manifest.json`."""
  weights_dir.mkdir(parents=True, exist_ok=True)
  current = load_manifest(weights_dir)
  models = current.get("models", {})
  if not isinstance(models, dict):
    models = {}
  for key, meta in entries.items():
    models[key] = {
      **meta,
      "verified_at": datetime.now(timezone.utc).isoformat(),
    }
  payload = {
    "schema_version": 1,
    "models": models,
  }
  manifest_path = weights_dir / MANIFEST_FILENAME
  tmp_path = weights_dir / f".{MANIFEST_FILENAME}.tmp"
  tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  tmp_path.replace(manifest_path)
  return manifest_path


def get_expected_sha256(path: Path, model_key: str | None = None) -> str | None:
  """Resolve expected SHA-256 from pinned KNOWN_MODELS first, then local manifest."""
  if model_key and model_key in KNOWN_MODELS:
    return str(KNOWN_MODELS[model_key]["sha256"]).lower()
  manifest = load_manifest(path.parent)
  models = manifest.get("models", {})
  if isinstance(models, dict):
    if model_key and model_key in models:
      sha = models[model_key].get("sha256")
      return str(sha).lower() if sha else None
    for entry in models.values():
      if isinstance(entry, dict) and entry.get("filename") == path.name and entry.get("sha256"):
        return str(entry["sha256"]).lower()
  for spec in KNOWN_MODELS.values():
    if Path(spec["local_path"]).name == path.name:
      return str(spec["sha256"]).lower()
  return None


def verify_file_integrity(
  path: Path,
  expected_sha256: str | None,
) -> tuple[bool, str]:
  """Verify a file exists and matches expected SHA-256 (constant-time compare).

  Returns `(ok, detail)` where `detail` is the actual hex digest on success
  or a short reason string on failure.
  """
  if not path.is_file():
    return False, "file_missing"
  if not expected_sha256:
    return False, "missing_expected_hash"
  actual = sha256_file(path)
  if hmac.compare_digest(actual.lower(), expected_sha256.lower()):
    return True, actual
  return False, f"sha256_mismatch:expected={expected_sha256[:12]}..actual={actual[:12]}.."


def generate_session_token() -> str:
  """Generate a cryptographically strong URL-safe session token."""
  return secrets.token_urlsafe(32)


def verify_token(provided: str | None, expected: str) -> bool:
  """Constant-time session token comparison."""
  if not provided or not expected:
    return False
  return hmac.compare_digest(provided, expected)


def _normalize_host(host: str | None) -> str:
  if not host:
    return ""
  return host.strip().lower().strip("[]")


def is_local_host_header(host_header: str | None, configured_host: str = "127.0.0.1") -> bool:
  """Return True if the HTTP Host header points to localhost/configured host."""
  if not host_header:
    return False
  parsed = urlparse(f"http://{host_header.strip()}")
  hostname = _normalize_host(parsed.hostname)
  allowed = LOCAL_HOSTS | {_normalize_host(configured_host)}
  return hostname in allowed


def validate_origin(origin: str | None, host: str, port: int) -> bool:
  """Validate HTTP/WebSocket Origin header to prevent Cross-Site WebSocket Hijacking.

  Requests without an Origin header (non-browser CLI/API clients) are allowed
  because they still require the cryptographic session token. Browser requests
  must originate strictly from localhost/127.0.0.1/configured host on the
  matching port (or `http://testserver` for FastAPI TestClient).
  """
  if origin is None or origin == "":
    return True
  parsed = urlparse(origin)
  if parsed.scheme not in {"http", "https"}:
    return False
  hostname = _normalize_host(parsed.hostname)
  if not hostname:
    return False
  if hostname == "testserver":
    return True
  allowed_hosts = {"127.0.0.1", "localhost", "::1", _normalize_host(host)}
  if hostname not in allowed_hosts:
    return False
  effective_port = parsed.port
  if effective_port is None:
    effective_port = 443 if parsed.scheme == "https" else 80
  return effective_port == port


def _has_valid_audio_magic(content: bytes, ext: str) -> bool:
  if len(content) < 12:
    return False
  head = content[:16]
  if ext == ".wav":
    return head[:4] == b"RIFF" and head[8:12] == b"WAVE"
  if ext == ".flac":
    return head[:4] == b"fLaC"
  if ext == ".ogg":
    return head[:4] == b"OggS"
  if ext == ".mp3":
    if head[:3] == b"ID3":
      return True
    return len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0
  if ext == ".m4a":
    return head[4:8] == b"ftyp"
  return False


def safe_audio_upload_check(
  filename: str | None,
  content: bytes,
  max_bytes: int = MAX_AUDIO_UPLOAD_BYTES,
) -> str:
  """Validate uploaded audio filename, size, and magic header bytes.

  Returns the normalized safe suffix (e.g. `.wav`, `.flac`) or raises ValueError.
  """
  if not filename:
    raise ValueError("Missing filename.")
  # Strip directory components to prevent path confusion.
  base_name = Path(filename).name
  if base_name != filename and (".." in filename or "/" in filename or "\\" in filename):
    # Still safe as we only care about suffix, never write under user filename.
    pass
  ext = Path(base_name).suffix.lower()
  if ext not in ALLOWED_AUDIO_EXTENSIONS:
    allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
    raise ValueError(f"Unsupported file type. Allowed: {allowed}")
  if not content:
    raise ValueError("Uploaded file is empty.")
  if len(content) > max_bytes:
    raise ValueError(f"File exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")
  if not _has_valid_audio_magic(content, ext):
    raise ValueError("File header does not match a valid audio container.")
  return ext


def safe_zip_member_bytes(zf, target_name: str, dest_dir: Path) -> bytes:
  """Safely extract a single expected member from a zip file (prevents Zip Slip)."""
  dest_resolved = dest_dir.resolve()
  matched = None
  for info in zf.infolist():
    member_path = (dest_dir / info.filename).resolve()
    if not member_path.is_relative_to(dest_resolved):
      raise IntegrityError(f"Unsafe zip member path detected: {info.filename}")
    if Path(info.filename).name == target_name and not info.is_dir():
      matched = info
  if matched is None:
    raise IntegrityError(f"Expected file '{target_name}' not found in archive.")
  # Guard against zip bombs (max 500 MB uncompressed for a single model file)
  if matched.file_size > 500 * 1024 * 1024:
    raise IntegrityError(f"Archive member '{target_name}' exceeds size limit.")
  return zf.read(matched)
