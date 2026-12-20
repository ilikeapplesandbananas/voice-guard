import io
import zipfile

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voiceguard.app.server import create_app
from voiceguard.config import AppConfig
from voiceguard.security import (
  IntegrityError,
  safe_audio_upload_check,
  safe_zip_member_bytes,
  sha256_file,
  validate_origin,
  verify_file_integrity,
)


def _make_wav_bytes(sr: int = 16000, duration: float = 1.0) -> bytes:
  t = np.linspace(0, duration, int(sr * duration), endpoint=False)
  sig = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
  buf = io.BytesIO()
  sf.write(buf, sig, sr, format="WAV")
  return buf.getvalue()


def _test_cfg() -> AppConfig:
  cfg = AppConfig()
  # Fast unit tests without requiring 360MB ONNX weights to load in TestClient
  cfg.models.enable_spectra = False
  cfg.models.enable_wav2vec2 = False
  cfg.models.enable_rawnet2 = False
  return cfg


def test_sha256_integrity_detects_single_byte_tamper(tmp_path):
  f = tmp_path / "model.onnx"
  f.write_bytes(b"clean-model-bytes")
  expected = sha256_file(f)
  ok, _ = verify_file_integrity(f, expected)
  assert ok is True

  f.write_bytes(b"clean-model-bytez")
  ok2, detail = verify_file_integrity(f, expected)
  assert ok2 is False
  assert "sha256_mismatch" in detail


def test_zip_slip_rejected(tmp_path):
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as zf:
    zf.writestr("../../evil.pth", b"pwned")
  buf.seek(0)
  with zipfile.ZipFile(buf, "r") as zf:
    with pytest.raises(IntegrityError):
      safe_zip_member_bytes(zf, "evil.pth", tmp_path)


def test_upload_magic_byte_validation():
  wav = _make_wav_bytes()
  assert safe_audio_upload_check("clip.wav", wav) == ".wav"

  with pytest.raises(ValueError, match="Unsupported"):
    safe_audio_upload_check("script.py", b"print(1)")
  with pytest.raises(ValueError, match="header"):
    safe_audio_upload_check("fake.wav", b"NOT_A_REAL_WAV_HEADER_DATA")
  with pytest.raises(ValueError, match="maximum"):
    safe_audio_upload_check("huge.wav", wav, max_bytes=16)


def test_origin_validation():
  assert validate_origin(None, "127.0.0.1", 8765) is True
  assert validate_origin("http://127.0.0.1:8765", "127.0.0.1", 8765) is True
  assert validate_origin("http://localhost:8765", "127.0.0.1", 8765) is True
  assert validate_origin("https://evil.example", "127.0.0.1", 8765) is False
  assert validate_origin("http://127.0.0.1:9999", "127.0.0.1", 8765) is False


def test_server_security_headers_and_auth():
  token = "test-secret-token-123456"
  app = create_app(_test_cfg(), session_token=token)
  client = TestClient(app)

  # Health endpoint exposes status & security headers (no filesystem leaks)
  r = client.get("/health")
  assert r.status_code == 200
  assert "Content-Security-Policy" in r.headers
  assert r.headers["X-Frame-Options"] == "DENY"
  assert r.headers["X-Content-Type-Options"] == "nosniff"
  assert "C:\\" not in r.text

  # Unauthenticated API rejected
  assert client.get("/api/devices").status_code == 401
  wav = _make_wav_bytes()
  assert client.post("/api/analyze", files={"file": ("a.wav", wav, "audio/wav")}).status_code == 401

  # Cross-origin rejected even WITH token
  headers = {"Authorization": f"Bearer {token}", "Origin": "https://evil.example"}
  assert client.get("/api/devices", headers=headers).status_code == 403

  # Authenticated same-origin succeeds
  ok_headers = {"Authorization": f"Bearer {token}"}
  assert client.get("/api/devices", headers=ok_headers).status_code == 200

  # Invalid audio header rejected
  bad = client.post(
    "/api/analyze",
    headers=ok_headers,
    files={"file": ("spoof.wav", b"not-wav-data-12345", "audio/wav")},
  )
  assert bad.status_code == 400


def test_server_blocks_cswsh_and_removes_ws_file():
  token = "test-ws-token-987654"
  app = create_app(_test_cfg(), session_token=token)
  client = TestClient(app)

  # Removed arbitrary-path /ws/file endpoint
  with pytest.raises(WebSocketDisconnect):
    with client.websocket_connect("/ws/file"):
      pass

  # Unauthenticated /ws/live rejected with 1008
  with pytest.raises(WebSocketDisconnect) as exc_unauth:
    with client.websocket_connect("/ws/live"):
      pass
  assert exc_unauth.value.code == 1008

  # Cross-origin /ws/live rejected with 1008 even with valid token
  with pytest.raises(WebSocketDisconnect) as exc_cswsh:
    with client.websocket_connect(
      f"/ws/live?token={token}", headers={"Origin": "https://evil.example"}
    ):
      pass
  assert exc_cswsh.value.code == 1008


def test_server_analyze_handles_short_clip_and_isolates_sessions():
  token = "test-iso-token-555555"
  app = create_app(_test_cfg(), session_token=token)
  client = TestClient(app)
  headers = {"Authorization": f"Bearer {token}"}
  wav = _make_wav_bytes(duration=1.2)  # Shorter than 4.04s — tests flush()!

  r1 = client.post("/api/analyze", headers=headers, files={"file": ("c1.wav", wav, "audio/wav")})
  r2 = client.post("/api/analyze", headers=headers, files={"file": ("c2.wav", wav, "audio/wav")})
  assert r1.status_code == 200
  assert r2.status_code == 200
  d1, d2 = r1.json(), r2.json()
  assert d1["summary"]["chunks_analyzed"] == 1
  assert d2["summary"]["chunks_analyzed"] == 1
  assert d1["chunks"][0]["chunk_index"] == 0
  assert d2["chunks"][0]["chunk_index"] == 0  # Isolated session index reset!
