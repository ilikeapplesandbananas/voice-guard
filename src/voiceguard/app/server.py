"""Hardened FastAPI acoustic forensics console with CSWSH protection & session auth."""

from __future__ import annotations

import asyncio
import io
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.websockets import WebSocketDisconnect, WebSocketState

from voiceguard.audio.capture import AudioStreamCapture, list_devices
from voiceguard.config import AppConfig
from voiceguard.detectors.ensemble import FallbackDetectorChain
from voiceguard.pipeline.engine import RealtimeDetectionEngine
from voiceguard.security import (
  generate_session_token,
  is_local_host_header,
  safe_audio_upload_check,
  validate_origin,
  verify_token,
)

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
SESSION_COOKIE_NAME = "vg_session"


def _decode_uploaded_audio(content: bytes, target_sr: int) -> tuple[np.ndarray, int]:
  """Decode validated audio bytes in memory (no user-controlled paths on disk)."""
  import soundfile as sf

  try:
    audio, sr = sf.read(io.BytesIO(content), dtype="float32", always_2d=False)
    if audio.ndim > 1:
      audio = np.mean(audio, axis=1, dtype=np.float32)
    return np.asarray(audio, dtype=np.float32), int(sr)
  except Exception:
    # Fallback via librosa + locked temporary file for MP3/M4A containers.
    import tempfile

    import librosa

    with tempfile.NamedTemporaryFile(suffix=".audio", delete=True) as tmp:
      tmp.write(content)
      tmp.flush()
      audio, sr = librosa.load(tmp.name, sr=target_sr, mono=True)
      return np.asarray(audio, dtype=np.float32), int(sr)


def _extract_token_from_headers_or_cookies(
  cookies: dict[str, str],
  auth_header: str | None,
  query_token: str | None,
) -> str | None:
  if auth_header and auth_header.lower().startswith("bearer "):
    return auth_header[7:].strip()
  if query_token:
    return query_token.strip()
  cookie_val = cookies.get(SESSION_COOKIE_NAME)
  if cookie_val:
    return cookie_val.strip()
  return None


def _summarize_chunks(chunks: list[dict[str, Any]], duration_sec: float, status: dict[str, Any]) -> dict[str, Any]:
  if not chunks:
    return {
      "synthetic_pct": 50.0,
      "confidence_pct": 0.0,
      "risk": "uncertain",
      "alert": False,
      "duration_sec": round(duration_sec, 2),
      "chunks_analyzed": 0,
      "models_used": status["models"],
      "integrity_verified": status["integrity_verified"],
      "model_scores": {},
    }
  speech_chunks = [c for c in chunks if c["source"] != "safe"]
  target = speech_chunks if speech_chunks else chunks
  avg_synth = float(np.mean([c["synthetic_pct"] for c in target]))
  avg_conf = float(np.mean([c["confidence_pct"] for c in target]))
  last = chunks[-1]
  any_alert = any(c.get("alert") for c in chunks)

  # Average per-model scores across active speech chunks.
  agg_models: dict[str, list[float]] = {}
  for c in target:
    for mk, mv in (c.get("model_scores") or {}).items():
      agg_models.setdefault(mk, []).append(float(mv))
  model_avg = {k: round(float(np.mean(v)), 1) for k, v in agg_models.items()}

  if avg_conf < 30.0:
    risk = "uncertain"
  elif any_alert or avg_synth >= 70.0:
    risk = "high"
  elif avg_synth >= 58.0:
    risk = "medium"
  else:
    risk = "low"

  return {
    "synthetic_pct": round(avg_synth, 1),
    "confidence_pct": round(avg_conf, 1),
    "risk": risk,
    "alert": any_alert or (risk == "high" and avg_conf >= 30.0),
    "duration_sec": round(duration_sec, 2),
    "chunks_analyzed": len(chunks),
    "models_used": status["models"],
    "integrity_verified": status["integrity_verified"],
    "model_scores": model_avg,
    "last_source": last["source"],
  }


def create_app(cfg: AppConfig, session_token: str | None = None) -> FastAPI:
  app = FastAPI(title="VoiceGuard", version="2.0.0", docs_url=None, redoc_url=None, openapi_url=None)
  token = session_token or os.environ.get("VOICEGUARD_TOKEN") or generate_session_token()
  app.state.session_token = token

  # Shared read-only detector chain; every client session gets its own chunker & scorer!
  shared_detector = FallbackDetectorChain(cfg)
  app.state.detector = shared_detector
  live_lock = asyncio.Lock()
  max_upload_bytes = cfg.server.max_upload_mb * 1024 * 1024

  if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

  @app.middleware("http")
  async def security_headers_middleware(request: Request, call_next):
    response: Response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
      "default-src 'self'; script-src 'self'; style-src 'self'; "
      "img-src 'self' data:; connect-src 'self' ws: wss:; "
      "font-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/") or request.url.path == "/health":
      response.headers["Cache-Control"] = "no-store"
    return response

  def _require_http_auth(request: Request) -> None:
    origin = request.headers.get("origin")
    if not validate_origin(origin, cfg.server.host, cfg.server.port):
      raise HTTPException(status_code=403, detail="Cross-origin request rejected.")
    provided = _extract_token_from_headers_or_cookies(
      cookies=request.cookies,
      auth_header=request.headers.get("authorization"),
      query_token=request.query_params.get("token"),
    )
    if not verify_token(provided, token):
      raise HTTPException(status_code=401, detail="Authentication token required.")

  @app.get("/")
  def index(request: Request) -> Response:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
      raise HTTPException(status_code=404, detail="UI assets not found.")
    resp = FileResponse(index_path)
    sec_fetch = request.headers.get("sec-fetch-site", "").lower()
    host_hdr = request.headers.get("host", "")
    # Issue HttpOnly SameSite=Strict cookie only for local non-cross-site browser navigation.
    if is_local_host_header(host_hdr, cfg.server.host) and sec_fetch != "cross-site":
      resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="strict",
        secure=False,
        path="/",
      )
    return resp

  @app.get("/health")
  def health() -> dict[str, Any]:
    st = shared_detector.status()
    return {
      "status": st["status"],
      "version": "2.0.0",
      "models": st["models"],
      "integrity_verified": st["integrity_verified"],
      "warnings": st["warnings"],
      "alert_threshold": cfg.detection.alert_threshold,
      "min_rms_db": cfg.audio.min_rms_db,
      "sample_rate": cfg.audio.sample_rate,
      "chunk_samples": cfg.audio.chunk_samples,
      "hop_samples": cfg.audio.hop_samples,
    }

  @app.get("/api/devices")
  def api_devices(request: Request) -> dict[str, Any]:
    _require_http_auth(request)
    try:
      devices = list_devices()
    except Exception:  # noqa: BLE001
      logger.exception("Failed listing audio devices")
      devices = []
    return {"devices": devices}

  @app.post("/api/analyze")
  async def api_analyze(request: Request, file: UploadFile = File(...)) -> JSONResponse:  # noqa: B008
    _require_http_auth(request)
    try:
      content = await file.read(max_upload_bytes + 1)
      safe_audio_upload_check(file.filename, content, max_bytes=max_upload_bytes)
    except ValueError as exc:
      raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _run_analysis() -> dict[str, Any]:
      audio, sr = _decode_uploaded_audio(content, cfg.audio.sample_rate)
      duration_sec = float(audio.shape[0] / max(sr, 1))
      session = RealtimeDetectionEngine(cfg, detector=shared_detector)
      hop = max(1, int(round(cfg.audio.hop_samples * (sr / cfg.audio.sample_rate))))
      results: list[dict[str, Any]] = []
      for start in range(0, audio.shape[0], hop):
        block = audio[start : start + hop]
        for score in session.process_pcm(block, sr):
          results.append(session.score_to_dict(score))
      tail = session.flush()
      if tail is not None:
        results.append(session.score_to_dict(tail))
      st = shared_detector.status()
      return {
        "filename": Path(file.filename or "clip").name,
        "summary": _summarize_chunks(results, duration_sec, st),
        "chunks": results,
      }

    try:
      payload = await asyncio.to_thread(_run_analysis)
      return JSONResponse(payload)
    except Exception:  # noqa: BLE001
      logger.exception("Audio file analysis failed")
      raise HTTPException(status_code=422, detail="Could not decode or analyze audio file.") from None

  @app.websocket("/ws/live")
  async def ws_live(websocket: WebSocket, device: int | None = None) -> None:
    origin = websocket.headers.get("origin")
    if not validate_origin(origin, cfg.server.host, cfg.server.port):
      await websocket.close(code=1008, reason="Cross-origin WebSocket rejected")
      return
    provided = _extract_token_from_headers_or_cookies(
      cookies=websocket.cookies,
      auth_header=websocket.headers.get("authorization"),
      query_token=websocket.query_params.get("token"),
    )
    if not verify_token(provided, token):
      await websocket.close(code=1008, reason="Authentication required")
      return

    if live_lock.locked():
      await websocket.accept()
      await websocket.send_json({"error": "Another live monitoring session is already active."})
      await websocket.close(code=1013)
      return

    await live_lock.acquire()
    capture: AudioStreamCapture | None = None
    pump_task: asyncio.Task | None = None
    await websocket.accept()

    try:
      # Isolated per-connection chunker & scorer sharing the verified detector.
      session = RealtimeDetectionEngine(cfg, detector=shared_detector)
      capture = AudioStreamCapture(sample_rate=cfg.audio.sample_rate, device=device)
      try:
        capture.start()
      except Exception:  # noqa: BLE001
        logger.exception("Audio capture failed to start for device=%s", device)
        await websocket.send_json({"error": "Could not open the selected audio input device."})
        return

      await websocket.send_json(
        {
          "type": "session_started",
          "device": device,
          "sample_rate": capture.actual_sample_rate,
          "channels": capture.actual_channels,
          **shared_detector.status(),
        }
      )

      loop = asyncio.get_running_loop()
      out_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
      actual_sr = capture.actual_sample_rate

      def _enqueue(payload: dict[str, Any]) -> None:
        if out_queue.full():
          try:
            out_queue.get_nowait()
          except asyncio.QueueEmpty:
            pass
        try:
          out_queue.put_nowait(payload)
        except asyncio.QueueFull:
          pass

      def on_block(block: np.ndarray) -> None:
        for score in session.process_pcm(block, actual_sr):
          loop.call_soon_threadsafe(_enqueue, session.score_to_dict(score))

      thread = capture.run_in_thread(on_block)

      async def pump() -> None:
        while thread.is_alive() or not out_queue.empty():
          try:
            payload = await asyncio.wait_for(out_queue.get(), timeout=0.25)
            if websocket.client_state == WebSocketState.CONNECTED:
              await websocket.send_json(payload)
          except TimeoutError:
            continue

      pump_task = asyncio.create_task(pump())
      while True:
        try:
          await websocket.receive_text()
        except WebSocketDisconnect:
          break
    finally:
      if pump_task is not None:
        pump_task.cancel()
        try:
          await pump_task
        except asyncio.CancelledError:
          pass
      if capture is not None:
        capture.stop()
      if websocket.client_state == WebSocketState.CONNECTED:
        try:
          await websocket.close()
        except RuntimeError:
          pass
      live_lock.release()

  return app
