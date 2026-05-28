"""FastAPI dashboard with WebSocket score stream."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from voiceguard.audio.capture import AudioStreamCapture
from voiceguard.config import AppConfig
from voiceguard.pipeline.engine import RealtimeDetectionEngine

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


def create_app(cfg: AppConfig) -> FastAPI:
  app = FastAPI(title="VoiceGuard", version="1.0.0")
  engine = RealtimeDetectionEngine(cfg)

  @app.get("/")
  def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")

  @app.get("/health")
  def health() -> dict:
    return {"status": "ok", "weights": Path(cfg.models.rawnet_weights).exists()}

  @app.websocket("/ws/live")
  async def ws_live(websocket: WebSocket, device: int | None = None) -> None:
    await websocket.accept()
    out_queue: asyncio.Queue[dict] = asyncio.Queue()
    capture = AudioStreamCapture(sample_rate=cfg.audio.sample_rate, device=device)
    capture.start()
    loop = asyncio.get_running_loop()

    def on_block(block) -> None:
      for score in engine.process_pcm(block, cfg.audio.sample_rate):
        loop.call_soon_threadsafe(out_queue.put_nowait, engine.score_to_dict(score))

    thread = capture.run_in_thread(on_block)

    async def pump() -> None:
      while thread.is_alive() or not out_queue.empty():
        try:
          payload = await asyncio.wait_for(out_queue.get(), timeout=0.25)
          await websocket.send_json(payload)
        except asyncio.TimeoutError:
          continue

    pump_task = asyncio.create_task(pump())
    try:
      while True:
        try:
          await websocket.receive_text()
        except WebSocketDisconnect:
          break
    finally:
      capture.stop()
      pump_task.cancel()
      await websocket.close()

  @app.websocket("/ws/file")
  async def ws_file(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
      msg = await websocket.receive_text()
      data = json.loads(msg)
      path = Path(data["path"])
      import librosa

      audio, sr = librosa.load(path, sr=cfg.audio.sample_rate, mono=True)
      hop = cfg.audio.hop_samples
      for start in range(0, len(audio), hop):
        block = audio[start : start + hop]
        for score in engine.process_pcm(block.astype("float32"), sr):
          await websocket.send_json(engine.score_to_dict(score))
          await asyncio.sleep(0.02)
      await websocket.send_json({"done": True})
    except WebSocketDisconnect:
      pass
    except Exception as exc:  # noqa: BLE001
      await websocket.send_json({"error": str(exc)})
    finally:
      await websocket.close()

  return app
