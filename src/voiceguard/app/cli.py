"""Command-line interface for VoiceGuard."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from voiceguard.audio.capture import AudioStreamCapture, list_devices
from voiceguard.config import load_config
from voiceguard.pipeline.engine import RealtimeDetectionEngine

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s [%(levelname)s] %(message)s",
)


def _load_audio(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
  try:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
      audio = np.mean(audio, axis=1, dtype=np.float32)
    return np.asarray(audio, dtype=np.float32), int(sr)
  except Exception:
    import librosa

    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    return np.asarray(audio, dtype=np.float32), int(sr)


def _print_score(score) -> None:
  flag = " *** ALERT ***" if score.alert else ""
  models = " ".join(f"{k}={v:.1f}%" for k, v in (score.model_scores or {}).items())
  extra = f"  [{models}]" if models else ""
  print(
    f"synthetic={score.synthetic_pct:5.1f}%  confidence={score.confidence_pct:5.1f}%  "
    f"risk={score.risk.value:9s}  src={score.source.value:15s}  "
    f"db={score.rms_db:5.1f}  latency={score.latency_ms:5.0f}ms{extra}{flag}"
  )


def cmd_devices(_: argparse.Namespace) -> None:
  devices = list_devices()
  if not devices:
    print("No audio input devices detected.")
    return
  for dev in devices:
    tag = " [LOOPBACK]" if dev.get("is_loopback") else ""
    print(f"[{dev['index']}] {dev['name']} (in={dev['inputs']}, sr={dev['default_sr']}){tag}")


def cmd_file(args: argparse.Namespace) -> None:
  cfg = load_config()
  engine = RealtimeDetectionEngine(cfg)
  st = engine.detector.status()
  print(f"Models: {st['models']} | Integrity verified: {st['integrity_verified']}")
  audio, sr = _load_audio(Path(args.path), cfg.audio.sample_rate)
  hop = max(1, int(round(cfg.audio.hop_samples * (sr / cfg.audio.sample_rate))))
  print(f"Analyzing {args.path} ({len(audio) / max(sr, 1):.2f}s @ {sr} Hz)...")
  emitted = 0
  for start in range(0, len(audio), hop):
    block = audio[start : start + hop]
    for score in engine.process_pcm(block, sr):
      _print_score(score)
      emitted += 1
  tail = engine.flush()
  if tail is not None:
    _print_score(tail)
    emitted += 1
  if emitted == 0:
    print("Clip too short (< 0.5s) to analyze.")


def cmd_live(args: argparse.Namespace) -> None:
  cfg = load_config()
  engine = RealtimeDetectionEngine(cfg)
  st = engine.detector.status()
  print(f"Models: {st['models']} | Integrity verified: {st['integrity_verified']}")
  capture = AudioStreamCapture(
    sample_rate=cfg.audio.sample_rate,
    blocksize=args.blocksize,
    device=args.device,
  )
  capture.start()
  print(
    f"Listening @ {capture.actual_sample_rate} Hz ({capture.actual_channels}ch) "
    "— Ctrl+C to stop. For Zoom/Teams, use a loopback / Stereo Mix / VB-Audio device."
  )
  try:
    for block in capture.blocks():
      for score in engine.process_pcm(block, capture.actual_sample_rate):
        _print_score(score)
  except KeyboardInterrupt:
    print("\nStopped.")
  finally:
    capture.stop()


def cmd_serve(args: argparse.Namespace) -> None:
  import uvicorn

  from voiceguard.app.server import create_app

  cfg = load_config()
  if args.host:
    cfg.server.host = args.host
  if args.port:
    cfg.server.port = args.port
  app = create_app(cfg)
  print(f"VoiceGuard Console: http://{cfg.server.host}:{cfg.server.port}")
  uvicorn.run(app, host=cfg.server.host, port=cfg.server.port)


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description="VoiceGuard — real-time AI voice forensics detector")
  sub = parser.add_subparsers(dest="command", required=True)

  p_dev = sub.add_parser("devices", help="List audio input devices")
  p_dev.set_defaults(func=cmd_devices)

  p_file = sub.add_parser("file", help="Analyze a WAV/FLAC/MP3/OGG/M4A file")
  p_file.add_argument("path", type=str)
  p_file.set_defaults(func=cmd_file)

  p_live = sub.add_parser("live", help="Monitor microphone or loopback in real time")
  p_live.add_argument("--device", type=int, default=None, help="sounddevice input index")
  p_live.add_argument("--blocksize", type=int, default=2048)
  p_live.set_defaults(func=cmd_live)

  p_srv = sub.add_parser("serve", help="Start hardened web forensics console")
  p_srv.add_argument("--host", default=None)
  p_srv.add_argument("--port", type=int, default=None)
  p_srv.set_defaults(func=cmd_serve)

  args = parser.parse_args(argv)
  args.func(args)


if __name__ == "__main__":
  main()
