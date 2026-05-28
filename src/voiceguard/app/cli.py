"""Command-line interface for VoiceGuard."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from voiceguard.audio.capture import AudioStreamCapture, list_devices
from voiceguard.config import load_config
from voiceguard.pipeline.engine import RealtimeDetectionEngine

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s [%(levelname)s] %(message)s",
)


def _load_wav(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
  try:
    import librosa
  except ImportError as exc:
    raise SystemExit("librosa required for file mode: pip install librosa") from exc
  audio, sr = librosa.load(path, sr=None, mono=True)
  if sr != target_sr:
    audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
  return audio.astype(np.float32), target_sr


def _print_score(score) -> None:
  flag = " *** ALERT ***" if score.alert else ""
  print(
    f"synthetic={score.synthetic_pct:5.1f}%  confidence={score.confidence_pct:5.1f}%  "
    f"risk={score.risk.value:9s}  src={score.source.value:10s}  "
    f"latency={score.latency_ms:5.0f}ms{flag}"
  )


def cmd_devices(_: argparse.Namespace) -> None:
  for dev in list_devices():
    print(f"[{dev['index']}] {dev['name']} (in={dev['inputs']}, sr={dev['default_sr']})")


def cmd_file(args: argparse.Namespace) -> None:
  cfg = load_config()
  engine = RealtimeDetectionEngine(cfg)
  audio, sr = _load_wav(Path(args.path), cfg.audio.sample_rate)
  hop = cfg.audio.hop_samples
  print(f"Analyzing {args.path} ({len(audio) / sr:.1f}s @ {sr} Hz)...")
  for start in range(0, len(audio), hop):
    block = audio[start : start + hop]
    for score in engine.process_pcm(block, sr):
      _print_score(score)


def cmd_live(args: argparse.Namespace) -> None:
  cfg = load_config()
  engine = RealtimeDetectionEngine(cfg)
  capture = AudioStreamCapture(
    sample_rate=cfg.audio.sample_rate,
    blocksize=args.blocksize,
    device=args.device,
  )
  capture.start()
  print("Listening… (Ctrl+C to stop). For Zoom/Teams, use a loopback / Stereo Mix device.")
  try:
    for block in capture.blocks():
      for score in engine.process_pcm(block, cfg.audio.sample_rate):
        _print_score(score)
  except KeyboardInterrupt:
    print("\nStopped.")
  finally:
    capture.stop()


def cmd_serve(args: argparse.Namespace) -> None:
  import uvicorn

  from voiceguard.app.server import create_app

  cfg = load_config()
  host = args.host or cfg.server.host
  port = args.port or cfg.server.port
  uvicorn.run(create_app(cfg), host=host, port=port)


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description="VoiceGuard — real-time AI voice detector")
  sub = parser.add_subparsers(dest="command", required=True)

  p_dev = sub.add_parser("devices", help="List audio input devices")
  p_dev.set_defaults(func=cmd_devices)

  p_file = sub.add_parser("file", help="Analyze a WAV/FLAC file")
  p_file.add_argument("path", type=str)
  p_file.set_defaults(func=cmd_file)

  p_live = sub.add_parser("live", help="Monitor microphone or loopback in real time")
  p_live.add_argument("--device", type=int, default=None, help="sounddevice input index")
  p_live.add_argument("--blocksize", type=int, default=2048)
  p_live.set_defaults(func=cmd_live)

  p_srv = sub.add_parser("serve", help="Start web dashboard")
  p_srv.add_argument("--host", default=None)
  p_srv.add_argument("--port", type=int, default=None)
  p_srv.set_defaults(func=cmd_serve)

  args = parser.parse_args(argv)
  args.func(args)


if __name__ == "__main__":
  main()
