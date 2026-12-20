#!/usr/bin/env python3
"""Generate a short test WAV and run VoiceGuard (no mic needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SAMPLE_RATE = 16000
DURATION = 6.0


def make_test_tone() -> np.ndarray:
  t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION), endpoint=False)
  # Speech-band harmonic stack resembling voiced speech (not a real spoof sample)
  sig = 0.25 * np.sin(2 * np.pi * 220 * t)
  sig += 0.18 * np.sin(2 * np.pi * 440 * t)
  sig += 0.12 * np.sin(2 * np.pi * 880 * t)
  env = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)
  return (sig * env).astype(np.float32)


def main() -> None:
  import soundfile as sf

  out = ROOT / "samples" / "test_voice.wav"
  out.parent.mkdir(parents=True, exist_ok=True)
  audio = make_test_tone()
  sf.write(out, audio, SAMPLE_RATE)
  print(f"Wrote {out}")

  from voiceguard.pipeline.engine import RealtimeDetectionEngine

  engine = RealtimeDetectionEngine()
  st = engine.detector.status()
  print(f"Models: {st['models']} | SHA-256 verified: {st['integrity_verified']}")
  hop = engine.cfg.audio.hop_samples
  print("\n--- Detection stream ---")
  for start in range(0, len(audio), hop):
    for score in engine.process_pcm(audio[start : start + hop], SAMPLE_RATE):
      print(
        f"synthetic={score.synthetic_pct:5.1f}%  conf={score.confidence_pct:5.1f}%  "
        f"risk={score.risk.value}  src={score.source.value}  models={score.model_scores}"
      )
  tail = engine.flush()
  if tail is not None:
    print(
      f"synthetic={tail.synthetic_pct:5.1f}%  conf={tail.confidence_pct:5.1f}%  "
      f"risk={tail.risk.value}  src={tail.source.value}  (flush)"
    )


if __name__ == "__main__":
  main()
