import numpy as np
import pytest

from voiceguard.config import AudioConfig, DetectionConfig, ServerConfig
from voiceguard.pipeline.chunker import SlidingWindowChunker


def test_chunker_emits_windows():
  cfg = AudioConfig(chunk_samples=8000, hop_samples=4000, sample_rate=16000)
  chunker = SlidingWindowChunker(cfg)
  chunks = []
  for _ in range(4):
    chunks.extend(chunker.push(np.ones(3000, dtype=np.float32) * 0.1))
  assert len(chunks) == 2
  assert chunks[0].samples.shape == (8000,)
  assert chunks[0].is_partial is False
  assert chunks[1].chunk_index == 1


def test_chunker_flush_short_clip():
  cfg = AudioConfig(chunk_samples=16000, hop_samples=4000, sample_rate=16000)
  chunker = SlidingWindowChunker(cfg)
  short = np.linspace(-0.5, 0.5, 10000, dtype=np.float32)
  assert chunker.push(short) == []
  flushed = chunker.flush()
  assert flushed is not None
  assert flushed.samples.shape == (16000,)
  assert flushed.is_partial is True
  # Second flush returns None (buffer cleared)
  assert chunker.flush() is None


def test_chunker_reset_clears_state():
  cfg = AudioConfig(chunk_samples=8000, hop_samples=4000, sample_rate=16000)
  chunker = SlidingWindowChunker(cfg)
  chunker.push(np.ones(8000, dtype=np.float32))
  chunker.reset()
  assert chunker.flush() is None
  chunks = chunker.push(np.ones(8000, dtype=np.float32))
  assert chunks[0].chunk_index == 0


def test_config_validation_rejects_invalid_bounds():
  with pytest.raises(ValueError):
    AudioConfig(hop_samples=0)
  with pytest.raises(ValueError):
    AudioConfig(hop_samples=70000, chunk_samples=64600)
  with pytest.raises(ValueError):
    DetectionConfig(ema_alpha=0.0)
  with pytest.raises(ValueError):
    DetectionConfig(consecutive_alert_chunks=0)
  with pytest.raises(ValueError):
    ServerConfig(port=99999)
