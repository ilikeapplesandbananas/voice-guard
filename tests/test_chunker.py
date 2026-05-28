import numpy as np

from voiceguard.config import AudioConfig
from voiceguard.pipeline.chunker import SlidingWindowChunker


def test_chunker_emits_windows():
  cfg = AudioConfig(chunk_samples=1000, hop_samples=400, sample_rate=16000)
  chunker = SlidingWindowChunker(cfg)
  chunks = []
  for _ in range(4):
    chunks.extend(chunker.push(np.ones(500, dtype=np.float32) * 0.1))
  assert len(chunks) >= 1
  assert chunks[0].samples.shape[0] == 1000
