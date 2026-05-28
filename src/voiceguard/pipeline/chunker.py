"""Sliding-window chunker for low-latency streaming."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from voiceguard.config import AudioConfig


@dataclass
class AudioChunk:
  samples: np.ndarray
  sample_rate: int
  chunk_index: int
  is_partial: bool


class SlidingWindowChunker:
  """
  Buffers incoming PCM and emits overlapping analysis windows.

  - Fills a ring buffer until `chunk_samples` are available.
  - Advances by `hop_samples` for real-time updates (~0.75s default).
  - Marks early windows as partial until the buffer has seen enough audio.
  """

  def __init__(self, cfg: AudioConfig) -> None:
    self.sample_rate = cfg.sample_rate
    self.chunk_samples = cfg.chunk_samples
    self.hop_samples = cfg.hop_samples
    self._buffer: deque[float] = deque(maxlen=self.chunk_samples * 2)
    self._chunk_index = 0
    self._total_samples = 0

  def push(self, pcm: np.ndarray) -> list[AudioChunk]:
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    self._buffer.extend(pcm.tolist())
    self._total_samples += pcm.shape[0]
    ready: list[AudioChunk] = []

    while len(self._buffer) >= self.chunk_samples:
      window = np.array(list(self._buffer)[: self.chunk_samples], dtype=np.float32)
      is_partial = self._total_samples < self.chunk_samples
      ready.append(
        AudioChunk(
          samples=window,
          sample_rate=self.sample_rate,
          chunk_index=self._chunk_index,
          is_partial=is_partial,
        )
      )
      self._chunk_index += 1
      for _ in range(self.hop_samples):
        if self._buffer:
          self._buffer.popleft()
    return ready

  def flush(self) -> AudioChunk | None:
    if len(self._buffer) < self.sample_rate:
      return None
    samples = np.array(self._buffer, dtype=np.float32)
    if samples.shape[0] < self.chunk_samples:
      repeats = int(np.ceil(self.chunk_samples / max(samples.shape[0], 1)))
      samples = np.tile(samples, repeats)[: self.chunk_samples]
    return AudioChunk(
      samples=samples,
      sample_rate=self.sample_rate,
      chunk_index=self._chunk_index,
      is_partial=True,
    )
