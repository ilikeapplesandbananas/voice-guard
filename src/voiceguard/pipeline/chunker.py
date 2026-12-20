"""Efficient NumPy sliding-window chunker for low-latency audio streaming."""

from __future__ import annotations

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
  """Buffers incoming float32 PCM and emits overlapping fixed-size windows."""

  def __init__(self, cfg: AudioConfig) -> None:
    if cfg.hop_samples <= 0 or cfg.hop_samples > cfg.chunk_samples:
      raise ValueError("hop_samples must be in (0, chunk_samples]")
    self.sample_rate = cfg.sample_rate
    self.chunk_samples = cfg.chunk_samples
    self.hop_samples = cfg.hop_samples
    self._buffer = np.empty(0, dtype=np.float32)
    self._chunk_index = 0

  def push(self, pcm: np.ndarray) -> list[AudioChunk]:
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size == 0:
      return []
    self._buffer = np.concatenate((self._buffer, arr)) if self._buffer.size else arr.copy()
    ready: list[AudioChunk] = []

    offset = 0
    buf_len = self._buffer.shape[0]
    while buf_len - offset >= self.chunk_samples:
      window = self._buffer[offset : offset + self.chunk_samples].copy()
      ready.append(
        AudioChunk(
          samples=window,
          sample_rate=self.sample_rate,
          chunk_index=self._chunk_index,
          is_partial=False,
        )
      )
      self._chunk_index += 1
      offset += self.hop_samples

    if offset > 0:
      self._buffer = self._buffer[offset:].copy()
    return ready

  def flush(self, min_samples: int | None = None) -> AudioChunk | None:
    """Emit remaining buffered audio (tile-padded) so short clips < 4s are scored."""
    threshold = min_samples if min_samples is not None else max(self.sample_rate // 2, 1)
    if self._buffer.shape[0] < threshold:
      return None
    samples = self._buffer
    is_partial = samples.shape[0] < self.chunk_samples
    if is_partial:
      repeats = int(np.ceil(self.chunk_samples / max(samples.shape[0], 1)))
      samples = np.tile(samples, repeats)[: self.chunk_samples].astype(np.float32)
    else:
      samples = samples[: self.chunk_samples].copy()
    chunk = AudioChunk(
      samples=samples,
      sample_rate=self.sample_rate,
      chunk_index=self._chunk_index,
      is_partial=is_partial,
    )
    self._chunk_index += 1
    self._buffer = np.empty(0, dtype=np.float32)
    return chunk

  def reset(self) -> None:
    self._buffer = np.empty(0, dtype=np.float32)
    self._chunk_index = 0
