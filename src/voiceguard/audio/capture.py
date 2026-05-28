"""Microphone and loopback capture for call monitoring."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterator

import numpy as np

logger = logging.getLogger(__name__)

try:
  import sounddevice as sd
except ImportError:  # pragma: no cover
  sd = None


def list_devices() -> list[dict]:
  if sd is None:
    return []
  devices = []
  for idx, dev in enumerate(sd.query_devices()):
    devices.append(
      {
        "index": idx,
        "name": dev["name"],
        "inputs": int(dev["max_input_channels"]),
        "outputs": int(dev["max_output_channels"]),
        "default_sr": dev["default_samplerate"],
      }
    )
  return devices


class AudioStreamCapture:
  """Non-blocking capture with a thread-safe queue."""

  def __init__(
    self,
    sample_rate: int = 16000,
    blocksize: int = 2048,
    device: int | None = None,
    channels: int = 1,
  ) -> None:
    if sd is None:
      raise RuntimeError("sounddevice is not installed")
    self.sample_rate = sample_rate
    self.blocksize = blocksize
    self.device = device
    self.channels = channels
    self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
    self._stream: sd.InputStream | None = None
    self._running = False

  def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ARG002
    if status:
      logger.debug("Audio status: %s", status)
    mono = np.mean(indata, axis=1).astype(np.float32) if indata.ndim > 1 else indata[:, 0].copy()
    try:
      self._queue.put_nowait(mono)
    except queue.Full:
      try:
        self._queue.get_nowait()
      except queue.Empty:
        pass
      self._queue.put_nowait(mono)

  def start(self) -> None:
    self._stream = sd.InputStream(
      samplerate=self.sample_rate,
      blocksize=self.blocksize,
      device=self.device,
      channels=self.channels,
      dtype="float32",
      callback=self._callback,
    )
    self._stream.start()
    self._running = True
    logger.info(
      "Capture started: device=%s sr=%s block=%s",
      self.device,
      self.sample_rate,
      self.blocksize,
    )

  def stop(self) -> None:
    self._running = False
    if self._stream:
      self._stream.stop()
      self._stream.close()
      self._stream = None

  def blocks(self) -> Iterator[np.ndarray]:
    while self._running:
      try:
        yield self._queue.get(timeout=0.5)
      except queue.Empty:
        continue

  def run_in_thread(self, handler: Callable[[np.ndarray], None]) -> threading.Thread:
    def _worker() -> None:
      for block in self.blocks():
        handler(block)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return thread
