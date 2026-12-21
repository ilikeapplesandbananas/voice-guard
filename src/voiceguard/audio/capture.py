"""Microphone and loopback capture with Windows WASAPI/Stereo Mix fallback probing."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterator

import numpy as np

logger = logging.getLogger(__name__)

try:
  import sounddevice as sd
except Exception:  # noqa: BLE001 (missing libportaudio or no audio daemon on headless Linux)
  sd = None

LOOPBACK_KEYWORDS = (
  "stereo mix",
  "vb-audio",
  "cable output",
  "voicemeeter",
  "loopback",
  "what u hear",
  "blackhole",
  "monitor of",
  "wave out",
)


def is_loopback_device(name: str) -> bool:
  low = name.lower()
  return any(kw in low for kw in LOOPBACK_KEYWORDS)


def list_devices() -> list[dict]:
  if sd is None:
    return []
  devices = []
  for idx, dev in enumerate(sd.query_devices()):
    inputs = int(dev["max_input_channels"])
    if inputs <= 0:
      continue
    name = str(dev["name"])
    devices.append(
      {
        "index": idx,
        "name": name,
        "inputs": inputs,
        "outputs": int(dev["max_output_channels"]),
        "default_sr": int(round(float(dev["default_samplerate"]))),
        "is_loopback": is_loopback_device(name),
      }
    )
  return devices


class AudioStreamCapture:
  """Non-blocking capture that automatically adapts to native device SR/channels."""

  def __init__(
    self,
    sample_rate: int = 16000,
    blocksize: int = 2048,
    device: int | None = None,
    channels: int = 1,
  ) -> None:
    if sd is None:
      raise RuntimeError("sounddevice is not installed")
    self.requested_sample_rate = sample_rate
    self.actual_sample_rate = sample_rate
    self.blocksize = blocksize
    self.device = device
    self.requested_channels = channels
    self.actual_channels = channels
    self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
    self._stream: sd.InputStream | None = None
    self._running = False

  def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ARG002
    if status:
      logger.debug("Audio status: %s", status)
    if indata.ndim > 1:
      mono = np.mean(indata, axis=1, dtype=np.float32) if indata.shape[1] > 1 else indata[:, 0].copy()
    else:
      mono = np.asarray(indata, dtype=np.float32).copy()
    try:
      self._queue.put_nowait(mono)
    except queue.Full:
      try:
        self._queue.get_nowait()
      except queue.Empty:
        pass
      try:
        self._queue.put_nowait(mono)
      except queue.Full:
        pass

  def _candidate_configs(self) -> list[tuple[int, int]]:
    candidates: list[tuple[int, int]] = [(self.requested_sample_rate, self.requested_channels)]
    try:
      dev_info = sd.query_devices(self.device, kind="input")
      native_sr = int(round(float(dev_info.get("default_samplerate") or self.requested_sample_rate)))
      max_ch = int(dev_info.get("max_input_channels") or 1)
      native_ch = min(max_ch, 2) if max_ch >= 2 else 1
      for sr in (self.requested_sample_rate, native_sr, 48000, 44100):
        for ch in (self.requested_channels, native_ch, 2):
          if ch <= max_ch and (sr, ch) not in candidates:
            candidates.append((sr, ch))
    except Exception:  # noqa: BLE001
      pass
    return candidates

  def start(self) -> None:
    last_err: Exception | None = None
    for sr, ch in self._candidate_configs():
      scaled_block = max(256, int(round(self.blocksize * (sr / self.requested_sample_rate))))
      try:
        stream = sd.InputStream(
          samplerate=sr,
          blocksize=scaled_block,
          device=self.device,
          channels=ch,
          dtype="float32",
          callback=self._callback,
        )
        stream.start()
        self._stream = stream
        self.actual_sample_rate = sr
        self.actual_channels = ch
        self._running = True
        logger.info(
          "Capture started: device=%s sr=%s (req=%s) ch=%s block=%s",
          self.device,
          sr,
          self.requested_sample_rate,
          ch,
          scaled_block,
        )
        return
      except Exception as exc:  # noqa: BLE001
        last_err = exc
        continue
    raise RuntimeError(f"Could not open audio input device {self.device}: {last_err}")

  def stop(self) -> None:
    self._running = False
    if self._stream is not None:
      try:
        self._stream.stop()
        self._stream.close()
      except Exception:  # noqa: BLE001
        pass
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
