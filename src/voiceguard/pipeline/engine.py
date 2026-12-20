"""Real-time detection engine with isolated per-session chunking and scoring."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace

from voiceguard.config import AppConfig, load_config
from voiceguard.detectors.ensemble import FallbackDetectorChain
from voiceguard.features.preprocess import resample_mono
from voiceguard.pipeline.chunker import SlidingWindowChunker
from voiceguard.pipeline.scorer import SessionScore, SessionScorer

logger = logging.getLogger(__name__)


class RealtimeDetectionEngine:
  """Detection session wrapping a chunker, shared immutable detector, and scorer."""

  def __init__(
    self,
    cfg: AppConfig | None = None,
    detector: FallbackDetectorChain | None = None,
  ) -> None:
    self.cfg = cfg or load_config()
    self.detector = detector if detector is not None else FallbackDetectorChain(self.cfg)
    self.chunker = SlidingWindowChunker(self.cfg.audio)
    self.scorer = SessionScorer(self.cfg)

  def reset(self) -> None:
    self.chunker.reset()
    self.scorer.reset()

  def _score_chunk(self, chunk) -> SessionScore:
    t0 = time.perf_counter()
    verdict = self.detector.score(chunk.samples, chunk.sample_rate)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if chunk.is_partial:
      verdict = replace(
        verdict,
        confidence_pct=verdict.confidence_pct * 0.8,
        note=(verdict.note + ";partial_window").strip(";"),
      )
    return self.scorer.update(verdict, chunk.chunk_index, latency_ms)

  def process_pcm(self, pcm, sample_rate: int) -> list[SessionScore]:
    resampled = resample_mono(pcm, sample_rate, self.cfg.audio.sample_rate)
    results: list[SessionScore] = []
    for chunk in self.chunker.push(resampled):
      results.append(self._score_chunk(chunk))
    return results

  def flush(self, min_samples: int | None = None) -> SessionScore | None:
    chunk = self.chunker.flush(min_samples=min_samples)
    if chunk is None:
      return None
    return self._score_chunk(chunk)

  def score_to_dict(self, score: SessionScore) -> dict:
    d = asdict(score)
    d["risk"] = score.risk.value
    d["source"] = score.source.value
    return d


def stream_scores(
  pcm_iterator: Iterator,
  sample_rate: int,
  cfg: AppConfig | None = None,
  on_score: Callable[[dict], None] | None = None,
) -> Iterator[dict]:
  engine = RealtimeDetectionEngine(cfg)
  for pcm in pcm_iterator:
    for score in engine.process_pcm(pcm, sample_rate):
      payload = engine.score_to_dict(score)
      if on_score:
        on_score(payload)
      yield payload
  final = engine.flush()
  if final is not None:
    payload = engine.score_to_dict(final)
    if on_score:
      on_score(payload)
    yield payload
