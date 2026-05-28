"""Real-time detection engine: capture → chunk → detect → score."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace

from voiceguard.config import AppConfig, load_config
from voiceguard.detectors.ensemble import FallbackDetectorChain
from voiceguard.pipeline.chunker import SlidingWindowChunker
from voiceguard.pipeline.scorer import SessionScore, SessionScorer

logger = logging.getLogger(__name__)


class RealtimeDetectionEngine:
  def __init__(self, cfg: AppConfig | None = None) -> None:
    self.cfg = cfg or load_config()
    self.chunker = SlidingWindowChunker(self.cfg.audio)
    self.detector = FallbackDetectorChain(self.cfg)
    self.scorer = SessionScorer(self.cfg)

  def process_pcm(self, pcm, sample_rate: int) -> list[SessionScore]:
    results: list[SessionScore] = []
    for chunk in self.chunker.push(pcm):
      t0 = time.perf_counter()
      verdict = self.detector.score(chunk.samples, chunk.sample_rate)
      latency_ms = (time.perf_counter() - t0) * 1000.0
      if chunk.is_partial:
        verdict = replace(
          verdict,
          confidence_pct=verdict.confidence_pct * 0.7,
          note=(verdict.note + ";partial_window").strip(";"),
        )
      results.append(self.scorer.update(verdict, chunk.chunk_index, latency_ms))
    return results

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
