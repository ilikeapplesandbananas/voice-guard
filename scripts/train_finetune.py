#!/usr/bin/env python3
"""
Fine-tune RawNet2 on local folders:
  data/real/  — human speech (label: 1 = bonafide)
  data/fake/  — AI / spoof speech (label: 0 = spoof)

Fixes from v1:
- Dynamic inverse-frequency class weights (defaults to balanced [1, 1] instead of biased [0.1, 0.9]).
- Uses NLLLoss matching RawNet2's LogSoftmax output (no double log-softmax!).
- Random 4s cropping + lightweight VoIP noise/gain augmentation during training.
- Reports Accuracy, ROC-AUC, and EER on validation set.
- Safe weights_only=True loading only.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceguard.features.preprocess import pad_or_trim  # noqa: E402
from voiceguard.models.rawnet2 import build_rawnet2  # noqa: E402

CHUNK = 64600
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def _augment(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  # Random gain jitter (-6 dB to +3 dB)
  gain = float(10.0 ** (rng.uniform(-6.0, 3.0) / 20.0))
  out = audio * gain
  # Mild additive Gaussian noise (VoIP mic floor)
  if rng.random() < 0.6:
    noise_std = float(10.0 ** (rng.uniform(-55.0, -32.0) / 20.0))
    out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
  return np.clip(out, -1.0, 1.0).astype(np.float32)


class FolderAntiSpoofDataset(Dataset):
  def __init__(self, files: list[tuple[Path, int]], train: bool = False, seed: int = 42) -> None:
    self.files = files
    self.train = train
    self.rng = np.random.default_rng(seed)

  def __len__(self) -> int:
    return len(self.files)

  def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
    import librosa

    path, label = self.files[idx]
    audio, _ = librosa.load(path, sr=16000, mono=True)
    audio = audio.astype(np.float32)
    if self.train and audio.shape[0] > CHUNK:
      start = int(self.rng.integers(0, audio.shape[0] - CHUNK + 1))
      audio = audio[start : start + CHUNK]
    else:
      audio = pad_or_trim(audio, CHUNK)
    if self.train:
      audio = _augment(audio, self.rng)
    return torch.from_numpy(audio), label


def collect_files(data_root: Path) -> list[tuple[Path, int]]:
  real_dir = data_root / "real"
  fake_dir = data_root / "fake"
  if not real_dir.is_dir() or not fake_dir.is_dir():
    raise SystemExit(
      f"Expected {real_dir} and {fake_dir}\n"
      "Create them and add audio files (human → real, AI → fake)."
    )
  files: list[tuple[Path, int]] = []
  for path in sorted(real_dir.rglob("*")):
    if path.suffix.lower() in AUDIO_EXT:
      files.append((path, 1))  # bonafide
  for path in sorted(fake_dir.rglob("*")):
    if path.suffix.lower() in AUDIO_EXT:
      files.append((path, 0))  # spoof
  if len(files) < 4:
    raise SystemExit(f"Need at least 4 audio files total; found {len(files)}")
  return files


def split_train_val(
  files: list[tuple[Path, int]], val_ratio: float, seed: int
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
  rng = random.Random(seed)
  by_class: dict[int, list[tuple[Path, int]]] = {0: [], 1: []}
  for item in files:
    by_class[item[1]].append(item)
  train: list[tuple[Path, int]] = []
  val: list[tuple[Path, int]] = []
  for label in (0, 1):
    items = list(by_class[label])
    rng.shuffle(items)
    n_val = max(1, int(len(items) * val_ratio)) if len(items) > 1 else 0
    val.extend(items[:n_val])
    train.extend(items[n_val:])
  rng.shuffle(train)
  rng.shuffle(val)
  return train, val


def compute_class_weights(train_files: list[tuple[Path, int]], device: torch.device) -> torch.Tensor:
  counts = [sum(1 for _, y in train_files if y == c) for c in (0, 1)]
  total = sum(counts)
  if any(c == 0 for c in counts):
    return torch.tensor([1.0, 1.0], device=device)
  weights = [total / (2.0 * c) for c in counts]
  return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_eer(y_true: np.ndarray, spoof_scores: np.ndarray) -> float:
  if len(np.unique(y_true)) < 2:
    return float("nan")
  fpr, tpr, _ = roc_curve(y_true, spoof_scores, pos_label=1)
  fnr = 1.0 - tpr
  idx = int(np.nanargmin(np.abs(fnr - fpr)))
  return float((fpr[idx] + fnr[idx]) / 2.0) * 100.0


def evaluate(loader: DataLoader, model: nn.Module, device: torch.device) -> tuple[float, float, float]:
  model.eval()
  all_y: list[int] = []
  all_spoof_p: list[float] = []
  with torch.no_grad():
    for x, y in loader:
      x = x.to(device)
      log_probs = model(x)
      probs = torch.exp(log_probs)
      all_spoof_p.extend(probs[:, 0].cpu().numpy().tolist())
      all_y.extend(y.numpy().tolist())
  y_arr = np.array(all_y, dtype=np.int32)
  # Convert to spoof=1 ground truth for ROC/EER
  y_spoof = (y_arr == 0).astype(np.int32)
  scores = np.array(all_spoof_p, dtype=np.float32)
  preds = (scores >= 0.5).astype(np.int32)
  acc = float(np.mean(preds == y_spoof)) * 100.0
  auc = float(roc_auc_score(y_spoof, scores)) if len(np.unique(y_spoof)) == 2 else float("nan")
  eer = compute_eer(y_spoof, scores)
  return acc, auc, eer


def main() -> None:
  parser = argparse.ArgumentParser(description="Fine-tune RawNet2 on data/real and data/fake")
  parser.add_argument("--data", type=Path, default=ROOT / "data")
  parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "rawnet2_asvspoof.pth")
  parser.add_argument("--out-dir", type=Path, default=ROOT / "weights" / "finetuned")
  parser.add_argument("--epochs", type=int, default=15)
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument("--lr", type=float, default=1e-5)
  parser.add_argument("--val-ratio", type=float, default=0.2)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cpu")
  args = parser.parse_args()

  torch.manual_seed(args.seed)
  device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
  files = collect_files(args.data)
  train_files, val_files = split_train_val(files, args.val_ratio, args.seed)
  print(f"Train: {len(train_files)}  Val: {len(val_files)}  Device: {device}")

  train_loader = DataLoader(
    FolderAntiSpoofDataset(train_files, train=True, seed=args.seed),
    batch_size=args.batch_size,
    shuffle=True,
    drop_last=False,
  )
  val_loader = DataLoader(
    FolderAntiSpoofDataset(val_files, train=False, seed=args.seed),
    batch_size=args.batch_size,
    shuffle=False,
  )

  model = build_rawnet2(str(device), asvspoof_compat=True).to(device)
  if args.weights.is_file():
    state = torch.load(args.weights, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
      state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if "Sinc_conv.filters" not in k]
    if bad_missing or unexpected:
      raise SystemExit(
        f"Checkpoint mismatch: missing={len(bad_missing)} unexpected={len(unexpected)}"
      )
    print(f"Loaded verified state_dict: {args.weights}")
  else:
    print("Warning: no checkpoint — training from random init (not recommended)")

  class_weights = compute_class_weights(train_files, device)
  print(f"Dynamic class weights [spoof, bonafide]: {class_weights.tolist()}")
  criterion = nn.NLLLoss(weight=class_weights)
  optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

  args.out_dir.mkdir(parents=True, exist_ok=True)
  best_score = -1.0
  best_path = args.out_dir / "rawnet2_finetuned.pth"

  for epoch in range(args.epochs):
    model.train()
    running = 0.0
    steps = 0
    for x, y in train_loader:
      if x.size(0) < 2:
        # BatchNorm1d requires batch size >= 2 in train mode.
        continue
      x, y = x.to(device), y.to(device)
      optimizer.zero_grad()
      loss = criterion(model(x), y)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
      optimizer.step()
      running += loss.item()
      steps += 1

    val_acc, val_auc, val_eer = evaluate(val_loader, model, device)
    avg_loss = running / max(steps, 1)
    metric = val_auc if np.isfinite(val_auc) else (val_acc / 100.0)
    print(
      f"epoch {epoch + 1:2d}/{args.epochs}  loss={avg_loss:.4f}  "
      f"val_acc={val_acc:.1f}%  roc_auc={val_auc:.3f}  eer={val_eer:.1f}%"
    )
    if metric >= best_score:
      best_score = metric
      torch.save(model.state_dict(), best_path)
      print(f"  saved {best_path}")

  print(f"\nDone. Best checkpoint: {best_path}")


if __name__ == "__main__":
  main()
