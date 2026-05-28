#!/usr/bin/env python3
"""
Fine-tune RawNet2 on local folders:
  data/real/  — human speech (label: bonafide)
  data/fake/  — AI / spoof speech (label: spoof)

Does NOT train during live calls. Run offline, then export ONNX and swap weights.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceguard.features.preprocess import pad_or_trim
from voiceguard.models.rawnet2 import build_rawnet2

CHUNK = 64600
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


class FolderAntiSpoofDataset(Dataset):
  def __init__(self, files: list[tuple[Path, int]]) -> None:
    self.files = files

  def __len__(self) -> int:
    return len(self.files)

  def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
    path, label = self.files[idx]
    try:
      import librosa
    except ImportError as exc:
      raise SystemExit("pip install librosa") from exc
    audio, _ = librosa.load(path, sr=16000, mono=True)
    audio = pad_or_trim(audio.astype(np.float32), CHUNK)
    return torch.tensor(audio), label


def collect_files(data_root: Path) -> list[tuple[Path, int]]:
  real_dir = data_root / "real"
  fake_dir = data_root / "fake"
  if not real_dir.is_dir() or not fake_dir.is_dir():
    raise SystemExit(
      f"Expected {real_dir} and {fake_dir}\n"
      "Create them and add .wav/.flac files (human → real, AI → fake)."
    )
  files: list[tuple[Path, int]] = []
  for path in real_dir.rglob("*"):
    if path.suffix.lower() in AUDIO_EXT:
      files.append((path, 1))  # bonafide
  for path in fake_dir.rglob("*"):
    if path.suffix.lower() in AUDIO_EXT:
      files.append((path, 0))  # spoof
  if len(files) < 4:
    raise SystemExit(f"Need at least 4 audio files total; found {len(files)}")
  return files


def split_train_val(
  files: list[tuple[Path, int]], val_ratio: float, seed: int
) -> tuple[list, list]:
  rng = random.Random(seed)
  by_class: dict[int, list] = {0: [], 1: []}
  for item in files:
    by_class[item[1]].append(item)
  train, val = [], []
  for label in (0, 1):
    rng.shuffle(by_class[label])
    n_val = max(1, int(len(by_class[label]) * val_ratio))
    val.extend(by_class[label][:n_val])
    train.extend(by_class[label][n_val:])
  rng.shuffle(train)
  rng.shuffle(val)
  return train, val


def accuracy(loader: DataLoader, model: nn.Module, device: torch.device) -> float:
  model.eval()
  correct = total = 0
  with torch.no_grad():
    for x, y in loader:
      x, y = x.to(device), y.to(device)
      pred = model(x).argmax(dim=1)
      correct += (pred == y).sum().item()
      total += y.size(0)
  return 100.0 * correct / max(total, 1)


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

  device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
  files = collect_files(args.data)
  train_files, val_files = split_train_val(files, args.val_ratio, args.seed)
  print(f"Train: {len(train_files)}  Val: {len(val_files)}  Device: {device}")

  train_loader = DataLoader(
    FolderAntiSpoofDataset(train_files),
    batch_size=args.batch_size,
    shuffle=True,
    drop_last=len(train_files) > args.batch_size,
  )
  val_loader = DataLoader(FolderAntiSpoofDataset(val_files), batch_size=args.batch_size, shuffle=False)

  model = build_rawnet2(str(device)).to(device)
  if args.weights.exists():
    state = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint: {args.weights}")
  else:
    print("Warning: no checkpoint — training from random init (not recommended)")

  # Spoofs are rarer in the wild; weight bonafide slightly less (same as ASVspoof baseline)
  weight = torch.tensor([0.1, 0.9], device=device)
  criterion = nn.CrossEntropyLoss(weight=weight)
  optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

  args.out_dir.mkdir(parents=True, exist_ok=True)
  best_acc = 0.0
  best_path = args.out_dir / "rawnet2_finetuned.pth"

  for epoch in range(args.epochs):
    model.train()
    running = 0.0
    for x, y in train_loader:
      x, y = x.to(device), y.to(device)
      optimizer.zero_grad()
      loss = criterion(model(x), y)
      loss.backward()
      optimizer.step()
      running += loss.item()

    val_acc = accuracy(val_loader, model, device)
    avg_loss = running / max(len(train_loader), 1)
    print(f"epoch {epoch + 1}/{args.epochs}  loss={avg_loss:.4f}  val_acc={val_acc:.1f}%")
    if val_acc >= best_acc:
      best_acc = val_acc
      torch.save(model.state_dict(), best_path)
      print(f"  saved {best_path}")

  print(f"\nDone. Best val accuracy: {best_acc:.1f}%")
  print("Deploy:")
  print(f"  copy {best_path} weights\\rawnet2_asvspoof.pth")
  print("  python scripts/export_onnx.py")


if __name__ == "__main__":
  main()
