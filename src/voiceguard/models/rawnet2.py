"""RawNet2 anti-spoofing backbone (ASVspoof 2021 LA/DF baseline compatible)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

RAWNET_MODEL_CONFIG: dict[str, Any] = {
  "nb_samp": 64600,
  "first_conv": 1024,
  "in_channels": 1,
  "filts": [20, [20, 20], [20, 128], [128, 128]],
  "blocks": [2, 4],
  "nb_fc_node": 1024,
  "gru_node": 1024,
  "nb_gru_layer": 3,
  "nb_classes": 2,
}


class SincConv(nn.Module):
  """Band-pass sinc filters precomputed once (ONNX/torch.export friendly)."""

  @staticmethod
  def to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595 * np.log10(1 + hz / 700)

  @staticmethod
  def to_hz(mel: np.ndarray) -> np.ndarray:
    return 700 * (10 ** (mel / 2595) - 1)

  @staticmethod
  def _build_filters(
    out_channels: int,
    kernel_size: int,
    sample_rate: int,
  ) -> torch.Tensor:
    nfft = 512
    f = int(sample_rate / 2) * np.linspace(0, 1, int(nfft / 2) + 1)
    fmel = SincConv.to_mel(f)
    mel_edges = np.linspace(np.min(fmel), np.max(fmel), out_channels + 1)
    hz_edges = SincConv.to_hz(mel_edges)
    hsupp = np.arange(-(kernel_size - 1) / 2, (kernel_size - 1) / 2 + 1)
    window = np.hamming(kernel_size)
    filters = np.zeros((out_channels, kernel_size), dtype=np.float32)
    for i in range(out_channels):
      fmin, fmax = hz_edges[i], hz_edges[i + 1]
      h_high = (2 * fmax / sample_rate) * np.sinc(2 * fmax * hsupp / sample_rate)
      h_low = (2 * fmin / sample_rate) * np.sinc(2 * fmin * hsupp / sample_rate)
      filters[i, :] = window * (h_high - h_low)
    return torch.from_numpy(filters).unsqueeze(1)  # (C, 1, K)

  def __init__(
    self,
    device: torch.device | str,
    out_channels: int,
    kernel_size: int,
    in_channels: int = 1,
    sample_rate: int = 16000,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
  ) -> None:
    super().__init__()
    if in_channels != 1:
      raise ValueError("SincConv only supports one input channel")
    self.out_channels = out_channels
    self.kernel_size = kernel_size + (kernel_size % 2 == 0)
    self.sample_rate = sample_rate
    self.stride = stride
    self.padding = padding
    self.dilation = dilation
    filters = self._build_filters(out_channels, self.kernel_size, sample_rate)
    self.register_buffer("filters", filters)

  def forward(self, x: Tensor) -> Tensor:
    weight = self.filters.to(dtype=x.dtype, device=x.device)
    return F.conv1d(x, weight, stride=self.stride, padding=self.padding, dilation=self.dilation)


class ResidualBlock(nn.Module):
  def __init__(
    self,
    nb_filts: list[int],
    first: bool = False,
    asvspoof_compat: bool = True,
  ) -> None:
    super().__init__()
    self.first = first
    self.asvspoof_compat = asvspoof_compat
    if not self.first:
      self.bn1 = nn.BatchNorm1d(nb_filts[0])
    self.lrelu = nn.LeakyReLU(0.3)
    self.conv1 = nn.Conv1d(nb_filts[0], nb_filts[1], 3, padding=1, stride=1)
    self.bn2 = nn.BatchNorm1d(nb_filts[1])
    self.conv2 = nn.Conv1d(nb_filts[1], nb_filts[1], 3, padding=1, stride=1)
    self.downsample = nb_filts[0] != nb_filts[1]
    if self.downsample:
      self.conv_downsample = nn.Conv1d(nb_filts[0], nb_filts[1], 1, stride=1)
    self.mp = nn.MaxPool1d(3)

  def forward(self, x: Tensor) -> Tensor:
    identity = x
    if self.asvspoof_compat:
      # Official ASVspoof 2021 LA/DF Baseline-RawNet2 forward behavior:
      # `conv1` consumes raw `x` directly, matching pretrained checkpoint weights.
      if not self.first:
        _ = self.lrelu(self.bn1(x))
      out = self.conv1(x)
    else:
      out = self.lrelu(self.bn1(x)) if not self.first else x
      out = self.conv1(out)
    out = self.bn2(out)
    out = self.lrelu(out)
    out = self.conv2(out)
    if self.downsample:
      identity = self.conv_downsample(identity)
    return self.mp(out + identity)


class RawNet2(nn.Module):
  """End-to-end anti-spoofing RawNet2 (ICASSP 2021 / ASVspoof baseline)."""

  def __init__(
    self,
    d_args: dict[str, Any],
    device: torch.device | str = "cpu",
    asvspoof_compat: bool = True,
  ) -> None:
    super().__init__()
    self.device = device
    self.asvspoof_compat = asvspoof_compat
    self.Sinc_conv = SincConv(
      device=device,
      out_channels=d_args["filts"][0],
      kernel_size=d_args["first_conv"],
      in_channels=d_args["in_channels"],
    )
    self.first_bn = nn.BatchNorm1d(d_args["filts"][0])
    self.selu = nn.SELU(inplace=True)
    f1 = list(d_args["filts"][1])
    f2 = list(d_args["filts"][2])
    f2_deep = [f2[1], f2[1]]
    self.block0 = nn.Sequential(ResidualBlock(f1, first=True, asvspoof_compat=asvspoof_compat))
    self.block1 = nn.Sequential(ResidualBlock(f1, asvspoof_compat=asvspoof_compat))
    self.block2 = nn.Sequential(ResidualBlock(f2, asvspoof_compat=asvspoof_compat))
    self.block3 = nn.Sequential(ResidualBlock(f2_deep, asvspoof_compat=asvspoof_compat))
    self.block4 = nn.Sequential(ResidualBlock(f2_deep, asvspoof_compat=asvspoof_compat))
    self.block5 = nn.Sequential(ResidualBlock(f2_deep, asvspoof_compat=asvspoof_compat))
    self.avgpool = nn.AdaptiveAvgPool1d(1)
    self.fc_attention0 = self._attention_fc(f1[-1], f1[-1])
    self.fc_attention1 = self._attention_fc(f1[-1], f1[-1])
    self.fc_attention2 = self._attention_fc(f2[-1], f2[-1])
    self.fc_attention3 = self._attention_fc(f2_deep[-1], f2_deep[-1])
    self.fc_attention4 = self._attention_fc(f2_deep[-1], f2_deep[-1])
    self.fc_attention5 = self._attention_fc(f2_deep[-1], f2_deep[-1])
    self.bn_before_gru = nn.BatchNorm1d(f2_deep[-1])
    self.gru = nn.GRU(
      f2_deep[-1],
      d_args["gru_node"],
      num_layers=d_args["nb_gru_layer"],
      batch_first=True,
    )
    self.fc1_gru = nn.Linear(d_args["gru_node"], d_args["nb_fc_node"])
    self.fc2_gru = nn.Linear(d_args["nb_fc_node"], d_args["nb_classes"], bias=True)
    self.sig = nn.Sigmoid()
    self.logsoftmax = nn.LogSoftmax(dim=1)

  @staticmethod
  def _attention_fc(in_features: int, out_features: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, out_features))

  def _attend(self, x: Tensor, block: nn.Module, fc_att: nn.Module) -> Tensor:
    x = block(x)
    y = self.sig(fc_att(self.avgpool(x).view(x.size(0), -1))).view(x.size(0), -1, 1)
    return x * y + y

  def forward(self, x: Tensor) -> Tensor:
    nb_samp, len_seq = x.shape
    x = x.view(nb_samp, 1, len_seq)
    x = self.selu(self.first_bn(F.max_pool1d(torch.abs(self.Sinc_conv(x)), 3)))
    x = self._attend(x, self.block0, self.fc_attention0)
    x = self._attend(x, self.block1, self.fc_attention1)
    x = self._attend(x, self.block2, self.fc_attention2)
    x = self._attend(x, self.block3, self.fc_attention3)
    x = self._attend(x, self.block4, self.fc_attention4)
    x = self._attend(x, self.block5, self.fc_attention5)
    x = self.selu(self.bn_before_gru(x)).permute(0, 2, 1)
    self.gru.flatten_parameters()
    x, _ = self.gru(x)
    x = self.fc2_gru(self.fc1_gru(x[:, -1, :]))
    return self.logsoftmax(x)

  def spoof_probability(self, x: Tensor) -> float:
    """Return P(spoof) in [0, 1]. Class 0 = spoof, 1 = bonafide (ASVspoof labels)."""
    with torch.no_grad():
      logits = self.forward(x)
      probs = torch.exp(logits)
      return float(probs[0, 0].item())


def build_rawnet2(device: str = "cpu", asvspoof_compat: bool = True) -> RawNet2:
  return RawNet2(RAWNET_MODEL_CONFIG, device=device, asvspoof_compat=asvspoof_compat).eval()
