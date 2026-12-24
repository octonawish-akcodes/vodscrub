"""Inference-only PANNs CNN14 (decision-level max) sound event detector.

The network architecture and pretrained weights come from PANNs:
  Kong et al., "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio
  Pattern Recognition", IEEE/ACM TASLP 2020.
  https://github.com/qiuqiangkong/audioset_tagging_cnn (MIT License)

This is a compact re-implementation of ``Cnn14_DecisionLevelMax`` for
inference only (no SpecAugment, mixup or dropout). Parameter names match the
original so the official checkpoint loads unchanged.
"""

from __future__ import annotations

import csv
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

SAMPLE_RATE = 32000
HOP_SIZE = 320  # 100 frames per second
FRAMES_PER_SECOND = SAMPLE_RATE // HOP_SIZE

CHECKPOINT_URL = (
    "https://zenodo.org/record/3987831/files/"
    "Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1"
)
CHECKPOINT_SHA256 = "dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142"
LABELS_URL = (
    "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/"
    "class_labels_indices.csv"
)
LABELS_SHA256 = "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429"


def cache_dir() -> Path:
    if os.environ.get("VODSCRUB_CACHE"):
        path = Path(os.environ["VODSCRUB_CACHE"])
    else:
        path = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "vodscrub"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, sha256: str, label: str) -> Path:
    if dest.exists() and _sha256(dest) == sha256:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {label} (one time) ...", file=sys.stderr)
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / total:6.1%} of {total / 1e6:.0f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    got = _sha256(tmp)
    if got != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{label}: checksum mismatch (got {got}); refusing to use it")
    tmp.replace(dest)
    return dest


def load_labels() -> list[str]:
    path = _download(LABELS_URL, cache_dir() / "class_labels_indices.csv", LABELS_SHA256, "AudioSet labels")
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return [row[2] for row in rows[1:]]


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool_size=(2, 2)) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class Cnn14DecisionLevelMax(nn.Module):
    """Outputs per-frame (10 ms) probabilities for the 527 AudioSet classes."""

    def __init__(self, classes_num: int = 527):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(
            n_fft=1024, hop_length=HOP_SIZE, win_length=1024, window="hann",
            center=True, pad_mode="reflect", freeze_parameters=True,
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=SAMPLE_RATE, n_fft=1024, n_mels=64, fmin=50, fmax=14000,
            ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True,
        )
        self.bn0 = nn.BatchNorm2d(64)
        widths = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(widths[i], widths[i + 1]))
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """audio: (batch, samples) at 32 kHz -> (batch, frames, classes)."""
        x = self.logmel_extractor(self.spectrogram_extractor(audio))  # (B, 1, T, 64)
        frames = x.shape[2]
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(1, 6):
            x = getattr(self, f"conv_block{i}")(x, pool_size=(2, 2))
        x = self.conv_block6(x, pool_size=(1, 1))
        x = torch.mean(x, dim=3)
        x = F.max_pool1d(x, 3, 1, 1) + F.avg_pool1d(x, 3, 1, 1)
        x = F.relu_(self.fc1(x.transpose(1, 2)))
        seg = torch.sigmoid(self.fc_audioset(x))  # (B, T/32, classes)
        out = seg.repeat_interleave(32, dim=1)  # nearest-neighbour upsample
        if out.shape[1] < frames:
            out = torch.cat([out, out[:, -1:].expand(-1, frames - out.shape[1], -1)], dim=1)
        return out[:, :frames]


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(device: torch.device) -> Cnn14DecisionLevelMax:
    path = _download(CHECKPOINT_URL, cache_dir() / "Cnn14_DecisionLevelMax.pth",
                     CHECKPOINT_SHA256, "PANNs CNN14 music detector (~330 MB)")
    # The official checkpoint predates PyTorch's zip format, so it cannot be
    # loaded with weights_only=True. It is only unpickled after its SHA-256
    # matched the pinned hash above, i.e. it is byte-identical to the
    # published PANNs release.
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    model = Cnn14DecisionLevelMax()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)
