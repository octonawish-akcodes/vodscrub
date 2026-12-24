"""Turn a per-frame music probability curve into clean time segments (pure numpy, no ML)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Segment:
    start: float
    end: float
    peak: float = 0.0
    mean: float = 0.0
    labels: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start"], d["end"] = round(self.start, 2), round(self.end, 2)
        d["peak"], d["mean"] = round(self.peak, 3), round(self.mean, 3)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        return cls(float(d["start"]), float(d["end"]), float(d.get("peak", 0)), float(d.get("mean", 0)), list(d.get("labels", [])))


def smooth(prob: np.ndarray, fps: float, window: float = 1.0) -> np.ndarray:
    """Moving average over ``window`` seconds (keeps length)."""
    n = max(1, int(round(window * fps)))
    if n == 1 or len(prob) == 0:
        return prob.astype(np.float32)
    kernel = np.ones(n, dtype=np.float32) / n
    pad = n // 2
    padded = np.pad(prob.astype(np.float32), (pad, n - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def hysteresis(prob: np.ndarray, on: float, off: float) -> list[tuple[int, int]]:
    """Frames enter a segment above ``on`` and leave below ``off``. Returns [start, end) frame pairs."""
    if off > on:
        raise ValueError("off threshold must be <= on threshold")
    spans: list[tuple[int, int]] = []
    active, start = False, 0
    for i, p in enumerate(prob):
        if not active and p >= on:
            active, start = True, i
        elif active and p < off:
            spans.append((start, i))
            active = False
    if active:
        spans.append((start, len(prob)))
    return spans


def merge_close(spans: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in sorted(spans):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def find_segments(prob: np.ndarray, fps: float, *, on: float = 0.5, off: float = 0.3,
                  min_duration: float = 4.0, merge_gap: float = 6.0, pad: float = 1.0,
                  total: float | None = None, smooth_window: float = 1.0) -> list[Segment]:
    """Detect music spans in a probability curve sampled at ``fps`` frames per second.

    Steps: smooth -> hysteresis thresholds -> merge spans separated by short gaps
    -> drop spans shorter than ``min_duration`` -> pad both sides (clamped to the file).
    """
    if len(prob) == 0:
        return []
    total = total if total is not None else len(prob) / fps
    sm = smooth(prob, fps, smooth_window)
    spans = [(a / fps, b / fps) for a, b in hysteresis(sm, on, off)]
    spans = merge_close(spans, merge_gap)
    spans = [(s, e) for s, e in spans if e - s >= min_duration]
    padded = merge_close([(max(0.0, s - pad), min(total, e + pad)) for s, e in spans], 0.0)
    segs = []
    for s, e in padded:
        a, b = int(s * fps), max(int(s * fps) + 1, int(e * fps))
        window = prob[a:b]
        segs.append(Segment(s, e, float(window.max()), float(window.mean())))
    return segs


def union_segments(a: list[Segment], b: list[Segment], gap: float = 0.0) -> list[Segment]:
    """Merge two segment lists; overlapping or nearby (<= ``gap`` s) segments become one."""
    out: list[Segment] = []
    for seg in sorted([*a, *b], key=lambda s: s.start):
        if out and seg.start - out[-1].end <= gap:
            last = out[-1]
            last.end = max(last.end, seg.end)
            last.peak = max(last.peak, seg.peak)
            last.labels = last.labels or seg.labels
        else:
            out.append(Segment(seg.start, seg.end, seg.peak, seg.mean, list(seg.labels)))
    return out


def format_ts(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
