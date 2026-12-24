"""Music detection over a whole VOD, streamed in chunks."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import numpy as np

from .media import iter_audio, probe
from .segments import Segment, find_segments

OUTPUT_FPS = 10  # probabilities are pooled to 100 ms steps

# AudioSet indices: Singing family (27-36), Music (137), genres and "Song" (216-266).
# Instruments (138-215) are left out because game sound effects (bells, drums,
# gunfire) trigger them; "Music" already covers instrumental tracks.
MUSIC_CLASS_INDICES = list(range(27, 37)) + [137] + list(range(216, 267))
# Extra context labels shown in reports (not used for detection).
CONTEXT_CLASS_INDICES = [0, 267, 268, 270, 272]  # Speech, Background/Theme/Soundtrack/Video game music


@dataclass
class Detection:
    prob: np.ndarray  # music probability at OUTPUT_FPS
    fps: int
    duration: float
    label_scores: np.ndarray  # (frames, n_report_labels) at OUTPUT_FPS
    report_labels: list[str]
    seconds_taken: float


def detect_music(path: str, track: int = 0, device: str = "auto", chunk_seconds: float = 60.0,
                 progress: bool = True) -> Detection:
    import torch  # heavy import kept local so `vodscrub tracks` and tests stay light

    from .model import FRAMES_PER_SECOND, SAMPLE_RATE, load_labels, load_model, pick_device

    info = probe(path)
    if not info.audio:
        raise SystemExit(f"{path} has no audio track")
    if track >= len(info.audio):
        raise SystemExit(f"audio track {track} does not exist (file has {len(info.audio)})")

    labels = load_labels()
    dev = pick_device("cpu" if device == "auto" and not torch.cuda.is_available() else device)
    model = load_model(dev)
    report_idx = MUSIC_CLASS_INDICES + CONTEXT_CLASS_INDICES
    pool = FRAMES_PER_SECOND // OUTPUT_FPS
    context = 2 * SAMPLE_RATE  # 2 s of audio either side of each chunk to avoid edge effects

    probs: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    prev_tail = np.zeros(0, dtype=np.float32)
    started = time.time()
    done = 0.0

    def run(audio: np.ndarray, lead: int, keep: int) -> None:
        with torch.no_grad():
            out = model(torch.from_numpy(audio[None]).to(dev))[0].float().cpu().numpy()
        frames = out[lead // (SAMPLE_RATE // FRAMES_PER_SECOND):][: keep // (SAMPLE_RATE // FRAMES_PER_SECOND)]
        usable = len(frames) - len(frames) % pool
        if usable <= 0:
            return
        pooled = frames[:usable].reshape(-1, pool, frames.shape[1]).max(axis=1)
        probs.append(pooled[:, MUSIC_CLASS_INDICES].max(axis=1))
        scores.append(pooled[:, report_idx].astype(np.float16))

    pending: np.ndarray | None = None
    for chunk in iter_audio(path, SAMPLE_RATE, track=track, chunk_seconds=chunk_seconds):
        if pending is not None:
            audio = np.concatenate([prev_tail, pending, chunk[:context]])
            run(audio, len(prev_tail), len(pending))
            prev_tail = pending[-context:]
            done += len(pending) / SAMPLE_RATE
            if progress and info.duration:
                rate = done / max(time.time() - started, 1e-6)
                print(f"\r  scanning {min(done / info.duration, 1):6.1%}  ({rate:.0f}x realtime)", end="", file=sys.stderr)
        pending = chunk
    if pending is not None and len(pending):
        audio = np.concatenate([prev_tail, pending])
        if len(audio) < SAMPLE_RATE:  # model needs at least ~1 s
            audio = np.pad(audio, (0, SAMPLE_RATE - len(audio)))
        run(audio, len(prev_tail), len(pending))
        done += len(pending) / SAMPLE_RATE
    if progress:
        print(f"\r  scanned {done / 60:.1f} min of audio in {time.time() - started:.0f}s" + " " * 20, file=sys.stderr)

    return Detection(
        prob=np.concatenate(probs) if probs else np.zeros(0, np.float32),
        fps=OUTPUT_FPS,
        duration=info.duration or done,
        label_scores=np.concatenate(scores) if scores else np.zeros((0, len(report_idx)), np.float16),
        report_labels=[labels[i] for i in report_idx],
        seconds_taken=time.time() - started,
    )


def segments_from_detection(det: Detection, *, threshold: float = 0.5, min_duration: float = 4.0,
                            merge_gap: float = 6.0, pad: float = 1.0, top_labels: int = 3) -> list[Segment]:
    segs = find_segments(det.prob, det.fps, on=threshold, off=threshold * 0.6, min_duration=min_duration,
                         merge_gap=merge_gap, pad=pad, total=det.duration)
    for seg in segs:
        a, b = int(seg.start * det.fps), max(int(seg.start * det.fps) + 1, int(seg.end * det.fps))
        mean_scores = det.label_scores[a:b].astype(np.float32).mean(axis=0)
        order = np.argsort(-mean_scores)
        seg.labels = [det.report_labels[i] for i in order[: top_labels + 1] if det.report_labels[i] != "Speech"][:top_labels]
    return segs
