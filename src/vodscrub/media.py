"""Thin ffmpeg / ffprobe helpers. Audio is streamed in chunks so multi-hour VODs fit in memory."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from typing import Iterator

import numpy as np


class MediaError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise MediaError(f"{tool} not found. Install FFmpeg (e.g. `brew install ffmpeg` or `apt install ffmpeg`).")


@dataclass
class AudioTrack:
    order: int  # position among audio streams (0-based), used as 0:a:<order>
    index: int  # absolute stream index
    codec: str
    channels: int
    sample_rate: int
    title: str


@dataclass
class MediaInfo:
    path: str
    duration: float
    has_video: bool
    video_codec: str | None
    audio: list[AudioTrack]


def probe(path: str) -> MediaInfo:
    require_ffmpeg()
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise MediaError(f"ffprobe could not read {path}: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    audio = []
    for s in streams:
        if s.get("codec_type") != "audio":
            continue
        tags = s.get("tags", {})
        audio.append(AudioTrack(
            order=len(audio), index=int(s["index"]), codec=s.get("codec_name", "?"),
            channels=int(s.get("channels") or 0), sample_rate=int(s.get("sample_rate") or 0),
            title=tags.get("title") or tags.get("handler_name") or "",
        ))
    duration = float(data.get("format", {}).get("duration") or 0.0)
    return MediaInfo(path, duration, video is not None, video.get("codec_name") if video else None, audio)


def iter_audio(path: str, sample_rate: int, track: int = 0, chunk_seconds: float = 60.0,
               channels: int = 1) -> Iterator[np.ndarray]:
    """Yield float32 audio chunks (``(n,)`` for mono, ``(n, ch)`` otherwise) from one audio track."""
    require_ffmpeg()
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", f"0:a:{track}",
           "-ac", str(channels), "-ar", str(sample_rate), "-f", "f32le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = 4 * channels
    want = int(chunk_seconds * sample_rate) * frame_bytes
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(want)
            if not buf:
                break
            usable = len(buf) - len(buf) % frame_bytes
            arr = np.frombuffer(buf[:usable], dtype=np.float32)
            yield arr if channels == 1 else arr.reshape(-1, channels)
    finally:
        if proc.stdout:
            proc.stdout.close()
        err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise MediaError(f"ffmpeg failed reading audio: {err.strip()}")


def read_audio(path: str, sample_rate: int, track: int = 0, start: float = 0.0,
               duration: float | None = None, channels: int = 2) -> np.ndarray:
    """Read a short span of one track as float32 ``(n, channels)``."""
    require_ffmpeg()
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(start, 0):.3f}", "-i", path]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-map", f"0:a:{track}", "-ac", str(channels), "-ar", str(sample_rate), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise MediaError(f"ffmpeg failed: {proc.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, channels)


def write_wav(path: str, audio: np.ndarray, sample_rate: int) -> None:
    """Write float32 ``(n, channels)`` audio to a WAV file through ffmpeg (no extra deps)."""
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", str(sample_rate),
           "-ac", str(channels), "-i", "-", "-c:a", "pcm_f32le", path]
    proc = subprocess.run(cmd, input=np.ascontiguousarray(audio, dtype=np.float32).tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise MediaError(f"ffmpeg failed writing {path}: {proc.stderr.decode(errors='replace').strip()}")


def run_ffmpeg(args: list[str]) -> None:
    require_ffmpeg()
    proc = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise MediaError(f"ffmpeg failed: {proc.stderr.strip()}")
