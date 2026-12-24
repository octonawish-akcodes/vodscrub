"""Build the cleaned file with ffmpeg: video is stream-copied, only the audio is re-encoded."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .media import MediaInfo, read_audio, run_ffmpeg, write_wav
from .segments import Segment

MODES = ("mute", "duck", "separate")


def gain_expr(seg: Segment, gain: float, fade: float) -> str:
    """ffmpeg expression: full volume outside the segment, ``gain`` inside, linear ramps of ``fade`` s."""
    f = max(min(fade, seg.duration / 2), 1e-3)
    w = f"clip(min((t-{seg.start:.3f})/{f:.3f}\\,({seg.end:.3f}-t)/{f:.3f})\\,0\\,1)"
    return f"1-{1 - gain:.4f}*{w}"


def volume_chain(segments: list[Segment], gain: float, fade: float = 0.3) -> str:
    """Comma-separated ``volume`` filters, one per segment, each enabled only inside its segment."""
    if not segments:
        return "anull"
    parts = [
        f"volume=eval=frame:enable='between(t,{s.start:.3f},{s.end:.3f})':volume='{gain_expr(s, gain, fade)}'"
        for s in segments
    ]
    return ",".join(parts)


def _video_args(info: MediaInfo, out: str) -> list[str]:
    if not info.has_video:
        return []
    args = ["-map", "0:v:0", "-c:v", "copy"]
    if info.video_codec == "hevc" and out.lower().endswith((".mp4", ".m4v", ".mov")):
        args += ["-tag:v", "hvc1"]  # plays in QuickTime / Safari
    return args


def _audio_codec_args(out: str, bitrate: str) -> list[str]:
    ext = Path(out).suffix.lower()
    if ext == ".wav":
        return ["-c:a", "pcm_s16le"]
    if ext == ".flac":
        return ["-c:a", "flac"]
    if ext == ".webm":
        return ["-c:a", "libopus", "-b:a", bitrate]
    return ["-c:a", "aac", "-b:a", bitrate]


def render(info: MediaInfo, segments: list[Segment], out: str, *, mode: str = "mute", track: int = 0,
           mix_tracks: list[int] | None = None, duck_gain: float = 0.15, fade: float = 0.3,
           bitrate: str = "192k", device: str = "auto", progress: bool = True) -> None:
    """Write ``out`` with music removed from audio ``track``; ``mix_tracks`` (e.g. a separate mic track)
    are mixed in untouched. The output has a single mixed audio track, which is what YouTube uses."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    mix_tracks = [t for t in (mix_tracks or []) if t != track]
    for t in [track, *mix_tracks]:
        if t >= len(info.audio):
            raise SystemExit(f"audio track {t} does not exist (file has {len(info.audio)})")

    inputs = ["-i", info.path]
    graph: list[str] = []
    gain = duck_gain if mode == "duck" else 0.0
    graph.append(f"[0:a:{track}]aresample=48000,aformat=channel_layouts=stereo,{volume_chain(segments, gain, fade)}[edited]")
    mix_labels = ["[edited]"]

    tmpdir = None
    if mode == "separate" and segments:
        from .separate import Separator

        tmpdir = tempfile.TemporaryDirectory(prefix="vodscrub-")
        sep = Separator(device=device)
        for i, seg in enumerate(segments):
            if progress:
                print(f"\r  separating voice from music: segment {i + 1}/{len(segments)}", end="", flush=True,
                      file=__import__("sys").stderr)
            audio = read_audio(info.path, sep.samplerate, track=track, start=seg.start,
                               duration=seg.duration, channels=2)
            vocals = sep.vocals(audio)
            wav = os.path.join(tmpdir.name, f"seg{i:03d}.wav")
            write_wav(wav, vocals, sep.samplerate)
            inputs += ["-i", wav]
            f = max(min(fade, seg.duration / 2), 1e-3)
            delay = int(round(seg.start * 1000))
            graph.append(
                f"[{i + 1}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"afade=t=in:d={f:.3f},afade=t=out:st={max(seg.duration - f, 0):.3f}:d={f:.3f},"
                f"adelay={delay}|{delay}[v{i}]"
            )
            mix_labels.append(f"[v{i}]")
        if progress:
            print(file=__import__("sys").stderr)

    for t in mix_tracks:
        graph.append(f"[0:a:{t}]aresample=48000,aformat=channel_layouts=stereo[m{t}]")
        mix_labels.append(f"[m{t}]")

    if len(mix_labels) > 1:
        graph.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[aout]")
    else:
        graph[-1] = graph[-1].rsplit("[edited]", 1)[0] + "[aout]"

    args = [*inputs, "-filter_complex", ";".join(graph), *_video_args(info, out),
            "-map", "[aout]", *_audio_codec_args(out, bitrate)]
    if Path(out).suffix.lower() in (".mp4", ".m4v", ".mov"):
        args += ["-movflags", "+faststart"]
    try:
        run_ffmpeg([*args, out])
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()
