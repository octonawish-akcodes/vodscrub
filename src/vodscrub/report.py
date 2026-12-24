"""Human-readable and JSON reports."""

from __future__ import annotations

import json
from pathlib import Path

from . import __version__
from .segments import Segment, format_ts


def summary(segments: list[Segment], duration: float) -> str:
    if not segments:
        return "No music found. Upload away."
    total = sum(s.duration for s in segments)
    lines = [f"Found {len(segments)} music segment(s), {format_ts(total)} of {format_ts(duration)} total:", ""]
    width = len(format_ts(duration))
    for i, s in enumerate(segments, 1):
        labels = ", ".join(s.labels) if s.labels else "Music"
        lines.append(
            f"  {i:>2}. {format_ts(s.start):>{width}} - {format_ts(s.end):>{width}}  "
            f"({format_ts(s.duration)})  confidence {s.peak:.2f}  [{labels}]"
        )
    return "\n".join(lines)


def save_json(path: str | Path, source: str, duration: float, segments: list[Segment], settings: dict) -> None:
    data = {
        "tool": f"vodscrub {__version__}",
        "source": str(source),
        "duration": round(duration, 2),
        "settings": settings,
        "segments": [s.to_dict() for s in segments],
    }
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def load_json(path: str | Path) -> list[Segment]:
    data = json.loads(Path(path).read_text())
    return [Segment.from_dict(d) for d in data.get("segments", [])]
