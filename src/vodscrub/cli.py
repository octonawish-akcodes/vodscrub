"""vodscrub command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .media import MediaError, probe
from .segments import format_ts


def _detection_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("detection")
    g.add_argument("--track", type=int, default=0, help="audio track to scan/clean, 0-based (default 0)")
    g.add_argument("--threshold", type=float, default=0.5, help="music probability to start a segment (default 0.5)")
    g.add_argument("--min-duration", type=float, default=4.0, help="ignore music shorter than this, seconds (default 4)")
    g.add_argument("--pad", type=float, default=1.0, help="seconds added before/after each segment (default 1)")
    g.add_argument("--merge-gap", type=float, default=6.0, help="join segments closer than this, seconds (default 6)")
    g.add_argument("--device", default="auto", help="torch device: auto, cpu, cuda, mps (default auto)")


def _detect(args) -> tuple[list, float, dict]:
    from .detect import detect_music, segments_from_detection

    det = detect_music(args.video, track=args.track, device=args.device)
    segs = segments_from_detection(det, threshold=args.threshold, min_duration=args.min_duration,
                                   merge_gap=args.merge_gap, pad=args.pad)
    settings = {k: getattr(args, k) for k in ("track", "threshold", "min_duration", "pad", "merge_gap")}
    return segs, det.duration, settings


def cmd_tracks(args) -> int:
    info = probe(args.video)
    print(f"{args.video}: {format_ts(info.duration)}, video: {info.video_codec or 'none'}")
    if not info.audio:
        print("  no audio tracks")
    for t in info.audio:
        title = f"  \"{t.title}\"" if t.title else ""
        print(f"  track {t.order}: {t.codec}, {t.channels} ch, {t.sample_rate} Hz{title}")
    if len(info.audio) > 1:
        print("\nTip: if one track is game audio and another is your mic, scan/clean the game track with "
              "--track N and keep your voice untouched with --mix-tracks M.")
    return 0


def cmd_scan(args) -> int:
    from .report import save_json, summary

    segs, duration, settings = _detect(args)
    print(summary(segs, duration))
    out = args.json or str(Path(args.video).with_suffix(".music.json"))
    save_json(out, args.video, duration, segs, settings)
    print(f"\nSaved segments to {out}")
    if segs:
        print(f"Edit it if you like, then: vodscrub clean \"{args.video}\" --segments \"{out}\"")
    return 0


def cmd_clean(args) -> int:
    from .render import render
    from .report import load_json, save_json, summary

    info = probe(args.video)
    if args.segments:
        segs = load_json(args.segments)
        duration = info.duration
        print(f"Using {len(segs)} segment(s) from {args.segments}")
    else:
        segs, duration, settings = _detect(args)
        save_json(str(Path(args.video).with_suffix(".music.json")), args.video, duration, segs, settings)
    print(summary(segs, duration))
    if not segs and not args.force:
        print("\nNothing to clean; no output written (use --force to write a copy anyway).")
        return 0
    src = Path(args.video)
    out = args.output or str(src.with_name(f"{src.stem}.clean{'.mp4' if info.has_video else '.m4a'}"))
    if Path(out).resolve() == src.resolve():
        raise SystemExit("output would overwrite the input; pick another -o")
    mix = [int(x) for x in args.mix_tracks.split(",") if x.strip()] if args.mix_tracks else []
    print(f"\nWriting {out} (mode: {args.mode}) ...")
    render(info, segs, out, mode=args.mode, track=args.track, mix_tracks=mix, duck_gain=args.duck_gain,
           fade=args.fade, bitrate=args.bitrate, device=args.device)

    # Loud songs can mask quieter music right next to them. Re-scan the cleaned file and
    # widen the segments if anything new shows up (not for duck mode: ducked music is
    # still audible on purpose).
    passes = 1 if args.mode == "duck" else args.passes
    for n in range(2, passes + 1):
        from .detect import detect_music, segments_from_detection
        from .segments import union_segments

        print(f"\nCheck pass {n}: re-scanning the cleaned file ...")
        det = detect_music(out, track=0, device=args.device)
        found = segments_from_detection(det, threshold=args.threshold, min_duration=args.min_duration,
                                        merge_gap=args.merge_gap, pad=args.pad)
        merged = union_segments(segs, found, gap=args.merge_gap)
        added = sum(s.duration for s in merged) - sum(s.duration for s in segs)
        if added < 0.5:
            print("  nothing new; output is clean")
            break
        print(f"  found {added:.0f}s more music; re-rendering")
        segs = merged
        render(info, segs, out, mode=args.mode, track=args.track, mix_tracks=mix, duck_gain=args.duck_gain,
               fade=args.fade, bitrate=args.bitrate, device=args.device)
    if passes > 1:
        save_json(str(Path(out).with_suffix(".music.json")), args.video, duration, segs,
                  {"mode": args.mode, "passes": passes})
        print("\n" + summary(segs, duration))
    print(f"\nDone: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vodscrub",
        description="Find and remove copyrighted music from stream VODs before you upload.",
    )
    p.add_argument("--version", action="version", version=f"vodscrub {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("tracks", help="list the audio tracks in a recording")
    t.add_argument("video")
    t.set_defaults(func=cmd_tracks)

    s = sub.add_parser("scan", help="find music and print timestamps (writes <video>.music.json)")
    s.add_argument("video")
    s.add_argument("--json", help="where to save the segments (default: next to the video)")
    _detection_args(s)
    s.set_defaults(func=cmd_scan)

    c = sub.add_parser("clean", help="write a copy of the video with the music removed")
    c.add_argument("video")
    c.add_argument("-o", "--output", help="output file (default: <video>.clean.mp4)")
    c.add_argument("--mode", choices=["mute", "duck", "separate"], default="mute",
                   help="mute: silence music parts; duck: turn them down; separate: keep only your voice "
                        "during music (needs vodscrub[separate]) (default mute)")
    c.add_argument("--duck-gain", type=float, default=0.15, help="volume inside music parts for --mode duck (default 0.15)")
    c.add_argument("--mix-tracks", help="other audio tracks to mix in untouched, e.g. your mic: --mix-tracks 2")
    c.add_argument("--segments", help="use segments from a JSON file (from `vodscrub scan`) instead of detecting")
    c.add_argument("--fade", type=float, default=0.3, help="fade length at segment edges, seconds (default 0.3)")
    c.add_argument("--bitrate", default="192k", help="audio bitrate (default 192k)")
    c.add_argument("--force", action="store_true", help="write the output even if no music was found")
    c.add_argument("--passes", type=int, default=2,
                   help="re-scan the result and extend segments up to this many times in total (default 2)")
    _detection_args(c)
    c.set_defaults(func=cmd_clean)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # keep stdout/stderr in order when piped
    try:
        return args.func(args)
    except MediaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
