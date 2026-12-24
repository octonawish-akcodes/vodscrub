"""Render tests use ffmpeg but no ML model."""

import shutil
import subprocess

import numpy as np
import pytest

from vodscrub.cli import main
from vodscrub.media import probe, read_audio
from vodscrub.render import render, volume_chain
from vodscrub.segments import Segment

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)


@pytest.fixture
def tone(tmp_path):
    """10 s video+audio test file: 440 Hz tone on track 0, 880 Hz tone on track 1."""
    path = tmp_path / "tone.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=160x90:r=10:d=10",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=10:sample_rate=48000",
         "-f", "lavfi", "-i", "sine=frequency=880:duration=10:sample_rate=48000",
         "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )
    return path


def test_volume_chain_shapes():
    assert volume_chain([], 0.0) == "anull"
    chain = volume_chain([Segment(1, 2), Segment(5, 8)], 0.0)
    assert chain.count("volume=eval") == 2 and "between(t,5.000,8.000)" in chain


def test_probe_lists_tracks(tone):
    info = probe(str(tone))
    assert info.has_video and len(info.audio) == 2
    assert abs(info.duration - 10) < 0.2


@pytest.mark.parametrize("mode,expect_inside", [("mute", -60), ("duck", -20)])
def test_render_mute_and_duck(tone, tmp_path, mode, expect_inside):
    info = probe(str(tone))
    out = str(tmp_path / f"out_{mode}.mp4")
    render(info, [Segment(3, 6)], out, mode=mode, fade=0.2, progress=False)
    before = read_audio(str(tone), 48000, channels=1)
    after = read_audio(out, 48000, channels=1)
    inside = slice(int(3.5 * 48000), int(5.5 * 48000))
    outside = slice(int(7 * 48000), int(9 * 48000))
    drop_inside = rms_db(after[inside]) - rms_db(before[inside])
    assert drop_inside < expect_inside if mode == "mute" else -20 < drop_inside < -12
    assert abs(rms_db(after[outside]) - rms_db(before[outside])) < 0.5
    assert probe(out).video_codec == "h264"  # video stream copied, not re-encoded


def test_render_mixes_extra_track_untouched(tone, tmp_path):
    """Muting track 0 must keep track 1 (e.g. a mic) audible during the segment."""
    info = probe(str(tone))
    out = str(tmp_path / "mixed.mp4")
    render(info, [Segment(3, 6)], out, mode="mute", track=0, mix_tracks=[1], progress=False)
    after = read_audio(out, 48000, channels=1)[int(3.5 * 48000):int(5.5 * 48000), 0]
    spectrum = np.abs(np.fft.rfft(after))
    freqs = np.fft.rfftfreq(len(after), 1 / 48000)
    assert spectrum[np.argmin(abs(freqs - 880))] > 100 * spectrum[np.argmin(abs(freqs - 440))]


def test_cli_tracks(tone, capsys):
    assert main(["tracks", str(tone)]) == 0
    out = capsys.readouterr().out
    assert "track 0" in out and "track 1" in out
