import numpy as np
import pytest

from vodscrub.segments import Segment, find_segments, format_ts, hysteresis, merge_close, smooth, union_segments

FPS = 10


def curve(spans, total=60.0, high=0.9, low=0.05):
    p = np.full(int(total * FPS), low, dtype=np.float32)
    for s, e in spans:
        p[int(s * FPS):int(e * FPS)] = high
    return p


def test_hysteresis_enters_high_leaves_low():
    p = np.array([0.1, 0.6, 0.45, 0.35, 0.2, 0.7, 0.7])
    assert hysteresis(p, on=0.5, off=0.3) == [(1, 4), (5, 7)]


def test_hysteresis_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        hysteresis(np.zeros(3), on=0.3, off=0.5)


def test_merge_close():
    assert merge_close([(0, 5), (7, 9), (20, 25)], gap=3) == [(0, 9), (20, 25)]


def test_smooth_keeps_length():
    p = np.random.rand(123).astype(np.float32)
    assert len(smooth(p, FPS, 1.0)) == 123


def test_find_segments_basic_padding_and_clamp():
    segs = find_segments(curve([(10, 20), (55, 60)]), FPS, pad=1.0, min_duration=4, merge_gap=4)
    # 1 s smoothing moves edges by a few frames; padding adds 1 s; the last one is clamped to 60
    expected = [(9.0, 21.0), (54.0, 60.0)]
    for seg, (s, e) in zip(segs, expected, strict=True):
        assert seg.start == pytest.approx(s, abs=0.5) and seg.end == pytest.approx(e, abs=0.5)
    assert segs[-1].end == 60.0
    assert all(0.85 < s.peak <= 0.9 for s in segs)


def test_find_segments_drops_short_and_merges_gaps():
    segs = find_segments(curve([(5, 7), (20, 30), (32, 40)]), FPS, pad=0, min_duration=4, merge_gap=4)
    assert [(round(s.start), round(s.end)) for s in segs] == [(20, 40)]


def test_find_segments_empty():
    assert find_segments(np.zeros(0), FPS) == []
    assert find_segments(curve([]), FPS) == []


def test_union_segments():
    a = [Segment(10, 20, 0.7, labels=["Pop music"]), Segment(40, 50, 0.6)]
    b = [Segment(19, 25, 0.9), Segment(60, 65, 0.5)]
    u = union_segments(a, b, gap=1)
    assert [(s.start, s.end) for s in u] == [(10, 25), (40, 50), (60, 65)]
    assert u[0].peak == 0.9 and u[0].labels == ["Pop music"]
    assert a[0].end == 20  # inputs untouched


def test_segment_json_roundtrip():
    s = Segment(1.234, 5.678, 0.91234, 0.5, ["Music"])
    assert Segment.from_dict(s.to_dict()).end == pytest.approx(5.68)


@pytest.mark.parametrize("sec,txt", [(0, "0:00"), (65.4, "1:05"), (3725, "1:02:05")])
def test_format_ts(sec, txt):
    assert format_ts(sec) == txt
