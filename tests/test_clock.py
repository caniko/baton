from fractions import Fraction

import numpy as np
import pytest
from pydantic import ValidationError

from baton.clock import MAX_DURATION_SECONDS, RATES, boundary, duration, presentation, windows
from baton.contracts import Project
from baton.domain import edit, new_shot
from baton.media import audio_cuts
from baton.store import Problem, put


@pytest.mark.parametrize("rate", RATES)
def test_G01(rate):
    # Long-form episodes (>180s, e.g. 210s) are supported up to MAX_DURATION_SECONDS.
    n_short = int(180 * Fraction(rate))
    n_long = int(210 * Fraction(rate))
    n_max = int(MAX_DURATION_SECONDS * Fraction(rate))
    assert duration(n_short, rate) <= 180
    assert duration(n_long, rate) > 180
    assert duration(n_max, rate) <= MAX_DURATION_SECONDS
    with pytest.raises(Problem, match="180"):
        duration(n_short + 1, rate, max_seconds=180)
    with pytest.raises(Problem, match=str(MAX_DURATION_SECONDS)):
        duration(n_max + 1, rate)
    s = {"rate": rate, "shots": [new_shot("a", 0, n_long)], "sources": {"a": {"count": n_long}}}
    target = s["shots"][0]["id"]
    edit(s, {"action": "trim", "target": target, "start": n_long - 1, "end": n_long})
    assert s["shots"][0]["start"] == n_long - 1
    with pytest.raises(Problem):
        edit(s, {"action": "trim", "target": target, "start": n_long - 1, "end": n_long + 1})
    for value in ("29.97", 29.97, "23.98", "-24"):
        with pytest.raises(ValidationError):
            Project(name="Invalid", rate=value)
    print(rate, n_long, "long-form frames allowed;", n_max + 1, "rejected")


@pytest.mark.parametrize("rate", ["30000/1001", "60000/1001"])
def test_G05(rate):
    n = 501
    samples = boundary(n, rate)
    pcm = np.arange(samples, dtype="<u4")
    order = list(range(n - 1, -1, -1))
    s = {
        "shots": [new_shot("a", i, i + 1) for i in order],
        "rate": rate,
        "sources": {"a": {"pcm": put(pcm.tobytes())}},
    }
    pieces = list(audio_cuts(s))
    for i, (piece, info) in enumerate(pieces):
        assert len(piece) == 4 * (boundary(i + 1, rate) - boundary(i, rate))
        assert abs(info["adjust"]) <= 1
        assert int.from_bytes(piece[:4], "little") == boundary(order[i], rate)
    assert sum(len(p) for p, _ in pieces) == samples * 4
    s["shots"].reverse()
    assert b"".join(p for p, _ in audio_cuts(s)) == pcm.tobytes()
    print(rate, n, "cuts", samples, "samples")


def test_G03_G15():
    assert presentation([Fraction(0), Fraction(1, 20)], Fraction(11, 100), "24") == (
        [0, 0, 1],
        "3/200",
    )
    for rate in RATES:
        for start, end in ((0, 1), (3, 7), (0, 120), (20, 851)):
            requests = windows(start, end, end, rate)
            assert [i for w in requests for i in range(*w["core"])] == list(range(start, end))
            for w in requests:
                assert 49 <= w["native_frames"] <= 81 and w["native_frames"] % 4 == 1
                assert len(w["sample"]) + w["pad_tail"] == w["native_frames"]
                assert all(0 <= i < end for i in w["sample"])
                assert len(w["crop"]) == w["core"][1] - w["core"][0]
                assert max(w["crop"]) < len(w["sample"])
    (request,) = windows(0, 120, 120, "24")
    assert (
        request["core"] == [0, 120] and request["pad_tail"] == 1 and request["native_frames"] == 81
    )
