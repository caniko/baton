from bisect import bisect_right
from fractions import Fraction
from math import ceil, floor

from .store import require

RATES = ("24", "25", "30", "50", "60", "24000/1001", "30000/1001", "60000/1001")


def duration(frames, rate):
    require(rate in RATES, "Choose an exact project rate")
    require(0 <= frames <= 180 * Fraction(rate), "Strip exceeds 180 seconds", "duration_cap")
    return Fraction(frames) / Fraction(rate)


def boundary(frame, rate):
    p, q = Fraction(rate).as_integer_ratio()
    return (2 * frame * q * 48000 + p) // (2 * p)


def presentation(pts, end, rate):
    require(
        pts and all(a < b for a, b in zip(pts, [*pts[1:], end])),
        "Missing or non-monotone frame times",
        "unsupported_media",
    )
    fps = Fraction(rate)
    count = ceil((end - pts[0]) * fps)
    duration(count, rate)
    # Hold the last presented sample. Never extrapolate motion or change playback speed.
    return [bisect_right(pts, pts[0] + i / fps) - 1 for i in range(count)], str(
        count / fps - (end - pts[0])
    )


def windows(start, end, length, rate, native=16, maximum=81, handle=2):
    require(0 <= start < end <= length and handle >= 0, "Invalid operation range")
    fps = Fraction(rate)
    limit = min(8 * native, maximum)
    limit -= (limit - 1) % 4
    capacity = floor(limit * fps / native)
    core = capacity - 2 * handle
    require(core > 0 and limit >= 3 * native, "No supported window", "unsupported_controls")
    # A short shot at a cut has no exterior handles. Don't create a tiny second request.
    if min(length, end + handle) - max(0, start - handle) <= capacity:
        core = end - start
    result = []
    for a in range(start, end, core):
        b = min(a + core, end)
        left, right = max(0, a - handle), min(length, b + handle)
        n = ceil((right - left) * native / fps)
        padded = 4 * ceil((max(3 * native, n) - 1) / 4) + 1
        require(padded <= limit, "Window exceeds worker limit")
        result.append(
            dict(
                core=[a, b],
                context=[left, right],
                pad_tail=padded - n,
                native_frames=padded,
                native_rate=native,
                sample=[left + floor(i * fps / native) for i in range(n)],
                crop=[floor((i - left) * native / fps) for i in range(a, b)],
            )
        )
    return result
