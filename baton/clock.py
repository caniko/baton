from bisect import bisect_right
from fractions import Fraction
from math import ceil, floor
from typing import Any

from .store import require

RATES = ("24", "25", "30", "50", "60", "24000/1001", "30000/1001", "60000/1001")
MAX_DURATION_SECONDS = 7200  # 2-hour long-form episode ceiling


def duration(frames, rate, max_seconds=MAX_DURATION_SECONDS):
    require(rate in RATES, "Choose an exact project rate")
    require(
        0 <= frames <= max_seconds * Fraction(rate),
        f"Strip exceeds {max_seconds} seconds",
        "duration_cap",
    )
    return Fraction(frames) / Fraction(rate)


def boundary(frame, rate, sample_rate=48000):
    p, q = Fraction(rate).as_integer_ratio()
    return (2 * frame * q * sample_rate + p) // (2 * p)


def to_studio_frame_range(start_0: int, end_0_exclusive: int) -> list[int]:
    """Convert 0-based half-open [start, end) to 1-based inclusive [first, last]."""
    require(
        not isinstance(start_0, bool)
        and not isinstance(end_0_exclusive, bool)
        and 0 <= start_0 < end_0_exclusive,
        "Invalid 0-based frame range",
    )
    return [start_0 + 1, end_0_exclusive]


def from_studio_frame_range(first_1: int, last_1_inclusive: int) -> list[int]:
    """Convert 1-based inclusive [first, last] to 0-based half-open [start, end)."""
    require(
        not isinstance(first_1, bool)
        and not isinstance(last_1_inclusive, bool)
        and 1 <= first_1 <= last_1_inclusive,
        "Invalid 1-based inclusive studio frame range",
    )
    return [first_1 - 1, last_1_inclusive]


def is_drop_frame_rate(rate: str) -> bool:
    return rate in ("30000/1001", "60000/1001")


def _nominal_fps(rate: str) -> int:
    require(rate in RATES, "Choose an exact project rate")
    return round(float(Fraction(rate)))


def frames_to_timecode(
    frame: int, rate: str, *, start_frames: int = 0, drop_frame: bool | None = None
) -> str:
    """Convert a 0-based frame index to SMPTE HH:MM:SS:FF (or HH:MM:SS;FF for drop-frame)."""
    require(frame >= 0 and start_frames >= 0, "Negative timecode frame")
    nominal = _nominal_fps(rate)
    use_df = is_drop_frame_rate(rate) if drop_frame is None else bool(drop_frame)
    require(
        not use_df or is_drop_frame_rate(rate),
        "Drop-frame timecode is only valid for 29.97 or 59.94 fps",
    )
    total = frame + start_frames
    if use_df:
        drop = 2 if nominal == 30 else 4
        frames_per_10min = nominal * 600 - drop * 9
        frames_per_min = nominal * 60 - drop
        d = total // frames_per_10min
        m = total % frames_per_10min
        if m >= drop:
            extra_min = (m - drop) // frames_per_min
            total += drop * 9 * d + drop * extra_min
        else:
            total += drop * 9 * d
    ff = total % nominal
    sec_total = total // nominal
    ss = sec_total % 60
    min_total = sec_total // 60
    mm = min_total % 60
    hh = min_total // 60
    sep = ";" if use_df else ":"
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{ff:02d}"


def timecode_to_frames(tc: str, rate: str, *, start_frames: int = 0) -> int:
    """Parse SMPTE timecode HH:MM:SS:FF or HH:MM:SS;FF into 0-based frame count."""
    nominal = _nominal_fps(rate)
    use_df = ";" in tc
    require(
        not use_df or is_drop_frame_rate(rate),
        "Drop-frame timecode is only valid for 29.97 or 59.94 fps",
    )
    parts = tc.replace(";", ":").split(":")
    require(len(parts) == 4 and all(p.isdigit() for p in parts), f"Invalid timecode: {tc}")
    hh, mm, ss, ff = (int(p) for p in parts)
    require(
        0 <= mm < 60 and 0 <= ss < 60 and 0 <= ff < nominal,
        f"Timecode fields out of range: {tc}",
    )
    if use_df:
        drop = 2 if nominal == 30 else 4
        require(
            not (ss == 0 and mm % 10 != 0 and ff < drop),
            f"Illegal dropped frame timecode: {tc}",
        )
        total_min = 60 * hh + mm
        dropped = drop * (total_min - total_min // 10)
        total = ((hh * 3600 + mm * 60 + ss) * nominal + ff) - dropped
    else:
        total = (hh * 3600 + mm * 60 + ss) * nominal + ff
    require(total >= start_frames, "Timecode precedes start timecode")
    return total - start_frames


class TimelineIndex:
    """O(log N) shot lookup index for long-form episode timelines."""

    rate: str
    shots: list[dict[str, Any]]
    starts: list[int]
    total_frames: int

    def __init__(self, shots: list[dict[str, Any]], rate: str):
        self.rate = rate
        self.shots = list(shots)
        self.starts = []
        cursor = 0
        for sh in self.shots:
            self.starts.append(cursor)
            cursor += int(sh["end"]) - int(sh["start"])
        self.total_frames = cursor

    def locate(self, frame: int) -> dict[str, Any]:
        require(0 <= frame < self.total_frames, "Timeline frame out of range")
        idx = bisect_right(self.starts, frame) - 1
        sh = self.shots[idx]
        local = frame - self.starts[idx]
        return {
            "shot_index": idx,
            "shot_id": sh["id"],
            "source_id": sh["source"],
            "timeline_frame": frame,
            "local_frame": local,
            "source_frame": int(sh["start"]) + local,
            "studio_frame": int(sh["start"]) + local + 1,
        }


def timeline_index(shots: list[dict[str, Any]], rate: str) -> TimelineIndex:
    return TimelineIndex(shots, rate)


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
            {
                "core": [a, b],
                "context": [left, right],
                "pad_tail": padded - n,
                "native_frames": padded,
                "native_rate": native,
                "sample": [left + floor(i * fps / native) for i in range(n)],
                "crop": [floor((i - left) * native / fps) for i in range(a, b)],
            }
        )
    return result
