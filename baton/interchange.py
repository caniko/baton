import json
import wave
from fractions import Fraction
from pathlib import Path

import opentimelineio as otio

from .clock import boundary
from .store import checksum, require


def wav(path, pcm):
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", "uncompressed"))
        f.writeframes(pcm)


def write_timeline(root, cuts, rate):
    timeline = otio.schema.Timeline(name="Baton")
    fps = float(Fraction(rate))
    video = otio.schema.Track(name="Selected takes", kind=otio.schema.TrackKind.Video)
    audio = otio.schema.Track(name="Linked PCM", kind=otio.schema.TrackKind.Audio)
    total = sum(c["frames"] for c in cuts)
    for track, parts in (
        (video, cuts),
        (audio, [dict(path="audio/sequence.wav", frames=total, id="PCM")]),
    ):
        for cut in parts:
            span = otio.opentime.TimeRange(
                otio.opentime.RationalTime(0, fps), otio.opentime.RationalTime(cut["frames"], fps)
            )
            ref = otio.schema.ExternalReference(target_url=cut["path"], available_range=span)
            track.append(
                otio.schema.Clip(
                    name=cut["id"], media_reference=ref, source_range=span, metadata={"baton": cut}
                )
            )
        timeline.tracks.append(track)
    otio.adapters.write_to_file(timeline, str(root / "timeline.otio"))
    (root / "README_IMPORT.md").write_text(
        "Import timeline.otio beside shots/ and audio/. Relink from this folder if prompted. One baked picture track and a continuous 48 kHz stereo WAV. Check all cut frames and audio markers after moving. Resolve compatibility has not been verified.\n"
    )
    validate(root, cuts, rate)


def validate(root, cuts, rate):
    timeline = otio.adapters.read_from_file(str(root / "timeline.otio"))
    total = sum(c["frames"] for c in cuts)
    video, audio = timeline.tracks
    require(len(video) == len(cuts) and len(audio) == 1, "Wrong track layout")
    for clip, cut in zip(
        [*video, *audio], [*cuts, dict(path="audio/sequence.wav", frames=total)], strict=True
    ):
        url = clip.media_reference.target_url
        path = (root / url).resolve()
        require(
            url == cut["path"]
            and not Path(url).is_absolute()
            and path.is_relative_to(root.resolve())
            and path.is_file(),
            "Invalid portable link",
        )
        require(
            clip.source_range.start_time.value == 0
            and clip.duration().rate == float(Fraction(rate))
            and clip.duration().value == cut["frames"],
            "OTIO cut mismatch",
        )
    with wave.open(str(root / "audio/sequence.wav")) as f:
        require(f.getnframes() == boundary(total, rate), "Audio length mismatch")


def finish(root, manifest):
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    sums = {str(f.relative_to(root)): checksum(f) for f in sorted(root.rglob("*")) if f.is_file()}
    (root / "checksums.sha256").write_text(
        "".join(f"{key}  {name}\n" for name, key in sums.items())
    )
    return sums
