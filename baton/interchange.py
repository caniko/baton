from __future__ import annotations

import json
import re
import shutil
import wave
from fractions import Fraction
from pathlib import Path
from typing import Any

import opentimelineio as otio

from .clock import (
    boundary,
    frames_to_timecode,
    is_drop_frame_rate,
    timecode_to_frames,
    to_studio_frame_range,
)
from .codec import probe
from .store import checksum, require

_RESOLVE_BINARY_PATHS = (
    Path("/opt/resolve/bin/resolve"),
    Path("/usr/local/bin/resolve"),
)

_EDL_EVENT_RE = re.compile(
    r"^(\d{3,4})\s+(\S+)\s+(V|A|AA|B|AA/V)\s+(C|D|W\d+)\s+"
    r"(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+"
    r"(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+(\d{2}:\d{2}:\d{2}[:;]\d{2})$"
)
_EDL_LOC_RE = re.compile(
    r"^\*\s*LOC:\s*(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+(\S+)\s+(.*)$"
)


def wav(path, pcm):
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", "uncompressed"))
        f.writeframes(pcm)


def reel_name_for(cut: dict[str, Any], index: int) -> str:
    """Deterministic 8-character uppercase CMX 3600 / DaVinci Resolve reel name."""
    raw = str(cut.get("reel") or "")
    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw).upper()[:8]
    if cleaned:
        return cleaned
    return f"BTON{index + 1:04d}"


def _clip_filename(cut: dict[str, Any]) -> str:
    return str(cut.get("clip_filename") or Path(cut["path"]).name)


def write_edl(
    path: Path,
    cuts: list[dict[str, Any]],
    rate: str,
    *,
    title: str = "Baton",
    start_tc_frames: int = 0,
    drop_frame: bool | None = None,
    markers: list[dict[str, Any]] | None = None,
    audio_path: str | None = "audio/sequence.wav",
) -> str:
    """Write a DaVinci Resolve-compatible CMX 3600 EDL matching the OTIO timeline."""
    use_df = is_drop_frame_rate(rate) if drop_frame is None else bool(drop_frame)
    lines = [
        f"TITLE: {title}",
        f"FCM: {'DROP FRAME' if use_df else 'NON-DROP FRAME'}",
        "",
    ]
    event_num = 1
    cursor = 0
    for idx, cut in enumerate(cuts):
        reel = reel_name_for(cut, idx)
        clip_name = _clip_filename(cut)
        frames = int(cut["frames"])
        src_start = int(cut.get("clip_source_start", 0))
        src_in = frames_to_timecode(src_start, rate, drop_frame=use_df)
        src_out = frames_to_timecode(src_start + frames, rate, drop_frame=use_df)
        rec_in = frames_to_timecode(cursor, rate, start_frames=start_tc_frames, drop_frame=use_df)
        rec_out = frames_to_timecode(
            cursor + frames, rate, start_frames=start_tc_frames, drop_frame=use_df
        )
        lines.append(f"{event_num:03d}  {reel:<8s} V     C        {src_in} {src_out} {rec_in} {rec_out}")
        lines.append(f"* FROM CLIP NAME: {clip_name}")
        lines.append(f"* SOURCE FILE: {cut['path']}")
        if cut.get("source_range"):
            sr = cut["source_range"]
            studio_sr = to_studio_frame_range(int(sr[0]), int(sr[1]))
            lines.append(
                f"* BATON SOURCE_RANGE_0BASED: {sr[0]}-{sr[1]} STUDIO_1BASED: {studio_sr[0]}-{studio_sr[1]}"
            )
        lines.append("")
        event_num += 1
        cursor += frames

    if audio_path and cursor > 0:
        src_in = frames_to_timecode(0, rate, drop_frame=use_df)
        src_out = frames_to_timecode(cursor, rate, drop_frame=use_df)
        rec_in = frames_to_timecode(0, rate, start_frames=start_tc_frames, drop_frame=use_df)
        rec_out = frames_to_timecode(cursor, rate, start_frames=start_tc_frames, drop_frame=use_df)
        lines.append(
            f"{event_num:03d}  {'BTONAUD1':<8s} AA    C        {src_in} {src_out} {rec_in} {rec_out}"
        )
        lines.append(f"* FROM CLIP NAME: {Path(audio_path).name}")
        lines.append(f"* SOURCE FILE: {audio_path}")
        lines.append("")

    if markers:
        for m in markers:
            f0 = int(m["frame_0based"])
            tc = frames_to_timecode(f0, rate, start_frames=start_tc_frames, drop_frame=use_df)
            color = str(m.get("color", "CYAN")).upper()
            name = str(m["name"]).replace("\n", " ").strip()
            lines.append(f"* LOC: {tc} {color} {name}")
        lines.append("")

    content = "\n".join(lines)
    path.write_text(content, encoding="utf-8")
    return content


def parse_edl(text: str, rate: str, *, start_tc_frames: int = 0) -> dict[str, Any]:
    """Parse a CMX 3600 EDL back into structured events, frame indices, and markers."""
    title = ""
    drop_frame = is_drop_frame_rate(rate)
    events: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("TITLE:"):
            title = line.split(":", 1)[1].strip()
            continue
        if line.startswith("FCM:"):
            mode = line.split(":", 1)[1].strip().upper()
            drop_frame = mode == "DROP FRAME"
            continue
        m_ev = _EDL_EVENT_RE.match(line)
        if m_ev:
            ev_num, reel, track, trans, s_in, s_out, r_in, r_out = m_ev.groups()
            s_in_f = timecode_to_frames(s_in, rate)
            s_out_f = timecode_to_frames(s_out, rate)
            r_in_f = timecode_to_frames(r_in, rate, start_frames=start_tc_frames)
            r_out_f = timecode_to_frames(r_out, rate, start_frames=start_tc_frames)
            require(
                s_out_f > s_in_f and r_out_f > r_in_f and (s_out_f - s_in_f) == (r_out_f - r_in_f),
                f"EDL event {ev_num} has mismatched source/record duration",
            )
            current = {
                "event_num": int(ev_num),
                "reel": reel,
                "track": track,
                "transition": trans,
                "src_in_tc": s_in,
                "src_out_tc": s_out,
                "rec_in_tc": r_in,
                "rec_out_tc": r_out,
                "src_in_frame": s_in_f,
                "src_out_frame": s_out_f,
                "rec_in_frame": r_in_f,
                "rec_out_frame": r_out_f,
                "frames": r_out_f - r_in_f,
                "clip_name": None,
                "source_file": None,
            }
            events.append(current)
            continue
        m_loc = _EDL_LOC_RE.match(line)
        if m_loc:
            tc, color, name = m_loc.groups()
            f0 = timecode_to_frames(tc, rate, start_frames=start_tc_frames)
            markers.append(
                {
                    "timecode": tc,
                    "frame_0based": f0,
                    "frame_1based": f0 + 1,
                    "color": color,
                    "name": name.strip(),
                }
            )
            continue
        if current is not None:
            if line.startswith("* FROM CLIP NAME:"):
                current["clip_name"] = line.split(":", 1)[1].strip()
            elif line.startswith("* SOURCE FILE:"):
                current["source_file"] = line.split(":", 1)[1].strip()

    return {
        "title": title,
        "drop_frame": drop_frame,
        "rate": rate,
        "events": events,
        "markers": markers,
    }


def write_timeline(
    root,
    cuts,
    rate,
    *,
    start_tc_frames: int = 0,
    drop_frame: bool | None = None,
    markers: list[dict[str, Any]] | None = None,
    emit_edl: bool = True,
    title: str = "Baton",
    audio_path: str = "audio/sequence.wav",
):
    root = Path(root)
    fps = float(Fraction(rate))
    use_df = is_drop_frame_rate(rate) if drop_frame is None else bool(drop_frame)
    timeline = otio.schema.Timeline(
        name=title,
        global_start_time=otio.opentime.RationalTime(start_tc_frames, fps),
        metadata={
            "baton": {
                "rate": rate,
                "drop_frame": use_df,
                "start_tc_frames": start_tc_frames,
                "start_tc": frames_to_timecode(
                    0, rate, start_frames=start_tc_frames, drop_frame=use_df
                ),
            }
        },
    )
    video = otio.schema.Track(name="Selected takes", kind=otio.schema.TrackKind.Video)
    audio = otio.schema.Track(name="Linked PCM", kind=otio.schema.TrackKind.Audio)
    total = sum(int(c["frames"]) for c in cuts)

    for idx, cut in enumerate(cuts):
        reel = reel_name_for(cut, idx)
        clip_name = _clip_filename(cut)
        frames = int(cut["frames"])
        src_start = int(cut.get("clip_source_start", 0))
        avail_frames = int(cut.get("available_frames", src_start + frames))
        src_span = otio.opentime.TimeRange(
            otio.opentime.RationalTime(src_start, fps),
            otio.opentime.RationalTime(frames, fps),
        )
        avail_span = otio.opentime.TimeRange(
            otio.opentime.RationalTime(0, fps),
            otio.opentime.RationalTime(avail_frames, fps),
        )
        ref_meta = {
            "cmx_3600": {"reel": reel},
            "Resolve_OTIO": {"ReelName": reel, "FileName": clip_name},
        }
        ref = otio.schema.ExternalReference(
            target_url=cut["path"],
            available_range=avail_span,
            metadata=ref_meta,
        )
        ref.name = clip_name
        clip_meta = {
            "baton": {
                **cut,
                "reel": reel,
                "clip_filename": clip_name,
                "clip_source_start": src_start,
                "available_frames": avail_frames,
                **(
                    {
                        "source_range_1based_inclusive": to_studio_frame_range(
                            int(cut["source_range"][0]), int(cut["source_range"][1])
                        )
                    }
                    if cut.get("source_range")
                    else {}
                ),
            },
            "cmx_3600": {"reel": reel},
            "Resolve_OTIO": {"ReelName": reel, "FileName": clip_name},
        }
        video.append(
            otio.schema.Clip(
                name=cut["id"],
                media_reference=ref,
                source_range=src_span,
                metadata=clip_meta,
            )
        )

    audio_span = otio.opentime.TimeRange(
        otio.opentime.RationalTime(0, fps),
        otio.opentime.RationalTime(total, fps),
    )
    audio_clip_name = Path(audio_path).name
    audio_ref = otio.schema.ExternalReference(
        target_url=audio_path,
        available_range=audio_span,
        metadata={
            "cmx_3600": {"reel": "BTONAUD1"},
            "Resolve_OTIO": {"ReelName": "BTONAUD1", "FileName": audio_clip_name},
        },
    )
    audio_ref.name = audio_clip_name
    audio.append(
        otio.schema.Clip(
            name="PCM",
            media_reference=audio_ref,
            source_range=audio_span,
            metadata={
                "baton": {"path": audio_path, "frames": total, "id": "PCM", "reel": "BTONAUD1"},
                "cmx_3600": {"reel": "BTONAUD1"},
            },
        )
    )

    if markers:
        for m in markers:
            f0 = int(m["frame_0based"])
            video.markers.append(
                otio.schema.Marker(
                    name=str(m["name"]),
                    marked_range=otio.opentime.TimeRange(
                        otio.opentime.RationalTime(f0, fps),
                        otio.opentime.RationalTime(1, fps),
                    ),
                    color=str(m.get("color", "CYAN")).upper(),
                    metadata={"baton": {"frame_0based": f0, "frame_1based": f0 + 1}},
                )
            )

    timeline.tracks.append(video)
    timeline.tracks.append(audio)
    otio.adapters.write_to_file(timeline, str(root / "timeline.otio"))
    if emit_edl:
        write_edl(
            root / "timeline.edl",
            cuts,
            rate,
            title=title,
            start_tc_frames=start_tc_frames,
            drop_frame=use_df,
            markers=markers,
            audio_path=audio_path,
        )
    (root / "README_IMPORT.md").write_text(
        "Import timeline.otio or timeline.edl beside media files and audio/sequence.wav.\n"
        "Relink from this folder if prompted. Reel names, clip filenames, FPS, and markers\n"
        "match across OTIO and CMX 3600 EDL for DaVinci Resolve relinking.\n",
        encoding="utf-8",
    )
    validate(root, cuts, rate, audio_path=audio_path)


def read_timeline(otio_path: Path) -> dict[str, Any]:
    """Read an OTIO timeline back into structured clip, range, reel, and marker metadata."""
    tl = otio.adapters.read_from_file(str(otio_path))
    baton_meta = tl.metadata.get("baton", {})
    video = next((t for t in tl.tracks if t.kind == otio.schema.TrackKind.Video), None)
    audio = next((t for t in tl.tracks if t.kind == otio.schema.TrackKind.Audio), None)
    require(video is not None, "OTIO missing video track")
    assert video is not None
    clips: list[dict[str, Any]] = []
    cursor = 0
    for clip in video:
        sr = clip.source_range
        ar = clip.media_reference.available_range
        src_start = round(sr.start_time.value)
        dur = round(sr.duration.value)
        avail_dur = round(ar.duration.value) if ar else (src_start + dur)
        reel = (
            clip.metadata.get("cmx_3600", {}).get("reel")
            or clip.media_reference.metadata.get("cmx_3600", {}).get("reel")
            or ""
        )
        clips.append(
            {
                "id": clip.name,
                "path": clip.media_reference.target_url,
                "clip_filename": clip.media_reference.name or Path(clip.media_reference.target_url).name,
                "reel": reel,
                "rate": sr.duration.rate,
                "clip_source_start": src_start,
                "frames": dur,
                "available_frames": avail_dur,
                "source_range_0based": [src_start, src_start + dur],
                "source_range_1based_inclusive": to_studio_frame_range(src_start, src_start + dur),
                "available_range_0based": [0, avail_dur],
                "available_range_1based_inclusive": to_studio_frame_range(0, avail_dur),
                "timeline_start": cursor,
                "baton": clip.metadata.get("baton", {}),
            }
        )
        cursor += dur
    markers = []
    for m in video.markers:
        f0 = round(m.marked_range.start_time.value)
        markers.append(
            {
                "name": m.name,
                "frame_0based": f0,
                "frame_1based": f0 + 1,
                "color": str(m.color),
            }
        )
    audio_clips = []
    if audio is not None:
        for clip in audio:
            audio_clips.append(
                {
                    "id": clip.name,
                    "path": clip.media_reference.target_url,
                    "frames": round(clip.source_range.duration.value),
                    "reel": clip.metadata.get("cmx_3600", {}).get("reel", ""),
                }
            )
    return {
        "name": tl.name,
        "global_start_frames": round(tl.global_start_time.value) if tl.global_start_time else 0,
        "rate": baton_meta.get("rate"),
        "drop_frame": baton_meta.get("drop_frame"),
        "clips": clips,
        "audio": audio_clips,
        "markers": markers,
        "total_frames": cursor,
    }


def validate(root, cuts, rate, *, audio_path: str = "audio/sequence.wav"):
    root = Path(root)
    timeline = otio.adapters.read_from_file(str(root / "timeline.otio"))
    total = sum(int(c["frames"]) for c in cuts)
    video, audio = timeline.tracks
    require(len(video) == len(cuts) and len(audio) == 1, "Wrong track layout")
    for idx, (clip, cut) in enumerate(
        zip([*video, *audio], [*cuts, {"path": audio_path, "frames": total}], strict=True)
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
        expected_start = int(cut.get("clip_source_start", 0))
        require(
            clip.source_range.start_time.value == expected_start
            and clip.duration().rate == float(Fraction(rate))
            and clip.duration().value == cut["frames"],
            "OTIO cut mismatch",
        )
        if idx < len(cuts):
            expected_reel = reel_name_for(cut, idx)
            actual_reel = clip.metadata.get("cmx_3600", {}).get("reel")
            require(actual_reel == expected_reel, "OTIO reel metadata mismatch")
    with wave.open(str(root / audio_path)) as f:
        require(f.getnframes() == boundary(total, rate), "Audio length mismatch")


def resolve_installed() -> str | None:
    for candidate in _RESOLVE_BINARY_PATHS:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("resolve")
    return found


def verify_resolve_relink(
    root: Path,
    *,
    expected_cuts: list[dict[str, Any]] | None = None,
    rate: str | None = None,
) -> dict[str, Any]:
    """Automated headless verification of OTIO/EDL parity and DaVinci Resolve relink metadata."""
    root = Path(root).resolve()
    otio_path = root / "timeline.otio"
    edl_path = root / "timeline.edl"
    require(otio_path.is_file(), "Missing timeline.otio")
    require(edl_path.is_file(), "Missing timeline.edl")

    otio_data = read_timeline(otio_path)
    tl_rate_raw = rate or otio_data.get("rate")
    require(tl_rate_raw is not None, "Timeline rate unavailable for EDL validation")
    tl_rate = str(tl_rate_raw)
    start_tc = int(otio_data.get("global_start_frames", 0))
    edl_data = parse_edl(edl_path.read_text(encoding="utf-8"), tl_rate, start_tc_frames=start_tc)

    video_events = [e for e in edl_data["events"] if e["track"] == "V"]
    otio_clips = otio_data["clips"]
    require(
        len(video_events) == len(otio_clips),
        f"OTIO clip count ({len(otio_clips)}) != EDL video event count ({len(video_events)})",
    )

    verified_clips = []
    for idx, (clip, ev) in enumerate(zip(otio_clips, video_events, strict=True)):
        media_path = (root / clip["path"]).resolve()
        require(
            not Path(clip["path"]).is_absolute()
            and media_path.is_relative_to(root)
            and media_path.is_file(),
            f"Clip {idx} media offline or non-portable: {clip['path']}",
        )
        require(
            clip["reel"] and clip["reel"] == ev["reel"],
            f"Reel mismatch on clip {idx}: OTIO={clip['reel']} EDL={ev['reel']}",
        )
        require(
            clip["clip_filename"] == ev["clip_name"],
            f"Clip filename mismatch on clip {idx}: OTIO={clip['clip_filename']} EDL={ev['clip_name']}",
        )
        require(
            clip["frames"] == ev["frames"]
            and clip["clip_source_start"] == ev["src_in_frame"]
            and clip["timeline_start"] == ev["rec_in_frame"],
            f"Frame range mismatch between OTIO and EDL on clip {idx}",
        )
        if media_path.suffix.lower() in (".mov", ".mp4", ".mkv"):
            info = probe(media_path)
            v = next(s for s in info["streams"] if s["codec_type"] == "video")
            nb = int(v["nb_frames"])
            require(
                nb >= clip["clip_source_start"] + clip["frames"],
                f"Clip {idx} media shorter than timeline source_range ({nb} < {clip['clip_source_start'] + clip['frames']})",
            )
            require(
                Fraction(v["avg_frame_rate"]) == Fraction(tl_rate),
                f"Clip {idx} FPS mismatch: media={v['avg_frame_rate']} timeline={tl_rate}",
            )
        verified_clips.append(
            {
                "index": idx,
                "id": clip["id"],
                "reel": clip["reel"],
                "clip_filename": clip["clip_filename"],
                "path": clip["path"],
                "frames": clip["frames"],
                "src_in_tc": ev["src_in_tc"],
                "src_out_tc": ev["src_out_tc"],
                "rec_in_tc": ev["rec_in_tc"],
                "rec_out_tc": ev["rec_out_tc"],
            }
        )

    require(
        len(otio_data["markers"]) == len(edl_data["markers"]),
        "OTIO and EDL marker counts diverge",
    )
    for om, em in zip(otio_data["markers"], edl_data["markers"], strict=True):
        require(
            om["frame_0based"] == em["frame_0based"] and om["name"] == em["name"],
            f"Marker mismatch between OTIO and EDL: {om} vs {em}",
        )

    if expected_cuts is not None:
        validate(root, expected_cuts, tl_rate)

    audio_events = [e for e in edl_data["events"] if e["track"] in ("A", "AA")]
    if otio_data["audio"]:
        audio_rel = otio_data["audio"][0]["path"]
        audio_abs = (root / audio_rel).resolve()
        require(audio_abs.is_relative_to(root) and audio_abs.is_file(), "Audio WAV offline")
        with wave.open(str(audio_abs)) as wf:
            require(
                wf.getnframes() == boundary(otio_data["total_frames"], tl_rate),
                "Audio WAV sample count mismatch",
            )
        require(len(audio_events) == 1, "Missing linked audio event in EDL")

    resolve_bin = resolve_installed()
    return {
        "root": str(root),
        "rate": tl_rate,
        "drop_frame": edl_data["drop_frame"],
        "otio_ok": True,
        "edl_ok": True,
        "relink_ok": True,
        "clips_verified": len(verified_clips),
        "markers_verified": len(otio_data["markers"]),
        "total_frames": otio_data["total_frames"],
        "clips": verified_clips,
        "resolve_installed": resolve_bin is not None,
        "resolve_binary": resolve_bin,
        "resolve_status": "installed_manual_check_available" if resolve_bin else "not_installed_headless_verified",
    }


def finish(root, manifest, *, filename="manifest.json"):
    root = Path(root)
    (root / filename).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sums = {str(f.relative_to(root)): checksum(f) for f in sorted(root.rglob("*")) if f.is_file()}
    (root / "checksums.sha256").write_text(
        "".join(f"{key}  {name}\n" for name, key in sums.items()),
        encoding="utf-8",
    )
    return sums
