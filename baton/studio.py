"""Studio brief interchange, frame-origin conversion, and upstream reference lineage."""

from __future__ import annotations

import copy
import re
from datetime import UTC, datetime
from fractions import Fraction
from typing import Any

from .clock import (
    RATES,
    frames_to_timecode,
    from_studio_frame_range,
    is_drop_frame_rate,
    to_studio_frame_range,
)
from .color import normalize_color_space, ocio_profile
from .store import digest, require

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _valid_sha256(value: object, label: str) -> str:
    require(
        isinstance(value, str) and bool(_SHA256_RE.match(value)),
        f"Invalid SHA-256 hash for {label}",
    )
    return str(value)


def _empty_upstream() -> dict[str, list[dict[str, Any]]]:
    return {
        "casting_decisions": [],
        "characters": [],
        "audio_manifests": [],
        "performance_manifests": [],
        "render_manifests": [],
    }


def ensure_lineage(s: dict[str, Any]) -> dict[str, Any]:
    """Ensure project state has an initialized, integrity-sealed lineage structure."""
    if "lineage" not in s or not s["lineage"]:
        upstream = _empty_upstream()
        s["lineage"] = {
            "schema_version": "1.0",
            "studio_shot_id": None,
            "studio_project_id": None,
            "shot_spec_sha256": None,
            "upstream": upstream,
            "upstream_sha256": digest(upstream),
            "edit_deltas": [],
        }
    return s["lineage"]


def verify_lineage_integrity(lineage: dict[str, Any]) -> None:
    """Verify upstream provenance hashes have never been mutated or corrupted."""
    require(isinstance(lineage, dict) and "upstream" in lineage, "Missing lineage record")
    upstream = lineage["upstream"]
    expected = lineage.get("upstream_sha256")
    require(
        expected == digest(upstream),
        "Upstream lineage digest mismatch; provenance was mutated",
        "export_incompatible",
        409,
    )
    for item in upstream.get("casting_decisions", []):
        _valid_sha256(item["decision_sha256"], "casting_decisions.decision_sha256")
        _valid_sha256(item["verified_reference_sha256"], "casting_decisions.verified_reference_sha256")
        if item.get("source_image_sha256"):
            _valid_sha256(item["source_image_sha256"], "casting_decisions.source_image_sha256")
    for ch in upstream.get("characters", []):
        _valid_sha256(ch["asset_sha256"], "characters.asset_sha256")
        for h in ch.get("reference_hashes", []):
            _valid_sha256(h, "characters.reference_hashes")
    for am in upstream.get("audio_manifests", []):
        _valid_sha256(am["sha256"], "audio_manifests.sha256")
    for pm in upstream.get("performance_manifests", []):
        _valid_sha256(pm["sha256"], "performance_manifests.sha256")
    for rm in upstream.get("render_manifests", []):
        _valid_sha256(rm["sha256"], "render_manifests.sha256")
        if rm.get("frame_locator_sha256"):
            _valid_sha256(rm["frame_locator_sha256"], "render_manifests.frame_locator_sha256")


def _merge_unique(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    key_fn,
    label: str,
) -> None:
    index = {key_fn(item): item for item in existing}
    for item in incoming:
        k = key_fn(item)
        if k in index:
            require(
                digest(index[k]) == digest(item),
                f"Conflicting upstream lineage for {label}: {k}",
                "revision_conflict",
                409,
            )
        else:
            existing.append(copy.deepcopy(item))
            index[k] = existing[-1]


def normalize_cast_handoff(handoff: dict[str, Any]) -> dict[str, Any]:
    """Convert a studio-pipeline cast-handoff.v1 record into Baton casting lineage."""
    decision_id = str(handoff["decision_id"])
    asset_sha = _valid_sha256(handoff["asset"]["sha256"], "cast_handoff.asset.sha256")
    source_sha = _valid_sha256(handoff["source"]["sha256"], "cast_handoff.source.sha256")
    return {
        "decision_id": decision_id,
        "decision_sha256": digest(handoff),
        "project_id": handoff.get("project_id"),
        "target_id": str(handoff["target_id"]),
        "subject_kind": str(handoff["subject_kind"]),
        "verified_reference_sha256": asset_sha,
        "source_image_sha256": source_sha,
        "asset_path": handoff["asset"].get("path"),
        "decided_at": handoff.get("decided_at"),
    }


def extract_lineage_from_shot_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Extract upstream studio lineage from a studio-pipeline shot-spec.json document."""
    characters: list[dict[str, Any]] = []
    dialogue_chars = {d["characterId"] for d in spec.get("dialogue", [])}
    for asset in spec.get("assets", []):
        aid = str(asset["assetId"])
        characters.append(
            {
                "character_id": aid,
                "revision_id": str(asset["revision"]),
                "asset_sha256": _valid_sha256(asset["sha256"], "shot_spec.assets.sha256"),
                "identity_constraints": {
                    "role": "speaking_character" if aid in dialogue_chars else "scene_asset",
                    "style_preset": spec.get("style", {}).get("preset"),
                    "style_version": spec.get("style", {}).get("version"),
                },
                "reference_hashes": [],
            }
        )
    audio_manifests = [
        {
            "id": f"dialogue:{i}:{d['characterId']}",
            "character_id": str(d["characterId"]),
            "sha256": _valid_sha256(d["audioSha256"], "shot_spec.dialogue.audioSha256"),
            "sample_rate": 48000,
        }
        for i, d in enumerate(spec.get("dialogue", []))
    ]
    performance_manifests = [
        {
            "id": f"performance:{i}",
            "sha256": _valid_sha256(p["sha256"], "shot_spec.performances.sha256"),
        }
        for i, p in enumerate(spec.get("performances", []))
    ]
    return {
        "studio_shot_id": str(spec["id"]),
        "shot_spec_sha256": digest(spec),
        "characters": characters,
        "audio_manifests": audio_manifests,
        "performance_manifests": performance_manifests,
    }


def import_lineage(s: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Import and seal upstream casting, character, audio, performance, and render lineage."""
    lineage = ensure_lineage(s)
    verify_lineage_integrity(lineage)
    upstream = copy.deepcopy(lineage["upstream"])

    if payload.get("studio_shot_id"):
        if lineage["studio_shot_id"]:
            require(
                lineage["studio_shot_id"] == payload["studio_shot_id"],
                "Cannot change studio_shot_id once bound",
                "revision_conflict",
                409,
            )
        lineage["studio_shot_id"] = str(payload["studio_shot_id"])
    if payload.get("studio_project_id"):
        lineage["studio_project_id"] = str(payload["studio_project_id"])
    if payload.get("shot_spec_sha256"):
        lineage["shot_spec_sha256"] = _valid_sha256(
            payload["shot_spec_sha256"], "shot_spec_sha256"
        )

    # Support raw shot-spec.json embedded in payload.
    if payload.get("shot_spec"):
        extracted = extract_lineage_from_shot_spec(payload["shot_spec"])
        if not lineage["studio_shot_id"]:
            lineage["studio_shot_id"] = extracted["studio_shot_id"]
        if not lineage["shot_spec_sha256"]:
            lineage["shot_spec_sha256"] = extracted["shot_spec_sha256"]
        _merge_unique(
            upstream["characters"],
            extracted["characters"],
            lambda c: (c["character_id"], c["revision_id"]),
            "character",
        )
        _merge_unique(
            upstream["audio_manifests"],
            extracted["audio_manifests"],
            lambda a: (a["id"], a["sha256"]),
            "audio_manifest",
        )
        _merge_unique(
            upstream["performance_manifests"],
            extracted["performance_manifests"],
            lambda p: p["sha256"],
            "performance_manifest",
        )

    # Support raw cast-handoff.v1 records.
    casting_in = [normalize_cast_handoff(h) for h in payload.get("cast_handoffs", [])]
    for item in payload.get("casting_decisions", []):
        norm = {
            "decision_id": str(item["decision_id"]),
            "decision_sha256": _valid_sha256(
                item["decision_sha256"], "casting_decisions.decision_sha256"
            ),
            "project_id": item.get("project_id"),
            "target_id": str(item.get("target_id", "")),
            "subject_kind": str(item.get("subject_kind", "character_face")),
            "verified_reference_sha256": _valid_sha256(
                item["verified_reference_sha256"], "casting_decisions.verified_reference_sha256"
            ),
            "source_image_sha256": (
                _valid_sha256(item["source_image_sha256"], "casting_decisions.source_image_sha256")
                if item.get("source_image_sha256")
                else None
            ),
            "asset_path": item.get("asset_path"),
            "decided_at": item.get("decided_at"),
        }
        casting_in.append(norm)
    _merge_unique(
        upstream["casting_decisions"],
        casting_in,
        lambda d: d["decision_id"],
        "casting_decision",
    )

    chars_in = []
    for ch in payload.get("characters", []):
        chars_in.append(
            {
                "character_id": str(ch["character_id"]),
                "revision_id": str(ch["revision_id"]),
                "asset_sha256": _valid_sha256(ch["asset_sha256"], "characters.asset_sha256"),
                "identity_constraints": copy.deepcopy(ch.get("identity_constraints") or {}),
                "reference_hashes": [
                    _valid_sha256(h, "characters.reference_hashes")
                    for h in ch.get("reference_hashes", [])
                ],
            }
        )
    _merge_unique(
        upstream["characters"],
        chars_in,
        lambda c: (c["character_id"], c["revision_id"]),
        "character",
    )

    audio_in = [
        {
            "id": str(a.get("id") or f"audio:{a['sha256'][:12]}"),
            "character_id": a.get("character_id"),
            "sha256": _valid_sha256(a["sha256"], "audio_manifests.sha256"),
            "sample_rate": a.get("sample_rate"),
        }
        for a in payload.get("audio_manifests", [])
    ]
    _merge_unique(
        upstream["audio_manifests"],
        audio_in,
        lambda a: (a["id"], a["sha256"]),
        "audio_manifest",
    )

    perf_in = [
        {
            "id": str(p.get("id") or f"perf:{p['sha256'][:12]}"),
            "sha256": _valid_sha256(p["sha256"], "performance_manifests.sha256"),
        }
        for p in payload.get("performance_manifests", [])
    ]
    _merge_unique(
        upstream["performance_manifests"],
        perf_in,
        lambda p: p["sha256"],
        "performance_manifest",
    )

    render_in = [
        {
            "id": str(r.get("id") or f"render:{r['sha256'][:12]}"),
            "shot_id": r.get("shot_id"),
            "sha256": _valid_sha256(r["sha256"], "render_manifests.sha256"),
            "frame_locator_sha256": (
                _valid_sha256(r["frame_locator_sha256"], "render_manifests.frame_locator_sha256")
                if r.get("frame_locator_sha256")
                else None
            ),
        }
        for r in payload.get("render_manifests", [])
    ]
    _merge_unique(
        upstream["render_manifests"],
        render_in,
        lambda r: (r["id"], r["sha256"]),
        "render_manifest",
    )

    lineage["upstream"] = upstream
    lineage["upstream_sha256"] = digest(upstream)
    return lineage


def record_edit_delta(
    s: dict[str, Any],
    kind: str,
    *,
    shot_id: str | None = None,
    revision: str | None = None,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append an edit/grade delta without mutating sealed upstream lineage hashes."""
    lineage = ensure_lineage(s)
    verify_lineage_integrity(lineage)
    deltas = lineage["edit_deltas"]
    entry = {
        "index": len(deltas),
        "kind": kind,
        "shot_id": shot_id,
        "revision": revision,
        "timestamp": _now(),
        "before": copy.deepcopy(before) if before is not None else {},
        "after": copy.deepcopy(after) if after is not None else {},
        "params": copy.deepcopy(params) if params is not None else {},
    }
    deltas.append(entry)
    return entry


def _rate_from_fps(fps: Any) -> str:
    if isinstance(fps, str) and fps in RATES:
        return fps
    if isinstance(fps, int) and str(fps) in RATES:
        return str(fps)
    if isinstance(fps, float):
        if abs(fps - 23.976) < 0.01:
            return "24000/1001"
        if abs(fps - 29.97) < 0.01:
            return "30000/1001"
        if abs(fps - 59.94) < 0.01:
            return "60000/1001"
        rounded = str(round(fps))
        if rounded in RATES and abs(fps - round(fps)) < 1e-6:
            return rounded
    require(False, f"Unsupported studio brief frame rate: {fps}")
    return "30"


def import_studio_brief(s: dict[str, Any], brief: dict[str, Any]) -> dict[str, Any]:
    """Import a studio shot-spec or episode brief with explicit 1-based -> 0-based conversion."""
    is_shot_spec = brief.get("shotVersion") == 1
    rate = s["rate"]
    if is_shot_spec:
        delivery = brief["delivery"]
        spec_rate = _rate_from_fps(delivery["fps"])
        require(
            Fraction(spec_rate) == Fraction(rate),
            f"Studio shot-spec fps ({spec_rate}) does not match project rate ({rate})",
        )
        cs = normalize_color_space(delivery.get("colorspace", "bt709"))
        fps_frac = Fraction(rate)
        total_frames = round(float(brief["duration"]) * float(fps_frac))
        ranges: list[dict[str, Any]] = []
        for cam in brief.get("cameras", []):
            fr = cam["frameRange"]
            start_0, end_0 = from_studio_frame_range(int(fr[0]), int(fr[1]))
            ranges.append(
                {
                    "studio_shot_id": f"{brief['id']}:{cam['id']}",
                    "camera_id": cam["id"],
                    "preset": cam["preset"],
                    "source_range_0based": [start_0, end_0],
                    "source_range_1based_inclusive": [int(fr[0]), int(fr[1])],
                    "available_range_0based": [0, max(total_frames, end_0)],
                    "available_range_1based_inclusive": [1, max(total_frames, end_0)],
                    "frame_count": end_0 - start_0,
                }
            )
        markers = [
            {
                "frame_0based": round(float(b["t"]) * float(fps_frac)),
                "frame_1based": round(float(b["t"]) * float(fps_frac)) + 1,
                "time_s": float(b["t"]),
                "name": str(b["action"]),
                "color": "CYAN",
            }
            for b in brief.get("beats", [])
        ]
        import_lineage(s, {"shot_spec": brief})
        normalized = {
            "schema_version": "1.0",
            "kind": "shot_spec",
            "studio_shot_id": str(brief["id"]),
            "brief_sha256": digest(brief),
            "rate": rate,
            "resolution": list(delivery["resolution"]),
            "color_space": cs,
            "drop_frame": is_drop_frame_rate(rate),
            "start_tc_frames": 0,
            "total_frames": total_frames,
            "shot_ranges": ranges,
            "markers": markers,
        }
    else:
        # Episode / multi-shot studio brief format.
        if brief.get("rate") or brief.get("fps"):
            spec_rate = _rate_from_fps(brief.get("rate") or brief.get("fps"))
            require(
                Fraction(spec_rate) == Fraction(rate),
                f"Studio brief fps ({spec_rate}) does not match project rate ({rate})",
            )
        cs = normalize_color_space(brief.get("color_space") or brief.get("colorspace") or s.get("color_space", "rec709"))
        drop_frame = (
            bool(brief["drop_frame"])
            if "drop_frame" in brief and brief["drop_frame"] is not None
            else is_drop_frame_rate(rate)
        )
        start_tc_frames = int(brief.get("start_tc_frames", 0))
        ranges = []
        cursor = 0
        for idx, sh in enumerate(brief.get("shots", [])):
            fr = sh.get("source_range_1based_inclusive") or sh.get("frameRange")
            if fr is not None:
                start_0, end_0 = from_studio_frame_range(int(fr[0]), int(fr[1]))
            else:
                dur_frames = max(1, round(float(sh["duration_s"]) * float(Fraction(rate))))
                start_0, end_0 = 0, dur_frames
            avail = sh.get("available_range_1based_inclusive")
            if avail is not None:
                av_start_0, av_end_0 = from_studio_frame_range(int(avail[0]), int(avail[1]))
            else:
                av_start_0, av_end_0 = 0, end_0
            count = end_0 - start_0
            ranges.append(
                {
                    "studio_shot_id": str(sh.get("studio_shot_id") or sh.get("id") or f"shot_{idx + 1:03d}"),
                    "clip": sh.get("clip"),
                    "camera": sh.get("camera"),
                    "reel": sh.get("reel"),
                    "source_range_0based": [start_0, end_0],
                    "source_range_1based_inclusive": to_studio_frame_range(start_0, end_0),
                    "available_range_0based": [av_start_0, av_end_0],
                    "available_range_1based_inclusive": to_studio_frame_range(av_start_0, av_end_0),
                    "timeline_range_0based": [cursor, cursor + count],
                    "timeline_range_1based_inclusive": to_studio_frame_range(cursor, cursor + count),
                    "frame_count": count,
                }
            )
            cursor += count
        markers = []
        for m in brief.get("markers", []):
            if "frame_1based" in m:
                f0 = int(m["frame_1based"]) - 1
            else:
                f0 = int(m.get("frame_0based", 0))
            require(f0 >= 0, "Negative marker frame")
            markers.append(
                {
                    "frame_0based": f0,
                    "frame_1based": f0 + 1,
                    "name": str(m["name"]),
                    "color": str(m.get("color", "CYAN")),
                }
            )
        if brief.get("lineage"):
            import_lineage(s, brief["lineage"])
        elif brief.get("id"):
            import_lineage(s, {"studio_shot_id": str(brief["id"])})
        normalized = {
            "schema_version": "1.0",
            "kind": "episode_brief",
            "studio_shot_id": str(brief["id"]) if brief.get("id") else None,
            "title": brief.get("title"),
            "brief_sha256": digest(brief),
            "rate": rate,
            "resolution": list(brief.get("resolution") or s["size"]),
            "color_space": cs,
            "drop_frame": drop_frame,
            "start_tc_frames": start_tc_frames,
            "total_frames": cursor,
            "shot_ranges": ranges,
            "markers": markers,
        }

    s["studio_brief"] = normalized
    s["markers"] = normalized["markers"]
    return normalized


def export_studio_brief(
    s: dict[str, Any],
    *,
    start_tc_frames: int = 0,
    drop_frame: bool | None = None,
) -> dict[str, Any]:
    """Export current Baton timeline back to studio brief interchange (1-based inclusive)."""
    rate = s["rate"]
    use_df = is_drop_frame_rate(rate) if drop_frame is None else bool(drop_frame)
    lineage = ensure_lineage(s)
    verify_lineage_integrity(lineage)
    cs = normalize_color_space(s.get("color_space", "rec709"))

    shots_out: list[dict[str, Any]] = []
    cursor = 0
    for idx, sh in enumerate(s.get("shots", [])):
        src = s["sources"][sh["source"]]
        start_0, end_0 = int(sh["start"]), int(sh["end"])
        count = end_0 - start_0
        avail_count = int(src["count"])
        src_origin = int(src.get("source_frame_origin", 0))
        studio_src_range = to_studio_frame_range(start_0, end_0)
        studio_avail_range = to_studio_frame_range(0, avail_count)
        studio_tl_range = to_studio_frame_range(cursor, cursor + count)
        shots_out.append(
            {
                "index": idx,
                "baton_shot_id": sh["id"],
                "studio_shot_id": sh.get("studio_shot_id")
                or (
                    f"{lineage['studio_shot_id']}_sh{idx + 1:03d}"
                    if lineage.get("studio_shot_id")
                    else f"shot_{idx + 1:03d}"
                ),
                "source_id": sh["source"],
                "source_name": src["name"],
                "source_frame_origin": src_origin,
                "source_range_0based": [start_0, end_0],
                "source_range_1based_inclusive": studio_src_range,
                "available_range_0based": [0, avail_count],
                "available_range_1based_inclusive": studio_avail_range,
                "timeline_range_0based": [cursor, cursor + count],
                "timeline_range_1based_inclusive": studio_tl_range,
                "frame_count": count,
                "source_in_tc": frames_to_timecode(start_0, rate, drop_frame=use_df),
                "source_out_tc": frames_to_timecode(end_0, rate, drop_frame=use_df),
                "record_in_tc": frames_to_timecode(
                    cursor, rate, start_frames=start_tc_frames, drop_frame=use_df
                ),
                "record_out_tc": frames_to_timecode(
                    cursor + count, rate, start_frames=start_tc_frames, drop_frame=use_df
                ),
                "selection": sh.get("selection"),
                "revision": sh["revision"],
            }
        )
        cursor += count

    markers_out = []
    for m in s.get("markers", []):
        f0 = int(m["frame_0based"])
        markers_out.append(
            {
                "frame_0based": f0,
                "frame_1based": f0 + 1,
                "timecode": frames_to_timecode(
                    f0, rate, start_frames=start_tc_frames, drop_frame=use_df
                ),
                "name": str(m["name"]),
                "color": str(m.get("color", "CYAN")),
            }
        )

    return {
        "schema_version": "1.0",
        "kind": "baton_studio_brief_export",
        "project_id": s["id"],
        "project_revision": s["revision"],
        "studio_shot_id": lineage.get("studio_shot_id"),
        "rate": rate,
        "fps_float": float(Fraction(rate)),
        "drop_frame": use_df,
        "start_tc_frames": start_tc_frames,
        "start_tc": frames_to_timecode(0, rate, start_frames=start_tc_frames, drop_frame=use_df),
        "resolution": list(s["size"]),
        "color_space": ocio_profile(cs),
        "total_frames": cursor,
        "shots": shots_out,
        "markers": markers_out,
        "upstream_lineage": copy.deepcopy(lineage["upstream"]),
        "upstream_sha256": lineage["upstream_sha256"],
        "edit_deltas": copy.deepcopy(lineage["edit_deltas"]),
    }
