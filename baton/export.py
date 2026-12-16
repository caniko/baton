from __future__ import annotations

import copy
import json
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from .clock import boundary, to_studio_frame_range
from .codec import BUILD, encode, write_exr
from .color import (
    color_spec,
    convert_rgb16,
    normalize_color_space,
    ocio_config_yaml,
    ocio_profile,
    rgb16_linear_to_float32,
)
from .domain import extent, selections
from .interchange import finish, reel_name_for, validate, wav, write_timeline
from .masks import export_reviewed
from .media import (
    audio_cuts,
    frame_keys,
    frames,
    space,
    stream_audio_cuts_to_wav,
    write_wav_from_pcm_path,
)
from .pixels import png, read_png
from .store import checksum, digest, keep, require, verified
from .studio import ensure_lineage, verify_lineage_integrity

SELECTED_ONLY_DEFAULT_FORMATS = ("hevc", "png_sequence", "wav", "otio", "edl")
_FORBIDDEN_HANDOFF_NAMES = {
    "provenance.json",
    "provenance",
    "notes.json",
    "reviews.json",
    "history.json",
    "mattes",
    "masks",
    "plans",
    "authorizations",
    "rejected",
}
_FORBIDDEN_MANIFEST_KEYS = {
    "notes",
    "reviews",
    "rejected",
    "plans",
    "authorizations",
    "masks",
    "versions",
    "review_history",
}


def _iter_selected_keys(s, selected):
    """Yield (shot, pick, source, media, stills) for each selected shot in timeline order."""
    for sh, pick in zip(s["shots"], selected, strict=True):
        source = s["sources"][sh["source"]]
        version = pick["version"]
        media = source if version == "original" else s["versions"][version]
        stills = frame_keys(media)
        if version == "original":
            stills = stills[sh["start"] : sh["end"]]
        count = extent(sh)
        require(len(stills) == count, "Selected duration changed", "export_incompatible")
        yield sh, pick, source, media, stills


def _iter_selected_frames(s, selected, *, target_cs: str):
    """Stream selected RGB16 frames across the timeline with O(1) frame memory."""
    for _, _, source, media, stills in _iter_selected_keys(s, selected):
        media_cs = normalize_color_space(
            media.get("color_space", source.get("color_space", s.get("color_space", "rec709")))
        )
        for key in stills:
            rgb = read_png(verified(key))
            if media_cs != target_cs:
                rgb = convert_rgb16(rgb, media_cs, target_cs)
            yield rgb


def assert_clean_handoff(root: Path, manifest: dict[str, Any]) -> None:
    """Fail-closed guard proving zero rejected takes, notes, references, or history leaked."""
    root = Path(root).resolve()
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        for part in rel.parts:
            require(
                part.lower() not in _FORBIDDEN_HANDOFF_NAMES,
                f"Forbidden review artifact leaked into selected_only export: {rel}",
                "export_incompatible",
            )
        if path.is_file():
            require(
                path.suffix.lower() not in (".webm", ".cube"),
                f"Forbidden review/scratch file leaked into selected_only export: {rel}",
                "export_incompatible",
            )
    leaked_keys = set(manifest.keys()) & _FORBIDDEN_MANIFEST_KEYS
    require(
        not leaked_keys,
        f"Forbidden review keys leaked into handoff-manifest.json: {sorted(leaked_keys)}",
        "export_incompatible",
    )


def export_selected_only(
    s: dict[str, Any],
    root: Path,
    progress=lambda _: None,
    *,
    formats: tuple[str, ...] | list[str] | None = None,
    frame_origin: int = 1,
    frame_pattern: str = "frame_%06d.png",
    hevc_bit_depth: int = 10,
    color_space: str | None = None,
    archive_path: Path | None = None,
    keep_archive: bool = False,
) -> dict[str, Any]:
    """Export ONLY approved/selected deliverables + deterministic handoff-manifest.json."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    require(frame_origin in (0, 1), "frame_origin must be 0 or 1")
    require(hevc_bit_depth in (8, 10), "hevc_bit_depth must be 8 or 10")

    requested = tuple(formats) if formats is not None else SELECTED_ONLY_DEFAULT_FORMATS
    allowed_formats = {"hevc", "h264", "prores", "png_sequence", "exr_sequence", "wav", "otio", "edl"}
    require(
        bool(requested) and all(f in allowed_formats for f in requested),
        f"Unsupported export formats: {requested}",
    )

    rate, size = s["rate"], s["size"]
    target_cs = normalize_color_space(color_space or s.get("color_space", "rec709"))
    spec = color_spec(target_cs)
    selected = selections(s)
    total = sum(map(extent, s["shots"]))
    space(size, total)

    lineage = ensure_lineage(s)
    verify_lineage_integrity(lineage)

    progress("verify selected inputs")
    inputs: list[dict[str, Any]] = []
    seen_input_keys: set[tuple[str, str]] = set()

    def add_input(role: str, sha_hex: str, **extra) -> None:
        tag = (role, sha_hex)
        if tag not in seen_input_keys:
            seen_input_keys.add(tag)
            inputs.append({"role": role, "sha256": sha_hex, **extra})

    shot_records: list[dict[str, Any]] = []
    cursor = 0
    for idx, (sh, pick, source, media, _stills) in enumerate(_iter_selected_keys(s, selected)):
        for f in source.get("files", []):
            verified(f["sha"])
            add_input("source_file", f["sha"], source_id=source["id"], name=f["name"])
        verified(source["canonical"])
        add_input("source_canonical", source["canonical"], source_id=source["id"])
        if pick["version"] != "original":
            verified(media["canonical"])
            add_input(
                "selected_canonical",
                media["canonical"],
                shot_id=sh["id"],
                version=pick["version"],
            )
        count = extent(sh)
        reel = reel_name_for({"reel": sh.get("reel")}, idx)
        shot_records.append(
            {
                "shot_id": sh["id"],
                "studio_shot_id": sh.get("studio_shot_id") or lineage.get("studio_shot_id"),
                "selection_version": pick["version"],
                "approval_sha256": pick["approval"],
                "source_id": source["id"],
                "source_range_0based": [sh["start"], sh["end"]],
                "source_range_1based_inclusive": to_studio_frame_range(sh["start"], sh["end"]),
                "timeline_start_0based": cursor,
                "timeline_range_1based_inclusive": to_studio_frame_range(cursor, cursor + count),
                "frame_count": count,
                "reel": reel,
            }
        )
        cursor += count

    selection_id = digest(
        [
            s["id"],
            s["revision"],
            [
                {
                    "shot_id": r["shot_id"],
                    "version": r["selection_version"],
                    "approval": r["approval_sha256"],
                    "source_range": r["source_range_0based"],
                }
                for r in shot_records
            ],
        ]
    )

    outputs: list[dict[str, Any]] = []

    # 1. Synced 48 kHz stereo WAV master (streamed cut-by-cut, O(1) RAM).
    need_wav = any(f in requested for f in ("wav", "hevc", "h264", "prores", "otio", "edl"))
    audio_path: Path | None = None
    if need_wav:
        progress("stream synced wav master")
        (root / "audio").mkdir(exist_ok=True)
        audio_path = root / "audio/sequence.wav"
        stream_audio_cuts_to_wav(s, audio_path)
        outputs.append(
            {
                "role": "wav_master",
                "path": "audio/sequence.wav",
                "sha256": checksum(audio_path),
                "bytes": audio_path.stat().st_size,
                "sample_rate": 48000,
                "channels": 2,
                "samples": boundary(total, rate),
            }
        )

    # 2. Lossless selected PNG / EXR sequence export (streamed frame-by-frame).
    if "png_sequence" in requested:
        progress("export lossless selected png sequence")
        frames_dir = root / "frames"
        frames_dir.mkdir(exist_ok=True)
        frame_digests: list[dict[str, Any]] = []
        frame_num = frame_origin
        for rgb in _iter_selected_frames(s, selected, target_cs=target_cs):
            fname = frame_pattern % frame_num
            fpath = frames_dir / fname
            data = png(rgb)
            fpath.write_bytes(data)
            frame_digests.append(
                {
                    "frame": frame_num,
                    "path": f"frames/{fname}",
                    "sha256": checksum(fpath),
                }
            )
            frame_num += 1
        require(
            len(frame_digests) == total,
            "Selected PNG sequence frame count mismatch",
            "output_invalid",
        )
        outputs.append(
            {
                "role": "png_sequence",
                "directory": "frames",
                "pattern": frame_pattern,
                "frame_origin": frame_origin,
                "frame_count": len(frame_digests),
                "bit_depth": 16,
                "first_frame": frame_digests[0]["path"],
                "last_frame": frame_digests[-1]["path"],
                "sequence_sha256": digest(frame_digests),
            }
        )

    if "exr_sequence" in requested:
        progress("export linear exr sequence")
        exr_dir = root / "exr_frames"
        exr_dir.mkdir(exist_ok=True)
        exr_pattern = "frame_%06d.exr"
        exr_digests: list[dict[str, Any]] = []
        frame_num = frame_origin
        for rgb in _iter_selected_frames(s, selected, target_cs=target_cs):
            fname = exr_pattern % frame_num
            fpath = exr_dir / fname
            write_exr(fpath, rgb16_linear_to_float32(rgb))
            exr_digests.append(
                {
                    "frame": frame_num,
                    "path": f"exr_frames/{fname}",
                    "sha256": checksum(fpath),
                }
            )
            frame_num += 1
        require(len(exr_digests) == total, "Selected EXR sequence frame count mismatch", "output_invalid")
        outputs.append(
            {
                "role": "exr_sequence",
                "directory": "exr_frames",
                "pattern": exr_pattern,
                "frame_origin": frame_origin,
                "frame_count": len(exr_digests),
                "color_space": target_cs,
                "first_frame": exr_digests[0]["path"],
                "last_frame": exr_digests[-1]["path"],
                "sequence_sha256": digest(exr_digests),
            }
        )

    # 3. Color management descriptor for non-Rec.709 pipelines (BT.2020 / ACEScg).
    if target_cs != "rec709":
        (root / "color").mkdir(exist_ok=True)
        ocio_path = root / "color/config.ocio"
        ocio_path.write_text(ocio_config_yaml(target_cs), encoding="utf-8")
        outputs.append(
            {
                "role": "ocio_config",
                "path": "color/config.ocio",
                "sha256": checksum(ocio_path),
                "bytes": ocio_path.stat().st_size,
                "color_space": target_cs,
            }
        )

    # 4. Delivery video streams (HEVC / H.264 / ProRes).
    delivery_rel_for_timeline: str | None = None
    if any(f in requested for f in ("hevc", "h264", "prores")):
        progress("encode selected delivery")
        (root / "delivery").mkdir(exist_ok=True)
        if "hevc" in requested:
            hevc_pix_fmt = "yuv420p10le" if hevc_bit_depth == 10 else "yuv420p"
            hevc_path = root / "delivery/sequence_hevc.mp4"
            encode(
                hevc_path,
                _iter_selected_frames(s, selected, target_cs=target_cs),
                size,
                rate,
                total,
                audio_path,
                codec_name="hevc",
                pix_fmt=hevc_pix_fmt,
                color_space=target_cs,
            )
            outputs.append(
                {
                    "role": "hevc_mp4",
                    "path": "delivery/sequence_hevc.mp4",
                    "codec": "hevc",
                    "pix_fmt": hevc_pix_fmt,
                    "bit_depth": hevc_bit_depth,
                    "color_space": target_cs,
                    "sha256": checksum(hevc_path),
                    "bytes": hevc_path.stat().st_size,
                    "frame_count": total,
                }
            )
            delivery_rel_for_timeline = "delivery/sequence_hevc.mp4"

        if "h264" in requested:
            h264_path = root / "delivery/sequence.mp4"
            encode(
                h264_path,
                _iter_selected_frames(s, selected, target_cs=target_cs),
                size,
                rate,
                total,
                audio_path,
                codec_name="h264",
                color_space=target_cs,
            )
            outputs.append(
                {
                    "role": "h264_mp4",
                    "path": "delivery/sequence.mp4",
                    "codec": "h264",
                    "color_space": target_cs,
                    "sha256": checksum(h264_path),
                    "bytes": h264_path.stat().st_size,
                    "frame_count": total,
                }
            )
            if delivery_rel_for_timeline is None:
                delivery_rel_for_timeline = "delivery/sequence.mp4"

        if "prores" in requested:
            prores_path = root / "delivery/sequence_prores.mov"
            encode(
                prores_path,
                _iter_selected_frames(s, selected, target_cs=target_cs),
                size,
                rate,
                total,
                audio_path,
                codec_name="prores",
                color_space=target_cs,
            )
            outputs.append(
                {
                    "role": "prores_mov",
                    "path": "delivery/sequence_prores.mov",
                    "codec": "prores",
                    "pix_fmt": "yuv422p10le",
                    "color_space": target_cs,
                    "sha256": checksum(prores_path),
                    "bytes": prores_path.stat().st_size,
                    "frame_count": total,
                }
            )
            delivery_rel_for_timeline = "delivery/sequence_prores.mov"

    # 5. OTIO / EDL interchange linking ONLY selected deliverables.
    if "otio" in requested or "edl" in requested:
        progress("write selected interchange")
        if delivery_rel_for_timeline is None:
            # Ensure OTIO/EDL has a valid portable video clip reference if only png_sequence was requested.
            (root / "delivery").mkdir(exist_ok=True)
            hevc_path = root / "delivery/sequence_hevc.mp4"
            hevc_pix_fmt = "yuv420p10le" if hevc_bit_depth == 10 else "yuv420p"
            encode(
                hevc_path,
                _iter_selected_frames(s, selected, target_cs=target_cs),
                size,
                rate,
                total,
                audio_path,
                codec_name="hevc",
                pix_fmt=hevc_pix_fmt,
                color_space=target_cs,
            )
            delivery_rel_for_timeline = "delivery/sequence_hevc.mp4"
            outputs.append(
                {
                    "role": "hevc_mp4",
                    "path": delivery_rel_for_timeline,
                    "codec": "hevc",
                    "pix_fmt": hevc_pix_fmt,
                    "bit_depth": hevc_bit_depth,
                    "color_space": target_cs,
                    "sha256": checksum(hevc_path),
                    "bytes": hevc_path.stat().st_size,
                    "frame_count": total,
                }
            )
        tl_cuts = [
            {
                "id": r["shot_id"],
                "reel": r["reel"],
                "path": delivery_rel_for_timeline,
                "clip_filename": Path(delivery_rel_for_timeline).name,
                "source_range": r["source_range_0based"],
                "clip_source_start": r["timeline_start_0based"],
                "available_frames": total,
                "frames": r["frame_count"],
                "timeline_start": r["timeline_start_0based"],
            }
            for r in shot_records
        ]
        write_timeline(
            root,
            tl_cuts,
            rate,
            markers=s.get("markers") or [],
            emit_edl=("edl" in requested),
            title=s.get("name", "Baton"),
        )
        if (root / "timeline.otio").is_file():
            outputs.append(
                {
                    "role": "otio",
                    "path": "timeline.otio",
                    "sha256": checksum(root / "timeline.otio"),
                    "bytes": (root / "timeline.otio").stat().st_size,
                }
            )
        if (root / "timeline.edl").is_file():
            outputs.append(
                {
                    "role": "edl",
                    "path": "timeline.edl",
                    "sha256": checksum(root / "timeline.edl"),
                    "bytes": (root / "timeline.edl").stat().st_size,
                }
            )

    # Filter edit_deltas for selected_only: retain machine-readable editorial/grade deltas, zero free-text notes.
    clean_deltas = [
        {k: v for k, v in delta.items() if k != "note_text"}
        for delta in lineage.get("edit_deltas", [])
    ]

    manifest = {
        "schema_version": "1.0",
        "mode": "selected_only",
        "studio_shot_id": lineage.get("studio_shot_id"),
        "project_id": s["id"],
        "revision_id": s["revision"],
        "selection_id": selection_id,
        "timeline_id": s["timeline"],
        "color_space": ocio_profile(target_cs),
        "color_description": spec["description"],
        "frame_count": total,
        "frame_origin": frame_origin,
        "fps": rate,
        "fps_float": float(Fraction(rate)),
        "resolution": list(size),
        "audio_sample_rate": 48000,
        "audio_samples": boundary(total, rate),
        "ffmpeg": BUILD,
        "inputs": inputs,
        "outputs": outputs,
        "shots": shot_records,
        "upstream_lineage": {
            "studio_shot_id": lineage.get("studio_shot_id"),
            "studio_project_id": lineage.get("studio_project_id"),
            "shot_spec_sha256": lineage.get("shot_spec_sha256"),
            "upstream": copy.deepcopy(lineage["upstream"]),
            "upstream_sha256": lineage["upstream_sha256"],
            "edit_deltas": clean_deltas,
        },
    }

    assert_clean_handoff(root, manifest)
    hashes = finish(root, manifest, filename="handoff-manifest.json")

    artifact_sha: str | None = None
    if archive_path is not None or keep_archive:
        target_zip = Path(archive_path) if archive_path is not None else (root / "baton-selected.zip")
        with ZipFile(target_zip, "w", allowZip64=True) as z:
            for name in [*hashes, "checksums.sha256"]:
                require(
                    name not in hashes or checksum(root / name) == hashes[name],
                    "Package changed during export",
                    "export_incompatible",
                )
                z.write(root / name, name)
        if keep_archive:
            artifact_sha = keep(target_zip)

    return {
        "mode": "selected_only",
        "root": str(root),
        "manifest_path": str(root / "handoff-manifest.json"),
        "manifest": manifest,
        "sha": digest(manifest),
        "checksums": hashes,
        **({"artifact": artifact_sha} if artifact_sha else {}),
    }


def bundle(s, root, progress, *, mode: str = "review_archive", **kwargs):
    """Export project package in either 'review_archive' (full ZIP) or 'selected_only' mode."""
    if mode == "selected_only":
        return export_selected_only(
            s,
            Path(root),
            progress,
            keep_archive=kwargs.pop("keep_archive", True),
            **kwargs,
        )
    require(mode == "review_archive", f"Unsupported export mode: {mode}")

    root = Path(root)
    rate, size = s["rate"], s["size"]
    target_cs = normalize_color_space(s.get("color_space", "rec709"))
    spec = color_spec(target_cs)
    selected = selections(s)
    total = sum(map(extent, s["shots"]))
    space(size, 2 * total + sum(v["count"] for v in s["versions"].values()))
    progress("verify source and selected takes")
    maps = root / "provenance"
    maps.mkdir()
    for asset in s["assets"].values():
        name = asset["id"] + (".cube" if asset["kind"] == "lut" else ".png")
        shutil.copyfile(verified(asset.get("image", asset["sha"])), maps / name)
    for src in s["sources"].values():
        for f in src["files"]:
            verified(f["sha"])
        shutil.copyfile(verified(src["timestamps"]), maps / (src["id"] + ".timestamps.json"))
        shutil.copyfile(verified(src["canonical"]), maps / (src["id"] + ".canonical.json"))
    for v in s["versions"].values():
        verified(v["artifact"])
        shutil.copyfile(verified(v["canonical"]), maps / (v["id"] + ".canonical.json"))
    for folder in ("shots", "delivery", "audio"):
        (root / folder).mkdir()

    cuts = []
    keys = []
    progress("bake shot media")
    for idx, (sh, pick, (pcm, _mapping)) in enumerate(
        zip(s["shots"], selected, audio_cuts(s), strict=True)
    ):
        sid = sh["id"]
        source = s["sources"][sh["source"]]
        version = pick["version"]
        media = source if version == "original" else s["versions"][version]
        folder = root / "shots" / sid / version
        folder.mkdir(parents=True)
        picture = folder / "picture.mov"
        stills = frame_keys(media)
        if version == "original":
            stills = stills[sh["start"] : sh["end"]]
        count = extent(sh)
        require(len(stills) == count, "Selected duration changed", "export_incompatible")
        encode(picture, frames(stills), size, rate, count, color_space=target_cs)
        wav(folder / "audio.wav", pcm)
        (folder / "version.json").write_text(json.dumps(media, indent=2), encoding="utf-8")
        cuts.append(
            {
                **pick,
                "id": sid,
                "reel": reel_name_for({"reel": sh.get("reel")}, idx),
                "source": source["id"],
                "source_range": [sh["start"], sh["end"]],
                "frames": count,
                "timeline_start": len(keys),
                "path": picture.relative_to(root).as_posix(),
                "canonical": media["canonical"],
                "artifact": media["artifact"],
                "baked": checksum(picture),
            }
        )
        keys.extend(stills)

    for key, v in s["versions"].items():
        folder = root / "shots" / v["shot"] / key
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(verified(v["artifact"]), folder / (v["stage"] + ".webm"))
        if not (folder / "picture.mov").exists():
            encode(
                folder / "picture.mov",
                frames(frame_keys(v)),
                size,
                rate,
                v["count"],
                color_space=target_cs,
            )
            a, b = v["range"]
            write_wav_from_pcm_path(
                folder / "audio.wav",
                verified(s["sources"][v["source"]]["pcm"]),
                4 * boundary(a, rate),
                4 * (boundary(b, rate) - boundary(a, rate)),
            )
            (folder / "version.json").write_text(json.dumps(v, indent=2), encoding="utf-8")

    # Stream full episode audio cuts directly to WAV (O(1) RAM).
    audio = root / "audio/sequence.wav"
    mappings = stream_audio_cuts_to_wav(s, audio)

    progress("encode delivery")
    for file in ("sequence.mp4", "sequence_prores.mov"):
        encode(root / "delivery" / file, frames(keys), size, rate, total, audio, color_space=target_cs)
    progress("check interchange")
    write_timeline(root, cuts, rate, markers=s.get("markers") or [], title=s.get("name", "Baton"))
    mattes = export_reviewed(s, root)
    history = {
        k: s[k]
        for k in (
            "sources",
            "notes",
            "looks",
            "assets",
            "plans",
            "authorizations",
            "versions",
            "reviews",
            "masks",
        )
    }
    if s.get("lineage"):
        history["lineage"] = s["lineage"]
    (root / "provenance.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    manifest = {
        "schema_version": "1.0",
        "mode": "review_archive",
        "project": s["id"],
        "revision": s["revision"],
        "rate": rate,
        "size": size,
        "frames": total,
        "cuts": cuts,
        "samples": boundary(total, rate),
        "audio": mappings,
        "ffmpeg": BUILD,
        "resolve": "not_run",
        "color": spec["description"],
        "color_profile": ocio_profile(target_cs),
        "audio_profile": "48 kHz stereo; continuous PCM16 WAV linked in OTIO",
        "delivery": {"mov": "ProRes 422 HQ 10-bit + PCM24", "mp4": "H.264 4:2:0 CRF 18 + AAC"},
        "native_generation": None,
        "upscaled_generation": False,
        "mattes": mattes,
        **({"upstream_lineage": s["lineage"]} if s.get("lineage") else {}),
        "limitations": [
            "Deterministic only. Reviewed mattes are not applied to the picture.",
            "Delivery codecs do not preserve canonical samples exactly.",
        ],
    }
    hashes = finish(root, manifest)
    validate(root, cuts, rate)
    archive = root / "baton.zip"
    with ZipFile(archive, "x", allowZip64=True) as z:
        for name in [*hashes, "checksums.sha256"]:
            require(
                name not in hashes or checksum(root / name) == hashes[name],
                "Package changed during export",
                "export_incompatible",
            )
            z.write(root / name, name)
    return {"artifact": keep(archive), "manifest": manifest, "sha": digest(manifest)}
