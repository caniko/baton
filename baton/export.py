import json
import shutil
from zipfile import ZipFile

from .clock import boundary
from .codec import BUILD, encode
from .domain import extent, selections
from .interchange import finish, validate, wav, write_timeline
from .masks import export_reviewed
from .media import audio_cuts, frame_keys, frames, space
from .store import checksum, digest, keep, require, verified


def bundle(s, root, progress):
    rate, size = s["rate"], s["size"]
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
    mappings = []
    cuts = []
    keys = []
    sequence = bytearray()
    progress("bake shot media")
    for sh, pick, (pcm, mapping) in zip(s["shots"], selected, audio_cuts(s), strict=True):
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
        encode(picture, frames(stills), size, rate, count)
        wav(folder / "audio.wav", pcm)
        (folder / "version.json").write_text(json.dumps(media, indent=2))
        cuts.append(
            dict(
                **pick,
                id=sid,
                source=source["id"],
                source_range=[sh["start"], sh["end"]],
                frames=count,
                timeline_start=len(keys),
                path=picture.relative_to(root).as_posix(),
                canonical=media["canonical"],
                artifact=media["artifact"],
                baked=checksum(picture),
            )
        )
        keys.extend(stills)
        mappings.append(dict(shot=sid, **mapping))
        sequence.extend(pcm)
    for key, v in s["versions"].items():
        folder = root / "shots" / v["shot"] / key
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(verified(v["artifact"]), folder / (v["stage"] + ".webm"))
        if not (folder / "picture.mov").exists():
            encode(folder / "picture.mov", frames(frame_keys(v)), size, rate, v["count"])
            a, b = v["range"]
            with verified(s["sources"][v["source"]]["pcm"]).open("rb") as f:
                f.seek(4 * boundary(a, rate))
                wav(folder / "audio.wav", f.read(4 * (boundary(b, rate) - boundary(a, rate))))
            (folder / "version.json").write_text(json.dumps(v, indent=2))
    audio = root / "audio/sequence.wav"
    wav(audio, sequence)
    progress("encode delivery")
    for file in ("sequence.mp4", "sequence_prores.mov"):
        encode(root / "delivery" / file, frames(keys), size, rate, total, audio)
    progress("check interchange")
    write_timeline(root, cuts, rate)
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
    (root / "provenance.json").write_text(json.dumps(history, indent=2))
    manifest = dict(
        schema_version="1.0",
        project=s["id"],
        revision=s["revision"],
        rate=rate,
        size=size,
        frames=total,
        cuts=cuts,
        samples=boundary(total, rate),
        audio=mappings,
        ffmpeg=BUILD,
        resolve="not_run",
        color="Rec.709 SDR, limited range",
        audio_profile="48 kHz stereo; continuous PCM16 WAV linked in OTIO",
        delivery={"mov": "ProRes 422 HQ 10-bit + PCM24", "mp4": "H.264 4:2:0 CRF 18 + AAC"},
        native_generation=None,
        upscaled_generation=False,
        mattes=mattes,
        limitations=[
            "Deterministic only. Reviewed anchor mattes are not applied to the picture.",
            "Delivery codecs do not preserve canonical samples exactly.",
        ],
    )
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
    return dict(artifact=keep(archive), manifest=manifest, sha=digest(manifest))
