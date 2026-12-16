"""Freeze private G28 inputs, prepare playback packets or unblind five independent returns."""

import argparse
import json
import secrets
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from zipfile import ZipFile

from pydantic import Field

from .codec import HASHES, TOOLS, codec, probe
from .contracts import ID, Command, Hash, Interpretation, Money, Text
from .media import video
from .pixels import png, read_png
from .qualification import Rating, cohesion
from .store import checksum, digest, require, sha, uid


class Brief(Command):
    palette: Text
    texture: Text
    lighting: Text
    preserve: Text


class Sequence(Brief):
    original: Hash
    unreal: Hash
    blender: Hash
    live: Hash
    rights: Hash
    references: list[Hash] = Field(min_length=1, max_length=3)


class Study(Command):
    sequences: list[Sequence] = Field(min_length=3)


class Take(Command):
    original: Hash
    kind: Literal["candidate", "deterministic"]
    movie: Hash
    receipt: Hash
    charged_micros: Money


class Comparisons(Command):
    study_sha: Hash
    takes: list[Take]


class Defect(Command):
    frame: int = Field(ge=0)
    severity: Literal["minor", "major", "severe"]
    description: Text
    disposition: Literal["open", "resolved"]


Score = Annotated[int, Field(ge=1, le=5)]


class Answer(Command):
    label: ID
    cohesion: Score
    alignment: Score
    preservation: Score
    observations: Text
    defects: list[Defect]


class Form(Command):
    packet: ID
    binding: Hash
    independent: bool
    answers: list[Answer]


RUBRIC = """Work independently, before learning which version is which. Do not compare notes.
Set independent to true only if you did not implement the recipe. Watch each entire movie
in the listed order against its references and constraints. Complete every answer in the JSON.
Cohesion: does this feel like one project? Alignment: does it follow the references?
Preservation: does it retain camera timing, composition, identity and layout?
1 fails; 2 major departures; 3 mixed; 4 minor issues; 5 fully meets. Add observations.
Log flicker, seams, deformation, changes to text or logos, and other violations in defects:
{"frame": 0, "severity": "major", "description": "...", "disposition": "open"}
Use zero-based frame numbers. Severity: minor, major or severe (prevents delivery or violates
a must-preserve constraint). Disposition: open or resolved. Use [] if there are no defects.
Return only your completed JSON file, keeping its filename, labels and order intact.
"""


def _json(value):
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def _asset(vault, key):
    path = vault / key
    require(path.is_file() and checksum(path) == key, f"Missing or altered panel asset: {key}")
    return path


def _check_tools():
    for tool, expected in HASHES.items():
        require(checksum(TOOLS / tool) == expected, "Need the pinned media tools")


def _playback(source, target):
    # Retain picture packets, not sound, credits in container tags, chapters or H.264 user data.
    opts = Interpretation().model_dump()
    meta, pts, end, _ = video(source, opts)
    require(meta["codec"] == "h264" and not meta["rotation"], "Use upright H.264 comparisons")
    stream = next(s for s in probe(source)["streams"] if s["codec_type"] == "video")
    require(
        stream.get("pix_fmt") == "yuv420p"
        and stream.get("profile") in ("Constrained Baseline", "Baseline", "Main", "High"),
        "Use 8-bit 4:2:0 H.264 playback copies (Baseline, Main or High profile)",
    )
    with codec(
        [
            "-f",
            "mov",
            "-enable_drefs",
            "0",
            "-i",
            source,
            "-map",
            "0:v:0",
            "-map_metadata",
            "-1",
            "-map_metadata:s:v",
            "-1",
            "-map_chapters",
            "-1",
            "-c:v",
            "copy",
            "-bsf:v",
            "filter_units=remove_types=6",
            "-fflags",
            "+bitexact",
            "-movflags",
            "+faststart",
            target,
        ]
    ):
        pass
    cleaned, times, stop, _ = video(target, opts)
    geometry = ("source_size", "sar", "tags", "color_range")
    require(
        (pts, end) == (times, stop) and all(meta[k] == cleaned[k] for k in geometry),
        "Playback remux changed timing or picture interpretation",
    )
    return (pts, end, *(meta[k] for k in geometry))


def _check_sequences(study):
    originals = {s.original for s in study.sequences}
    require(len(originals) == len(study.sequences), "Duplicate sequence")
    for seq in study.sequences:
        require(len({seq.unreal, seq.blender, seq.live}) == 3, "Need three distinct source assets")
    return originals


def _stage(path, vault):
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size,
        f"Expected a nonempty local file: {path}",
    )
    pending = vault / "incoming"
    shutil.copyfile(path, pending)
    key = checksum(pending)
    pending.chmod(0o400)
    pending.replace(vault / key)
    return key


def _sequence(folder, vault):
    def one(pattern):
        files = list(folder.glob(pattern))
        require(len(files) == 1, f"Expected one {pattern} in {folder}")
        return _stage(files[0], vault)

    brief = folder / "brief.json"
    require(brief.is_file() and not brief.is_symlink(), f"Missing local brief: {brief}")
    intent = Brief.model_validate_json(brief.read_bytes())
    refs = sorted(folder.glob("look-*.png"))
    require(1 <= len(refs) <= 3, f"Expected one to three look-*.png references in {folder}")
    references = [_stage(ref, vault) for ref in refs]
    for key in references:
        read_png(vault / key)
    return Sequence(
        original=one("original.mp4"),
        unreal=one("unreal.*"),
        blender=one("blender.*"),
        live=one("live.*"),
        rights=one("rights.*"),
        references=references,
        **intent.model_dump(),
    )


def freeze(intake: Path, output: Path):
    """Snapshot the originals and brief before any candidates or reviewer labels exist."""
    require(intake.is_dir(), f"Missing intake directory: {intake}")
    folders = sorted(p for p in intake.iterdir() if p.is_dir())
    require(not any(p.is_symlink() for p in folders), "Use local sequence folders")
    require(len(folders) >= 3, "Need at least three sequence folders")
    require(not output.exists(), "Use a new study directory")
    _check_tools()
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        vault = root / "vault"
        vault.mkdir()
        study = Study(sequences=[_sequence(folder, vault) for folder in folders])
        _check_sequences(study)
        for seq in study.sequences:
            movie = root / "check.mp4"
            _playback(vault / seq.original, movie)
            movie.unlink()
        data = _json(study.model_dump()).encode()
        (root / "study.json").write_bytes(data)
        (root / "study.json").chmod(0o400)
        output.mkdir(mode=0o700)
        vault.rename(output / "vault")
        (root / "study.json").rename(output / "study.json")
    return sha(data)


def _materialize(study, comparisons, vault, temp):
    originals = _check_sequences(study)
    takes = comparisons.takes
    require({t.original for t in takes} == originals, "Comparison set does not match study")
    require(len({t.receipt for t in takes}) == len(takes), "Duplicate receipt")
    groups = []
    timings = {}
    for seq in study.sequences:
        for key in (seq.unreal, seq.blender, seq.live, seq.rights):
            _asset(vault, key)
        refs = [png(read_png(_asset(vault, key))) for key in seq.references]
        variants = {"original": seq.original}
        for take in takes:
            if take.original != seq.original:
                continue
            _asset(vault, take.receipt)
            name = "candidate:" + take.receipt if take.kind == "candidate" else take.kind
            require(name not in variants, "Duplicate deterministic comparator")
            variants[name] = take.movie
        require(any(k.startswith("candidate:") for k in variants), "Missing candidate")
        for key in variants.values():
            if key not in timings:
                movie = temp / (key + ".mp4")
                timings[key] = _playback(_asset(vault, key), movie)
        clock = timings[seq.original]
        require(
            all(timings[k] == clock for k in variants.values()),
            "Mismatched playback geometry or timing",
        )
        groups.append((seq, refs, variants, len(clock[0])))
    return groups


def _packet(archive, groups, temp, manifests):
    packet = uid()
    key, answers, playlist = {}, [], []
    rng = secrets.SystemRandom()
    with ZipFile(archive / (packet + ".zip"), "x") as bundle:
        bundle.writestr("instructions.txt", RUBRIC)
        for seq, refs, variants, count in rng.sample(groups, len(groups)):
            group = seq.model_dump(include={"palette", "texture", "lighting", "preserve"})
            group["references"] = []
            for ref in refs:
                name = uid() + ".png"
                bundle.writestr(name, ref)
                group["references"].append(name)
            group["movies"] = []
            for condition, movie in rng.sample(list(variants.items()), len(variants)):
                label = uid()
                group["movies"].append(label + ".mp4")
                with (
                    (temp / (movie + ".mp4")).open("rb") as src,
                    bundle.open(label + ".mp4", "w", force_zip64=True) as dst,
                ):
                    shutil.copyfileobj(src, dst)
                key[label] = [seq.original, condition, count]
                answers.append({k: label if k == "label" else None for k in Answer.model_fields})
            playlist.append(group)
        bundle.writestr("playlist.json", _json(playlist))
        form = dict(
            packet=packet, binding=digest([manifests, key]), independent=None, answers=answers
        )
        bundle.writestr(packet + ".json", _json(form))
    return packet, key


def prepare(study_path: Path, takes_path: Path, vault: Path, output: Path):
    study_bytes, takes_bytes = study_path.read_bytes(), takes_path.read_bytes()
    study = Study.model_validate_json(study_bytes)
    comparisons = Comparisons.model_validate_json(takes_bytes)
    require(sha(study_bytes) == comparisons.study_sha, "Study changed since generation")
    _check_tools()
    with TemporaryDirectory(dir=output.parent) as tmp:
        temp = Path(tmp)
        groups = _materialize(study, comparisons, vault, temp)
        packets, private = temp / "packets", temp / "private"
        packets.mkdir()
        private.mkdir()
        manifests = [sha(study_bytes), sha(takes_bytes)]
        key = dict(_packet(packets, groups, temp, manifests) for _ in range(5))
        (private / "study.json").write_bytes(study_bytes)
        (private / "takes.json").write_bytes(takes_bytes)
        (private / "key.json").write_text(_json(key))
        output.mkdir(mode=0o700)
        private.rename(output / "private")
        packets.rename(output / "packets")


def collect(private: Path, returns: Path, output: Path):
    key = json.loads((private / "key.json").read_bytes())
    manifests = [checksum(private / name) for name in ("study.json", "takes.json")]
    files = {f.stem: f.read_bytes() for f in returns.glob("*.json")}
    require(len(files) == 5 and files.keys() == key.keys(), "Need exactly five matching forms")
    forms = {name: Form.model_validate_json(data) for name, data in files.items()}
    for name, form in forms.items():
        require(form.packet == name and form.independent, "Wrong packet or non-independent rater")
        require(form.binding == digest([manifests, key[name]]), "Changed study, takes or label key")
        require([a.label for a in form.answers] == list(key[name]), "Missing or reordered answers")
        for answer in form.answers:
            count = key[name][answer.label][2]
            require(all(d.frame < count for d in answer.defects), "Defect outside movie")
    output.mkdir(mode=0o700)
    archive = output / "forms"
    archive.mkdir()
    for name, data in files.items():
        (archive / (name + ".json")).write_bytes(data)
    ratings = []
    for name, form in forms.items():
        for a in form.answers:
            sequence, condition, _ = key[name][a.label]
            severe = any(d.severity == "severe" and d.disposition == "open" for d in a.defects)
            ratings.append(
                Rating(
                    sequence_sha=sequence,
                    condition=condition,
                    reviewer=name,
                    unresolved_severe=severe,
                    **a.model_dump(exclude={"label", "defects"}),
                )
            )
    summary = cohesion(ratings)
    (output / "ratings.json").write_text(_json([r.model_dump() for r in ratings]))
    (output / "summary.json").write_text(_json(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("schema")
    snapshot = commands.add_parser("freeze")
    snapshot.add_argument("intake", type=Path)
    snapshot.add_argument("output", type=Path)
    pack = commands.add_parser("prepare")
    for arg in ("study_path", "takes_path", "vault", "output"):
        pack.add_argument(arg, type=Path)
    unpack = commands.add_parser("collect")
    for arg in ("private", "returns", "output"):
        unpack.add_argument(arg, type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "schema":
        schemas = (Brief, Study, Comparisons, Form)
        print(_json({cls.__name__: cls.model_json_schema() for cls in schemas}))
    elif action == "freeze":
        print(freeze(**args))
    elif action == "prepare":
        prepare(**args)
    else:
        collect(**args)
