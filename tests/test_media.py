import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from baton.clock import RATES, boundary, presentation
from baton.codec import codec, encode, probe
from baton.contracts import Grade, Interpretation
from baton.domain import edit, new_shot
from baton.interchange import wav
from baton.media import detect, frame_keys, ingest, picture, sequence, sound, space, video
from baton.panel import collect, freeze, prepare
from baton.pixels import REC709, composite, cube, effective, grade, png, polygon, read_png
from baton.store import SCRATCH, Problem, keep, put, sha, verified


def clip(tmp, tags=True, extra=(), audio=(), filters=""):
    path = tmp / "source.mp4"
    args = [
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=128x72:duration=1:rate=24",
        *audio,
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-bf",
        "2",
    ]
    if tags:
        filters += (
            "," if filters else ""
        ) + "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=limited"
    if filters:
        args += ["-vf", filters]
    with codec([*args, *extra, path]):
        pass
    return path


@pytest.fixture
def worker_dir():
    with TemporaryDirectory(dir=SCRATCH) as tmp:
        yield Path(tmp)


def test_G02_G03(worker_dir):
    tmp_path = worker_dir
    path = clip(
        tmp_path, filters="select='not(eq(mod(n,5),2))',setsar=2", extra=["-fps_mode", "vfr"]
    )
    target = tmp_path / "portrait.mov"
    with codec(["-display_rotation", "90", "-i", path, "-c", "copy", target]):
        pass
    opts = Interpretation().model_dump()
    meta, pts, end, _ = video(target, opts)
    assert meta["rotation"] == 90 and meta["sar"] == "2"
    assert len(set(b - a for a, b in zip(pts, pts[1:]))) > 1
    for rate in RATES:
        mapping, pad = presentation(pts, end, rate)
        for i, k in enumerate(mapping):
            t = pts[0] + i / Fraction(rate)
            assert pts[k] <= t < (pts[k + 1] if k + 1 < len(pts) else end)
        assert 0 <= Fraction(pad) < 1 / Fraction(rate)
    out = ingest(
        dict(files=[dict(name="not-the-format.png", sha=keep(target))], kind="video", options=opts),
        dict(size=[160, 90], rate="30000/1001"),
        tmp_path,
        lambda _: None,
    )
    assert out["rect"] == [67, 0, 25, 90]
    assert out["count"] == 30 and len(frame_keys(out)) == 30
    assert not any(verified(out["pcm"]).read_bytes())
    times = json.loads(verified(out["timestamps"]).read_bytes())
    assert Fraction(times["hold"]) == Fraction(1, 1000)
    print("G02/G03", out["files"], out["recipe"], out["timestamps"], out["canonical"])


@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67", "log100", None])
def test_G02_unknown_or_hdr(tmp_path, transfer):
    path = clip(tmp_path, False, filters="setparams=color_trc=" + transfer if transfer else "")
    with pytest.raises(Problem) as e:
        video(path, Interpretation().model_dump())
    assert e.value.code == "unknown_color"
    if transfer:
        with pytest.raises(Problem):
            video(path, Interpretation(color="bt709-limited").model_dump())
    else:
        assert (
            video(path, Interpretation(color="bt709-limited").model_dump())[0]["color_range"]
            == "tv"
        )


def test_G02_video_alpha(tmp_path):
    path = tmp_path / "rgba.mov"
    with codec(
        [
            "-f",
            "lavfi",
            "-i",
            "color=blue@0.5:s=160x90:r=24,format=yuva444p10le",
            "-frames:v",
            "2",
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4",
            path,
        ]
    ):
        pass
    with pytest.raises(Problem, match="Flatten video alpha"):
        video(path, Interpretation(color="bt709-limited").model_dump())


def test_G04(tmp_path):
    path = clip(
        tmp_path,
        audio=[
            "-itsoffset",
            "0.25",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc='if(eq(n,0),0.9,0)':sample_rate=44100:duration=0.4",
            "-c:a",
            "aac",
            "-movie_timescale",
            "48000",
        ],
    )
    meta, pts, end, _ = video(path, Interpretation(audio_stream=1).model_dump())
    pcm, offset = sound(path, meta["audio"], pts[0], end - pts[0], 48000)
    samples = np.frombuffer(pcm, "<i2").reshape(-1, 2)
    start = int(samples[:, 0].argmax())
    assert abs(start - 12000) <= 1 and samples.shape == (48000, 2)
    assert not samples[34000:].any()
    wav(tmp_path / "audio.wav", pcm)
    for name in ("delivery.mp4", "delivery.mov"):
        target = tmp_path / name
        encode(
            target,
            (np.zeros((90, 160, 3), np.uint16) for _ in range(24)),
            [160, 90],
            "24",
            24,
            tmp_path / "audio.wav",
        )
        info, clock, stop, _ = video(target, Interpretation(color="bt709-limited").model_dump())
        assert info["audio"]["channels"] == 2 and info["audio"]["sample_rate"] == "48000"
        decoded, _ = sound(target, info["audio"], clock[0], stop - clock[0], 48000)
        observed = int(np.frombuffer(decoded, "<i2").reshape(-1, 2)[:, 0].argmax())
        assert abs(observed - start) <= 1
        print(
            "G04 mono AAC at 44100 → stereo PCM at 48000, offset",
            offset,
            "canonical peak",
            start,
            name,
            observed,
        )


def test_G06(tmp_path):
    data = np.full((17, 31, 3), 12345, np.uint16)
    files = [{"name": f"take_{i:03}.png", "sha": put(png(data + i))} for i in range(3)]
    opts = Interpretation(color="srgb", png_rate="24").model_dump()
    for wrong in ([files[0], files[2]], [files[1], files[1]], files[::-1]):
        with pytest.raises(Problem):
            sequence(wrong, opts)
    with pytest.raises(Problem):
        sequence(files, {**opts, "png_rate": None})
    assert [int(x[0, 0, 0]) for x in sequence(files, opts)[3]] == [
        int(REC709[12345 + i]) for i in range(3)
    ]
    rgba = np.zeros((17, 31, 4), np.uint16)
    rgba[5:, :, 3] = 65535
    path = tmp_path / "alpha.png"
    cv2.imwrite(str(path), rgba)
    with pytest.raises(Problem):
        picture(path, None)
    rgb = picture(path, "white")
    assert (rgb[:5] == 65535).all() and not rgb[5:].any()
    assert not picture(path, "black").any()


def test_G09_G12_G13_G14(tmp_path):
    parent = np.arange(31 * 17 * 3, dtype=np.uint16).reshape(17, 31, 3) * 31
    original = put(png(parent))
    assert np.array_equal(parent, read_png(verified(original)))
    assert np.array_equal(grade(parent, Grade().model_dump()), parent)
    lut = tmp_path / "inverse.cube"
    lut.write_text(
        "LUT_3D_SIZE 2\n"
        + "\n".join(f"{r} {g} {b}" for b in (1, 0) for g in (1, 0) for r in (1, 0))
    )
    graded = grade(parent, Grade().model_dump(), cube(lut))
    assert np.array_equal(graded, 65535 - parent)
    points = [dict(x=x, y=y) for x, y in [(0, 0), (0.5, 0), (0.5, 0.8), (0, 0.8)]]
    mask = polygon(points, [31, 17])
    assert mask[0, 0] and not mask[15, 20]
    with pytest.raises(Problem):
        polygon([points[i] for i in (0, 2, 1, 3)], [31, 17])
    reports = []
    for alpha in (mask, effective(mask, 1, 3), np.zeros_like(mask), np.full_like(mask, 65535)):
        before = graded
        out, report = composite(before, np.full_like(before, 17), alpha)
        reports.append(report)
        assert np.array_equal(out[alpha == 0], before[alpha == 0])
        assert (out[alpha == 65535] == 17).all()
        assert np.array_equal(out, read_png(verified(put(png(out)))))
        graded = out
    assert sum(x["mismatches"] for x in reports) == 0
    print("G12/G13 synthetic only", original, reports)
    with pytest.raises(Problem):
        composite(parent, parent, mask[:-1])


def test_G23_bad_output(tmp_path):
    path = tmp_path / "bad.mov"
    path.write_bytes(b"broken")
    with pytest.raises(Problem):
        probe(path)
    with pytest.raises(Problem):
        encode(tmp_path / "wrong.mov", [np.zeros((90, 160, 3), np.uint16)], [160, 90], "24", 2)
    assert boundary(5, "30000/1001") == 8008


def test_G07_suggest_then_correct():
    black = np.zeros((90, 160, 3), np.uint16)
    white = 65535 - black
    half = black.copy()
    half[:, 80:] = 65535
    # One-frame flash, hard cut, dissolve, then fast translation.
    images = [
        black,
        white,
        black,
        black,
        white,
        white,
        *[white - i * 10000 for i in range(1, 7)],
        half,
        np.roll(half, 80, axis=1),
    ]
    marks = detect([put(png(f)) for f in images])
    assert 4 in marks and 1 in marks and 2 in marks and 13 in marks
    sh = new_shot("fixture", 0, len(images))
    sh["note"] = "retired"
    s = dict(shots=[sh], rate="24")
    edit(s, dict(action="confirm", target=sh["id"], cuts=[4]))
    assert [(a["start"], a["end"], a["note"]) for a in s["shots"]] == [(0, 4, None), (4, 14, None)]
    print("G07 suggestions", marks, "confirmed only frame 4")


def test_G28_freeze_rejects_missing_clearance_and_incompatible_playback(tmp_path):
    intake, frozen = tmp_path / "intake", tmp_path / "frozen"
    brief = dict(palette="gold", texture="grain", lighting="warm", preserve="framing")
    for i in range(3):
        folder = intake / str(i)
        folder.mkdir(parents=True)
        (folder / "brief.json").write_text(json.dumps(brief))
        (folder / "look-1.png").write_bytes(png(np.zeros((72, 128, 3), np.uint16)))
        for source in ("unreal", "blender", "live"):
            (folder / f"{source}.mov").write_bytes(source.encode())
        if i:
            (folder / "rights.txt").write_bytes(b"synthetic test")
            clip(folder, filters=f"hue=h={i * 45}").rename(folder / "original.mp4")

    first = intake / "0"
    original = first / "original.mp4"
    clip(first, extra=["-pix_fmt", "yuv444p"]).rename(original)
    with pytest.raises(Problem, match="rights"):
        freeze(intake, frozen)
    rights = first / "rights.txt"
    rights.write_bytes(b"synthetic test")
    with pytest.raises(Problem, match="4:2:0"):
        freeze(intake, frozen)
    assert not frozen.exists()

    clip(first).replace(original)
    study_sha = freeze(intake, frozen)
    study = (frozen / "study.json").read_bytes()
    assert sha(study) == study_sha
    seq = json.loads(study)["sequences"][0]
    rights.write_bytes(b"revised")
    assert (frozen / "vault" / seq["rights"]).read_bytes() == b"synthetic test"
    assert (frozen / "vault" / seq["original"]).read_bytes() == original.read_bytes()
    with pytest.raises(Problem, match="new study directory"):
        freeze(intake, frozen)


def test_G28_blind_packets_bind_each_return_to_the_right_take(tmp_path):
    # Synthetic packet and scoring regression only. These are not panel results.
    def store(data):
        key = sha(data)
        (tmp_path / key).write_bytes(data)
        return key

    movies = []
    for i in range(3):
        path = clip(tmp_path, extra=["-metadata", "title=private-title"], filters=f"hue=h={i * 45}")
        movies.append(store(path.read_bytes()))
        path.unlink()
    ref = store(png(np.zeros((72, 128, 3), np.uint16)))
    sequences = [
        dict(
            original=m,
            unreal=movies[0],
            blender=movies[1],
            live=movies[2],
            rights=store(b"synthetic test"),
            references=[ref],
            palette="gold",
            texture="grain",
            lighting="warm",
            preserve="framing",
        )
        for m in movies
    ]
    study = tmp_path / "study.json"
    study.write_text(json.dumps(dict(sequences=sequences)))
    takes = tmp_path / "takes.json"
    variants = [
        dict(
            original=movies[i],
            kind=kind,
            movie=movies[(n + 1) % 3],
            receipt=store(str(n).encode()),
            charged_micros=0,
        )
        for n, (i, kind) in enumerate(
            [
                (0, "candidate"),
                (1, "candidate"),
                (2, "candidate"),
                (0, "candidate"),
                (0, "deterministic"),
            ]
        )
    ]
    takes.write_text(json.dumps(dict(study_sha=sha(study.read_bytes()), takes=variants)))
    root = tmp_path / "panel"
    prepare(study, takes, tmp_path, root)
    private = root / "private"
    key = json.loads((private / "key.json").read_bytes())
    returns = tmp_path / "returns"
    returns.mkdir()
    result = tmp_path / "result"
    flagged = "candidate:" + variants[3]["receipt"]
    for packet, labels in key.items():
        name = packet + ".json"
        with ZipFile(root / "packets" / (packet + ".zip")) as z:
            form = json.loads(z.read(name))
            order = [v for group in json.loads(z.read("playlist.json")) for v in group["movies"]]
            assert order == [a["label"] + ".mp4" for a in form["answers"]]
            for member in z.namelist():
                data = z.read(member)
                assert b"private-title" not in data and b"candidate:" not in data
                assert all(m.encode() not in data for m in movies)
                if member.endswith(".mp4"):
                    assert data.index(b"moov") < data.index(b"mdat")
        form["independent"] = True
        for answer in form["answers"]:
            assert answer["cohesion"] is None and answer["defects"] is None
            answer.update(cohesion=5, alignment=4, preservation=4, observations="test", defects=[])
            if labels[answer["label"]][1] == flagged:
                answer["defects"].append(
                    dict(frame=23, severity="severe", description="drift", disposition="open")
                )
        path = returns / name
        path.write_text(json.dumps(form))
    correct = path.read_bytes()
    form["independent"] = False
    path.write_text(json.dumps(form))
    with pytest.raises(Problem, match="non-independent"):
        collect(private, returns, result)
    form["independent"] = True
    form["answers"][0]["label"] = form["answers"][1]["label"]
    path.write_text(json.dumps(form))
    with pytest.raises(Problem, match="answers"):
        collect(private, returns, result)
    assert not result.exists()
    path.write_bytes(correct)
    (private / "takes.json").write_bytes(takes.read_bytes() + b" ")
    with pytest.raises(Problem, match="Changed"):
        collect(private, returns, result)
    (private / "takes.json").write_bytes(takes.read_bytes())
    collect(private, returns, result)
    scores = json.loads((result / "summary.json").read_bytes())
    assert not scores[movies[0]][flagged]["threshold_met"]
    assert scores[movies[0]]["candidate:" + variants[0]["receipt"]]["threshold_met"]
    assert scores[movies[0]]["deterministic"]["threshold_met"]
    assert "deterministic" not in scores[movies[1]]
    assert (result / "forms" / name).read_bytes() == correct


def test_G30_resource_rejection():
    with pytest.raises(Problem, match="raster"):
        space([8192, 8192], 1)
    with pytest.raises(Problem, match="working space"):
        space([3840, 2160], 10**12)


def test_G30_codec_deadline(tmp_path, monkeypatch):
    source = clip(tmp_path)
    monkeypatch.setattr("baton.codec.TIMEOUT", 1)
    with pytest.raises(Problem, match="exceeded its limits"):
        with codec(["-readrate", "0.1", "-i", source, "-f", "null", "-"]):
            pass
    print("G30 one-second decoder wall deadline stopped throttled input")
