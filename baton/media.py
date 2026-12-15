import json
import re
import shutil
from fractions import Fraction

import cv2
import numpy as np
import rfc8785
from PIL import Image

from .clock import boundary, presentation
from .codec import BUILD, codec, encode, probe
from .domain import extent, record
from .interchange import wav
from .pixels import REC709, cube, grade, png, read_png
from .spike import chart
from .store import SCRATCH, digest, keep, put, require, uid, verified

MAX_PIXELS = 4096 * 2304


def space(size, count):
    require(
        size[0] * size[1] <= MAX_PIXELS and min(size) > 0, "Unsupported raster", "unsupported_media"
    )
    require(
        shutil.disk_usage(SCRATCH).free > size[0] * size[1] * count * 8 + 256 * 1024**2,
        "Insufficient working space",
        "output_invalid",
        413,
    )


def frame_keys(asset):
    return json.loads(verified(asset["canonical"]).read_bytes())["frames"]


def frames(keys):
    for key in keys:
        yield read_png(verified(key))


def picture(path, flatten, reference=False):
    with Image.open(path) as src:
        require(
            src.format in (("PNG", "JPEG") if reference else ("PNG",))
            and getattr(src, "n_frames", 1) == 1,
            "Expected a still PNG or reference JPEG",
            "unsupported_media",
        )
        space(src.size, 1)
        require(
            "icc_profile" not in src.info
            and ("gamma" not in src.info or abs(src.info["gamma"] - 0.45455) < 0.001),
            "Convert tagged images to standard sRGB first",
            "unknown_color",
        )
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    require(image is not None, "Cannot decode image", "unsupported_media")
    if image.dtype == np.uint8:
        image = image.astype(np.uint16) * 257
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        require(flatten, "Choose a black or white flatten background", "unknown_color")
        a = image[:, :, 3:].astype(np.uint32)
        image = (
            (image[:, :, :3] * a + (65535 - a) * (65535 if flatten == "white" else 0) + 32767)
            // 65535
        ).astype(np.uint16)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def fit(image, size, sar, rotation):
    h, w = image.shape[:2]
    aspect = Fraction(w, h) * sar
    if rotation:
        image = np.rot90(image, rotation // 90)
        if rotation % 180:
            aspect = 1 / aspect
    width, height = size
    tw = min(width, max(1, round(height * aspect)))
    th = min(height, max(1, round(width / aspect)))
    x, y = (width - tw) // 2, (height - th) // 2
    resized = cv2.resize(image, (tw, th), interpolation=cv2.INTER_LANCZOS4)
    return cv2.copyMakeBorder(
        resized, y, height - th - y, x, width - tw - x, cv2.BORDER_CONSTANT
    ), [x, y, tw, th]


def sequence(files, options):
    rate = options["png_rate"]
    require(
        rate and options["color"] == "srgb", "Assign sRGB and an exact PNG rate", "unknown_color"
    )
    indexes = []
    for part in files:
        match = re.search(r"(\d+)\.png$", part["name"], re.I)
        require(match, "Use numbered PNG filenames", "unsupported_media")
        indexes.append(int(match[1]))
    require(
        indexes == list(range(indexes[0], indexes[0] + len(files))),
        "Sequence numbers must be ordered with no duplicates or holes",
        "unsupported_media",
    )

    def images():
        shape = None
        for f in files:
            rgb = picture(verified(f["sha"]), options["flatten"])
            require(not shape or shape == rgb.shape, "PNG dimensions changed", "unsupported_media")
            shape = rgb.shape
            yield REC709[rgb]

    return (
        dict(codec="png", sar="1", rotation=0, audio=None, source_rate=rate),
        [Fraction(i) / Fraction(rate) for i in range(len(files))],
        Fraction(len(files)) / Fraction(rate),
        images(),
    )


def video(path, options):
    info = probe(path)
    videos = [s for s in info["streams"] if s["codec_type"] == "video"]
    require(
        len(videos) == 1 and videos[0]["codec_name"] in ("h264", "prores"),
        "Choose MP4/MOV with one H.264 or ProRes picture stream",
        "unsupported_media",
    )
    v = videos[0]
    w, h = v["width"], v["height"]
    space([w, h], 1)
    require(
        not v.get("pix_fmt", "").startswith(("yuva", "gbrap", "rgba", "bgra", "argb", "abgr")),
        "Flatten video alpha before import",
        "unsupported_media",
    )
    require(
        v.get("field_order", "progressive") == "progressive"
        and int(v.get("nb_frames", 0)) <= 21600,
        "Use progressive media up to 21600 input frames",
        "unsupported_media",
    )
    tags = [v.get(k, "unknown") for k in ("color_space", "color_transfer", "color_primaries")]
    require(
        all(t in ("unknown", "bt709") for t in tags),
        "Convert HDR, log or non-709 footage to Rec.709 SDR first",
        "unknown_color",
    )
    color = options["color"]
    cr = v.get("color_range")
    if color == "tags":
        require(
            "unknown" not in tags and cr in ("pc", "tv"),
            "Confirm Rec.709 and full or limited range",
            "unknown_color",
        )
    else:
        require(
            color in ("bt709-limited", "bt709-full"),
            "Choose a video interpretation",
            "unknown_color",
        )
        cr = "pc" if color == "bt709-full" else "tv"
    sar = Fraction(v.get("sample_aspect_ratio", "1:1").replace(":", "/"))
    rotation = next((x["rotation"] for x in v.get("side_data_list", []) if "rotation" in x), 0)
    require(
        rotation % 90 == 0 and 0 < sar <= 16,
        "Unsupported orientation or pixel aspect",
        "unsupported_media",
    )
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    index = options["audio_stream"]
    if index is not None:
        audio = [a for a in audio if a["index"] == index]
        require(audio, "Audio stream not found", "unsupported_media")
    require(
        len(audio) <= 1 and (not audio or audio[0].get("channels") in (1, 2)),
        "Select one mono or stereo stream by index",
        "unsupported_media",
    )
    a = audio[0] if audio else None
    timeline = probe(path, frames=True)["frames"]
    require(
        0 < len(timeline) <= 21600
        and all(
            "best_effort_timestamp" in f and (f["width"], f["height"]) == (w, h) for f in timeline
        ),
        "Invalid presentation times or changing dimensions",
        "unsupported_media",
    )
    tb = Fraction(v["time_base"])
    pts = [f["best_effort_timestamp"] * tb for f in timeline]
    last = timeline[-1].get("duration", 0)
    require(last > 0, "Missing final presentation duration", "unsupported_media")
    end = pts[-1] + last * tb

    def images():
        args = [
            "-noautorotate",
            "-f",
            "mov",
            "-enable_drefs",
            "0",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-vf",
            f"scale=in_range={cr}:out_range=full:in_color_matrix=bt709:flags=accurate_rnd+bitexact",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb48le",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        with codec(args) as stream:
            for _ in timeline:
                data = stream.read(w * h * 6)
                require(len(data) == w * h * 6, "Truncated video", "unsupported_media")
                yield np.frombuffer(data, "<u2").reshape((h, w, 3))
            require(not stream.read(1), "Extra picture frames", "unsupported_media")

    selected = None
    if a:
        require("start_pts" in a, "Unknown audio offset", "unsupported_media")
        selected = {
            k: a[k]
            for k in ("index", "codec_name", "channels", "sample_rate", "start_pts", "time_base")
        }
    meta = dict(
        codec=v["codec_name"],
        container=info["format"]["format_name"],
        source_size=[w, h],
        sar=str(sar),
        rotation=rotation,
        audio=selected,
        time_base=str(tb),
        tags=tags,
        color_range=cr,
        source_rate=v["avg_frame_rate"],
    )
    return meta, pts, end, images()


def sound(path, stream, origin, seconds, count):
    if not stream:
        return bytes(count * 4), 0
    offset = Fraction(stream["start_pts"]) * Fraction(stream["time_base"]) - origin
    shift = (offset * 48000 + Fraction(1, 2)) // 1
    stop = min(count, int(seconds * 48000 + Fraction(1, 2)))
    require(abs(shift) <= 48000 * 180, "Audio offset exceeds input limit", "unsupported_media")
    args = [
        "-f",
        "mov",
        "-enable_drefs",
        "0",
        "-i",
        path,
        "-map",
        f"0:{stream['index']}",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    with codec(args) as audio:
        pcm = audio.read(4 * 48000 * 361)
        require(
            len(pcm) < 4 * 48000 * 361 and len(pcm) % 4 == 0,
            "Audio exceeds input limit",
            "unsupported_media",
        )
    first = max(0, -shift) * 4
    payload = (
        bytes(min(stop, max(0, shift)) * 4) + pcm[first : first + max(0, stop - max(0, shift)) * 4]
    )
    return payload.ljust(count * 4, b"\0"), shift


def detect(keys):
    cuts = []
    prev = None
    for i, frame in enumerate(frames(keys)):
        sample = (
            cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535
        )
        if prev is not None and np.mean(np.abs(sample - prev)) > 0.23:
            cuts.append(i)
        prev = sample
    return cuts


def proxy(tmp, keys, pcm, size, rate, final=False):
    audio = tmp / "audio.wav"
    wav(audio, pcm)
    path = tmp / "view.webm"
    encode(path, frames(keys), size, rate, len(keys), audio, preview=not final)
    return keep(path)


def ingest(request, s, tmp, progress):
    files = request["files"]
    kind = request["kind"]
    options = request["options"]
    size, rate = s["size"], s["rate"]
    if kind == "demo":
        demo = tmp / "demo.mp4"
        encode(demo, (chart(i, [640, 360]) for i in range(48)), [640, 360], "24", 48)
        files = [dict(name="Synthetic · motion chart", sha=keep(demo))]
    path = verified(files[0]["sha"])
    progress("probe")
    if kind == "reference":
        require(options["color"] == "srgb", "Assign reference sRGB", "unknown_color")
        rgb = picture(path, options["flatten"], True)
        return dict(
            id=uid(),
            kind=kind,
            sha=files[0]["sha"],
            image=put(png(rgb)),
            color="sRGB",
            name=files[0]["name"],
        )
    if kind == "lut":
        cube(path)
        return dict(id=uid(), kind=kind, sha=files[0]["sha"], name=files[0]["name"])
    meta, pts, end, images = (
        sequence(files, options) if kind == "sequence" else video(path, options)
    )
    mapping, hold = presentation(pts, end, rate)
    count = len(mapping)
    space(size, count)
    progress("conform")
    pcm, shift = sound(path, meta["audio"], pts[0], end - pts[0], boundary(count, rate))
    keys = []
    for i, image in enumerate(images):
        if len(keys) < count and i == mapping[len(keys)]:
            fitted, rect = fit(image, size, Fraction(meta["sar"]), meta["rotation"])
            key = put(png(fitted))
            while len(keys) < count and mapping[len(keys)] == i:
                keys.append(key)
    require(len(keys) == count, "Incomplete conform", "output_invalid")
    recipe = dict(
        ffmpeg=BUILD,
        opencv=cv2.__version__,
        fit="contain-lanczos4-black",
        options=options,
        color="rec709_sdr_rgb16",
        cadence="hold-presented",
        rate=rate,
        size=size,
        **meta,
    )
    canonical = put(rfc8785.dumps(dict(frames=keys, recipe=digest(recipe))))
    timestamps = put(
        rfc8785.dumps(dict(pts=list(map(str, pts)), end=str(end), map=mapping, hold=hold))
    )
    progress("detect cuts")
    cuts = detect(keys)
    progress("encode proxy")
    artifact = proxy(tmp, keys, pcm, size, rate)
    return record(
        kind=kind,
        files=files,
        name=files[0]["name"],
        canonical=canonical,
        pcm=put(pcm),
        audio_shift=shift,
        recipe=recipe,
        timestamps=timestamps,
        cuts=cuts,
        rect=rect,
        count=count,
        artifact=artifact,
    )


def render(s, stage, request, tmp, progress):
    plan = s["plans"][request["plan"]]["plan"]
    require(plan["sha"] == request["sha"] and stage == plan["stage"], "Plan identity mismatch")
    op = next(o for o in plan["operations"] if o["id"] == request["operation"])
    require(op["primitive"] == "deterministic", "Unqualified profile", "adapter_unqualified")
    src = s["sources"][op["source"]]
    a, b = op["range"]
    rate, size = s["rate"], s["size"]
    space(size, b - a)
    progress("validate parent")
    parent = s["versions"][op["parent"]] if op["parent"] else src
    require(parent["canonical"] == op["note"]["parent_sha"], "Wrong parent", "approval_stale")
    if stage == "final":
        accepted = s["versions"][op["preview"]]
        require(
            accepted["canonical"] == op["canonical"]
            and accepted["artifact"] == op["preview_artifact"],
            "Preview changed",
            "approval_stale",
        )
        verified(accepted["artifact"])
        canonical = accepted["canonical"]
        keys = frame_keys(accepted)
    else:
        keys = frame_keys(parent)
        if parent is src:
            keys = keys[a:b]
        n = op["note"]
        params = n["grade"]
        lut = cube(verified(s["assets"][params["lut"]]["sha"])) if params["lut"] else None
        progress("grade")
        if (
            params["exposure"]
            or params["contrast"] != 1
            or params["warmth"]
            or (lut is not None and params["strength"])
        ):
            for i in range(n["start"], n["end"]):
                keys[i] = put(png(grade(read_png(verified(keys[i])), params, lut)))
        canonical = put(rfc8785.dumps(dict(frames=keys, recipe=digest(op))))
    require(len(keys) == b - a, "Wrong canonical duration", "output_invalid")
    pcm = verified(src["pcm"]).read_bytes()[4 * boundary(a, rate) : 4 * boundary(b, rate)]
    progress("encode and verify")
    artifact = proxy(tmp, keys, pcm, size, rate, stage == "final")
    return record(
        shot=op["shot"],
        source=op["source"],
        revision=op["revision"],
        binding=op["binding"],
        stage=stage,
        plan_sha=plan["sha"],
        plan=plan["id"],
        operation=op["id"],
        canonical=canonical,
        artifact=artifact,
        parent=op["parent"],
        preview=op.get("preview"),
        acceptance=op.get("acceptance"),
        policy=digest([plan["view"], plan["profile"]]),
        range=[a, b],
        view=plan["view"],
        count=b - a,
        validated=True,
    )


def audio_cuts(s):
    rate = s["rate"]
    cursor = 0
    for sh in s["shots"]:
        src = s["sources"][sh["source"]]
        first, last = boundary(sh["start"], rate), boundary(sh["end"], rate)
        stop = cursor + extent(sh)
        required = boundary(stop, rate) - boundary(cursor, rate)
        adjust = required - (last - first)
        require(abs(adjust) <= 1, "Audio allocation error", "output_invalid")
        with verified(src["pcm"]).open("rb") as f:
            f.seek(first * 4)
            pcm = f.read(min(last - first, required) * 4)
        yield (
            pcm.ljust(required * 4, b"\0"),
            dict(
                source_start=first,
                timeline=[boundary(cursor, rate), boundary(stop, rate)],
                adjust=adjust,
            ),
        )
        cursor = stop
