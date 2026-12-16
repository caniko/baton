import json
import re
import shutil
import tempfile
import wave
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import rfc8785
from PIL import Image

from .clock import MAX_DURATION_SECONDS, boundary, presentation
from .codec import BUILD, codec, encode, input_demuxer_args, probe, probe_frame_pts, read_exr
from .color import (
    color_spec,
    convert_rgb16,
    detect_video_color_space,
    float32_to_rgb16_linear,
    normalize_color_space,
    ocio_profile,
)
from .domain import extent, record
from .interchange import wav
from .pixels import REC709, cube, grade, png, read_png
from .spike import chart
from .store import SCRATCH, digest, keep, publish, put, require, uid, verified

MAX_PIXELS = 4096 * 2304
MAX_INPUT_FRAMES = 60 * MAX_DURATION_SECONDS
PCM_CHUNK_BYTES = 1024 * 1024  # 1 MiB (~5.46s of 48 kHz stereo PCM16)
SUPPORTED_WAV_RATES = (24000, 48000)


def space(size, count):
    require(
        size[0] * size[1] <= MAX_PIXELS and min(size) > 0, "Unsupported raster", "unsupported_media"
    )
    # Streamed processing bounds simultaneous RAM while still guarding scratch disk capacity.
    require(
        shutil.disk_usage(SCRATCH).free > size[0] * size[1] * count * 2 + 256 * 1024**2,
        "Insufficient working space",
        "output_invalid",
        413,
    )


def frame_keys(asset):
    return json.loads(verified(asset["canonical"]).read_bytes())["frames"]


def frames(keys):
    for key in keys:
        yield read_png(verified(key))


def _is_exr(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) == b"\x76\x2f\x31\x01"
    except OSError:
        return False


def picture(path, flatten, reference=False, color_space="rec709"):
    path = Path(path)
    cs = normalize_color_space(color_space)
    if _is_exr(path):
        require(
            not reference and cs == "acescg",
            "OpenEXR stills require ACEScg linear interpretation",
            "unknown_color",
        )
        rgb_f32 = read_exr(path)
        h, w = rgb_f32.shape[:2]
        space([w, h], 1)
        return float32_to_rgb16_linear(rgb_f32)

    with Image.open(path) as src:
        require(
            src.format in (("PNG", "JPEG") if reference else ("PNG",))
            and getattr(src, "n_frames", 1) == 1,
            "Expected a still PNG or reference JPEG",
            "unsupported_media",
        )
        space(src.size, 1)
        if cs == "rec709":
            require(
                "icc_profile" not in src.info
                and ("gamma" not in src.info or abs(src.info["gamma"] - 0.45455) < 0.001),
                "Convert tagged images to standard sRGB first",
                "unknown_color",
            )
        else:
            require(
                "icc_profile" not in src.info,
                "Strip embedded ICC profiles for explicit color-managed PNG sequences",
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


def _probe_wav(path: Path) -> dict[str, object]:
    """Inspect a standalone PCM WAV file and enforce supported studio audio specs."""
    info = probe(path)
    streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    require(len(streams) == 1, "Standalone WAV must contain one audio stream", "unsupported_media")
    a = streams[0]
    codec_name = str(a.get("codec_name", ""))
    require(
        codec_name.startswith("pcm_"),
        "Standalone audio must be uncompressed PCM WAV",
        "unsupported_media",
    )
    sample_rate = int(a.get("sample_rate", 0))
    channels = int(a.get("channels", 0))
    require(
        sample_rate in SUPPORTED_WAV_RATES,
        "Standalone WAV sample rate must be 24000 or 48000 Hz",
        "unsupported_media",
    )
    require(
        channels in (1, 2),
        "Standalone WAV must be mono or stereo",
        "unsupported_media",
    )
    duration_samples = None
    if a.get("duration_ts") is not None:
        duration_samples = int(a["duration_ts"])
    else:
        try:
            with wave.open(str(path), "rb") as wf:
                duration_samples = wf.getnframes()
        except wave.Error:
            duration_samples = 0
    return {
        "kind": "external_wav",
        "codec_name": codec_name,
        "sample_rate": str(sample_rate),
        "channels": channels,
        "nframes": duration_samples,
    }


def sequence(files, options):
    rate = options["png_rate"]
    color = options.get("color", "srgb")
    allowed_colors = (
        "srgb",
        "bt709-limited",
        "bt709-full",
        "bt2020-sdr",
        "bt2020-pq",
        "bt2020-hlg",
        "acescg",
    )
    require(
        rate and color in allowed_colors,
        "Assign sRGB and an exact PNG rate",
        "unknown_color",
    )
    canonical_cs = normalize_color_space(color)

    image_files = []
    wav_files = []
    for part in files:
        if re.search(r"\.wav$", part["name"], re.IGNORECASE):
            wav_files.append(part)
        else:
            image_files.append(part)

    opt_audio = options.get("audio_file")
    if opt_audio:
        if isinstance(opt_audio, str):
            wav_files.append({"name": "audio.wav", "sha": opt_audio})
        else:
            wav_files.append(opt_audio)

    require(len(wav_files) <= 1, "Provide at most one standalone WAV file", "unsupported_media")
    require(len(image_files) > 0, "Use numbered PNG filenames", "unsupported_media")
    require(
        len(image_files) <= MAX_INPUT_FRAMES,
        f"Sequence exceeds {MAX_INPUT_FRAMES} frames",
        "unsupported_media",
    )

    indexes = []
    exts = set()
    for part in image_files:
        match = re.search(r"(\d+)\.(png|exr)$", part["name"], re.IGNORECASE)
        require(match, "Use numbered PNG filenames", "unsupported_media")
        indexes.append(int(match[1]))
        exts.add(match[2].lower())
    require(len(exts) == 1, "Do not mix PNG and EXR in one sequence", "unsupported_media")
    require(
        indexes == list(range(indexes[0], indexes[0] + len(image_files))),
        "Sequence numbers must be ordered with no duplicates or holes",
        "unsupported_media",
    )
    ext = next(iter(exts))
    if ext == "exr":
        require(
            canonical_cs == "acescg",
            "OpenEXR sequences require ACEScg linear interpretation",
            "unknown_color",
        )

    audio_meta = None
    if wav_files:
        wav_entry = wav_files[0]
        wav_path = verified(wav_entry["sha"])
        audio_meta = {
            **_probe_wav(wav_path),
            "sha": wav_entry["sha"],
            "name": wav_entry["name"],
            "offset_samples": int(options.get("audio_offset_samples") or 0),
        }

    origin_opt = options.get("frame_origin")
    source_frame_origin = int(origin_opt) if origin_opt is not None else indexes[0]

    def images():
        shape = None
        for f in image_files:
            rgb = picture(verified(f["sha"]), options["flatten"], color_space=canonical_cs)
            require(not shape or shape == rgb.shape, "PNG dimensions changed", "unsupported_media")
            shape = rgb.shape
            yield REC709[rgb] if color == "srgb" else rgb

    return (
        {
            "codec": ext,
            "sar": "1",
            "rotation": 0,
            "audio": audio_meta,
            "source_rate": rate,
            "color_space": canonical_cs,
            "source_frame_origin": source_frame_origin,
            "frame_numbers": [indexes[0], indexes[-1]],
            "bit_depth": 16,
        },
        [Fraction(i) / Fraction(rate) for i in range(len(image_files))],
        Fraction(len(image_files)) / Fraction(rate),
        images(),
    )


def video(path, options):
    info = probe(path)
    videos = [s for s in info["streams"] if s["codec_type"] == "video"]
    require(
        len(videos) == 1 and videos[0]["codec_name"] in ("h264", "hevc", "prores"),
        "Choose MP4/MOV/MKV with one H.264, HEVC or ProRes picture stream",
        "unsupported_media",
    )
    v = videos[0]
    w, h = v["width"], v["height"]
    space([w, h], 1)
    pix_fmt = v.get("pix_fmt", "")
    require(
        not pix_fmt.startswith(("yuva", "gbrap", "rgba", "bgra", "argb", "abgr")),
        "Flatten video alpha before import",
        "unsupported_media",
    )
    nb_frames_raw = v.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else 0
    require(
        v.get("field_order", "progressive") == "progressive" and nb_frames <= MAX_INPUT_FRAMES,
        f"Use progressive media up to {MAX_INPUT_FRAMES} input frames",
        "unsupported_media",
    )
    tags = [v.get(k, "unknown") for k in ("color_space", "color_transfer", "color_primaries")]
    detected = detect_video_color_space(tags[0], tags[1], tags[2])
    color = options["color"]
    cr = v.get("color_range")
    if color == "tags":
        require(
            detected is not None and cr in ("pc", "tv"),
            "Confirm Rec.709/BT.2020 color tags and full or limited range",
            "unknown_color",
        )
        canonical_cs = detected
    elif color in ("bt709-limited", "bt709-full"):
        require(
            all(t in ("unknown", "bt709") for t in tags),
            "Convert HDR, log or non-709 footage to Rec.709 SDR first",
            "unknown_color",
        )
        canonical_cs = "rec709"
        cr = "pc" if color == "bt709-full" else "tv"
    elif color in ("bt2020-sdr", "bt2020-pq", "bt2020-hlg"):
        allowed_bt2020_tags = (
            "unknown",
            "bt2020",
            "bt2020nc",
            "bt2020c",
            "bt2020-10",
            "bt2020-12",
            "smpte2084",
            "arib-std-b67",
        )
        require(
            all(t in allowed_bt2020_tags for t in tags),
            "Conflicting non-BT.2020 color tags",
            "unknown_color",
        )
        canonical_cs = normalize_color_space(color)
        cr = cr if cr in ("pc", "tv") else "tv"
    else:
        require(False, "Choose a video interpretation", "unknown_color")
        canonical_cs = "rec709"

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
    raw_pts, last = probe_frame_pts(path, w, h, MAX_INPUT_FRAMES)
    tb = Fraction(v["time_base"])
    pts = [ts * tb for ts in raw_pts]
    if last <= 0 and len(pts) >= 2:
        # Matroska/MKV packets occasionally omit final frame duration; infer from nominal frame rate.
        fps_avg = Fraction(v.get("avg_frame_rate", "0/1"))
        if fps_avg > 0:
            end = pts[-1] + Fraction(1, fps_avg)
        else:
            require(False, "Missing final presentation duration", "unsupported_media")
            end = pts[-1]
    else:
        require(last > 0, "Missing final presentation duration", "unsupported_media")
        end = pts[-1] + last * tb

    in_matrix = str(color_spec(canonical_cs)["scale_matrix"])
    demuxer = input_demuxer_args(path)

    def images():
        args = [
            "-noautorotate",
            *demuxer,
            "-i",
            path,
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-vf",
            f"scale=in_range={cr}:out_range=full:in_color_matrix={in_matrix}:flags=accurate_rnd+bitexact",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb48le",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        with codec(args) as stream:
            for _ in raw_pts:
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
    bit_depth = 10 if ("10" in pix_fmt or v["codec_name"] == "prores") else 8
    meta = {
        "codec": v["codec_name"],
        "profile": v.get("profile"),
        "pix_fmt": pix_fmt,
        "bit_depth": bit_depth,
        "container": info["format"]["format_name"],
        "source_size": [w, h],
        "sar": str(sar),
        "rotation": rotation,
        "audio": selected,
        "time_base": str(tb),
        "tags": tags,
        "color_range": cr,
        "color_space": canonical_cs,
        "source_rate": v["avg_frame_rate"],
        "source_frame_origin": 0,
    }
    return meta, pts, end, images()


def _write_zeros(out, nbytes: int) -> None:
    zero_block = bytes(min(nbytes, PCM_CHUNK_BYTES))
    remaining = nbytes
    while remaining > 0:
        chunk = min(remaining, len(zero_block))
        out.write(zero_block[:chunk])
        remaining -= chunk


def _stream_audio_pcm(path, stream, origin, seconds, count, out_file) -> int:
    """Decode embedded video audio or standalone WAV into 48 kHz stereo PCM16 in bounded RAM."""
    if not stream:
        _write_zeros(out_file, count * 4)
        return 0

    max_shift = 48000 * MAX_DURATION_SECONDS
    if stream.get("kind") == "external_wav":
        src_path = verified(stream["sha"])
        shift = int(stream.get("offset_samples", 0))
        require(abs(shift) <= max_shift, "Audio offset exceeds input limit", "unsupported_media")
        args = [
            "-f",
            "wav",
            "-i",
            src_path,
            "-ac",
            "2",
            "-ar",
            "48000",
            "-af",
            "aresample=48000:async=0",
            "-f",
            "s16le",
            "pipe:1",
        ]
    else:
        offset = Fraction(stream["start_pts"]) * Fraction(stream["time_base"]) - origin
        shift = int((offset * 48000 + Fraction(1, 2)) // 1)
        require(abs(shift) <= max_shift, "Audio offset exceeds input limit", "unsupported_media")
        args = [
            *input_demuxer_args(path),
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

    stop = min(count, int(seconds * 48000 + Fraction(1, 2)))
    max_source_bytes = 4 * 48000 * (MAX_DURATION_SECONDS + 1)

    lead_pad_samples = min(stop, max(0, shift))
    _write_zeros(out_file, lead_pad_samples * 4)
    written_samples = lead_pad_samples
    to_skip_bytes = max(0, -shift) * 4
    to_copy_bytes = max(0, stop - lead_pad_samples) * 4
    total_read = 0

    with codec(args) as audio:
        while True:
            chunk = audio.read(PCM_CHUNK_BYTES)
            if not chunk:
                break
            total_read += len(chunk)
            require(
                total_read < max_source_bytes and len(chunk) % 4 == 0,
                "Audio exceeds input limit",
                "unsupported_media",
            )
            if to_skip_bytes > 0:
                if len(chunk) <= to_skip_bytes:
                    to_skip_bytes -= len(chunk)
                    continue
                chunk = chunk[to_skip_bytes:]
                to_skip_bytes = 0
            if to_copy_bytes > 0:
                take = chunk[:to_copy_bytes]
                out_file.write(take)
                written_samples += len(take) // 4
                to_copy_bytes -= len(take)

    if written_samples < count:
        _write_zeros(out_file, (count - written_samples) * 4)
    return shift


def sound_to_blob(path, stream, origin, seconds, count) -> tuple[str, int]:
    """Stream conformed 48 kHz stereo PCM16 directly to content-addressed storage."""
    with tempfile.NamedTemporaryFile(dir=SCRATCH) as tmp_pcm:
        shift = _stream_audio_pcm(path, stream, origin, seconds, count, tmp_pcm)
        return publish(tmp_pcm), shift


def sound(path, stream, origin, seconds, count):
    """Backward-compatible helper returning in-memory PCM bytes and sample shift."""
    with tempfile.NamedTemporaryFile(dir=SCRATCH) as tmp_pcm:
        shift = _stream_audio_pcm(path, stream, origin, seconds, count, tmp_pcm)
        tmp_pcm.seek(0)
        return tmp_pcm.read(), shift


def waveform_peaks(pcm_path: Path, buckets: int = 256) -> list[dict[str, float]]:
    """Compute min/max stereo waveform peaks in fixed-size chunks without loading full PCM."""
    require(buckets > 0, "Invalid waveform bucket count")
    total_bytes = pcm_path.stat().st_size
    total_samples = total_bytes // 4
    if total_samples == 0:
        return [{"min": 0.0, "max": 0.0, "rms": 0.0} for _ in range(buckets)]
    peaks: list[dict[str, float]] = []
    with pcm_path.open("rb") as f:
        for b in range(buckets):
            start_s = (b * total_samples) // buckets
            end_s = max(start_s + 1, ((b + 1) * total_samples) // buckets)
            end_s = min(end_s, total_samples)
            remaining = (end_s - start_s) * 4
            f.seek(start_s * 4)
            lo = 0.0
            hi = 0.0
            sq_sum = 0.0
            n_vals = 0
            while remaining > 0:
                raw = f.read(min(remaining, PCM_CHUNK_BYTES))
                if not raw:
                    break
                remaining -= len(raw)
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
                if arr.size:
                    lo = min(lo, float(arr.min()))
                    hi = max(hi, float(arr.max()))
                    sq_sum += float(np.dot(arr, arr))
                    n_vals += arr.size
            rms = float(np.sqrt(sq_sum / n_vals)) if n_vals else 0.0
            peaks.append({"min": round(lo, 6), "max": round(hi, 6), "rms": round(rms, 6)})
    return peaks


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


def write_wav_from_pcm_path(wav_path: Path, pcm_path: Path, offset_bytes: int = 0, length_bytes: int | None = None) -> None:
    """Stream PCM16 stereo samples from disk into a WAV file in bounded RAM."""
    total_size = pcm_path.stat().st_size
    remaining = (total_size - offset_bytes) if length_bytes is None else length_bytes
    with pcm_path.open("rb") as src, wave.open(str(wav_path), "wb") as wf:
        wf.setparams((2, 2, 48000, 0, "NONE", "uncompressed"))
        src.seek(offset_bytes)
        while remaining > 0:
            chunk = src.read(min(remaining, PCM_CHUNK_BYTES))
            if not chunk:
                break
            wf.writeframes(chunk)
            remaining -= len(chunk)
        if remaining > 0:
            zero_block = bytes(min(remaining, PCM_CHUNK_BYTES))
            while remaining > 0:
                n = min(remaining, len(zero_block))
                wf.writeframes(zero_block[:n])
                remaining -= n


def proxy(tmp, keys, pcm, size, rate, final=False, color_space="rec709"):
    tag = uid()
    audio = tmp / f"audio-{tag}.wav"
    if isinstance(pcm, Path):
        write_wav_from_pcm_path(audio, pcm)
    else:
        wav(audio, pcm)
    path = tmp / f"view-{tag}.webm"
    encode(
        path,
        frames(keys),
        size,
        rate,
        len(keys),
        audio,
        preview=not final,
        color_space=color_space,
    )
    return keep(path)


def ingest(request, s, tmp, progress):
    files = request["files"]
    kind = request["kind"]
    options = request["options"]
    size, rate = s["size"], s["rate"]
    project_cs = normalize_color_space(s.get("color_space", "rec709"))
    if kind == "demo":
        demo = tmp / "demo.mp4"
        encode(demo, (chart(i, [640, 360]) for i in range(48)), [640, 360], "24", 48)
        files = [{"name": "Synthetic · motion chart", "sha": keep(demo)}]
    path = verified(files[0]["sha"])
    progress("probe")
    if kind == "reference":
        require(options["color"] == "srgb", "Assign reference sRGB", "unknown_color")
        rgb = picture(path, options["flatten"], True)
        return {
            "id": uid(),
            "kind": kind,
            "sha": files[0]["sha"],
            "image": put(png(rgb)),
            "color": "sRGB",
            "name": files[0]["name"],
        }
    if kind == "lut":
        cube(path)
        return {"id": uid(), "kind": kind, "sha": files[0]["sha"], "name": files[0]["name"]}
    meta, pts, end, images = (
        sequence(files, options) if kind == "sequence" else video(path, options)
    )
    source_cs = normalize_color_space(meta.get("color_space", "rec709"))
    # Preserve native color space if project wasn't explicitly set differently or matches source;
    # convert into project's color space when explicitly configured.
    target_cs = project_cs if s.get("color_space") else source_cs
    mapping, hold = presentation(pts, end, rate)
    count = len(mapping)
    space(size, count)
    progress("conform")
    pcm_blob, shift = sound_to_blob(path, meta["audio"], pts[0], end - pts[0], boundary(count, rate))
    keys = []
    rect = [0, 0, size[0], size[1]]
    for i, image in enumerate(images):
        if len(keys) < count and i == mapping[len(keys)]:
            fitted, rect = fit(image, size, Fraction(meta["sar"]), meta["rotation"])
            if source_cs != target_cs:
                fitted = convert_rgb16(fitted, source_cs, target_cs)
            key = put(png(fitted))
            while len(keys) < count and mapping[len(keys)] == i:
                keys.append(key)
    require(len(keys) == count, "Incomplete conform", "output_invalid")
    spec = color_spec(target_cs)
    recipe = {
        "ffmpeg": BUILD,
        "opencv": cv2.__version__,
        "fit": "contain-lanczos4-black",
        "options": options,
        "color": spec["canonical_format"],
        "color_space": target_cs,
        "source_color_space": source_cs,
        "ocio_profile": ocio_profile(target_cs),
        "cadence": "hold-presented",
        "rate": rate,
        "size": size,
        **meta,
    }
    canonical = put(rfc8785.dumps({"frames": keys, "recipe": digest(recipe)}))
    timestamps = put(
        rfc8785.dumps({"pts": list(map(str, pts)), "end": str(end), "map": mapping, "hold": hold})
    )
    progress("detect cuts")
    cuts = detect(keys)
    progress("encode proxy")
    artifact = proxy(tmp, keys, verified(pcm_blob), size, rate, color_space=target_cs)
    return record(
        kind=kind,
        files=files,
        name=files[0]["name"],
        canonical=canonical,
        pcm=pcm_blob,
        audio_shift=shift,
        color_space=target_cs,
        source_frame_origin=meta.get("source_frame_origin", 0),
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
    target_cs = normalize_color_space(s.get("color_space", src.get("color_space", "rec709")))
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
        canonical = put(rfc8785.dumps({"frames": keys, "recipe": digest(op)}))
    require(len(keys) == b - a, "Wrong canonical duration", "output_invalid")
    # Slice only this shot's PCM bytes instead of reading full-episode PCM into RAM.
    start_byte = 4 * boundary(a, rate)
    length_bytes = 4 * (boundary(b, rate) - boundary(a, rate))
    tag = uid()
    audio_path = tmp / f"audio-{tag}.wav"
    write_wav_from_pcm_path(audio_path, verified(src["pcm"]), start_byte, length_bytes)
    progress("encode and verify")
    view_path = tmp / f"view-{tag}.webm"
    encode(
        view_path,
        frames(keys),
        size,
        rate,
        len(keys),
        audio_path,
        preview=(stage != "final"),
        color_space=target_cs,
    )
    artifact = keep(view_path)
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
        color_space=target_cs,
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
            {
                "source_start": first,
                "timeline": [boundary(cursor, rate), boundary(stop, rate)],
                "adjust": adjust,
            },
        )
        cursor = stop


def stream_audio_cuts_to_wav(s, wav_path: Path) -> list[dict[str, object]]:
    """Stream all timeline audio cuts directly into a 48 kHz stereo WAV in bounded RAM."""
    rate = s["rate"]
    cursor = 0
    mappings: list[dict[str, object]] = []
    with wave.open(str(wav_path), "wb") as wf:
        wf.setparams((2, 2, 48000, 0, "NONE", "uncompressed"))
        for sh in s["shots"]:
            src = s["sources"][sh["source"]]
            first, last = boundary(sh["start"], rate), boundary(sh["end"], rate)
            stop = cursor + extent(sh)
            required = boundary(stop, rate) - boundary(cursor, rate)
            adjust = required - (last - first)
            require(abs(adjust) <= 1, "Audio allocation error", "output_invalid")
            to_copy_bytes = min(last - first, required) * 4
            pad_bytes = required * 4 - to_copy_bytes
            with verified(src["pcm"]).open("rb") as f:
                f.seek(first * 4)
                rem = to_copy_bytes
                while rem > 0:
                    chunk = f.read(min(rem, PCM_CHUNK_BYTES))
                    if not chunk:
                        pad_bytes += rem
                        break
                    wf.writeframes(chunk)
                    rem -= len(chunk)
            if pad_bytes > 0:
                zeros = bytes(min(pad_bytes, PCM_CHUNK_BYTES))
                while pad_bytes > 0:
                    n = min(pad_bytes, len(zeros))
                    wf.writeframes(zeros[:n])
                    pad_bytes -= n
            mappings.append(
                {
                    "shot": sh["id"],
                    "source_start": first,
                    "timeline": [boundary(cursor, rate), boundary(stop, rate)],
                    "adjust": adjust,
                }
            )
            cursor = stop
    return mappings
