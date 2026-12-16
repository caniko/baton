import json
import os
import shutil
import subprocess as sp
import tempfile
import threading
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .color import color_spec, convert_rgb16, normalize_color_space
from .store import HOME, SCRATCH, Problem, checksum, prepare, require

BUILD = "n8.0.1-48-g0592be14ff-20260116"
HASHES = {
    "ffmpeg": "ff45e18f5823f3036e419b22de5582ee5c956907910465e94e6d56df0aebb470",
    "ffprobe": "9960ffd53be2a73bf2d33849ab792ba405e3701a996917c6f6b5d28bc9354296",
}
TOOLS = HOME / "tools"
TIMEOUT = int(os.getenv("BATON_CODEC_TIMEOUT", "600"))
AS_LIMIT = int(os.getenv("BATON_CODEC_AS_BYTES", str(4 * 1024**3)))


def install():
    prepare()
    TOOLS.mkdir(exist_ok=True)
    if not all((TOOLS / name).is_file() for name in HASHES):
        url = "https://github.com/zackees/ffmpeg_bins/raw/df95abcb0ce6efff710dda5ef28a2f6f1dc21493/v8.0/linux.zip"
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            archive = Path(tmp) / "tools.zip"
            sp.run(
                ["curl", "--proto", "=https", "--max-time", "120", "-fsSL", "-o", archive, url],
                check=True,
            )
            require(
                checksum(archive)
                == "ca75b05e887c7a97676632f673031875847be83daa9794298fed9cef8cac14ad",
                "Unexpected FFmpeg archive",
            )
            with ZipFile(archive) as z:
                for name, key in HASHES.items():
                    path = Path(tmp) / name
                    entry = next(i for i in z.namelist() if Path(i).name == name)
                    with z.open(entry) as source, path.open("wb") as out:
                        shutil.copyfileobj(source, out)
                    require(
                        checksum(path) == key,
                        "FFmpeg build changed. Install the pinned binaries manually.",
                    )
                    path.chmod(0o500)
                    path.replace(TOOLS / name)
    for name, key in HASHES.items():
        require(checksum(TOOLS / name) == key, f"{name} does not match the pinned build")


def command(tool, args):
    return [
        "prlimit",
        f"--as={AS_LIMIT}",
        f"--cpu={TIMEOUT}",
        "--nofile=128",
        "--",
        TOOLS / tool,
        "-v",
        "error",
        "-threads",
        "2",
        "-protocol_whitelist",
        "file,pipe",
        *args,
    ]


def input_demuxer_args(path) -> list[str]:
    """Select an explicit, safe FFmpeg demuxer from magic bytes (no playlists or drefs)."""
    p = Path(path)
    try:
        with p.open("rb") as f:
            head = f.read(16)
    except OSError:
        head = b""
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return ["-f", "matroska"]
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return ["-f", "wav"]
    if head.startswith(b"\x76\x2f\x31\x01"):
        return ["-f", "exr_pipe"]
    return ["-f", "mov", "-enable_drefs", "0"]


def probe(path, frames=False):
    args = ["-show_streams", "-show_format", "-of", "json"]
    if frames:
        args += [
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=pts,best_effort_timestamp,duration,width,height",
        ]
    args += [*input_demuxer_args(path), "-i", path]
    with tempfile.TemporaryFile(dir=SCRATCH) as out:
        p = sp.run(command("ffprobe", args), check=False, stdout=out, stderr=sp.DEVNULL, timeout=TIMEOUT)
        require(
            p.returncode == 0 and 0 < out.tell() < 64 << 20,
            "Cannot read this media container",
            "unsupported_media",
        )
        out.seek(0)
        return json.load(out)


def probe_frame_pts(path, width: int, height: int, max_frames: int) -> tuple[list[int], int]:
    """Stream video frame timestamps without buffering large ffprobe JSON in memory."""
    args = [
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp,duration,width,height",
        "-of",
        "compact=p=0",
        *input_demuxer_args(path),
        "-i",
        path,
    ]
    pts: list[int] = []
    last_duration = 0
    with sp.Popen(
        command("ffprobe", args),
        stdin=sp.DEVNULL,
        stdout=sp.PIPE,
        stderr=sp.DEVNULL,
        text=True,
    ) as proc:
        timer = threading.Timer(TIMEOUT, proc.kill)
        timer.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                fields: dict[str, str] = {}
                for token in line.split("|"):
                    if "=" in token and "/" not in token.split("=", 1)[0]:
                        k, v = token.split("=", 1)
                        fields[k] = v
                ts_s = fields.get("best_effort_timestamp", "")
                w_s = fields.get("width", "")
                h_s = fields.get("height", "")
                require(
                    ts_s not in ("", "N/A") and w_s.isdigit() and h_s.isdigit(),
                    "Invalid presentation times or changing dimensions",
                    "unsupported_media",
                )
                ts = int(ts_s)
                dur_s = fields.get("duration", "")
                dur = int(dur_s) if dur_s not in ("", "N/A") and dur_s.lstrip("-").isdigit() else 0
                fw, fh = int(w_s), int(h_s)
                require(
                    (fw, fh) == (width, height),
                    "Invalid presentation times or changing dimensions",
                    "unsupported_media",
                )
                pts.append(ts)
                last_duration = dur
                require(
                    len(pts) <= max_frames,
                    f"Use progressive media up to {max_frames} input frames",
                    "unsupported_media",
                )
            require(proc.wait() == 0, "Cannot read frame timestamps", "unsupported_media")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
    require(len(pts) > 0, "Invalid presentation times or changing dimensions", "unsupported_media")
    return pts, last_duration


@contextmanager
def codec(args, writing=False):
    args = ["-nostdin", "-xerror", "-filter_threads", "2", *args]
    with sp.Popen(
        command("ffmpeg", args),
        stdin=sp.PIPE if writing else sp.DEVNULL,
        stdout=sp.DEVNULL if writing else sp.PIPE,
        stderr=sp.DEVNULL,
    ) as p:
        timer = threading.Timer(TIMEOUT, p.kill)
        timer.start()
        try:
            pipe = p.stdin if writing else p.stdout
            assert pipe is not None
            with pipe:
                yield pipe
            require(
                p.wait() == 0, "Media processing failed or exceeded its limits", "output_invalid"
            )
        except BrokenPipeError as error:
            raise Problem("Encoder stopped before completion", "output_invalid") from error
        finally:
            timer.cancel()
            if p.poll() is None:
                p.kill()


def read_exr(path) -> np.ndarray:
    """Decode a linear OpenEXR image into HxWx3 float32 RGB using pinned FFmpeg."""
    info = probe(path)
    videos = [s for s in info["streams"] if s["codec_type"] == "video"]
    require(
        len(videos) == 1 and videos[0].get("codec_name") == "exr",
        "Expected an OpenEXR image",
        "unsupported_media",
    )
    w, h = int(videos[0]["width"]), int(videos[0]["height"])
    args = [
        "-f",
        "exr_pipe",
        "-i",
        path,
        "-pix_fmt",
        "gbrpf32le",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with codec(args) as stream:
        raw = stream.read(w * h * 12)
        require(len(raw) == w * h * 12, "Truncated EXR image", "unsupported_media")
    # gbrpf32le stores 3 planar float32 channels in G, B, R order.
    planes = np.frombuffer(raw, dtype="<f4").reshape((3, h, w))
    return np.stack([planes[2], planes[0], planes[1]], axis=-1).copy()


def write_exr(path, rgb_f32: np.ndarray) -> None:
    """Encode an HxWx3 float32 linear RGB array to lossless OpenEXR via pinned FFmpeg."""
    arr = np.asarray(rgb_f32, dtype="<f4")
    require(arr.ndim == 3 and arr.shape[2] == 3, "Invalid float32 RGB frame", "output_invalid")
    h, w, _ = arr.shape
    # Pack planar G, B, R for gbrpf32le.
    planes = np.ascontiguousarray(np.stack([arr[:, :, 1], arr[:, :, 2], arr[:, :, 0]], axis=0))
    args = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gbrpf32le",
        "-s",
        f"{w}x{h}",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-c:v",
        "exr",
        "-compression",
        "zip1",
        path,
    ]
    with codec(args, writing=True) as pipe:
        pipe.write(memoryview(planes).cast("B"))


def preview_size(size):
    return [2 * round(Fraction(d * 240, min(size))) for d in size]


def encode(
    path,
    frames,
    size,
    rate,
    count,
    audio=None,
    preview=False,
    *,
    codec_name: str | None = None,
    pix_fmt: str | None = None,
    color_space: str = "rec709",
    preset: str | None = None,
):
    path = Path(path)
    cs = normalize_color_space(color_space)
    spec = color_spec(cs)
    is_aces = cs == "acescg"
    # Video delivery of ACEScg applies explicit ACEScg -> Rec.709 SDR view transform.
    out_spec = color_spec("rec709") if is_aces else spec

    prores = (codec_name == "prores") or (codec_name is None and path.suffix == ".mov")
    web = (codec_name == "vp9") or (codec_name is None and path.suffix == ".webm")
    hevc = codec_name == "hevc"
    require(
        codec_name in (None, "h264", "hevc", "prores", "vp9"),
        f"Unsupported video codec: {codec_name}",
        "unsupported_media",
    )

    target = preview_size(size) if preview else list(size)
    args = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "-s",
        f"{size[0]}x{size[1]}",
        "-r",
        rate,
        "-i",
        "pipe:0",
    ]
    if audio:
        args += [
            "-i",
            audio,
            "-c:a",
            "pcm_s24le" if prores else "libopus" if web else "aac",
            "-ar",
            "48000",
        ]

    # For preview WebM, keep Rec.709 sRGB-compatible playback; for delivery, tag exact out_spec.
    tag_spec = color_spec("rec709") if web else out_spec
    c_prim = str(tag_spec["primaries"])
    c_trc = str(tag_spec["transfer"])
    c_mat = str(tag_spec["matrix"])
    s_mat = str(tag_spec["scale_matrix"])
    c_rng = str(tag_spec["range"])

    scale = (
        f"scale={target[0]}:{target[1]}:flags=lanczos:in_range=full:out_range={c_rng}"
        f":out_color_matrix={s_mat}"
    )
    scale += f",setparams=range=limited:color_primaries={c_prim}:color_trc={c_trc}:colorspace={c_mat}"
    args += [
        "-vf",
        scale,
        "-colorspace",
        c_mat,
        "-color_trc",
        c_trc,
        "-color_primaries",
        c_prim,
        "-color_range",
        c_rng,
        "-threads",
        "2",
    ]

    expected_pix_fmt: str | None = None
    expected_trc = c_trc
    if prores:
        expected_pix_fmt = "yuv422p10le"
        expected_trc = c_trc if c_trc in ("bt709", "smpte2084", "arib-std-b67") else "bt709"
        args += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", expected_pix_fmt]
        args += [
            "-bsf:v",
            f"prores_metadata=color_primaries={c_prim}:color_trc={expected_trc}:colorspace={c_mat}",
            "-movflags",
            "+write_colr",
        ]
    elif web:
        expected_pix_fmt = "yuv420p"
        args += [
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            expected_pix_fmt,
            "-crf",
            "22",
            "-b:v",
            "0",
            "-deadline",
            "realtime",
            "-cpu-used",
            "5",
            "-row-mt",
            "1",
            "-g",
            "12",
        ]
    elif hevc:
        expected_pix_fmt = pix_fmt or str(out_spec["default_hevc_pix_fmt"])
        require(
            expected_pix_fmt in ("yuv420p", "yuv420p10le"),
            f"Unsupported HEVC pixel format: {expected_pix_fmt}",
            "unsupported_media",
        )
        profile = "main10" if expected_pix_fmt == "yuv420p10le" else "main"
        x265_params = (
            f"colorprim={out_spec['x265_primaries']}"
            f":transfer={out_spec['x265_transfer']}"
            f":colormatrix={out_spec['x265_matrix']}"
            f":range={out_spec['x265_range']}"
            ":pools=2:frame-threads=1:log-level=error"
        )
        args += [
            "-c:v",
            "libx265",
            "-profile:v",
            profile,
            "-pix_fmt",
            expected_pix_fmt,
            "-crf",
            "20",
            "-preset",
            preset or "veryfast",
            "-g",
            "12",
            "-tag:v",
            "hvc1",
            "-x265-params",
            x265_params,
            "-movflags",
            "+faststart+write_colr",
        ]
    else:
        expected_pix_fmt = pix_fmt or ("yuv420p10le" if out_spec["bit_depth"] == 10 else "yuv420p")
        args += [
            "-c:v",
            "libx264",
            "-pix_fmt",
            expected_pix_fmt,
            "-crf",
            "18",
            "-preset",
            preset or "veryfast",
            "-g",
            "12",
            "-movflags",
            "+faststart+write_colr",
        ]
    if not web and path.suffix != ".mkv":
        args += ["-movie_timescale", "240000"]

    need_view_transform = is_aces or (web and cs != "rec709")
    with codec([*args, path], writing=True) as pipe:
        for frame in frames:
            out_frame = (
                convert_rgb16(frame, cs, "rec709", apply_view_transform=True)
                if need_view_transform
                else frame
            )
            pipe.write(memoryview(out_frame).cast("B"))

    if web:
        probe_args = ["-f", "matroska", "-count_frames", "-show_streams", "-of", "json", "-i", path]
        streams = json.loads(
            sp.check_output(command("ffprobe", probe_args), timeout=TIMEOUT, stderr=sp.DEVNULL)
        )["streams"]
    else:
        streams = probe(path)["streams"]

    video = streams[0]
    expected_codec = "prores" if prores else "vp9" if web else "hevc" if hevc else "h264"
    nb_key = "nb_read_frames" if web else "nb_frames"
    actual_frames = int(video[nb_key]) if nb_key in video else count
    require(
        video["codec_name"] == expected_codec
        and actual_frames == count
        and Fraction(video["avg_frame_rate"]) == Fraction(rate)
        and [video["width"], video["height"]] == target
        and video.get("color_space") == c_mat
        and video.get("color_primaries") == c_prim
        and video.get("color_transfer") == c_trc
        and (expected_pix_fmt is None or video.get("pix_fmt") == expected_pix_fmt),
        "Encoded picture does not match output policy",
        "output_invalid",
    )
    if audio:
        require(
            streams[1]["codec_name"] == ("pcm_s24le" if prores else "opus" if web else "aac")
            and streams[1]["sample_rate"] == "48000",
            "Invalid audio",
            "output_invalid",
        )
    with codec([*input_demuxer_args(path), "-i", path, "-map", "0:v:0", "-map", "0:a?", "-f", "null", "-"]):
        pass


if __name__ == "__main__":
    install()
