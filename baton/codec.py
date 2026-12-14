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

from .store import HOME, SCRATCH, Problem, checksum, prepare, require

BUILD = "n8.0.1-48-g0592be14ff-20260116"
HASHES = {
    "ffmpeg": "ff45e18f5823f3036e419b22de5582ee5c956907910465e94e6d56df0aebb470",
    "ffprobe": "9960ffd53be2a73bf2d33849ab792ba405e3701a996917c6f6b5d28bc9354296",
}
TOOLS = HOME / "tools"
TIMEOUT = int(os.getenv("BATON_CODEC_TIMEOUT", "600"))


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
        "--as=2147483648",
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
    # Restrict the input demuxer: no playlists, concat scripts or external data references.
    args += ["-f", "mov", "-enable_drefs", "0", "-i", path]
    with tempfile.TemporaryFile(dir=SCRATCH) as out:
        p = sp.run(command("ffprobe", args), stdout=out, stderr=sp.DEVNULL, timeout=TIMEOUT)
        require(
            p.returncode == 0 and 0 < out.tell() < 32 << 20,
            "Cannot read this MP4 or MOV",
            "unsupported_media",
        )
        out.seek(0)
        return json.load(out)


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


def preview_size(size):
    return [2 * round(Fraction(d * 240, min(size))) for d in size]


def encode(path, frames, size, rate, count, audio=None, preview=False):
    prores = path.suffix == ".mov"
    web = path.suffix == ".webm"
    target = preview_size(size) if preview else size
    args = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "-s",
        "%dx%d" % tuple(size),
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
    scale = "scale=%d:%d:flags=lanczos:in_range=full:out_range=tv:out_color_matrix=bt709" % tuple(
        target
    )
    scale += ",setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    args += [
        "-vf",
        scale,
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_range",
        "tv",
        "-threads",
        "2",
    ]
    if prores:
        args += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]
        args += [
            "-bsf:v",
            "prores_metadata=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-movflags",
            "+write_colr",
        ]
    elif web:
        args += [
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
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
    else:
        args += [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-g",
            "12",
            "-movflags",
            "+faststart",
        ]
    if not web:
        args += ["-movie_timescale", "240000"]
    with codec([*args, path], writing=True) as pipe:
        for frame in frames:
            pipe.write(memoryview(frame).cast("B"))
    if web:
        args = ["-f", "matroska", "-count_frames", "-show_streams", "-of", "json", "-i", path]
        streams = json.loads(
            sp.check_output(command("ffprobe", args), timeout=TIMEOUT, stderr=sp.DEVNULL)
        )["streams"]
    else:
        streams = probe(path)["streams"]
    video = streams[0]
    require(
        video["codec_name"] == ("prores" if prores else "vp9" if web else "h264")
        and int(video["nb_read_frames" if web else "nb_frames"]) == count
        and Fraction(video["avg_frame_rate"]) == Fraction(rate)
        and [video["width"], video["height"]] == target
        and video.get("color_space") == "bt709",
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
    with codec(["-i", path, "-map", "0:v:0", "-map", "0:a?", "-f", "null", "-"]):
        pass


if __name__ == "__main__":
    install()
