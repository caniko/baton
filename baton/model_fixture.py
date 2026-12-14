"""Synthetic inputs for the offline SAM/VACE qualification run. No model execution."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .clock import windows
from .codec import BUILD, codec, install, probe
from .interchange import finish
from .pixels import DISPLAY, png
from .spike import chart
from .store import require

SIZE = (832, 480)


def _rgb(index):
    # Average four pixels/frame, avoiding the chart's wrap at the right edge.
    return DISPLAY[chart(index, SIZE, -(index // 5))]


def _edge(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(cv2.Canny(gray, 50, 100), cv2.COLOR_GRAY2RGB)


def _write(path, indices, rate, edges=False):
    args = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "%dx%d" % SIZE,
        "-r",
        str(rate),
        "-i",
        "pipe:0",
        "-threads",
        "2",
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        path,
    ]
    expected = hashlib.sha256()
    with codec(args, writing=True) as pipe:
        for index in indices:
            frame = _rgb(index)
            if edges:
                frame = _edge(frame)
            expected.update(frame)
            pipe.write(memoryview(frame).cast("B"))
    video = probe(path)["streams"][0]
    require(
        (video["width"], video["height"]) == SIZE
        and video["avg_frame_rate"] == f"{rate}/1"
        and int(video["nb_frames"]) == len(indices),
        "Unexpected fixture geometry or clock",
    )
    with codec(["-i", path, "-pix_fmt", "rgb24", "-threads", "2", "-f", "hash", "-"]) as pipe:
        require(pipe.read().strip() == b"SHA256=" + expected.hexdigest().encode(), "RGB drift")
    return expected.hexdigest()


def prepare_inputs(root):
    install()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    (window,) = windows(0, 120, 120, "24")
    native = window["sample"] + [window["sample"][-1]] * window["pad_tail"]
    rgb = {
        "source.mp4": _write(root / "source.mp4", range(120), 24),
        "chart.mp4": _write(root / "chart.mp4", native, window["native_rate"]),
        "edges.mp4": _write(root / "edges.mp4", native, window["native_rate"], edges=True),
    }
    # Only a keyframe. Propagation and support review must come from the real tracker run.
    anchor = np.zeros(SIZE[::-1], np.uint8)
    cv2.circle(anchor, (SIZE[0] // 6, SIZE[1] // 2), SIZE[1] // 5, 255, -1)
    require(cv2.imwrite(str(root / "anchor-0.png"), anchor), "Cannot write anchor")
    refs = {}
    for i, gain in enumerate(((1.16, 0.94, 0.78), (1.1, 0.91, 0.81), (1.2, 1, 0.86))):
        name = f"look-{i}.png"
        refs[name] = gain
        look = np.rint(_rgb(i * 40) * gain).clip(0, 255).astype(np.uint8)
        (root / name).write_bytes(png(look))
    manifest = dict(
        purpose="synthetic inputs only; no tracking, depth, approval or model output",
        ffmpeg=BUILD,
        opencv=cv2.__version__,
        size=SIZE,
        frames=120,
        rate="24",
        window=window,
        padding="repeat last sampled frame; discard before mapping back with crop",
        color="Rec.709 RGB16 chart via DISPLAY to full-range sRGB8; lossless libx264rgb",
        edges="OpenCV RGB2GRAY then Canny(50,100), repeat across RGB",
        anchor="anchor-0.png: white foreground at source frame 0",
        reference_gains=refs,
        decoded_rgb24_sha256=rgb,
    )
    print(json.dumps({**manifest, "hashes": finish(root, manifest)}, indent=2))


if __name__ == "__main__":
    prepare_inputs(Path(sys.argv[1]))
