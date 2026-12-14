"""Synthetic fractional-rate picture and PCM markers; no inference or NLE claims."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import opentimelineio as otio

from .clock import boundary
from .codec import BUILD, encode, install
from .interchange import finish, validate, wav, write_timeline


def chart(index, size, offset=0):
    w, h = size
    image = np.zeros((h, w, 3), np.uint8)
    for i, rgb in enumerate(
        ((84, 99, 121), (204, 148, 87), (178, 199, 193), (52, 94, 89), (197, 91, 65))
    ):
        image[:, i * w // 5 : (i + 1) * w // 5] = rgb
    cv2.circle(
        image, (w // 6 + ((index + offset) * 5) % (2 * w // 3), h // 2), h // 5, (35, 43, 51), -1
    )
    cv2.putText(
        image, f"{index:04}", (w // 20, h * 5 // 6), cv2.FONT_HERSHEY_DUPLEX, h / 280, (255,) * 3, 2
    )
    return image.astype(np.uint16) * 257


def spike(root):
    install()
    root.mkdir(parents=True, exist_ok=False)
    rate, size = "30000/1001", [320, 180]
    cuts, cursor = [], 0
    for i, (start, end) in enumerate(((8, 21), (2, 19), (0, 24))):
        n = end - start
        cuts.append(
            dict(
                id=f"shot-{i}",
                path=f"shots/{i}/picture.mov",
                source_range=[start, end],
                frames=n,
                timeline_start=cursor,
                locked=i == 2,
            )
        )
        cursor += n
    pcm = np.zeros((boundary(cursor, rate), 2), "<i2")
    for cut in cuts:
        path = root / cut["path"]
        path.parent.mkdir(parents=True)
        n = cut["frames"]

        def frames(n=n, cut=cut):
            for i in range(n):
                frame = chart(i + cut["source_range"][0], size)
                if i in (0, n - 1):
                    frame[:32, :32] = 65535
                    b = boundary(cut["timeline_start"] + i, rate)
                    pcm[b : b + 32] = 24000
                yield frame

        encode(path, frames(), size, rate, n)
    (root / "audio").mkdir()
    wav(root / "audio/sequence.wav", pcm.tobytes())
    write_timeline(root, cuts, rate)
    data = dict(
        rate=rate,
        cuts=cuts,
        samples=len(pcm),
        markers=np.where(np.diff(pcm[:, 0], prepend=0) > 0)[0].tolist(),
        ffmpeg=BUILD,
        otio=otio.__version__,
        resolve="blocked",
    )
    hashes = finish(root, data)
    moved = root.with_name(root.name + "-relocated")
    root.rename(moved)
    validate(moved, cuts, rate)
    print(json.dumps(dict(**data, hashes=hashes), indent=2))


if __name__ == "__main__":
    spike(Path(sys.argv[1]))
