"""Check the nine-frame Wan diagnostic against the actual tracked chart, not a final."""

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from baton.clock import windows
from baton.codec import HASHES, TOOLS, codec, encode, probe
from baton.contracts import Grade
from baton.model_fixture import SIZE
from baton.pixels import DISPLAY, REC709, composite, effective, grade, png, read_png
from baton.spike import chart
from baton.store import checksum, require, sha

NATIVE = 9


def parent_at(index):
    return chart(index, SIZE, -(index // 5))


def native_frames(path):
    stream = probe(path)["streams"][0]
    require(
        (stream["width"], stream["height"]) == SIZE
        and stream["avg_frame_rate"] == "16/1"
        and int(stream["nb_frames"]) == NATIVE,
        f"Unexpected geometry or cadence: {path.name}",
    )
    args = ["-f", "mov", "-enable_drefs", "0", "-i", path, "-map", "0:v:0"]
    with codec([*args, "-pix_fmt", "rgb24", "-threads", "2", "-f", "rawvideo", "-"]) as pipe:
        assert pipe is not None
        data = pipe.read(NATIVE * SIZE[0] * SIZE[1] * 3 + 1)
    return np.frombuffer(data, np.uint8).reshape(NATIVE, *SIZE[::-1], 3)


def check_inputs(root, run, generated):
    manifest = root / "inputs/manifest.json"
    masks = root / "controls3/masks.gray"
    require(
        checksum(manifest) == "7c040b9e570b9ca13beca3d1e3657dfc2ae0690b6dc413c2fe18b19cdfdbdb6a"
        and checksum(masks) == "a87c3999c7e46c696ca93f4374e5eda7f4c04a6160d6e0b8e0b0027ff1840d4f",
        "Expected the original chart window and full project-rate tracking result",
    )
    window = json.loads(manifest.read_bytes())["window"]
    require([window] == windows(0, 120, 120, "24"), "Project clock differs from fixture")
    sample = window["sample"][:NATIVE]
    crop = window["crop"][: window["crop"].index(NATIVE)]
    support = np.memmap(masks, dtype=np.uint8, mode="r", shape=(120, *SIZE[::-1]))
    sources = native_frames(run / "chart.mp4")
    native_masks = native_frames(run / "mask.mp4")
    raw_changes = 0
    for n, index in enumerate(sample):
        require(np.array_equal(DISPLAY[parent_at(index)], sources[n]), "Chart mismatch")
        require((native_masks[n] == support[index, :, :, None]).all(), "Mask mismatch")
        raw_changes += int(np.count_nonzero((generated[n] != sources[n])[support[index] == 0]))
    return sample, crop, support, raw_changes


def check_pixels(out, index, parent, patch, alpha):
    frame, qc = composite(parent, patch, alpha)
    path = out / f"{index:04}.png"
    path.write_bytes(png(frame))
    stored = read_png(path)
    require(np.array_equal(frame, stored), "Canonical PNG round trip changed samples")
    changed = stored != parent
    exterior = alpha == 0
    outside = int(np.count_nonzero(changed[exterior]))
    require(
        qc["samples"] == 3 * int(np.count_nonzero(exterior)) > 0
        and outside == qc["mismatches"] == qc["max_difference"] == 0,
        "Stored exterior differs from the immediate parent",
    )
    inside = int(np.count_nonzero(changed))
    require((inside > 0) == bool(alpha.any()), "Expected a change only for nonempty support")
    return frame, Counter(
        exterior_samples=qc["samples"], mismatches=outside, changed_samples=inside
    )


def _rec709(frame):
    return REC709[frame.astype(np.uint16) * 257]


def main(root, run, out):
    for name, digest in HASHES.items():
        require(checksum(TOOLS / name) == digest, f"Unexpected {name} build")
    generated = native_frames(run / "generated.mp4")
    require(sha(generated) == checksum(run / "generated.rgb"), "Lossless output differs")
    require(len({sha(frame) for frame in generated}) == NATIVE, "Duplicate generated frame")
    sample, crop, masks, raw_changes = check_inputs(root, run, generated)
    out.mkdir(mode=0o700)
    totals = {name: Counter() for name in ("zero", "binary", "feather", "graded_feather")}
    for name in totals:
        (out / name).mkdir()
    exposure = Grade.model_validate({"exposure": 0.25}).model_dump()
    contact = []
    hashes = []
    for index, n in enumerate(crop):
        parent = parent_at(index)
        patch = _rec709(generated[n])
        mask = masks[index].astype(np.uint16) * 257
        soft = effective(mask, dilation=1, feather=3)
        require(((soft > 0) & (soft < 65535)).any(), "No fractional support")
        for name, base, alpha in (
            ("zero", parent, np.zeros_like(mask)),
            ("binary", parent, mask),
            ("feather", parent, soft),
            ("graded_feather", grade(parent, exposure), soft),
        ):
            frame, qc = check_pixels(out / name, index, base, patch, alpha)
            totals[name].update(qc)
            if name == "feather":
                hashes.append(sha(frame))
            if name == "feather" and index in (0, 6, 12):
                row = np.hstack((DISPLAY[parent], generated[n], DISPLAY[frame]))
                contact.append(cv2.resize(row, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))

    (out / "contact.png").write_bytes(png(np.vstack(contact)))
    frames = (read_png(out / "feather" / f"{i:04}.png") for i in range(len(crop)))
    encode(out / "composite.mp4", frames, list(SIZE), "24", len(crop))
    # Keep the byte-exact RGB master for QC. Most players need 8-bit 4:2:0.
    previews = (out / "generated-preview.mp4", out / "generated-preview.webm")
    for path in previews:
        encode(path, map(_rec709, generated), list(SIZE), "16", NATIVE)
    result = dict(
        sample=sample,
        crop=crop,
        raw_native_exterior_srgb8_changed_samples=raw_changes,
        canonical_rgb16=totals,
        output_sha256={
            p.name: checksum(p) for p in (out / "contact.png", out / "composite.mp4", *previews)
        },
        composite_rgb16_sha256=hashes,
    )
    (out / "qc.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
