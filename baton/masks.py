"""Authored support inspection. Never interpret a missing tracker result as background."""

import json
import shutil

import cv2
import numpy as np
import rfc8785

from .domain import record
from .pixels import effective, polygon
from .store import digest, put, require, verified


def matte(alpha):
    ok, encoded = cv2.imencode(".png", alpha)
    require(ok, "Cannot encode support", "output_invalid")
    return put(encoded.tobytes())


def inspect(n, size, count):
    w, h = size
    empty = matte(np.zeros((h, w), np.uint16))
    frames = [empty if not n["start"] <= i < n["end"] else None for i in range(count)]
    anchors = {}
    for a in n["anchors"]:
        raw = polygon(a["points"], size)
        alpha = effective(raw, n["dilation"], n["feather"])
        key = matte(alpha)
        frames[a["frame"]] = key
        overlay = np.zeros((h, w, 4), np.uint8)
        overlay[alpha > 0] = [80, 175, 255, 90]
        overlay[raw > 0] = [119, 239, 200, 125]
        anchors[str(a["frame"])] = dict(candidate=matte(raw), effective=key, overlay=matte(overlay))
    manifest = dict(
        frames=frames,
        dimensions=size,
        range=[n["start"], n["end"]],
        parent=n["parent_sha"],
        method="manual anchors only",
        dilation=n["dilation"],
        feather=n["feather"],
    )
    return record(
        shot=n["shot"],
        note=n["id"],
        anchors=anchors,
        missing=frames.count(None),
        support_sha=put(rfc8785.dumps(manifest)),
        recipe=digest(manifest),
    )


def export_reviewed(s, root):
    exported = []
    for mask in s["masks"].values():
        review = next((r for r in reversed(s["reviews"]) if r.get("mask") == mask["id"]), None)
        if not review or not review["accept"]:
            continue
        manifest = verified(mask["support_sha"])
        data = json.loads(manifest.read_bytes())
        folder = root / "mattes" / mask["id"]
        folder.mkdir(parents=True)
        shutil.copyfile(manifest, folder / "manifest.json")
        for i, key in enumerate(data["frames"]):
            shutil.copyfile(verified(key), folder / f"frame_{i:06}.png")
        exported.append(
            dict(mask=mask["id"], note=mask["note"], review=review["sha"], applied=False)
        )
    return exported
