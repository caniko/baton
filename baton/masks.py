"""Canonical authored and propagated support. Missing coverage is never background."""

import json
import shutil

import cv2
import numpy as np
import rfc8785

from .domain import mask_review, record
from .pixels import effective, polygon
from .store import digest, put, require, verified


def matte(alpha):
    ok, encoded = cv2.imencode(".png", alpha)
    require(ok, "Cannot encode support", "output_invalid")
    return put(encoded.tobytes())


def _clip(image, rect):
    x, y, w, h = rect
    image[:y] = image[y + h :] = 0
    image[:, :x] = image[:, x + w :] = 0


def _confidence(raw, alpha, rect, prev, profile, anchored):
    x, y, w, h = rect
    picture = alpha[y : y + h, x : x + w]
    stats = cv2.moments(raw, binaryImage=True)
    area = stats["m00"]
    alerts = []
    if not area:
        return (0, 0, 0), ["absent"], anchored
    center = (stats["m10"] / area, stats["m01"] / area)
    if cv2.countNonZero(picture) == w * h:
        return (area, *center), ["whole picture"], True
    if picture[0].any() or picture[-1].any() or picture[:, 0].any() or picture[:, -1].any():
        alerts.append("edge")
    uncertain = False
    if prev:
        last, cx, cy = prev
        if not last:
            alerts.append("reappeared")
            uncertain = True
        else:
            if max(area, last) > min(area, last) * profile["max_area_ratio"]:
                alerts.append("area jump")
                uncertain = True
            if np.hypot((center[0] - cx) / w, (center[1] - cy) / h) > profile["max_centroid_shift"]:
                alerts.append("position jump")
                uncertain = True
    return (area, *center), alerts, uncertain and not anchored


def inspect(n, size, count, rect, *, tracked=None, tracking=None):
    w, h = size
    empty = matte(np.zeros((h, w), np.uint16))
    frames = [empty if not n["start"] <= i < n["end"] else None for i in range(count)]
    anchors = {a["frame"]: a for a in n["anchors"]}
    authored, overlays, candidates, alerts, blocked = {}, {}, {}, {}, []
    prev = None
    indices = range(n["start"], n["end"]) if tracked is not None else sorted(anchors)
    for i in indices:
        if tracked is None:
            raw = polygon(anchors[i]["points"], size)
        else:
            plane = tracked[i - n["start"]]
            require(plane.max() <= 1, "Invalid binary mask", "output_invalid")
            raw = plane.astype(np.uint16) * 65535
        candidate = matte(raw)
        candidates[str(i)] = candidate
        _clip(raw, rect)
        alpha = effective(raw, n["dilation"], n["feather"])
        _clip(alpha, rect)
        if tracking:
            prev, warnings, failed = _confidence(
                raw, alpha, rect, prev, tracking["profile"], i in anchors
            )
            if warnings:
                alerts[str(i)] = warnings
            if failed or (not prev[0] and i in (n["start"], n["end"] - 1)):
                blocked.append(i)
        key = matte(alpha)
        frames[i] = key
        overlay = np.zeros((h, w, 4), np.uint8)
        overlay[alpha > 0] = [80, 175, 255, 90]
        overlay[raw > 0] = [119, 239, 200, 125]
        overlays[str(i)] = matte(overlay)
        if i in anchors:
            authored[str(i)] = {"candidate": candidate, "effective": key, "overlay": overlays[str(i)]}

    boundaries = []
    unreviewed_boundaries = []
    if tracking:
        raw_boundaries = tracking.get("receipt", {}).get("boundaries", [])
        for b in raw_boundaries:
            b_copy = dict(b)
            boundaries.append(b_copy)
            unreviewed_boundaries.append(int(b_copy["seam_index"]))
            hf = int(b_copy["handoff_frame"])
            frame_alerts = alerts.setdefault(str(hf), [])
            if "boundary seam" not in frame_alerts:
                frame_alerts.append("boundary seam")
            if b_copy.get("drift_detected"):
                if "boundary drift" not in frame_alerts:
                    frame_alerts.append("boundary drift")
                if hf not in blocked:
                    blocked.append(hf)

    manifest = {
        "frames": frames,
        "dimensions": size,
        "range": [n["start"], n["end"]],
        "parent": n["parent_sha"],
        "rect": rect,
        "candidates": candidates,
        "annotation": n["sha"],
        "alpha_format": "uint16_grayscale",
        "method": "SAM 2.1" if tracking else "manual anchors only",
        "tracking": tracking,
        "boundaries": boundaries,
        "dilation": n["dilation"],
        "feather": n["feather"],
    }
    return record(
        shot=n["shot"],
        note=n["id"],
        anchors=authored,
        overlays=overlays,
        alerts=alerts,
        blocked=blocked,
        boundaries=boundaries,
        unreviewed_boundaries=unreviewed_boundaries,
        tracking=tracking and tracking["plan"],
        missing=frames.count(None),
        support_sha=put(rfc8785.dumps(manifest)),
        recipe=digest(manifest),
    )


def export_reviewed(s, root):
    exported = []
    for mask in s["masks"].values():
        review = mask_review(s, mask)
        if not review or not review["accept"]:
            continue
        manifest = verified(mask["support_sha"])
        data = json.loads(manifest.read_bytes())
        folder = root / "mattes" / mask["id"]
        folder.mkdir(parents=True)
        shutil.copyfile(manifest, folder / "manifest.json")
        for i, key in enumerate(data["frames"]):
            shutil.copyfile(verified(key), folder / f"frame_{i:06}.png")
        for i, key in data.get("candidates", {}).items():
            shutil.copyfile(verified(key), folder / f"candidate_{int(i):06}.png")
        exported.append(
            {"mask": mask["id"], "note": mask["note"], "review": review["sha"], "applied": False}
        )
    return exported
