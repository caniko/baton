import math

import cv2
import numpy as np

from .store import require

cv2.setNumThreads(1)


def transfer(srgb):
    x = np.arange(65536, dtype=np.float64) / 65535
    if srgb:
        linear = np.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1 / 0.45))
        y = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        return np.rint(y * 255).astype(np.uint8)
    linear = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return np.rint(
        np.where(linear < 0.018, 4.5 * linear, 1.099 * linear**0.45 - 0.099) * 65535
    ).astype(np.uint16)


DISPLAY = transfer(True)
REC709 = transfer(False)


def png(rgb):
    ok, encoded = cv2.imencode(
        ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 2]
    )
    require(ok, "PNG encoding failed", "output_invalid")
    return encoded.tobytes()


def read_png(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    require(
        bgr is not None and bgr.dtype == np.uint16 and bgr.ndim == 3 and bgr.shape[2] == 3,
        "Invalid canonical PNG",
        "output_invalid",
    )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def polygon(points, size):
    w, h = size
    coords = [(p["x"] * w, p["y"] * h) for p in points]
    edges = list(zip(coords, coords[1:] + coords[:1]))

    def side(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    require(len(set(coords)) == len(coords), "Remove duplicate points")
    for i, (a, b) in enumerate(edges):
        for c, d in edges[i + 2 :]:
            if a == d:
                continue
            if any(
                max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k])
                for k in (0, 1)
            ):
                continue
            require(
                side(a, b, c) * side(a, b, d) > 0 or side(c, d, a) * side(c, d, b) > 0,
                "Lasso crosses itself",
            )
    # Scan at pixel centers. Each non-horizontal edge owns only its lower endpoint.
    mask = np.zeros((h, w), np.uint16)
    for row in range(h):
        y = row + 0.5
        xs = sorted(
            math.ceil(x1 + (y - y1) * (x2 - x1) / (y2 - y1) - 0.5)
            for (x1, y1), (x2, y2) in edges
            if (y1 <= y < y2 or y2 <= y < y1)
        )
        for left, right in zip(xs[::2], xs[1::2]):
            mask[row, left:right] = 65535
    require(mask.any(), "Region covers no pixels")
    return mask


def effective(mask, dilation, feather):
    if dilation:
        k = 2 * dilation + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if feather:
        k = 2 * feather + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0, borderType=cv2.BORDER_REPLICATE)
    return mask


def composite(parent, generated, alpha):
    require(
        parent.shape == generated.shape
        and alpha.shape == parent.shape[:2]
        and parent.dtype == generated.dtype == alpha.dtype == np.uint16,
        "Unaligned canonical samples",
        "output_invalid",
    )
    support = alpha > 0
    out = parent.copy()
    a = alpha[support, None].astype(np.uint32)
    out[support] = (parent[support] * (65535 - a) + generated[support] * a + 32767) // 65535
    difference = cv2.absdiff(parent, out)[~support]
    count = int(np.count_nonzero(difference))
    require(not count, "Collateral changes detected", "pixel_invariant_failed")
    return out, dict(
        samples=int(difference.size),
        mismatches=count,
        max_difference=int(difference.max(initial=0)),
    )


def cube(path):
    require(path.stat().st_size <= 12 << 20, "LUT exceeds 12 MiB")
    n = 0
    values = []
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            fields = line.split("#")[0].split()
            if not fields or fields[0] == "TITLE":
                continue
            if fields[0] == "LUT_3D_SIZE":
                require(
                    not n
                    and len(fields) == 2
                    and fields[1].isdigit()
                    and 2 <= int(fields[1]) <= 65,
                    "Use a 2–65 point 3D .cube",
                )
                n = int(fields[1])
            else:
                require(
                    len(fields) == 3 and len(values) < n**3, "Expected RGB triplets and unit domain"
                )
                row = list(map(float, fields))
                require(all(0 <= v <= 1 for v in row), "LUT outside unit domain")
                values.append(row)
    require(n and len(values) == n**3, "Incomplete LUT")
    return np.array(values, dtype=np.float64).reshape(n, n, n, 3)


def grade(rgb, params, lut=None):
    gain = params["warmth"] * 0.25
    pivot = params["pivot"]
    x = np.arange(65536, dtype=np.float64)[:, None] / 65535
    table = np.clip(
        (x * (2 ** params["exposure"]) * [1 + gain, 1, 1 - gain] - pivot) * params["contrast"]
        + pivot,
        0,
        1,
    )
    out = np.empty_like(rgb)
    for start in range(0, len(rgb), 64):
        part = rgb[start : start + 64]
        v = table[part, np.arange(3)]
        if lut is not None:
            scaled = v * (len(lut) - 1)
            base = np.minimum(scaled.astype(int), len(lut) - 2)
            frac = scaled - base
            mapped = np.zeros_like(v)
            for i in range(8):
                step = np.array([i & 1, (i >> 1) & 1, i >> 2])
                r, g, b = np.moveaxis(base + step, -1, 0)
                mapped += lut[b, g, r] * np.prod(
                    np.where(step, frac, 1 - frac), axis=2, keepdims=True
                )
            v += (mapped - v) * params["strength"]
        out[start : start + 64] = np.rint(v * 65535)
    return out
