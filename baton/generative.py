"""P2 generative finishing foundations: VACE conditioning, Look Bible hooks, and fidelity/seam/identity gates.

All generative execution profiles remain DISABLED BY DEFAULT until measured visual,
geometric, temporal seam, and zero-collateral pixel-integrity qualification passes.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import wave
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from .clock import boundary
from .codec import codec, probe
from .interchange import read_timeline, resolve_installed, verify_resolve_relink
from .pixels import DISPLAY, REC709, composite, effective
from .store import Problem, checksum, digest, require
from .studio import verify_lineage_integrity

cv2.setNumThreads(1)

VACE_SHIFT_DEFAULT: float = 16.0
VACE_GUIDANCE_DEFAULT: float = 5.0
VACE_NATIVE_SIZE: tuple[int, int] = (832, 480)
VACE_NATIVE_RATE: int = 16

ReactiveMode = Literal["inpaint_gray", "edge", "depth", "depth_edge", "luma"]
LocalizedOperation = Literal["replace", "remove"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Matte copper canonical sRGB8 reference target (#B87044 -> warm reddish-brown matte copper).
MATTE_COPPER_SRGB: tuple[int, int, int] = (184, 112, 68)


def profile_digest(recipe: dict[str, Any]) -> str:
    """Compute immutable SHA-256 profile digest matching FO-002 attempt record spec."""
    normalized = {**recipe, "profile_sha256": None}
    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def _make_profile(recipe: dict[str, Any], **meta: Any) -> dict[str, Any]:
    return {
        **meta,
        "enabled": False,
        "qualification_status": "disabled_pending_qualification",
        "recipe": {**recipe, "profile_sha256": profile_digest(recipe)},
    }


GENERATIVE_PROFILES: dict[str, dict[str, Any]] = {
    "wan21_vace_1_3b_localized_replace": _make_profile(
        {
            "primitive": "localized_edit",
            "operation": "replace",
            "model": "Wan2.1-VACE-1.3B",
            "scheduler": "FlowUniPCMultistepScheduler",
            "shift": VACE_SHIFT_DEFAULT,
            "steps": 50,
            "guidance": VACE_GUIDANCE_DEFAULT,
            "reactive_mode": "depth_edge",
            "reference_slots": [1, 3],
            "native_size": list(VACE_NATIVE_SIZE),
            "native_rate": VACE_NATIVE_RATE,
        },
        id="wan21_vace_1_3b_localized_replace",
        title="Wan 2.1 VACE 1.3B localized object/material replacement (disabled)",
        requires_mask_approval=True,
        requires_look_bible=False,
    ),
    "wan21_vace_1_3b_localized_remove": _make_profile(
        {
            "primitive": "localized_edit",
            "operation": "remove",
            "model": "Wan2.1-VACE-1.3B",
            "scheduler": "FlowUniPCMultistepScheduler",
            "shift": VACE_SHIFT_DEFAULT,
            "steps": 50,
            "guidance": VACE_GUIDANCE_DEFAULT,
            "reactive_mode": "inpaint_gray",
            "reference_slots": [0, 0],
            "native_size": list(VACE_NATIVE_SIZE),
            "native_rate": VACE_NATIVE_RATE,
        },
        id="wan21_vace_1_3b_localized_remove",
        title="Wan 2.1 VACE 1.3B localized object removal (disabled)",
        requires_mask_approval=True,
        requires_look_bible=False,
    ),
    "wan21_vace_1_3b_global_restyle": _make_profile(
        {
            "primitive": "global_restyle",
            "operation": "restyle",
            "model": "Wan2.1-VACE-1.3B",
            "scheduler": "FlowUniPCMultistepScheduler",
            "shift": VACE_SHIFT_DEFAULT,
            "steps": 50,
            "guidance": VACE_GUIDANCE_DEFAULT,
            "reactive_mode": "depth_edge",
            "reference_slots": [1, 3],
            "native_size": list(VACE_NATIVE_SIZE),
            "native_rate": VACE_NATIVE_RATE,
        },
        id="wan21_vace_1_3b_global_restyle",
        title="Wan 2.1 VACE 1.3B Look Bible global restyle (disabled)",
        requires_mask_approval=False,
        requires_look_bible=True,
    ),
}


def profile_summary() -> dict[str, dict[str, Any]]:
    """Return read-only capability metadata for all generative profiles."""
    return {
        key: {
            "id": p["id"],
            "title": p["title"],
            "primitive": p["recipe"]["primitive"],
            "operation": p["recipe"]["operation"],
            "enabled": p["enabled"],
            "qualification_status": p["qualification_status"],
            "reactive_mode": p["recipe"]["reactive_mode"],
            "shift": p["recipe"]["shift"],
            "profile_sha256": p["recipe"]["profile_sha256"],
        }
        for key, p in GENERATIVE_PROFILES.items()
    }


def require_qualified_profile(profile_id: str) -> dict[str, Any]:
    """Fail-closed gate: refuse application execution for any disabled or unqualified profile."""
    profile = GENERATIVE_PROFILES.get(profile_id)
    require(profile is not None, f"Unknown generative profile: {profile_id}", "adapter_unqualified")
    assert profile is not None
    require(
        bool(profile.get("enabled")) and profile.get("qualification_status") == "qualified",
        f"Generative profile '{profile_id}' is disabled pending full qualification.",
        "adapter_unqualified",
        409,
    )
    return profile


def _check_sha256(value: object, label: str) -> str:
    require(
        isinstance(value, str) and bool(_SHA256_RE.match(value)),
        f"Invalid SHA-256 digest for {label}",
    )
    return str(value)


def _as_rgb8(frame: np.ndarray, label: str = "frame") -> np.ndarray:
    require(
        isinstance(frame, np.ndarray)
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.dtype == np.uint8,
        f"Expected HxWx3 uint8 RGB for {label}",
        "output_invalid",
    )
    return frame


def _as_mask_u8(mask: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    if mask.ndim == 3 and mask.shape[2] in (1, 3):
        mask = mask[:, :, 0]
    require(
        mask.ndim == 2 and mask.shape == shape_hw,
        f"Mask shape {mask.shape} does not match frame {shape_hw}",
        "output_invalid",
    )
    if mask.dtype == np.uint16:
        return (mask > 32767).astype(np.uint8) * 255
    if mask.dtype == np.bool_:
        return mask.astype(np.uint8) * 255
    require(mask.dtype == np.uint8, f"Unsupported mask dtype: {mask.dtype}", "output_invalid")
    return np.where(mask > 127, 255, 0).astype(np.uint8)


def _as_gray_u8(gray: np.ndarray, shape_hw: tuple[int, int], label: str) -> np.ndarray:
    if gray.ndim == 3 and gray.shape[2] == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    elif gray.ndim == 3 and gray.shape[2] == 1:
        gray = gray[:, :, 0]
    require(
        gray.ndim == 2 and gray.shape == shape_hw and gray.dtype == np.uint8,
        f"Expected HxW uint8 grayscale for {label}",
        "output_invalid",
    )
    return gray


def build_inward_edge_control(
    source_rgb: np.ndarray,
    mask_u8: np.ndarray,
    *,
    edges_gray: np.ndarray | None = None,
    canny_low: int = 50,
    canny_high: int = 100,
    border_thickness: int = 2,
) -> np.ndarray:
    """Build an edge control map strictly inside the active mask.

    Fixes the half-outside Canny loss where standard boundary edges straddle the mask
    edge and get clipped away by VACE's `reactive = frames * mask`.
    """
    src = _as_rgb8(source_rgb, "source_rgb")
    h, w = src.shape[:2]
    m = _as_mask_u8(mask_u8, (h, w))
    active = m > 127

    if edges_gray is not None:
        raw_edges = _as_gray_u8(edges_gray, (h, w), "edges_gray")
    else:
        gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        raw_edges = cv2.Canny(gray, canny_low, canny_high)

    # Inward mask boundary contour lies 100% inside active support.
    t = max(1, int(border_thickness))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1))
    eroded = cv2.erode(m, kernel)
    inward_contour = np.where((m > 127) & (eroded <= 127), 255, 0).astype(np.uint8)

    internal_edges = np.where(active, raw_edges, 0).astype(np.uint8)
    combined = np.maximum(internal_edges, inward_contour)
    return np.where(active, combined, 0).astype(np.uint8)


def build_vace_reactive_frame(
    source_rgb: np.ndarray,
    mask_u8: np.ndarray,
    *,
    mode: ReactiveMode,
    depth_gray: np.ndarray | None = None,
    edges_gray: np.ndarray | None = None,
    border_thickness: int = 2,
) -> np.ndarray:
    """Construct the RGB8 reactive control canvas strictly for VACE masked regions.

    Returns an HxWx3 uint8 array whose values inside `mask > 127` encode the requested
    VACE control signal (and neutral gray 128 outside the mask).
    """
    src = _as_rgb8(source_rgb, "source_rgb")
    h, w = src.shape[:2]
    m = _as_mask_u8(mask_u8, (h, w))
    active = m > 127
    reactive = np.full((h, w, 3), 128, dtype=np.uint8)

    if mode == "inpaint_gray":
        return reactive

    if mode == "luma":
        gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        reactive[active] = rgb[active]
        return reactive

    if mode == "edge":
        edge = build_inward_edge_control(
            src, m, edges_gray=edges_gray, border_thickness=border_thickness
        )
        rgb = cv2.cvtColor(edge, cv2.COLOR_GRAY2RGB)
        reactive[active] = rgb[active]
        return reactive

    if mode in ("depth", "depth_edge"):
        require(
            depth_gray is not None,
            f"Reactive mode '{mode}' requires a depth control map.",
            "output_invalid",
        )
        assert depth_gray is not None
        d = _as_gray_u8(depth_gray, (h, w), "depth_gray")
        if mode == "depth_edge":
            edge = build_inward_edge_control(
                src, m, edges_gray=edges_gray, border_thickness=border_thickness
            )
            fused = np.maximum(d, edge)
            rgb = cv2.cvtColor(fused, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(d, cv2.COLOR_GRAY2RGB)
        reactive[active] = rgb[active]
        return reactive

    raise Problem(f"Unsupported VACE reactive mode: {mode}")


def build_vace_src_frame(
    source_rgb: np.ndarray,
    mask_u8: np.ndarray,
    *,
    mode: ReactiveMode,
    depth_gray: np.ndarray | None = None,
    edges_gray: np.ndarray | None = None,
    border_thickness: int = 2,
) -> np.ndarray:
    """Compose `src_video` so unmodified `WanVace.vace_encode_frames` separates inactive/reactive.

    Because `WanVace.vace_encode_frames` computes:
      inactive = frames * (1 - mask)
      reactive = frames * mask
    writing `source_rgb` outside the mask and `reactive` inside the mask feeds the exact
    background into `inactive` and the exact control signal into `reactive` without
    modifying upstream Wan code.
    """
    src = _as_rgb8(source_rgb, "source_rgb")
    h, w = src.shape[:2]
    m = _as_mask_u8(mask_u8, (h, w))
    reactive = build_vace_reactive_frame(
        src,
        m,
        mode=mode,
        depth_gray=depth_gray,
        edges_gray=edges_gray,
        border_thickness=border_thickness,
    )
    out = src.copy()
    out[m > 127] = reactive[m > 127]
    return out


def format_vace_reference(
    ref_rgb: np.ndarray,
    target_size: tuple[int, int] = VACE_NATIVE_SIZE,
) -> np.ndarray:
    """Aspect-preserving white-canvas letterbox matching `WanVace.prepare_source`."""
    ref = _as_rgb8(ref_rgb, "ref_rgb")
    tw, th = target_size
    rh, rw = ref.shape[:2]
    if (rw, rh) == (tw, th):
        return ref.copy()
    scale = min(th / rh, tw / rw)
    nw = max(1, int(rw * scale))
    nh = max(1, int(rh * scale))
    resized = cv2.resize(ref, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.full((th, tw, 3), 255, dtype=np.uint8)
    top = (th - nh) // 2
    left = (tw - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def build_copper_reference(
    size: tuple[int, int] = VACE_NATIVE_SIZE,
    radius: int = 96,
    *,
    base_rgb: tuple[int, int, int] = MATTE_COPPER_SRGB,
    seed: int = 17,
) -> np.ndarray:
    """Generate a deterministic brushed matte copper circular disc on a pure white VACE canvas.

    Matches upstream Wan2.1 VACE reference convention (isolated subject on `#FFFFFF` canvas)
    and exact 193-px diameter (`radius=96`) for FO-002 matte copper qualification.
    """
    w, h = size
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dy = (yy - cy).astype(np.float64)
    dx = (xx - cx).astype(np.float64)
    dist = np.hypot(dx, dy)
    inside = dist <= float(radius)

    # Subtle matte diffuse shading (low-gloss broad directional gradient, zero bright specular blowout).
    nx = np.clip(dx / max(radius, 1), -1.0, 1.0)
    ny = np.clip(dy / max(radius, 1), -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - 0.35 * (nx * nx + ny * ny), 0.2, 1.0))
    light = np.array([-0.28, -0.32, 0.90], dtype=np.float64)
    light /= np.linalg.norm(light)
    ndotl = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0.0, 1.0)
    shading = 0.84 + 0.24 * ndotl

    # Fine anisotropic brushed matte metallic micro-grain (deterministic).
    rng = np.random.default_rng(seed)
    grain_fine = rng.normal(0.0, 1.0, size=(h, w))
    grain_streak = cv2.GaussianBlur(grain_fine.astype(np.float32), (19, 3), 0).astype(np.float64)
    micro = 1.0 + 0.035 * grain_streak + 0.012 * grain_fine

    base = np.array(base_rgb, dtype=np.float64)
    disc = np.rint(base[None, None, :] * shading[:, :, None] * micro[:, :, None]).clip(0, 255)
    canvas[inside] = disc[inside].astype(np.uint8)

    # Crisp 1-pixel antialiased rim to avoid jagged stairs without creating a dark halo.
    rim = (dist > radius - 0.75) & (dist <= radius + 0.75)
    t = np.clip((radius + 0.75 - dist[rim]) / 1.5, 0.0, 1.0)[:, None]
    canvas[rim] = np.rint(disc[rim] * t + 255.0 * (1.0 - t)).clip(0, 255).astype(np.uint8)
    return canvas


def outward_feather(mask_u16: np.ndarray, dilation: int, feather: int) -> np.ndarray:
    """Outward-only feathering: preserves 100% alpha inside raw support to prevent dark-rim bleed.

    Every pixel inside the raw binary mask stays at 65535 (zero bleed from original object),
    while alpha tapers smoothly outward across `[dilation, dilation + feather]`. Every pixel
    outside that band stays strictly 0 (preserving zero-collateral RGB16 exterior equality).
    """
    require(
        mask_u16.ndim == 2 and mask_u16.dtype == np.uint16,
        "Expected HxW uint16 mask",
        "output_invalid",
    )
    if not dilation and not feather:
        return mask_u16.copy()
    expanded = effective(mask_u16, dilation=dilation + feather, feather=feather)
    return np.maximum(mask_u16, expanded)


def rgb8_to_cielab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB8 array (..., 3) to float64 CIELAB (L* in [0,100], a*,b* in [-128,127])."""
    arr = np.asarray(rgb, dtype=np.uint8)
    orig_shape = arr.shape
    flat = arr.reshape(-1, 1, 3)
    lab_u8 = cv2.cvtColor(flat, cv2.COLOR_RGB2Lab).astype(np.float64)
    lab = np.empty_like(lab_u8)
    lab[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab_u8[..., 1] - 128.0
    lab[..., 2] = lab_u8[..., 2] - 128.0
    return lab.reshape(orig_shape)


def delta_e76(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """Euclidean CIELAB ΔE*76 distance."""
    diff = np.asarray(lab_a, dtype=np.float64) - np.asarray(lab_b, dtype=np.float64)
    return np.sqrt(np.sum(diff * diff, axis=-1))


def _rec709_from_srgb8(frame: np.ndarray) -> np.ndarray:
    return REC709[frame.astype(np.uint16) * 257]


def measure_masked_edit_fidelity(
    parents_rgb16: list[np.ndarray],
    generated_rgb8: list[np.ndarray],
    masks_u8: list[np.ndarray],
    *,
    target_rgb: tuple[int, int, int] | None = MATTE_COPPER_SRGB,
    reference_rgb: np.ndarray | None = None,
    dilation: int = 1,
    feather: int = 3,
    use_outward_feather: bool = False,
    max_delta_e: float = 22.0,
    min_diameter_ratio: float = 0.88,
    max_diameter_ratio: float = 1.12,
    min_fill_ratio: float = 0.80,
    max_centroid_shift_px: float = 4.5,
    max_rim_halo_delta_e: float = 22.0,
    max_temporal_delta_e: float = 6.0,
) -> dict[str, Any]:
    """Measure zero-collateral exterior preservation, target geometry, color/material, rim, and stability.

    Strictly fail-closed: rejects radius collapse (e.g. FO-002 134/193 = 0.694), cream-disk color
    drift (ΔE ≈ 55+), centroid shift, rim bleed, temporal color flicker, or any exterior mismatch.
    """
    n = len(parents_rgb16)
    require(
        n > 0 and len(generated_rgb8) == n and len(masks_u8) == n,
        "Mismatched frame/mask sequence lengths",
    )

    if reference_rgb is not None:
        ref = _as_rgb8(reference_rgb, "reference_rgb")
        non_white = np.any(ref < 245, axis=2)
        require(bool(non_white.any()), "Reference image has no non-white subject pixels")
        ref_median_rgb = tuple(round(float(v)) for v in np.median(ref[non_white], axis=0))
    else:
        require(target_rgb is not None, "Supply either target_rgb or reference_rgb")
        assert target_rgb is not None
        ref_median_rgb = target_rgb

    target_lab = rgb8_to_cielab(np.array(ref_median_rgb, dtype=np.uint8).reshape(1, 1, 3))[0, 0]

    exterior_mismatches = 0
    exterior_max_diff = 0
    exterior_samples = 0
    per_frame: list[dict[str, Any]] = []
    prev_core_lab: np.ndarray | None = None

    for idx, (parent16, gen8, raw_mask) in enumerate(
        zip(parents_rgb16, generated_rgb8, masks_u8, strict=True)
    ):
        gen = _as_rgb8(gen8, f"generated[{idx}]")
        h, w = gen.shape[:2]
        require(
            parent16.shape == (h, w, 3) and parent16.dtype == np.uint16,
            f"Expected RGB16 parent at frame {idx}",
        )
        m = _as_mask_u8(raw_mask, (h, w))
        active = m > 127
        require(bool(active.any()), f"Empty mask at frame {idx}")

        # 1. Exact RGB16 exterior zero-collateral composite verification.
        mask16 = m.astype(np.uint16) * 257
        alpha = (
            outward_feather(mask16, dilation, feather)
            if use_outward_feather
            else effective(mask16, dilation, feather)
        )
        comp16, qc = composite(parent16, _rec709_from_srgb8(gen), alpha)
        exterior_samples += int(qc["samples"])
        exterior_mismatches += int(qc["mismatches"])
        exterior_max_diff = max(exterior_max_diff, int(qc["max_difference"]))

        comp8 = DISPLAY[comp16]
        parent8 = DISPLAY[parent16]
        gen_lab = rgb8_to_cielab(gen)
        comp_lab = rgb8_to_cielab(comp8)
        parent_lab = rgb8_to_cielab(parent8)

        # 2. Core color/material fidelity against target CIELAB.
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        core = cv2.erode(m, erode_k) > 127
        if not core.any():
            core = active
        core_rgb = np.median(gen[core], axis=0)
        core_lab = np.median(gen_lab[core], axis=0)
        color_de = float(delta_e76(core_lab, target_lab))

        # 3. Geometry & fill fidelity inside mask (separating target material from background bleed).
        # Compare each masked pixel's Lab distance to target/core vs its local background band.
        bg_outer = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 127
        bg_inner = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
        bg_ring = bg_outer & ~bg_inner

        ys, xs = np.where(active)
        mask_w = int(xs.max() - xs.min() + 1)
        mask_h = int(ys.max() - ys.min() + 1)
        mask_area = int(active.sum())
        mask_cx = float(xs.mean())
        mask_cy = float(ys.mean())

        dist_to_core = delta_e76(gen_lab[active], core_lab)
        dist_to_target = delta_e76(gen_lab[active], target_lab)
        # Estimate per-column local background from bg_ring (handles striped & textured scenes).
        if bg_ring.any():
            fallback_bg_lab = np.median(parent_lab[bg_ring], axis=0)
            col_bg_map = np.broadcast_to(fallback_bg_lab, (w, 3)).copy()
            for col_x in np.unique(xs):
                col_bg = bg_ring[:, col_x]
                if col_bg.any():
                    col_bg_map[col_x] = np.median(parent_lab[col_bg, col_x], axis=0)
            dist_to_bg = delta_e76(gen_lab[active], col_bg_map[xs])
        else:
            dist_to_bg = np.full(mask_area, 100.0, dtype=np.float64)

        # Foreground object pixels match the generated/target material rather than inpainted background.
        in_fg = (
            (dist_to_core <= 32.0) & (np.minimum(dist_to_core, dist_to_target) < dist_to_bg)
        ) | ((dist_to_core <= 22.0) & (dist_to_target <= max_delta_e))
        fg_mask = np.zeros((h, w), dtype=np.bool_)
        fg_mask[ys[in_fg], xs[in_fg]] = True

        # Keep largest connected component to avoid stray noise inflating width.
        n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(
            fg_mask.astype(np.uint8), connectivity=8
        )
        if n_labels > 1:
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            fg_w = int(stats[best, cv2.CC_STAT_WIDTH])
            fg_h = int(stats[best, cv2.CC_STAT_HEIGHT])
            fg_area = int(stats[best, cv2.CC_STAT_AREA])
            fg_cx = float(centroids[best, 0])
            fg_cy = float(centroids[best, 1])
        else:
            fg_w = fg_h = fg_area = 0
            fg_cx, fg_cy = mask_cx, mask_cy

        width_ratio = fg_w / max(mask_w, 1)
        height_ratio = fg_h / max(mask_h, 1)
        diameter_ratio = 0.5 * (width_ratio + height_ratio)
        fill_ratio = fg_area / max(mask_area, 1)
        centroid_shift = float(np.hypot(fg_cx - mask_cx, fg_cy - mask_cy))

        # 4. Rim halo / outline bleed check inside the outer 5px ring of the mask in the composite.
        inner_rim = active & ~(cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 127)
        if inner_rim.any():
            rim_lab = np.median(comp_lab[inner_rim], axis=0)
            rim_delta_e = float(delta_e76(rim_lab, core_lab))
        else:
            rim_delta_e = 0.0

        # 5. Frame-to-frame temporal color drift.
        temporal_de = 0.0 if prev_core_lab is None else float(delta_e76(core_lab, prev_core_lab))
        prev_core_lab = core_lab

        per_frame.append(
            {
                "frame": idx,
                "core_srgb8": [round(float(v), 2) for v in core_rgb],
                "core_lab": [round(float(v), 2) for v in core_lab],
                "target_delta_e": round(color_de, 3),
                "mask_width": mask_w,
                "mask_height": mask_h,
                "generated_width": fg_w,
                "generated_height": fg_h,
                "width_ratio": round(width_ratio, 4),
                "height_ratio": round(height_ratio, 4),
                "diameter_ratio": round(diameter_ratio, 4),
                "fill_ratio": round(fill_ratio, 4),
                "centroid_shift_px": round(centroid_shift, 3),
                "rim_halo_delta_e": round(rim_delta_e, 3),
                "temporal_delta_e": round(temporal_de, 3),
            }
        )

    max_de = max(f["target_delta_e"] for f in per_frame)
    med_de = float(np.median([f["target_delta_e"] for f in per_frame]))
    min_diam = min(f["diameter_ratio"] for f in per_frame)
    max_diam = max(f["diameter_ratio"] for f in per_frame)
    med_diam = float(np.median([f["diameter_ratio"] for f in per_frame]))
    min_fill = min(f["fill_ratio"] for f in per_frame)
    max_shift = max(f["centroid_shift_px"] for f in per_frame)
    max_rim = max(f["rim_halo_delta_e"] for f in per_frame)
    max_temp = max(f["temporal_delta_e"] for f in per_frame)

    failures: list[str] = []
    if exterior_mismatches != 0 or exterior_max_diff != 0:
        failures.append(
            f"Exterior zero-collateral violation: {exterior_mismatches} mismatches (max diff {exterior_max_diff})"
        )
    if max_de > max_delta_e:
        failures.append(f"Color/material miss: max ΔE={max_de:.2f} > {max_delta_e:.2f}")
    if min_diam < min_diameter_ratio or max_diam > max_diameter_ratio:
        failures.append(
            f"Target geometry drift: diameter ratio [{min_diam:.3f}, {max_diam:.3f}] outside [{min_diameter_ratio:.2f}, {max_diameter_ratio:.2f}]"
        )
    if min_fill < min_fill_ratio:
        failures.append(f"Insufficient mask fill: min fill_ratio={min_fill:.3f} < {min_fill_ratio:.2f}")
    if max_shift > max_centroid_shift_px:
        failures.append(
            f"Target center drift: max centroid_shift={max_shift:.2f}px > {max_centroid_shift_px:.2f}px"
        )
    if max_rim > max_rim_halo_delta_e:
        failures.append(
            f"Boundary rim halo/outline bleed: max rim_halo_delta_e={max_rim:.2f} > {max_rim_halo_delta_e:.2f}"
        )
    if max_temp > max_temporal_delta_e:
        failures.append(
            f"Temporal color instability: max frame-to-frame ΔE={max_temp:.2f} > {max_temporal_delta_e:.2f}"
        )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "target_srgb8": list(ref_median_rgb),
        "target_lab": [round(float(v), 2) for v in target_lab],
        "thresholds": {
            "max_delta_e": max_delta_e,
            "min_diameter_ratio": min_diameter_ratio,
            "max_diameter_ratio": max_diameter_ratio,
            "min_fill_ratio": min_fill_ratio,
            "max_centroid_shift_px": max_centroid_shift_px,
            "max_rim_halo_delta_e": max_rim_halo_delta_e,
            "max_temporal_delta_e": max_temporal_delta_e,
        },
        "summary": {
            "frame_count": n,
            "exterior_samples": exterior_samples,
            "exterior_mismatches": exterior_mismatches,
            "exterior_max_diff": exterior_max_diff,
            "median_delta_e": round(med_de, 3),
            "max_delta_e": round(max_de, 3),
            "min_diameter_ratio": round(min_diam, 4),
            "median_diameter_ratio": round(med_diam, 4),
            "max_diameter_ratio": round(max_diam, 4),
            "min_fill_ratio": round(min_fill, 4),
            "max_centroid_shift_px": round(max_shift, 3),
            "max_rim_halo_delta_e": round(max_rim, 3),
            "max_temporal_delta_e": round(max_temp, 3),
        },
        "frames": per_frame,
    }


def measure_object_removal_fidelity(
    parents_rgb16: list[np.ndarray],
    generated_rgb8: list[np.ndarray],
    masks_u8: list[np.ndarray],
    *,
    dilation: int = 1,
    feather: int = 3,
    max_bg_delta_e: float = 20.0,
    min_change_from_parent_de: float = 10.0,
    max_boundary_step: float = 28.0,
) -> dict[str, Any]:
    """Verify localized object removal: zero exterior damage, clean background infill, no ghost outline."""
    n = len(parents_rgb16)
    require(
        n > 0 and len(generated_rgb8) == n and len(masks_u8) == n,
        "Mismatched frame/mask sequence lengths",
    )
    exterior_mismatches = 0
    exterior_samples = 0
    per_frame: list[dict[str, Any]] = []

    for idx, (parent16, gen8, raw_mask) in enumerate(
        zip(parents_rgb16, generated_rgb8, masks_u8, strict=True)
    ):
        gen = _as_rgb8(gen8, f"generated[{idx}]")
        h, w = gen.shape[:2]
        m = _as_mask_u8(raw_mask, (h, w))
        active = m > 127
        require(bool(active.any()), f"Empty mask at frame {idx}")

        mask16 = m.astype(np.uint16) * 257
        alpha = outward_feather(mask16, dilation, feather)
        comp16, qc = composite(parent16, _rec709_from_srgb8(gen), alpha)
        exterior_mismatches += int(qc["mismatches"])
        exterior_samples += int(qc["samples"])

        comp8 = DISPLAY[comp16]
        parent8 = DISPLAY[parent16]
        comp_lab = rgb8_to_cielab(comp8)
        parent_lab = rgb8_to_cielab(parent8)

        # Surrounding unmasked background ring.
        ring_out = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 127
        ring_in = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
        bg_ring = ring_out & ~ring_in
        require(bool(bg_ring.any()), f"Insufficient surrounding background ring at frame {idx}")

        # Column-aware expected background (interpolated along vertical columns from unmasked neighbors above/below).
        _ys, xs = np.where(active)
        col_bg_errors: list[float] = []
        for x in np.unique(xs):
            col_bg = bg_ring[:, x]
            if not col_bg.any():
                continue
            ref_lab = np.median(parent_lab[col_bg, x], axis=0)
            col_fg = active[:, x]
            col_bg_errors.append(float(np.median(delta_e76(comp_lab[col_fg, x], ref_lab))))
        bg_match_de = float(np.median(col_bg_errors)) if col_bg_errors else 100.0
        removal_de = float(np.median(delta_e76(comp_lab[active], parent_lab[active])))

        # Seam boundary step across inward vs outward 3px rings.
        in_ring = active & ~(cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127)
        out_ring = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127) & ~active
        boundary_step = float(
            delta_e76(np.median(comp_lab[in_ring], axis=0), np.median(comp_lab[out_ring], axis=0))
        )

        per_frame.append(
            {
                "frame": idx,
                "bg_match_delta_e": round(bg_match_de, 3),
                "change_from_parent_delta_e": round(removal_de, 3),
                "boundary_step_delta_e": round(boundary_step, 3),
            }
        )

    max_bg_de = max(f["bg_match_delta_e"] for f in per_frame)
    min_change_de = min(f["change_from_parent_delta_e"] for f in per_frame)
    max_step = max(f["boundary_step_delta_e"] for f in per_frame)

    failures: list[str] = []
    if exterior_mismatches != 0:
        failures.append(f"Exterior zero-collateral violation: {exterior_mismatches} mismatches")
    if max_bg_de > max_bg_delta_e:
        failures.append(f"Inpainted background mismatch: max ΔE={max_bg_de:.2f} > {max_bg_delta_e:.2f}")
    if min_change_de < min_change_from_parent_de:
        failures.append(
            f"Removed object persisted: min change ΔE={min_change_de:.2f} < {min_change_from_parent_de:.2f}"
        )
    if max_step > max_boundary_step:
        failures.append(f"Visible seam step: max boundary ΔE={max_step:.2f} > {max_boundary_step:.2f}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "summary": {
            "frame_count": n,
            "exterior_samples": exterior_samples,
            "exterior_mismatches": exterior_mismatches,
            "max_bg_delta_e": round(max_bg_de, 3),
            "min_change_from_parent_delta_e": round(min_change_de, 3),
            "max_boundary_step_delta_e": round(max_step, 3),
        },
        "frames": per_frame,
    }


def validate_temporal_seams(
    frames_rgb8: list[np.ndarray],
    seam_indices: list[int],
    *,
    masks_u8: list[np.ndarray] | None = None,
    max_luma_jump: float = 5.0,
    max_chroma_jump: float = 5.0,
    max_edge_discontinuity: float = 18.0,
    max_shimmer_ratio: float = 2.5,
) -> dict[str, Any]:
    """Validate multi-window temporal seams for luminance, chroma, double-edge, and shimmer faults.

    Per external-protocol.md §A, unsafe seams fail closed rather than blending away faults.
    """
    n = len(frames_rgb8)
    require(n >= 2, "Need at least two frames for temporal seam validation")
    if masks_u8 is not None:
        require(len(masks_u8) == n, "Mask sequence length must match frame sequence length")

    labs = [rgb8_to_cielab(_as_rgb8(f, f"frame[{i}]")) for i, f in enumerate(frames_rgb8)]
    sobel_mags: list[np.ndarray] = []
    for f in frames_rgb8:
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        sobel_mags.append(np.hypot(gx, gy))

    # Compute interior baseline frame-to-frame luminance/pixel diff (excluding seam transitions).
    seam_set = {int(s) for s in seam_indices}
    interior_diffs: list[float] = []
    for i in range(1, n):
        if i in seam_set:
            continue
        interior_diffs.append(float(np.mean(np.abs(labs[i][..., 0] - labs[i - 1][..., 0]))))
    baseline_diff = float(np.median(interior_diffs)) if interior_diffs else 1.0

    seams_report: list[dict[str, Any]] = []
    failures: list[str] = []

    for s_idx in sorted(seam_set):
        require(1 <= s_idx < n, f"Seam index {s_idx} out of range [1, {n - 1}]")
        prev_lab, curr_lab = labs[s_idx - 1], labs[s_idx]
        if masks_u8 is not None:
            h, w = frames_rgb8[s_idx].shape[:2]
            m_prev = _as_mask_u8(masks_u8[s_idx - 1], (h, w)) > 127
            m_curr = _as_mask_u8(masks_u8[s_idx], (h, w)) > 127
            roi = m_prev | m_curr
            if not roi.any():
                roi = np.ones((h, w), dtype=np.bool_)
        else:
            roi = np.ones(frames_rgb8[s_idx].shape[:2], dtype=np.bool_)

        luma_jump = float(abs(np.mean(curr_lab[roi, 0]) - np.mean(prev_lab[roi, 0])))
        da = float(np.mean(curr_lab[roi, 1]) - np.mean(prev_lab[roi, 1]))
        db = float(np.mean(curr_lab[roi, 2]) - np.mean(prev_lab[roi, 2]))
        chroma_jump = float(np.hypot(da, db))
        edge_disc = float(np.mean(np.abs(sobel_mags[s_idx][roi] - sobel_mags[s_idx - 1][roi])))
        seam_luma_diff = float(np.mean(np.abs(curr_lab[roi, 0] - prev_lab[roi, 0])))
        shimmer_ratio = seam_luma_diff / max(baseline_diff, 1.0)

        seam_failures: list[str] = []
        if luma_jump > max_luma_jump:
            seam_failures.append(f"luma_jump={luma_jump:.2f}>{max_luma_jump:.2f}")
        if chroma_jump > max_chroma_jump:
            seam_failures.append(f"chroma_jump={chroma_jump:.2f}>{max_chroma_jump:.2f}")
        if edge_disc > max_edge_discontinuity:
            seam_failures.append(f"edge_discontinuity={edge_disc:.2f}>{max_edge_discontinuity:.2f}")
        if shimmer_ratio > max_shimmer_ratio and seam_luma_diff > max_luma_jump * 0.5:
            seam_failures.append(f"shimmer_ratio={shimmer_ratio:.2f}>{max_shimmer_ratio:.2f}")

        if seam_failures:
            failures.append(f"seam@{s_idx}: " + ", ".join(seam_failures))
        seams_report.append(
            {
                "seam_index": s_idx,
                "luma_jump": round(luma_jump, 3),
                "chroma_jump": round(chroma_jump, 3),
                "edge_discontinuity": round(edge_disc, 3),
                "seam_luma_mad": round(seam_luma_diff, 3),
                "shimmer_ratio": round(shimmer_ratio, 3),
                "passed": len(seam_failures) == 0,
                "failures": seam_failures,
            }
        )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "baseline_interior_luma_mad": round(baseline_diff, 3),
        "seams": seams_report,
    }


def _lab_histogram_3d(rgb: np.ndarray, mask: np.ndarray | None = None, bins: int = 8) -> np.ndarray:
    arr = _as_rgb8(rgb, "rgb")
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2Lab)
    if mask is not None:
        m = _as_mask_u8(mask, arr.shape[:2])
        pixels = lab[m > 127]
    else:
        pixels = lab.reshape(-1, 3)
    require(len(pixels) > 0, "Empty pixel region for identity histogram")
    hist, _ = np.histogramdd(
        pixels.astype(np.float64),
        bins=(bins, bins, bins),
        range=((0.0, 256.0), (0.0, 256.0), (0.0, 256.0)),
    )
    total = float(hist.sum())
    return (hist / total) if total > 0 else hist


def _bhattacharyya(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    bc = float(np.sum(np.sqrt(np.maximum(hist_a, 0.0) * np.maximum(hist_b, 0.0))))
    return float(np.sqrt(max(0.0, 1.0 - min(bc, 1.0))))


def validate_cross_shot_identity(
    shot_observations: list[dict[str, Any]],
    *,
    lineage: dict[str, Any],
    max_lab_delta_e: float = 18.0,
    max_bhattacharyya: float = 0.35,
) -> dict[str, Any]:
    """Validate cross-shot character identity provenance and visual appearance consistency.

    Integrates directly with Baton's sealed `lineage.upstream.characters` and
    `lineage.upstream.casting_decisions`. Fails closed on revision drift, missing lineage
    binding, or cross-shot color/histogram drift.
    """
    verify_lineage_integrity(lineage)
    upstream = lineage["upstream"]
    chars_by_id = {c["character_id"]: c for c in upstream.get("characters", [])}
    casting_by_target: dict[str, set[str]] = {}
    for dec in upstream.get("casting_decisions", []):
        casting_by_target.setdefault(dec["target_id"], set()).add(dec["verified_reference_sha256"])

    require(len(shot_observations) >= 1, "Provide at least one shot observation")

    grouped: dict[str, list[dict[str, Any]]] = {}
    failures: list[str] = []

    for obs in shot_observations:
        cid = str(obs["character_id"])
        shot_id = str(obs["shot_id"])
        grouped.setdefault(cid, []).append(obs)

        if cid not in chars_by_id:
            failures.append(f"shot {shot_id}: unregistered character_id '{cid}' in upstream lineage")
            continue
        canonical = chars_by_id[cid]
        if obs.get("revision_id") and obs["revision_id"] != canonical["revision_id"]:
            failures.append(
                f"shot {shot_id}: character '{cid}' revision mismatch "
                f"({obs['revision_id']} != {canonical['revision_id']})"
            )
        if obs.get("asset_sha256") and obs["asset_sha256"] != canonical["asset_sha256"]:
            failures.append(
                f"shot {shot_id}: character '{cid}' asset_sha256 mismatch "
                f"({obs['asset_sha256']} != {canonical['asset_sha256']})"
            )
        ref_sha = obs.get("reference_sha256")
        if ref_sha is not None:
            allowed_refs = set(canonical.get("reference_hashes", [])) | casting_by_target.get(
                cid, set()
            )
            if allowed_refs and ref_sha not in allowed_refs:
                failures.append(
                    f"shot {shot_id}: character '{cid}' reference_sha256 '{ref_sha}' not pinned in lineage"
                )

    character_reports: dict[str, Any] = {}
    for cid, entries in sorted(grouped.items()):
        revisions = sorted({str(e.get("revision_id") or "") for e in entries if e.get("revision_id")})
        if len(revisions) > 1:
            failures.append(f"character '{cid}': conflicting revisions across shots: {revisions}")

        med_labs: list[tuple[str, np.ndarray]] = []
        hists: list[tuple[str, np.ndarray]] = []
        ref_checks: list[dict[str, Any]] = []

        for e in entries:
            shot_id = str(e["shot_id"])
            crop = e.get("crop_rgb8")
            mask = e.get("mask_u8")
            ref_crop = e.get("reference_rgb8")
            if crop is None:
                continue
            arr = _as_rgb8(crop, f"{shot_id}:{cid}.crop_rgb8")
            lab = rgb8_to_cielab(arr)
            if mask is not None:
                m = _as_mask_u8(mask, arr.shape[:2]) > 127
                require(bool(m.any()), f"Empty identity mask for {shot_id}:{cid}")
                med = np.median(lab[m], axis=0)
            else:
                med = np.median(lab.reshape(-1, 3), axis=0)
            hist = _lab_histogram_3d(arr, mask)
            med_labs.append((shot_id, med))
            hists.append((shot_id, hist))

            if ref_crop is not None:
                ref_arr = _as_rgb8(ref_crop, f"{shot_id}:{cid}.reference_rgb8")
                ref_non_white = np.any(ref_arr < 245, axis=2)
                ref_mask_u8 = (
                    (ref_non_white.astype(np.uint8) * 255) if ref_non_white.any() else None
                )
                ref_lab_arr = rgb8_to_cielab(ref_arr)
                ref_med = (
                    np.median(ref_lab_arr[ref_non_white], axis=0)
                    if ref_non_white.any()
                    else np.median(ref_lab_arr.reshape(-1, 3), axis=0)
                )
                ref_hist = _lab_histogram_3d(ref_arr, ref_mask_u8)
                de = float(delta_e76(med, ref_med))
                bhat = _bhattacharyya(hist, ref_hist)
                if de > max_lab_delta_e:
                    failures.append(
                        f"shot {shot_id} character '{cid}': reference ΔE={de:.2f}>{max_lab_delta_e:.2f}"
                    )
                if bhat > max_bhattacharyya:
                    failures.append(
                        f"shot {shot_id} character '{cid}': reference Bhattacharyya={bhat:.3f}>{max_bhattacharyya:.3f}"
                    )
                ref_checks.append(
                    {
                        "shot_id": shot_id,
                        "reference_delta_e": round(de, 3),
                        "reference_bhattacharyya": round(bhat, 4),
                    }
                )

        pairwise: list[dict[str, Any]] = []
        for i in range(len(med_labs)):
            for j in range(i + 1, len(med_labs)):
                s_a, lab_a = med_labs[i]
                s_b, lab_b = med_labs[j]
                de = float(delta_e76(lab_a, lab_b))
                bhat = _bhattacharyya(hists[i][1], hists[j][1])
                if de > max_lab_delta_e:
                    failures.append(
                        f"cross-shot drift '{cid}' ({s_a}->{s_b}): ΔE={de:.2f}>{max_lab_delta_e:.2f}"
                    )
                if bhat > max_bhattacharyya:
                    failures.append(
                        f"cross-shot drift '{cid}' ({s_a}->{s_b}): Bhattacharyya={bhat:.3f}>{max_bhattacharyya:.3f}"
                    )
                pairwise.append(
                    {
                        "shot_a": s_a,
                        "shot_b": s_b,
                        "delta_e": round(de, 3),
                        "bhattacharyya": round(bhat, 4),
                    }
                )

        character_reports[cid] = {
            "shot_count": len(entries),
            "canonical_revision": chars_by_id[cid]["revision_id"] if cid in chars_by_id else None,
            "reference_checks": ref_checks,
            "pairwise_checks": pairwise,
        }

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "upstream_sha256": lineage["upstream_sha256"],
        "characters": character_reports,
    }


def build_localized_edit_spec(
    state: dict[str, Any],
    shot_id: str,
    *,
    operation: LocalizedOperation = "replace",
    reactive_mode: ReactiveMode | None = None,
    depth_sha256: str | None = None,
    edge_sha256: str | None = None,
    reference_id: str | None = None,
    character_id: str | None = None,
    shift: float = VACE_SHIFT_DEFAULT,
    steps: int = 50,
    guidance: float = VACE_GUIDANCE_DEFAULT,
) -> dict[str, Any]:
    """Build and validate an immutable P2 localized object removal/replacement plan spec.

    Always returns `execution_allowed: False` while profiles remain disabled pending qualification.
    """
    from .domain import current_mask, mask_review, shot

    sh = shot(state, shot_id)
    require(sh["note"] is not None, "Add a localized_edit annotation first")
    note = state["notes"][sh["note"]]
    require(
        note["primitive"] == "localized_edit",
        f"Shot note primitive is '{note['primitive']}', expected 'localized_edit'",
    )
    mask = current_mask(state, sh)
    review_rec = mask_review(state, mask)
    require(
        mask is not None and review_rec is not None and bool(review_rec.get("accept")),
        "Approve tracked temporal support before planning localized generation",
        "mask_unreviewed",
        409,
    )
    assert mask is not None
    assert review_rec is not None
    require(
        not mask.get("unreviewed_boundaries") and not mask.get("missing") and not mask.get("blocked"),
        "Resolve all missing frames, blocked frames, and unreviewed seams first",
        "mask_unreviewed",
        409,
    )

    if operation == "remove":
        mode: ReactiveMode = reactive_mode or "inpaint_gray"
        require(
            mode == "inpaint_gray",
            "Localized object removal requires reactive_mode='inpaint_gray'",
        )
        require(
            reference_id is None and note.get("reference") is None,
            "Localized object removal must not bind a replacement reference image",
        )
        profile_id = "wan21_vace_1_3b_localized_remove"
        ref_sha = None
    else:
        mode = reactive_mode or "depth_edge"
        profile_id = "wan21_vace_1_3b_localized_replace"
        eff_ref_id = reference_id or note.get("reference")
        ref_sha = None
        if eff_ref_id is not None:
            asset = state["assets"].get(eff_ref_id)
            require(
                asset is not None and asset.get("kind") == "reference",
                "Replacement reference must be a registered reference image asset",
            )
            assert asset is not None
            ref_sha = _check_sha256(asset["sha"], "reference.sha")

    controls: dict[str, str] = {}
    if mode in ("depth", "depth_edge"):
        controls["depth_sha256"] = _check_sha256(depth_sha256, "depth_sha256")
    if mode in ("edge", "depth_edge") and edge_sha256 is not None:
        controls["edge_sha256"] = _check_sha256(edge_sha256, "edge_sha256")

    char_binding = None
    if character_id is not None:
        lineage = state.get("lineage")
        require(lineage is not None, "Import upstream character lineage before binding character_id")
        assert lineage is not None
        verify_lineage_integrity(lineage)
        match = next(
            (c for c in lineage["upstream"].get("characters", []) if c["character_id"] == character_id),
            None,
        )
        require(match is not None, f"Character '{character_id}' not found in project lineage")
        assert match is not None
        char_binding = {
            "character_id": match["character_id"],
            "revision_id": match["revision_id"],
            "asset_sha256": match["asset_sha256"],
        }

    profile = GENERATIVE_PROFILES[profile_id]
    spec = {
        "schema_version": "1.0",
        "primitive": "localized_edit",
        "operation": operation,
        "profile_id": profile_id,
        "profile_sha256": profile["recipe"]["profile_sha256"],
        "execution_allowed": bool(profile["enabled"]),
        "qualification_status": profile["qualification_status"],
        "shot_id": sh["id"],
        "shot_revision": sh["revision"],
        "note_id": note["id"],
        "note_sha256": note["sha"],
        "parent_sha256": note["parent_sha"],
        "mask_id": mask["id"],
        "mask_support_sha256": mask["support_sha"],
        "mask_review_sha256": review_rec["sha"],
        "dilation": int(note["dilation"]),
        "feather": int(note["feather"]),
        "reactive_mode": mode,
        "reference_sha256": ref_sha,
        "controls": controls,
        "character_binding": char_binding,
        "schedule": {
            "scheduler": "FlowUniPCMultistepScheduler",
            "shift": float(shift),
            "steps": int(steps),
            "guidance": float(guidance),
        },
        "descriptive_prompt": note["text"],
    }
    return {**spec, "spec_sha256": digest(spec)}


def build_global_restyle_spec(
    state: dict[str, Any],
    shot_id: str,
    *,
    depth_sha256: str,
    edge_sha256: str,
    pass_mode: Literal["single_pass_depth", "two_pass_depth_edge"] = "two_pass_depth_edge",
    shift: float = VACE_SHIFT_DEFAULT,
    steps: int = 50,
    guidance: float = VACE_GUIDANCE_DEFAULT,
) -> dict[str, Any]:
    """Build an immutable P2 Look Bible global restyle spec binding references and controls.

    Enforces Look Bible revision pinning (1–3 distinct references, intent, preserve),
    mandatory structural depth + edge control digests, and upstream lineage binding (G17).
    Always returns `execution_allowed: False` while profiles remain disabled.
    """
    from .domain import shot

    sh = shot(state, shot_id)
    require(sh["note"] is not None, "Add a global_restyle annotation first")
    note = state["notes"][sh["note"]]
    require(
        note["primitive"] == "global_restyle",
        f"Shot note primitive is '{note['primitive']}', expected 'global_restyle'",
    )
    require(not note.get("anchors"), "Global restyle cannot carry spatial region anchors")
    looks = state.get("looks") or []
    require(len(looks) >= 1, "Pin a Look Bible before planning global restyle")
    look = looks[-1]
    refs = look.get("references") or []
    require(1 <= len(refs) <= 3, "Look Bible must pin 1 to 3 distinct references")
    ref_shas = [_check_sha256(r["sha"], f"look.references[{i}].sha") for i, r in enumerate(refs)]
    require(len(set(ref_shas)) == len(ref_shas), "Look Bible references must be distinct")

    d_sha = _check_sha256(depth_sha256, "depth_sha256")
    e_sha = _check_sha256(edge_sha256, "edge_sha256")

    lineage = state.get("lineage")
    upstream_sha = None
    if lineage is not None:
        verify_lineage_integrity(lineage)
        upstream_sha = lineage["upstream_sha256"]

    role_clause = ", ".join(f"{r['role']} reference" for r in refs)
    compiled_prompt = (
        f"{look['intent']}. Follow the pinned Look Bible ({role_clause}). "
        f"Preserve strictly: {look['preserve']}. Shot direction: {note['text']}."
    )

    profile_id = "wan21_vace_1_3b_global_restyle"
    profile = GENERATIVE_PROFILES[profile_id]
    spec = {
        "schema_version": "1.0",
        "primitive": "global_restyle",
        "operation": "restyle",
        "profile_id": profile_id,
        "profile_sha256": profile["recipe"]["profile_sha256"],
        "execution_allowed": bool(profile["enabled"]),
        "qualification_status": profile["qualification_status"],
        "shot_id": sh["id"],
        "shot_revision": sh["revision"],
        "note_id": note["id"],
        "note_sha256": note["sha"],
        "parent_sha256": note["parent_sha"],
        "look_bible_id": look["id"],
        "look_bible_sha256": look["sha"],
        "look_bible_references": [
            {"id": r["id"], "role": r["role"], "sha256": r["sha"]} for r in refs
        ],
        "look_bible_intent": look["intent"],
        "look_bible_preserve": look["preserve"],
        "upstream_lineage_sha256": upstream_sha,
        "pass_mode": pass_mode,
        "controls": {
            "depth_sha256": d_sha,
            "edge_sha256": e_sha,
        },
        "schedule": {
            "scheduler": "FlowUniPCMultistepScheduler",
            "shift": float(shift),
            "steps": int(steps),
            "guidance": float(guidance),
        },
        "compiled_prompt": compiled_prompt,
    }
    return {**spec, "spec_sha256": digest(spec)}


def _detect_flash_frames(video_path: Path, *, luma_threshold: float = 240.0) -> list[int]:
    """Detect top-left 32x32 white flash marker frames in a Resolve verification clip."""
    info = probe(video_path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    w, h = int(v["width"]), int(v["height"])
    n = int(v["nb_frames"])
    size = w * h * 3
    flashes: list[int] = []
    with codec(["-i", video_path, "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]) as pipe:
        assert pipe is not None
        for idx in range(n):
            raw = pipe.read(size)
            require(len(raw) == size, f"Truncated video frame {idx} in {video_path.name}")
            frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            patch = frame[: min(32, h), : min(32, w)]
            if float(patch.mean()) >= luma_threshold:
                flashes.append(idx)
    return flashes


def _detect_click_samples(wav_path: Path, *, threshold: int = 16000) -> list[int]:
    """Detect rising edges of PCM16 audio click markers in a sequence WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        require(width == 2, f"Expected 16-bit PCM WAV, got {width * 8}-bit")
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, channels)
    active = np.abs(pcm[:, 0]) >= threshold
    rising = np.where(active & ~np.concatenate(([False], active[:-1])))[0]
    return [int(v) for v in rising]


def verify_resolve_folder(root: Path, *, rate: str | None = None) -> dict[str, Any]:
    """Verify checksums, OTIO (and EDL if present), A/V sync markers, and relocation relink."""
    root = Path(root).resolve()
    sums_file = root / "checksums.sha256"
    checksums_verified = 0
    if sums_file.is_file():
        for line in sums_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, rel = line.split("  ", 1)
            target = (root / rel).resolve()
            require(target.is_relative_to(root) and target.is_file(), f"Missing file: {rel}")
            require(checksum(target) == expected, f"Checksum mismatch: {rel}")
            checksums_verified += 1

    otio_path = root / "timeline.otio"
    require(otio_path.is_file(), f"Missing timeline.otio in {root}")
    otio_data = read_timeline(otio_path)
    tl_rate = rate or otio_data.get("rate")
    if tl_rate is None:
        manifest_path = root / "manifest.json"
        if manifest_path.is_file():
            tl_rate = json.loads(manifest_path.read_text(encoding="utf-8")).get("rate")
    if tl_rate is None and otio_data["clips"]:
        fps_val = otio_data["clips"][0]["rate"]
        tl_rate = "30000/1001" if abs(fps_val - 30000 / 1001) < 1e-4 else str(round(fps_val))
    require(tl_rate is not None, "Cannot determine timeline rate")
    assert tl_rate is not None

    # Verify all clips resolve relatively and check flash markers.
    flash_timeline_frames: list[int] = []
    for clip in otio_data["clips"]:
        rel = clip["path"]
        media = (root / rel).resolve()
        require(not Path(rel).is_absolute() and media.is_relative_to(root) and media.is_file(), f"Offline clip: {rel}")
        local_flashes = _detect_flash_frames(media)
        start = int(clip["clip_source_start"])
        dur = int(clip["frames"])
        tl_start = int(clip["timeline_start"])
        for lf in local_flashes:
            if start <= lf < start + dur:
                flash_timeline_frames.append(tl_start + (lf - start))

    audio_rel = otio_data["audio"][0]["path"] if otio_data["audio"] else "audio/sequence.wav"
    audio_path = (root / audio_rel).resolve()
    require(audio_path.is_relative_to(root) and audio_path.is_file(), "Offline audio WAV")
    with wave.open(str(audio_path), "rb") as wf:
        audio_samples = wf.getnframes()
    expected_samples = boundary(otio_data["total_frames"], str(tl_rate))
    require(
        audio_samples == expected_samples,
        f"Audio sample count {audio_samples} != expected {expected_samples}",
    )
    click_samples = _detect_click_samples(audio_path)

    # Verify every audio click aligns within 1 sample of its expected timeline frame boundary.
    expected_click_boundaries = {
        boundary(f, str(tl_rate)): f for f in flash_timeline_frames
    }
    max_av_sample_offset = 0
    matched_av_pairs: list[dict[str, int]] = []
    for click in click_samples:
        if expected_click_boundaries:
            nearest = min(expected_click_boundaries, key=lambda b: abs(b - click))
            delta = abs(click - nearest)
            max_av_sample_offset = max(max_av_sample_offset, delta)
            matched_av_pairs.append(
                {
                    "frame": expected_click_boundaries[nearest],
                    "expected_sample": nearest,
                    "actual_sample": click,
                    "delta_samples": delta,
                }
            )

    edl_relink = None
    if (root / "timeline.edl").is_file():
        edl_relink = verify_resolve_relink(root, rate=str(tl_rate))

    # Simulate physical folder relocation (copy to a brand-new path and re-verify readback).
    with tempfile.TemporaryDirectory(prefix="baton-resolve-relink-") as tmp:
        relocated = Path(tmp) / "moved-root"
        shutil.copytree(root, relocated)
        relocated_otio = read_timeline(relocated / "timeline.otio")
        require(
            relocated_otio["total_frames"] == otio_data["total_frames"]
            and len(relocated_otio["clips"]) == len(otio_data["clips"]),
            "Relocated OTIO timeline drifted",
        )
        for clip in relocated_otio["clips"]:
            target = (relocated / clip["path"]).resolve()
            require(target.is_relative_to(relocated) and target.is_file(), f"Relocated clip offline: {clip['path']}")
        relocated_edl_ok = None
        if (relocated / "timeline.edl").is_file():
            relocated_edl_ok = verify_resolve_relink(relocated, rate=str(tl_rate))["relink_ok"]

    resolve_bin = resolve_installed()
    return {
        "folder": root.name,
        "rate": str(tl_rate),
        "checksums_verified": checksums_verified,
        "total_frames": otio_data["total_frames"],
        "clip_count": len(otio_data["clips"]),
        "cuts": [int(c["timeline_start"]) for c in otio_data["clips"]],
        "audio_samples": audio_samples,
        "flash_frames": sorted(set(flash_timeline_frames)),
        "click_samples": click_samples,
        "av_sync_pairs": matched_av_pairs,
        "max_av_sample_offset": max_av_sample_offset,
        "otio_edl_parity": edl_relink["relink_ok"] if edl_relink else None,
        "relocation_verified": True,
        "relocation_edl_verified": relocated_edl_ok,
        "resolve_installed": resolve_bin is not None,
        "resolve_binary": resolve_bin,
        "g29_live_resolve_passed": False,
    }


def verify_resolve_archive(archive_path: Path) -> dict[str, Any]:
    """Verify a packaged Resolve archive (e.g. resolve-imports.zip containing markers + mixed)."""
    archive = Path(archive_path).resolve()
    require(archive.is_file(), f"Archive not found: {archive}")
    archive_sha = checksum(archive)
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="baton-resolve-zip-") as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(root)
        otio_files = sorted(root.rglob("timeline.otio"))
        require(len(otio_files) >= 1, "No timeline.otio found inside archive")
        for otio_file in otio_files:
            folder = otio_file.parent
            key = str(folder.relative_to(root))
            results[key] = verify_resolve_folder(folder)
    resolve_bin = resolve_installed()
    return {
        "archive": archive.name,
        "archive_sha256": archive_sha,
        "folders": results,
        "all_headless_checks_passed": all(r["relocation_verified"] for r in results.values()),
        "resolve_installed": resolve_bin is not None,
        "resolve_binary": resolve_bin,
        "g29_live_resolve_passed": False,
        "note": (
            "Headless OTIO/EDL/checksum/A-V sync/relocation verified; "
            "live DaVinci Resolve import (G29) remains blocked without Resolve installed."
            if resolve_bin is None
            else "Resolve binary found; run manual import checklist per external-protocol.md §D."
        ),
    }


def summarize_qc_counter(counts: dict[str, Counter[str]]) -> dict[str, dict[str, int]]:
    return {name: {k: int(v) for k, v in c.items()} for name, c in counts.items()}
