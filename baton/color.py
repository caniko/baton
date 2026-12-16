"""Color-managed pipeline metadata, OCIO descriptors, and deterministic transforms.

Supports Rec.709 SDR (default), BT.2020 (SDR / PQ / HLG), and ACEScg (AP1 scene-linear).
"""

from __future__ import annotations

import numpy as np

from .store import require

# Exact ITU-R BT.709 <-> BT.2020 linear RGB 3x3 matrices (D65 white point).
BT709_TO_BT2020 = np.array(
    [
        [0.6274039, 0.3292830, 0.0433131],
        [0.0690973, 0.9195404, 0.0113623],
        [0.0163914, 0.0880133, 0.8955953],
    ],
    dtype=np.float64,
)
BT2020_TO_BT709 = np.linalg.inv(BT709_TO_BT2020)

# Exact ACEScg (AP1, D60) <-> Linear Rec.709/sRGB (D65, Bradford chromatic adaptation).
ACESCG_TO_BT709 = np.array(
    [
        [1.7050509927, -0.6217921207, -0.0832588720],
        [-0.1302564175, 1.1408047366, -0.0105483191],
        [-0.0240033568, -0.1289689761, 1.1529723329],
    ],
    dtype=np.float64,
)
BT709_TO_ACESCG = np.linalg.inv(ACESCG_TO_BT709)

ACESCG_TO_BT2020 = BT709_TO_BT2020 @ ACESCG_TO_BT709
BT2020_TO_ACESCG = np.linalg.inv(ACESCG_TO_BT2020)

# SMPTE ST 2084 (PQ) constants.
_PQ_M1 = 2610.0 / 16384.0
_PQ_M2 = 2523.0 / 4096.0 * 128.0
_PQ_C1 = 3424.0 / 4096.0
_PQ_C2 = 2413.0 / 4096.0 * 32.0
_PQ_C3 = 2392.0 / 4096.0 * 32.0

# ITU-R BT.2100 HLG constants.
_HLG_A = 0.17883277
_HLG_B = 1.0 - 4.0 * _HLG_A
_HLG_C = 0.5 - _HLG_A * np.log(4.0 * _HLG_A)

COLOR_SPACES: dict[str, dict[str, object]] = {
    "rec709": {
        "name": "rec709",
        "canonical_format": "rec709_sdr_rgb16",
        "description": "Rec.709 SDR, limited range",
        "primaries": "bt709",
        "transfer": "bt709",
        "matrix": "bt709",
        "scale_matrix": "bt709",
        "range": "tv",
        "x265_range": "limited",
        "x265_primaries": "bt709",
        "x265_transfer": "bt709",
        "x265_matrix": "bt709",
        "bit_depth": 8,
        "default_hevc_pix_fmt": "yuv420p",
        "working_space": "Rec.709 - Display",
        "view_transform": "Un-tone-mapped",
        "display": "sRGB - Display",
        "is_linear": False,
        "is_hdr": False,
    },
    "bt2020_sdr": {
        "name": "bt2020_sdr",
        "canonical_format": "bt2020_sdr_rgb16",
        "description": "BT.2020 SDR 10-bit, limited range",
        "primaries": "bt2020",
        "transfer": "bt2020-10",
        "matrix": "bt2020nc",
        "scale_matrix": "bt2020",
        "range": "tv",
        "x265_range": "limited",
        "x265_primaries": "bt2020",
        "x265_transfer": "bt2020-10",
        "x265_matrix": "bt2020nc",
        "bit_depth": 10,
        "default_hevc_pix_fmt": "yuv420p10le",
        "working_space": "Rec.2020 - Display",
        "view_transform": "Un-tone-mapped",
        "display": "sRGB - Display",
        "is_linear": False,
        "is_hdr": False,
    },
    "bt2020_pq": {
        "name": "bt2020_pq",
        "canonical_format": "bt2020_pq_rgb16",
        "description": "BT.2020 HDR PQ (SMPTE ST 2084) 10-bit, limited range",
        "primaries": "bt2020",
        "transfer": "smpte2084",
        "matrix": "bt2020nc",
        "scale_matrix": "bt2020",
        "range": "tv",
        "x265_range": "limited",
        "x265_primaries": "bt2020",
        "x265_transfer": "smpte2084",
        "x265_matrix": "bt2020nc",
        "bit_depth": 10,
        "default_hevc_pix_fmt": "yuv420p10le",
        "working_space": "Rec.2100-PQ - Display",
        "view_transform": "ACES 1.0 - HDR 1000 nits",
        "display": "Rec.2100-PQ - Display",
        "is_linear": False,
        "is_hdr": True,
    },
    "bt2020_hlg": {
        "name": "bt2020_hlg",
        "canonical_format": "bt2020_hlg_rgb16",
        "description": "BT.2020 HDR HLG (ARIB STD-B67) 10-bit, limited range",
        "primaries": "bt2020",
        "transfer": "arib-std-b67",
        "matrix": "bt2020nc",
        "scale_matrix": "bt2020",
        "range": "tv",
        "x265_range": "limited",
        "x265_primaries": "bt2020",
        "x265_transfer": "arib-std-b67",
        "x265_matrix": "bt2020nc",
        "bit_depth": 10,
        "default_hevc_pix_fmt": "yuv420p10le",
        "working_space": "Rec.2100-HLG - Display",
        "view_transform": "ACES 1.0 - HLG 1000 nits",
        "display": "Rec.2100-HLG - Display",
        "is_linear": False,
        "is_hdr": True,
    },
    "acescg": {
        "name": "acescg",
        "canonical_format": "acescg_linear_rgb16",
        "description": "ACEScg (AP1 scene-linear) with explicit OCIO view/display transform",
        "primaries": "bt709",
        "transfer": "bt709",
        "matrix": "bt709",
        "scale_matrix": "bt709",
        "range": "tv",
        "x265_range": "limited",
        "x265_primaries": "bt709",
        "x265_transfer": "bt709",
        "x265_matrix": "bt709",
        "bit_depth": 16,
        "default_hevc_pix_fmt": "yuv420p10le",
        "working_space": "ACEScg",
        "view_transform": "ACES 1.0 - SDR Video",
        "display": "sRGB - Display",
        "is_linear": True,
        "is_hdr": False,
    },
}

_ALIASES = {
    "rec709": "rec709",
    "rec.709": "rec709",
    "bt709": "rec709",
    "bt709-limited": "rec709",
    "bt709-full": "rec709",
    "srgb": "rec709",
    "bt2020": "bt2020_sdr",
    "bt2020-sdr": "bt2020_sdr",
    "bt2020_sdr": "bt2020_sdr",
    "bt2020-10": "bt2020_sdr",
    "bt2020-pq": "bt2020_pq",
    "bt2020_pq": "bt2020_pq",
    "hdr10": "bt2020_pq",
    "bt2020-hlg": "bt2020_hlg",
    "bt2020_hlg": "bt2020_hlg",
    "hlg": "bt2020_hlg",
    "acescg": "acescg",
    "aces-cg": "acescg",
    "aces_cg": "acescg",
}


def normalize_color_space(name: str | None) -> str:
    if not name:
        return "rec709"
    key = _ALIASES.get(str(name).strip().lower())
    require(key is not None, f"Unsupported color space: {name}", "unknown_color")
    return key


def color_spec(name: str | None = "rec709") -> dict[str, object]:
    return dict(COLOR_SPACES[normalize_color_space(name)])


def ocio_profile(name: str | None = "rec709") -> dict[str, object]:
    spec = color_spec(name)
    return {
        "ocio_version": "2.2",
        "color_space": spec["name"],
        "canonical_format": spec["canonical_format"],
        "working_space": spec["working_space"],
        "display": spec["display"],
        "view_transform": spec["view_transform"],
        "primaries": "ap1" if spec["name"] == "acescg" else spec["primaries"],
        "transfer": "linear" if spec["name"] == "acescg" else spec["transfer"],
        "matrix": "rgb" if spec["name"] == "acescg" else spec["matrix"],
        "range": "full" if spec["name"] == "acescg" else spec["range"],
        "is_linear": spec["is_linear"],
        "is_hdr": spec["is_hdr"],
        "description": spec["description"],
    }


def ocio_config_yaml(name: str | None = "rec709") -> str:
    """Emit a deterministic minimal OCIO v2 configuration descriptor for interchange."""
    profile = ocio_profile(name)
    return (
        "ocio_profile_version: 2\n"
        f"name: baton_{profile['color_space']}_v1\n"
        "description: Baton color-managed interchange configuration\n"
        "roles:\n"
        f"  scene_linear: {profile['working_space']}\n"
        f"  compositing_log: {profile['working_space']}\n"
        "  color_picking: sRGB - Display\n"
        "  default: sRGB - Display\n"
        "displays:\n"
        f"  {profile['display']}:\n"
        f"    - !<View> {{name: {profile['view_transform']}, colorspace: {profile['working_space']}}}\n"
        "    - !<View> {name: Raw, colorspace: Raw}\n"
        "active_displays: [" + str(profile["display"]) + "]\n"
        "active_views: [" + str(profile["view_transform"]) + ", Raw]\n"
    )


def detect_video_color_space(
    color_space: str, color_transfer: str, color_primaries: str
) -> str | None:
    """Resolve complete FFmpeg video color tags to a canonical Baton color space."""
    if color_primaries == "bt709" and color_transfer == "bt709" and color_space == "bt709":
        return "rec709"
    if color_primaries == "bt2020" and color_space in ("bt2020nc", "bt2020c"):
        if color_transfer == "smpte2084":
            return "bt2020_pq"
        if color_transfer == "arib-std-b67":
            return "bt2020_hlg"
        if color_transfer in ("bt2020-10", "bt2020-12", "bt709"):
            return "bt2020_sdr"
    return None


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def rec709_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1.0 / 0.45))


def linear_to_rec709(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x < 0.018, 4.5 * x, 1.099 * (x**0.45) - 0.099)


def pq_to_linear(x: np.ndarray, reference_nits: float = 203.0) -> np.ndarray:
    """SMPTE ST 2084 EOTF returning scene-referred linear relative to reference_nits."""
    v = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    vp = np.power(v, 1.0 / _PQ_M2)
    num = np.maximum(vp - _PQ_C1, 0.0)
    den = np.maximum(_PQ_C2 - _PQ_C3 * vp, 1e-12)
    nits_norm = np.power(num / den, 1.0 / _PQ_M1)
    return nits_norm * (10000.0 / reference_nits)


def linear_to_pq(x: np.ndarray, reference_nits: float = 203.0) -> np.ndarray:
    """SMPTE ST 2084 inverse EOTF from linear (1.0 = reference_nits)."""
    y = np.clip(np.asarray(x, dtype=np.float64) * (reference_nits / 10000.0), 0.0, 1.0)
    ym = np.power(y, _PQ_M1)
    return np.power((_PQ_C1 + _PQ_C2 * ym) / (1.0 + _PQ_C3 * ym), _PQ_M2)


def hlg_to_linear(x: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(v <= 0.5, (v * v) / 3.0, (np.exp((v - _HLG_C) / _HLG_A) + _HLG_B) / 12.0)


def linear_to_hlg(x: np.ndarray) -> np.ndarray:
    e = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(e <= 1.0 / 12.0, np.sqrt(3.0 * e), _HLG_A * np.log(np.maximum(12.0 * e - _HLG_B, 1e-12)) + _HLG_C)


def _apply_matrix(rgb: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return np.einsum("...j,ij->...i", rgb, mat)


def aces_filmic_tonemap(x: np.ndarray) -> np.ndarray:
    """Deterministic ACES filmic tone-mapping curve (Narkowicz fit) for SDR view transform."""
    v = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return np.clip((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0)


def convert_rgb16(
    rgb16: np.ndarray,
    src_space: str,
    dst_space: str,
    *,
    apply_view_transform: bool = False,
) -> np.ndarray:
    """Convert uint16 RGB image deterministically between supported Baton color spaces."""
    src = normalize_color_space(src_space)
    dst = normalize_color_space(dst_space)
    if src == dst and not apply_view_transform:
        return np.asarray(rgb16, dtype=np.uint16).copy()

    x = np.asarray(rgb16, dtype=np.float64) / 65535.0

    # 1. Decode source transfer -> linear in source primaries.
    if src == "rec709":
        lin = rec709_to_linear(x)
        prim = "bt709"
    elif src == "bt2020_sdr":
        lin = rec709_to_linear(x)
        prim = "bt2020"
    elif src == "bt2020_pq":
        lin = pq_to_linear(x)
        prim = "bt2020"
    elif src == "bt2020_hlg":
        lin = hlg_to_linear(x)
        prim = "bt2020"
    else:  # acescg
        lin = x
        prim = "ap1"

    # 2. Convert primaries to destination primaries.
    dst_prim = "ap1" if dst == "acescg" else ("bt2020" if dst.startswith("bt2020") else "bt709")
    if prim != dst_prim:
        matrix_map = {
            ("bt709", "bt2020"): BT709_TO_BT2020,
            ("bt2020", "bt709"): BT2020_TO_BT709,
            ("ap1", "bt709"): ACESCG_TO_BT709,
            ("bt709", "ap1"): BT709_TO_ACESCG,
            ("ap1", "bt2020"): ACESCG_TO_BT2020,
            ("bt2020", "ap1"): BT2020_TO_ACESCG,
        }
        lin = _apply_matrix(lin, matrix_map[(prim, dst_prim)])

    # 3. Apply view transform when rendering scene-linear ACEScg or HDR to SDR video/display.
    if apply_view_transform and dst in ("rec709", "bt2020_sdr"):
        lin = aces_filmic_tonemap(lin)

    # 4. Encode destination transfer.
    if dst == "rec709" or dst == "bt2020_sdr":
        out = linear_to_rec709(lin)
    elif dst == "bt2020_pq":
        out = linear_to_pq(lin)
    elif dst == "bt2020_hlg":
        out = linear_to_hlg(lin)
    else:  # acescg linear
        out = np.clip(lin, 0.0, 1.0)

    return np.rint(np.clip(out, 0.0, 1.0) * 65535.0).astype(np.uint16)


def to_display_srgb8(rgb16: np.ndarray, color_space: str = "rec709") -> np.ndarray:
    """Convert canonical uint16 RGB in any supported space to display sRGB uint8."""
    from .pixels import DISPLAY

    cs = normalize_color_space(color_space)
    if cs == "rec709":
        return DISPLAY[rgb16]
    rec = convert_rgb16(rgb16, cs, "rec709", apply_view_transform=(cs in ("acescg", "bt2020_pq", "bt2020_hlg")))
    return DISPLAY[rec]


def float32_to_rgb16_linear(rgb_f32: np.ndarray) -> np.ndarray:
    """Clamp scene-linear float32 [0..1] to canonical uint16 linear representation."""
    return np.rint(np.clip(np.asarray(rgb_f32, dtype=np.float64), 0.0, 1.0) * 65535.0).astype(
        np.uint16
    )


def rgb16_linear_to_float32(rgb16: np.ndarray) -> np.ndarray:
    """Convert canonical uint16 linear representation to float32 [0..1] for EXR interchange."""
    return (np.asarray(rgb16, dtype=np.float32) / np.float32(65535.0)).astype("<f4")
