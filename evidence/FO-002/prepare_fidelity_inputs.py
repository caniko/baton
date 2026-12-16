"""Prepare deterministic VACE reactive control videos, references, and profile catalog for FO-002."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from baton.codec import codec, probe
from baton.generative import (
    build_copper_reference,
    build_vace_src_frame,
    format_vace_reference,
)
from baton.model_fixture import SIZE
from baton.pixels import DISPLAY, png
from baton.spike import chart
from baton.store import checksum, require

WEIGHT_SHA256 = {
    "Wan2.1_VAE.pth": "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981",
    "config.json": "e19df24acf3f440e0aea37d299f22b96f88d164f3349ae696daecd960a35ab1e",
    "diffusion_pytorch_model.safetensors": "c46a6f5f7d32c453c3983bbc59761ea41cd02ad584fb55d1a7ee2b76145847a2",
}

DEFAULT_PROMPTS = {
    "copper_replace": (
        "A large solid matte copper metallic circular disc moving smoothly horizontally across a "
        "flat graphic chart of five vertical colored stripes. The entire circular disc is made of "
        "brushed reddish-brown oxidized matte copper metal with warm bronze-copper color, subtle "
        "diffuse matte metallic texture, and a crisp full circular edge matching the exact "
        "silhouette of the circle, even studio lighting."
    ),
    "object_remove": (
        "A clean flat graphic chart of five solid vertical colored stripes with a crisp white "
        "four-digit frame counter in the bottom-left corner, completely empty uniform vertical "
        "color bars with no circle, no disc, and no foreground object anywhere in the frame, flat "
        "even studio lighting."
    ),
    "global_restyle": (
        "A moving dark slate circular disc crossing five vertical colored stripes with a crisp "
        "frame counter, restyled to match the warm amber golden-hour palette, lighting, and subtle "
        "surface texture of the reference image while strictly preserving the exact circle size, "
        "position, motion trajectory, and vertical stripe layout."
    ),
}

DIAG_WHITE = 259676
PREVIEW_WHITE = 2343308
FULL_9_WHITE = 9 * 480 * 832


def write_lossless_rgb(path: Path, frames_list: list[np.ndarray]) -> str:
    args = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{SIZE[0]}x{SIZE[1]}",
        "-r",
        "16",
        "-i",
        "pipe:0",
        "-threads",
        "2",
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        str(path),
    ]
    expected = hashlib.sha256()
    with codec(args, writing=True) as pipe:
        assert pipe is not None
        for frame in frames_list:
            expected.update(frame)
            pipe.write(memoryview(frame).cast("B"))
    info = probe(path)["streams"][0]
    require(
        (info["width"], info["height"]) == SIZE
        and info["avg_frame_rate"] == "16/1"
        and int(info["nb_frames"]) == len(frames_list),
        f"Unexpected encoded metadata for {path}",
    )
    with codec(["-i", str(path), "-pix_fmt", "rgb24", "-threads", "2", "-f", "hash", "-"]) as pipe:
        assert pipe is not None
        actual = pipe.read().strip()
        require(actual == b"SHA256=" + expected.hexdigest().encode(), f"RGB drift: {path}")
    return checksum(path)


def build_profile_catalog(prompts: dict[str, str]) -> dict[str, dict]:
    catalog: dict[str, dict] = {}
    for mode in ("inpaint_gray", "edge", "depth_edge", "luma"):
        catalog[f"diag_copper_{mode}_ref"] = {
            "name": f"diag_copper_{mode}_ref",
            "count": 9,
            "steps": 25,
            "shift": 16.0,
            "guidance": 5.0,
            "seed": 17,
            "context_scale": 1.0,
            "src_video": f"diagnostic/src_{mode}.mp4",
            "src_mask": "diagnostic/mask.mp4",
            "expected_white": DIAG_WHITE,
            "ref_images": ["refs/copper-ref.png"],
            "prompt_file": "prompts/copper_replace.safetensors",
            "prompt": prompts["copper_replace"],
            "output_name": f"diag_copper_{mode}_ref.rgb",
        }
        for steps, suffix in ((30, ""), (50, "_50")):
            catalog[f"preview_copper_{mode}_ref{suffix}"] = {
                "name": f"preview_copper_{mode}_ref{suffix}",
                "count": 81,
                "steps": steps,
                "shift": 16.0,
                "guidance": 5.0,
                "seed": 17,
                "context_scale": 1.0,
                "src_video": f"preview/src_{mode}.mp4",
                "src_mask": "preview/mask.mp4",
                "expected_white": PREVIEW_WHITE,
                "ref_images": ["refs/copper-ref.png"],
                "prompt_file": "prompts/copper_replace.safetensors",
                "prompt": prompts["copper_replace"],
                "output_name": f"preview_copper_{mode}_ref{suffix}.rgb",
            }

    catalog["diag_remove"] = {
        "name": "diag_remove",
        "count": 9,
        "steps": 25,
        "shift": 16.0,
        "guidance": 5.0,
        "seed": 17,
        "context_scale": 1.0,
        "src_video": "diagnostic/src_inpaint_gray.mp4",
        "src_mask": "diagnostic/mask.mp4",
        "expected_white": DIAG_WHITE,
        "ref_images": [],
        "prompt_file": "prompts/object_remove.safetensors",
        "prompt": prompts["object_remove"],
        "output_name": "diag_remove.rgb",
    }
    catalog["diag_restyle"] = {
        "name": "diag_restyle",
        "count": 9,
        "steps": 25,
        "shift": 16.0,
        "guidance": 5.0,
        "seed": 17,
        "context_scale": 1.0,
        "src_video": "diagnostic/depth.mp4",
        "src_mask": None,
        "expected_white": FULL_9_WHITE,
        "ref_images": ["refs/look-0.png"],
        "prompt_file": "prompts/global_restyle.safetensors",
        "prompt": prompts["global_restyle"],
        "output_name": "diag_restyle.rgb",
    }
    return catalog


def prepare(feasibility_dir: Path, prior_wan_dir: Path, out_dir: Path) -> str:
    inp = out_dir / "nomad-input"
    for sub in ("diagnostic", "preview", "refs", "prompts", "weights"):
        (inp / sub).mkdir(mode=0o700, parents=True, exist_ok=True)

    for name, expected_sha in WEIGHT_SHA256.items():
        dst = inp / "weights" / name
        if not dst.exists():
            os.link(prior_wan_dir / "nomad-input/weights" / name, dst)
        require(checksum(dst) == expected_sha, f"Weight SHA mismatch: {name}")

    copper_ref = build_copper_reference(SIZE, radius=96)
    (inp / "refs/copper-ref.png").write_bytes(png(copper_ref))
    look0_bgr = cv2.imread(str(feasibility_dir / "inputs/look-0.png"), cv2.IMREAD_COLOR)
    require(look0_bgr is not None, "Missing look-0.png")
    look0_rgb = format_vace_reference(cv2.cvtColor(look0_bgr, cv2.COLOR_BGR2RGB), SIZE)
    (inp / "refs/look-0.png").write_bytes(png(look0_rgb))

    manifest = json.loads((feasibility_dir / "inputs/manifest.json").read_bytes())
    window = manifest["window"]
    sample = window["sample"] + [window["sample"][-1]] * window["pad_tail"]
    masks_81 = np.fromfile(feasibility_dir / "controls3/mask.gray", dtype=np.uint8).reshape(
        81, 480, 832
    )
    depth_81 = np.fromfile(feasibility_dir / "controls3/depth.gray", dtype=np.uint8).reshape(
        81, 480, 832
    )
    chart_81 = [DISPLAY[chart(idx, SIZE, -(idx // 5))] for idx in sample]

    for sub, count in (("diagnostic", 9), ("preview", 81)):
        shutil.copyfile(prior_wan_dir / f"nomad-input/{sub}/mask.mp4", inp / f"{sub}/mask.mp4")
        shutil.copyfile(prior_wan_dir / f"nomad-input/{sub}/chart.mp4", inp / f"{sub}/chart.mp4")
        for mode in ("inpaint_gray", "edge", "depth_edge", "luma"):
            frames_out = [
                build_vace_src_frame(
                    chart_81[i],
                    masks_81[i],
                    mode=mode,
                    depth_gray=depth_81[i] if mode in ("depth", "depth_edge") else None,
                )
                for i in range(count)
            ]
            write_lossless_rgb(inp / f"{sub}/src_{mode}.mp4", frames_out)
        depth_rgb = [cv2.cvtColor(depth_81[i], cv2.COLOR_GRAY2RGB) for i in range(count)]
        write_lossless_rgb(inp / f"{sub}/depth.mp4", depth_rgb)

    (out_dir / "prompts.json").write_text(json.dumps(DEFAULT_PROMPTS, indent=2) + "\n")
    (inp / "profiles.json").write_text(
        json.dumps(build_profile_catalog(DEFAULT_PROMPTS), indent=2, sort_keys=True) + "\n"
    )

    lines = []
    for p in sorted(
        (x for x in inp.rglob("*") if x.is_file() and x.name != "checksums.sha256"),
        key=str,
    ):
        lines.append(f"{checksum(p)}  {p.relative_to(inp).as_posix()}")
    manifest_path = inp / "checksums.sha256"
    manifest_path.write_text("\n".join(lines) + "\n")
    return checksum(manifest_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feasibility_dir", type=Path)
    parser.add_argument("prior_wan_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    print(prepare(args.feasibility_dir, args.prior_wan_dir, args.out_dir))
