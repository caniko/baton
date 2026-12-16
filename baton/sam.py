"""One opt-in, offline Atlas tracking profile with chunked long-shot propagation.

The API never accepts executable paths. Long shots are partitioned into bounded
overlapping windows (<=120 frames per GPU pass) with resumable checkpoints and
explicit temporal boundary seam checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess as sp
import time
import tomllib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .pixels import DISPLAY, polygon
from .store import Problem, checksum, digest, require, uid

ENV = Path("/data/nvme0/models/animation/.venvs/sam2")
SCRIPT = Path(__file__).with_name("sam.sh")
PREDICTOR = Path(__file__).with_name("sam_predict.py")
WEIGHTS = "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"
TREE = "f92990aa9a9773ae923f9a93c04976e418289115c5fd7ede56f8117ef82e4eff"
DEFAULT_CHUNK_FRAMES = 120
DEFAULT_OVERLAP_FRAMES = 8
DEFAULT_MAX_TOTAL_FRAMES = 7200
DEFAULT_MIN_SEAM_IOU = 0.85


def configured():
    return all(
        path.is_file()
        for path in (
            ENV / "bin/python",
            Path(os.getenv("BATON_SAM_CHECKPOINT", "")),
            Path(os.getenv("BATON_SAM_CONFIG", "")),
        )
    )


def tracker_profile():
    require(configured(), "Configure the Atlas SAM worker first", "adapter_unqualified", 409)
    return {
        "tracker": "SAM 2.1 Hiera small",
        "commit": "2b90b9f5ceec907a1c18123530e92e794ad901a4",
        "tree": TREE,
        "checkpoint": WEIGHTS,
        "predictor": checksum(PREDICTOR),
        "launcher": checksum(SCRIPT),
        "preprocessing": checksum(Path(__file__)),
        "support": checksum(SCRIPT.with_name("masks.py")),
        "raster": checksum(SCRIPT.with_name("pixels.py")),
        "runtime_config": checksum(Path(os.environ["BATON_SAM_CONFIG"])),
        "torch": "2.14.1+rocm7.2",
        "hip": "7.2.53211",
        "device": "atlas-7900xtx",
        "precision": "BF16 autocast",
        "seed": 17,
        "input": "Rec.709 RGB16 to sRGB8 JPEG 4:4:4 quality 98; SAM square 1024",
        "output": "canonical logits > 0; uint16; dilation then finite Gaussian; clip to picture",
        "corrections": "all masks conditioning; forward from earliest then reverse; video on CPU",
        "max_frames": DEFAULT_CHUNK_FRAMES,
        "chunk_frames": DEFAULT_CHUNK_FRAMES,
        "overlap_frames": DEFAULT_OVERLAP_FRAMES,
        "max_total_frames": DEFAULT_MAX_TOTAL_FRAMES,
        "min_seam_iou": DEFAULT_MIN_SEAM_IOU,
        "max_pixels": 1920 * 1080,
        "max_area_ratio": 3,
        "max_centroid_shift": 0.25,
    }


def plan_tracking_chunks(
    start: int,
    end: int,
    anchors: list[dict[str, Any]],
    *,
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
    overlap_frames: int = DEFAULT_OVERLAP_FRAMES,
) -> dict[str, Any]:
    """Partition [start, end) into bounded overlapping windows with explicit seam boundaries."""
    require(0 <= start < end, "Invalid tracking range")
    require(chunk_frames >= 8 and 0 < overlap_frames < chunk_frames // 2, "Invalid chunk parameters")
    total = end - start
    anchor_frames = sorted({int(a["frame"]) for a in anchors})
    if total <= chunk_frames:
        return {
            "range": [start, end],
            "total_frames": total,
            "chunk_frames": chunk_frames,
            "overlap_frames": overlap_frames,
            "chunks": [
                {
                    "index": 0,
                    "range": [start, end],
                    "frames": total,
                    "overlap_with_prev": None,
                    "handoff_frame": None,
                    "anchor_frames": [f for f in anchor_frames if start <= f < end],
                }
            ],
            "seams": [],
        }

    step = chunk_frames - overlap_frames
    windows: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        win_end = min(pos + chunk_frames, end)
        if windows and (win_end - pos) <= overlap_frames:
            # Extend previous window or slide last window back to guarantee non-degenerate overlap.
            prev_s, _prev_e = windows[-1]
            if (end - prev_s) <= chunk_frames:
                windows[-1] = (prev_s, end)
                break
            pos = max(start, end - chunk_frames)
            win_end = end
        windows.append((pos, win_end))
        if win_end >= end:
            break
        pos += step

    chunks: list[dict[str, Any]] = []
    seams: list[dict[str, Any]] = []
    for idx, (c_start, c_end) in enumerate(windows):
        ov_range = None
        handoff = None
        if idx > 0:
            prev_end = windows[idx - 1][1]
            ov_range = [c_start, prev_end]
            handoff = (c_start + prev_end) // 2
            seams.append(
                {
                    "seam_index": idx - 1,
                    "left_chunk": idx - 1,
                    "right_chunk": idx,
                    "overlap_range": ov_range,
                    "handoff_frame": handoff,
                }
            )
        chunks.append(
            {
                "index": idx,
                "range": [c_start, c_end],
                "frames": c_end - c_start,
                "overlap_with_prev": ov_range,
                "handoff_frame": handoff,
                "anchor_frames": [f for f in anchor_frames if c_start <= f < c_end],
            }
        )
    return {
        "range": [start, end],
        "total_frames": total,
        "chunk_frames": chunk_frames,
        "overlap_frames": overlap_frames,
        "chunks": chunks,
        "seams": seams,
    }


def _mask_stats(plane: np.ndarray) -> tuple[float, float, float]:
    m = cv2.moments((plane > 0).astype(np.uint8), binaryImage=True)
    area = float(m["m00"])
    if area <= 0:
        return 0.0, 0.0, 0.0
    return area, float(m["m10"] / area), float(m["m01"] / area)


def evaluate_seam(
    left_overlap: np.ndarray,
    right_overlap: np.ndarray,
    size: list[int],
    *,
    min_seam_iou: float = DEFAULT_MIN_SEAM_IOU,
    max_area_ratio: float = 3.0,
    max_centroid_shift: float = 0.25,
) -> dict[str, Any]:
    """Evaluate temporal consistency between adjacent chunks across their overlap frames."""
    require(left_overlap.shape == right_overlap.shape, "Seam overlap shapes mismatch")
    w, h = int(size[0]), int(size[1])
    ious: list[float] = []
    worst_area_ratio = 1.0
    worst_shift = 0.0
    for i in range(left_overlap.shape[0]):
        a = left_overlap[i] > 0
        b = right_overlap[i] > 0
        inter = int(np.count_nonzero(a & b))
        union = int(np.count_nonzero(a | b))
        iou = 1.0 if union == 0 else (inter / union)
        ious.append(iou)
        area_a, cx_a, cy_a = _mask_stats(a)
        area_b, cx_b, cy_b = _mask_stats(b)
        if area_a > 0 and area_b > 0:
            ratio = max(area_a, area_b) / min(area_a, area_b)
            shift = float(np.hypot((cx_a - cx_b) / max(w, 1), (cy_a - cy_b) / max(h, 1)))
        elif area_a == 0 and area_b == 0:
            ratio, shift = 1.0, 0.0
        else:
            ratio, shift = float("inf"), 1.0
        worst_area_ratio = max(worst_area_ratio, ratio)
        worst_shift = max(worst_shift, shift)

    min_iou = min(ious) if ious else 1.0
    mean_iou = float(sum(ious) / len(ious)) if ious else 1.0
    drift_detected = bool(
        min_iou < min_seam_iou
        or worst_area_ratio > max_area_ratio
        or worst_shift > max_centroid_shift
    )
    return {
        "overlap_frames": int(left_overlap.shape[0]),
        "min_iou": round(min_iou, 6),
        "mean_iou": round(mean_iou, 6),
        "max_area_ratio": round(worst_area_ratio, 6) if np.isfinite(worst_area_ratio) else 9999.0,
        "max_centroid_shift": round(worst_shift, 6),
        "drift_detected": drift_detected,
        "needs_review": True,
        "status": "flagged" if drift_detected else "pending_review",
    }


def _assets():
    model = Path(os.environ["BATON_SAM_CHECKPOINT"]).resolve()
    root = ENV / "lib/python3.12/site-packages/sam2"
    tree = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.suffix in (".py", ".yaml")):
        tree.update(str(path.relative_to(root)).encode() + b"\0" + bytes.fromhex(checksum(path)))
    require(
        tree.hexdigest() == TREE and checksum(model) == WEIGHTS,
        "SAM source, configuration or checkpoint changed",
        "adapter_unqualified",
    )
    with open(os.environ["BATON_SAM_CONFIG"], "rb") as file:
        adapters = tomllib.load(file)["adapters"]
    libs = [
        a["environment"]["LD_LIBRARY_PATH"]
        for a in adapters
        if a["command"] == str(ENV / "bin/python")
    ]
    require(len(libs) == 1, "Missing SAM runtime libraries", "adapter_unqualified")
    return model, libs[0]


def _run_sam_window(tmp, profile, size, count, anchor_masks, frames_iter, stage, check):
    """Run a single bounded (<=120 frames) SAM 2.1 GPU propagation pass."""
    start = time.monotonic()
    model, libs = _assets()
    inputs = tmp / "input"
    images = inputs / "frames"
    images.mkdir(parents=True, exist_ok=True)
    (inputs / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    for rel_idx, mask_u16 in anchor_masks.items():
        Image.fromarray(mask_u16).save(inputs / f"{rel_idx:05}.png")
    hashes = []
    for i, rgb in enumerate(frames_iter):
        path = images / f"{i:05}.jpg"
        Image.fromarray(DISPLAY[rgb]).save(path, quality=98, subsampling=0)
        hashes.append(checksum(path))
    output = tmp / "output"
    output.touch()
    unit = "baton-sam-" + uid()
    command = [
        "systemd-run",
        "--user",
        "--pipe",
        "--wait",
        "--collect",
        "--quiet",
        "--expand-environment=no",
        "--unit=" + unit,
        "--setenv=PATH=" + os.environ["PATH"],
        "-p",
        "MemoryMax=6G",
        "-p",
        "MemorySwapMax=0",
        "-p",
        "CPUQuota=400%",
        "-p",
        "TasksMax=128",
        "-p",
        "RuntimeMaxSec=90s",
        "-p",
        "LimitFSIZE=256M",
        "-p",
        "NoNewPrivileges=yes",
        "--",
        "bash",
        SCRIPT,
        ENV,
        model,
        tmp,
        PREDICTOR,
        libs,
    ]
    stage("admit GPU and propagate SAM masks")
    with sp.Popen(command, stdin=sp.DEVNULL, stdout=sp.PIPE) as proc:
        try:
            while True:
                try:
                    stdout, _ = proc.communicate(timeout=2)
                    break
                except sp.TimeoutExpired:
                    check()
                    require(time.monotonic() - start < 120, "Tracking deadline", "output_invalid")
        finally:
            if proc.poll() is None:
                sp.run(["systemctl", "--user", "stop", unit], timeout=10, check=False)
        if proc.returncode == 75:
            raise Problem(
                "GPU busy or not admitted. Request a new tracking plan later.",
                "adapter_unqualified",
            )
        require(proc.returncode == 0, "SAM failed. Check the local worker log.", "output_invalid")
    stage("validate tracked support")
    receipt = json.loads(stdout)
    w, h = size
    require(
        receipt["frames"] == count and output.stat().st_size == count * w * h,
        "Incomplete SAM output",
        "output_invalid",
    )
    receipt.update(jpeg_sha256=hashes, elapsed_s=time.monotonic() - start)
    return np.memmap(output, mode="r", dtype=np.uint8, shape=(count, h, w)), receipt


def propagate(tmp, profile, note, size, frames, stage, check):
    require(tracker_profile() == profile, "Tracker changed", "approval_stale", 409)
    stage("verify SAM and prepare exact parent frames")
    count = note["end"] - note["start"]
    anchor_masks = {
        anchor["frame"] - note["start"]: polygon(anchor["points"], size)
        for anchor in note["anchors"]
    }
    return _run_sam_window(tmp, profile, size, count, anchor_masks, frames, stage, check)


def propagate_chunked(
    tmp: Path,
    profile: dict[str, Any],
    note: dict[str, Any],
    size: list[int],
    frame_loader,
    stage,
    check,
    *,
    checkpoint_dir: Path | None = None,
    chunk_runner=None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Propagate mattes across arbitrary-length shots via overlapping resumable chunks.

    - `frame_loader(c_start, c_end)` yields RGB16 frames for global note-relative slice `[c_start, c_end)`.
    - `chunk_runner(chunk_tmp, chunk_info, anchor_masks, frames_iter)` optional injectable backend
      returning `(planes_uint8[chunk_len, h, w], chunk_receipt)` for deterministic testing or custom runners.
    """
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    start_ts = time.monotonic()
    chunk_frames = int(profile.get("chunk_frames", profile.get("max_frames", DEFAULT_CHUNK_FRAMES)))
    overlap_frames = int(profile.get("overlap_frames", DEFAULT_OVERLAP_FRAMES))
    min_seam_iou = float(profile.get("min_seam_iou", DEFAULT_MIN_SEAM_IOU))
    max_area_ratio = float(profile.get("max_area_ratio", 3.0))
    max_centroid_shift = float(profile.get("max_centroid_shift", 0.25))

    plan = plan_tracking_chunks(
        note["start"],
        note["end"],
        note["anchors"],
        chunk_frames=chunk_frames,
        overlap_frames=overlap_frames,
    )
    chunks = plan["chunks"]
    if len(chunks) == 1 and chunk_runner is None:
        return propagate(
            tmp,
            profile,
            note,
            size,
            frame_loader(note["start"], note["end"]),
            stage,
            check,
        )

    if chunk_runner is None:
        require(tracker_profile() == profile, "Tracker changed", "approval_stale", 409)

    w, h = int(size[0]), int(size[1])
    total = note["end"] - note["start"]
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir else (tmp / "checkpoints")
    ckpt_root.mkdir(parents=True, exist_ok=True)

    authored_by_frame = {
        int(a["frame"]): polygon(a["points"], size) for a in note["anchors"]
    }

    stitched_path = tmp / "stitched_output.bin"
    stitched = np.memmap(stitched_path, mode="w+", dtype=np.uint8, shape=(total, h, w))

    prev_planes: np.ndarray | None = None
    prev_range: list[int] | None = None
    chunk_receipts: list[dict[str, Any]] = []
    resumed_chunks: list[int] = []
    boundaries: list[dict[str, Any]] = []

    for chunk in chunks:
        check()
        idx = int(chunk["index"])
        c_start, c_end = int(chunk["range"][0]), int(chunk["range"][1])
        c_len = c_end - c_start

        # Assemble anchor masks for this chunk: authored anchors inside chunk + boundary seed from prev chunk.
        anchor_masks: dict[int, np.ndarray] = {}
        for f_abs, mask_u16 in authored_by_frame.items():
            if c_start <= f_abs < c_end:
                anchor_masks[f_abs - c_start] = mask_u16

        if idx > 0 and prev_planes is not None and prev_range is not None:
            seed_rel_in_prev = c_start - prev_range[0]
            if 0 not in anchor_masks:
                seed_plane = prev_planes[seed_rel_in_prev]
                anchor_masks[0] = (seed_plane > 0).astype(np.uint16) * 65535
        elif not anchor_masks:
            # If the earliest user anchor is in a later chunk, require at least one anchor in chunk 0
            # or propagate backward from the chunk containing the earliest anchor.
            require(
                bool(authored_by_frame),
                "At least one authored anchor is required for chunked tracking",
                "mask_unreviewed",
            )

        anchors_fingerprint = digest(
            {
                str(k): hashlib.sha256(v.tobytes()).hexdigest()
                for k, v in sorted(anchor_masks.items())
            }
        )

        ckpt_meta_path = ckpt_root / f"chunk_{idx:04d}.json"
        ckpt_bin_path = ckpt_root / f"chunk_{idx:04d}.bin"
        loaded_from_ckpt = False
        planes: np.ndarray | None = None
        c_receipt: dict[str, Any] = {}

        if ckpt_meta_path.is_file() and ckpt_bin_path.is_file():
            try:
                saved = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
                if (
                    saved.get("range") == [c_start, c_end]
                    and saved.get("anchors_sha256") == anchors_fingerprint
                    and saved.get("planes_sha256") == checksum(ckpt_bin_path)
                    and ckpt_bin_path.stat().st_size == c_len * w * h
                ):
                    planes = np.memmap(ckpt_bin_path, mode="r", dtype=np.uint8, shape=(c_len, h, w))
                    c_receipt = dict(saved.get("receipt", {}))
                    loaded_from_ckpt = True
                    resumed_chunks.append(idx)
            except (OSError, ValueError, KeyError):
                loaded_from_ckpt = False

        if not loaded_from_ckpt:
            stage(f"track chunk {idx + 1}/{len(chunks)} (frames {c_start}..{c_end - 1})")
            chunk_tmp = tmp / f"chunk_{idx:04d}"
            chunk_tmp.mkdir(parents=True, exist_ok=True)
            frames_iter = frame_loader(c_start, c_end)
            if chunk_runner is not None:
                raw_planes, c_receipt = chunk_runner(chunk_tmp, chunk, anchor_masks, frames_iter)
                raw_arr = np.asarray(raw_planes, dtype=np.uint8)
                require(
                    raw_arr.shape == (c_len, h, w) and int(raw_arr.max(initial=0)) <= 1,
                    "Invalid chunk matte shape or values",
                    "output_invalid",
                )
                ckpt_bin_tmp = ckpt_root / f"chunk_{idx:04d}.bin.tmp"
                ckpt_bin_tmp.write_bytes(raw_arr.tobytes())
                ckpt_bin_tmp.replace(ckpt_bin_path)
                planes = np.memmap(ckpt_bin_path, mode="r", dtype=np.uint8, shape=(c_len, h, w))
            else:
                raw_mm, c_receipt = _run_sam_window(
                    chunk_tmp, profile, size, c_len, anchor_masks, frames_iter, stage, check
                )
                ckpt_bin_tmp = ckpt_root / f"chunk_{idx:04d}.bin.tmp"
                ckpt_bin_tmp.write_bytes(bytes(raw_mm))
                ckpt_bin_tmp.replace(ckpt_bin_path)
                planes = np.memmap(ckpt_bin_path, mode="r", dtype=np.uint8, shape=(c_len, h, w))

            ckpt_payload = {
                "chunk_index": idx,
                "range": [c_start, c_end],
                "anchors_sha256": anchors_fingerprint,
                "planes_sha256": checksum(ckpt_bin_path),
                "receipt": c_receipt,
            }
            ckpt_meta_tmp = ckpt_root / f"chunk_{idx:04d}.json.tmp"
            ckpt_meta_tmp.write_text(json.dumps(ckpt_payload, indent=2), encoding="utf-8")
            ckpt_meta_tmp.replace(ckpt_meta_path)

        assert planes is not None
        if idx == 0:
            stitched[0:c_len] = planes
        else:
            assert prev_planes is not None and prev_range is not None
            ov_start, ov_end = chunk["overlap_with_prev"]
            handoff = int(chunk["handoff_frame"])
            left_ov = prev_planes[ov_start - prev_range[0] : ov_end - prev_range[0]]
            right_ov = planes[0 : ov_end - ov_start]
            metrics = evaluate_seam(
                left_ov,
                right_ov,
                size,
                min_seam_iou=min_seam_iou,
                max_area_ratio=max_area_ratio,
                max_centroid_shift=max_centroid_shift,
            )
            boundaries.append(
                {
                    "seam_index": idx - 1,
                    "left_chunk": idx - 1,
                    "right_chunk": idx,
                    "overlap_range": [ov_start, ov_end],
                    "handoff_frame": handoff,
                    **metrics,
                }
            )
            # Write right chunk from handoff_frame onward; preserve left chunk up to handoff_frame.
            right_start_in_chunk = handoff - c_start
            stitched[handoff - note["start"] : c_end - note["start"]] = planes[right_start_in_chunk:]

        # Guarantee authored anchor frames remain exact binary masks.
        for f_abs, mask_u16 in authored_by_frame.items():
            if c_start <= f_abs < c_end:
                stitched[f_abs - note["start"]] = (mask_u16 > 0).astype(np.uint8)

        chunk_receipts.append(
            {
                "chunk_index": idx,
                "range": [c_start, c_end],
                "frames": c_len,
                "resumed": loaded_from_ckpt,
                "checkpoint_sha256": checksum(ckpt_bin_path),
                "receipt": c_receipt,
            }
        )
        prev_planes = planes
        prev_range = [c_start, c_end]

    stitched.flush()
    receipt = {
        "frames": total,
        "chunked": len(chunks) > 1,
        "chunk_count": len(chunks),
        "chunk_frames": chunk_frames,
        "overlap_frames": overlap_frames,
        "resumed_chunks": resumed_chunks,
        "chunks": chunk_receipts,
        "boundaries": boundaries,
        "elapsed_s": time.monotonic() - start_ts,
    }
    return np.memmap(stitched_path, mode="r", dtype=np.uint8, shape=(total, h, w)), receipt
