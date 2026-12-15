"""Offline control probes on the fixed five-second fixture. Run via rocm-smoke.sh."""

import hashlib
import json
import os
import socket
import sys
import time
from importlib.metadata import distribution
from pathlib import Path

import cv2
import numpy as np
import torch
from depth_anything_v2.dpt import DepthAnythingV2
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor


def check_device():
    assert os.readlink("/proc/self/ns/net") != sys.argv[1]
    assert all(name == "lo" for _, name in socket.if_nameindex())
    assert not Path("/home").exists() and not Path("/run").exists()
    origin = distribution("sam-2").read_text("direct_url.json")
    assert origin
    rev = json.loads(origin)["vcs_info"]["commit_id"]
    assert rev == "2b90b9f5ceec907a1c18123530e92e794ad901a4"
    assert torch.version.hip and torch.cuda.device_count() == 1
    device = torch.cuda.get_device_properties(0)
    assert device.gcnArchName.split(":")[0] == "gfx1100"
    free, total = torch.cuda.mem_get_info()
    used = int(Path("/sys/class/drm/renderD128/device/mem_info_vram_used").read_text())
    if min(free, total - used) < 8 * 2**30:
        sys.exit("Need 8 GiB free before loading weights")
    torch.cuda.set_per_process_memory_fraction(0.25)
    print(rev, torch.__version__, torch.version.hip, device.gcnArchName, free, total)


def truth(anchor, i):
    # Exact displacement of the circle in baton.model_fixture._rgb.
    return np.roll(anchor, (i - i // 5) * 5, axis=1)


def propagate(predictor, state, start, reverse=False):
    results = predictor.propagate_in_video(state, start_frame_idx=start, reverse=reverse)
    for i, ids, logits in results:
        assert ids == [1] and logits.is_cuda
        assert logits.shape == (1, 1, 480, 832) and torch.isfinite(logits).all()
        yield i, (logits[0, 0] > 0).cpu().numpy()


def iou(mask, expected):
    return np.count_nonzero(mask & expected) / np.count_nonzero(mask | expected)


def occlusion(predictor, anchor):
    state = predictor.init_state("/hidden", offload_video_to_cpu=True)
    predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=anchor)
    masks = dict(propagate(predictor, state, 0))
    assert sorted(masks) == list(range(24))
    predictor.add_new_mask(state, frame_idx=16, obj_id=1, mask=truth(anchor, 16))
    corrected = dict(propagate(predictor, state, 16))
    assert sorted(corrected) == list(range(16, 24))
    backward = dict(propagate(predictor, state, 16, reverse=True))
    assert sorted(backward) == list(range(17))
    assert np.array_equal(backward[16], corrected[16])
    print(
        json.dumps(
            {
                "hidden_area": [int(np.count_nonzero(masks[i])) for i in range(8, 16)],
                "reverse_hidden_area": [int(np.count_nonzero(backward[i])) for i in range(8, 16)],
                "correction_changed_pixels": int(np.count_nonzero(masks[16] != corrected[16])),
                "reappeared_iou": [iou(masks[i], truth(anchor, i)) for i in range(16, 24)],
                "corrected_iou": [iou(corrected[i], truth(anchor, i)) for i in range(16, 24)],
            }
        )
    )


def track():
    anchor = np.asarray(Image.open("/inputs/anchor-0.png")) > 0
    start = time.monotonic()
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        "/model.pt",
        device="cuda",
        apply_postprocessing=False,
        # Otherwise propagation overwrites the new mask at an already tracked frame.
        hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"],
    )
    assert next(predictor.parameters()).is_cuda
    with torch.autocast("cuda", dtype=torch.bfloat16):
        track_chart(predictor, anchor, start)
        occlusion(predictor, anchor)


def track_chart(predictor, anchor, start):
    ious = []
    state = predictor.init_state("/frames", offload_video_to_cpu=True)
    assert state["num_frames"] == 120
    predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=anchor)
    torch.cuda.synchronize()
    ready = time.monotonic()
    with open("/masks.gray", "wb") as output:
        for i, mask in propagate(predictor, state, 0):
            assert i == len(ious)
            ious.append(iou(mask, truth(anchor, i)))
            (mask.astype(np.uint8) * 255).tofile(output)
    assert len(ious) == 120
    print(
        json.dumps(
            {
                "frames": len(ious),
                "anchor_iou": ious[0],
                "min_propagated_iou": min(ious[1:]),
                "mean_propagated_iou": float(np.mean(ious[1:])),
                "worst_frame": int(np.argmin(ious[1:])) + 1,
                "load_and_anchor_s": ready - start,
                "propagation_and_qc_s": time.monotonic() - ready,
            }
        )
    )


def depth():
    model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load("/depth.pth", map_location="cpu", weights_only=True))
    model.cuda().eval()
    assert next(model.parameters()).is_cuda
    chart = cv2.VideoCapture("/inputs/chart.mp4")
    rgb = hashlib.sha256()
    frames = np.empty((80, 480, 832), np.float32)
    for frame in frames:
        ok, bgr = chart.read()
        assert ok
        rgb.update(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        frame[:] = model.infer_image(bgr, input_size=518)
        assert np.isfinite(frame).all() and np.ptp(frame) > 0
    ok, pad = chart.read()
    assert ok and np.array_equal(bgr, pad) and not chart.read()[0]
    rgb.update(cv2.cvtColor(pad, cv2.COLOR_BGR2RGB))
    assert rgb.hexdigest() == "a1c1f216b30fd9110cd5e3102a582fd94a05e022c40d62e49da393c9a71144b7"
    chart.release()
    # One scale for the entire clip, not an independent exposure for every frame.
    low, high = float(frames.min()), float(frames.max())
    frames -= low
    frames *= 255 / (high - low)
    with open("/depth.gray", "wb") as output:
        for frame in frames:
            np.rint(frame).astype(np.uint8).tofile(output)
        np.rint(frames[-1]).astype(np.uint8).tofile(output)
    print(json.dumps({"depth_min": low, "depth_max": high, "opencv": cv2.__version__}))


@torch.inference_mode()
def main():
    check_device()
    cv2.setNumThreads(2)
    torch.manual_seed(17)
    for probe in (track, depth):
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        probe()
        print(
            json.dumps(
                {
                    "probe": probe.__name__,
                    "seconds": time.monotonic() - start,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
            )
        )
    masks = np.memmap("/masks.gray", dtype=np.uint8, mode="r", shape=(120, 480, 832))
    window = json.loads(Path("/inputs/manifest.json").read_text())["window"]
    with open("/mask.gray", "wb") as output:
        for i in window["sample"] + [window["sample"][-1]] * window["pad_tail"]:
            masks[i].tofile(output)


if __name__ == "__main__":
    main()
