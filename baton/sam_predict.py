"""Entry point inside the offline SAM environment, not the application interpreter."""

import json
import time
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor


def main():
    start = time.monotonic()
    profile = json.loads(Path("/input/profile.json").read_text())
    metadata = distribution("sam-2").read_text("direct_url.json")
    if not metadata:
        raise SystemExit("Missing SAM provenance")
    origin = json.loads(metadata)
    if (
        origin["vcs_info"]["commit_id"] != profile["commit"]
        or torch.__version__ != profile["torch"]
        or torch.version.hip != profile["hip"]
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1100"
    ):
        raise SystemExit("SAM runtime or GPU changed")
    free, total = torch.cuda.mem_get_info()
    used = int(Path("/sys/class/drm/renderD128/device/mem_info_vram_used").read_text())
    if min(free, total - used) < 8 * 2**30:
        raise SystemExit("Need 8 GiB free before loading SAM")
    torch.cuda.set_per_process_memory_fraction(0.25)
    torch.manual_seed(profile["seed"])
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        "/model.pt",
        device="cuda",
        apply_postprocessing=False,
        hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"],
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state("/input/frames", offload_video_to_cpu=True)
        n, h, w = state["num_frames"], state["video_height"], state["video_width"]
        anchors = {}
        for path in sorted(Path("/input").glob("*.png")):
            index = int(path.stem)
            with Image.open(path) as image:
                prompt = np.asarray(image) > 0
            _, _, logits = predictor.add_new_mask(state, frame_idx=index, obj_id=1, mask=prompt)
            anchors[index] = (logits[0, 0] > 0).cpu().numpy()
        first = min(anchors)
        ready = time.monotonic()
        seen = set()
        with open("/output", "r+b") as output:
            for reverse in [False, True] if first else [False]:
                results = predictor.propagate_in_video(
                    state, start_frame_idx=first, reverse=reverse
                )
                for i, ids, logits in results:
                    if (
                        ids != [1]
                        or not logits.is_cuda
                        or logits.shape != (1, 1, h, w)
                        or not torch.isfinite(logits).all()
                    ):
                        raise ValueError("Invalid SAM logits")
                    mask = (logits[0, 0] > 0).cpu().numpy()
                    if i in anchors and not np.array_equal(mask, anchors[i]):
                        raise ValueError("SAM lost a correction anchor")
                    if reverse and i == first:
                        continue
                    if i in seen or not 0 <= i < n:
                        raise ValueError("Unexpected propagated frame")
                    seen.add(i)
                    output.seek(i * w * h)
                    output.write(mask.tobytes())
            if len(seen) != n:
                raise ValueError("Incomplete propagation")
    print(
        json.dumps(
            dict(
                frames=n,
                anchors=sorted(anchors),
                free_before=free,
                load_and_prompt_s=ready - start,
                propagation_s=time.monotonic() - ready,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
        )
    )


if __name__ == "__main__":
    main()
