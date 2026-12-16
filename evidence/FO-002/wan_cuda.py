"""Offline CUDA VACE qualification supporting legacy and reference/control-conditioned profiles."""

import gc
import hashlib
import importlib
import json
import os
import signal
import socket
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

INPUT = Path("/tmp/nomad-input")
WEIGHTS = INPUT / "weights"
OVERLAY = Path("/tmp/nomad-overlay")
LEGACY_INPUT_SHA = "7026c35e0a8ceb29d37f5be104aa6b7af9123bd92874b919eb1f7fc1575ee26c"
OVERLAY_SHA = "1a5b8dccee9a4814a3c84976eb19dda273ee637a9ff7b3b17254bff90a490d73"
WAN_TREE_SHA = "49094fbb943955cfdb7fa12657d56e4443ed77afcdf601c13124d7df3ed16f80"
UMT5_SHA = "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory, manifest, expected):
    assert digest(manifest) == expected, manifest
    files = set()
    for line in manifest.read_text().splitlines():
        checksum, name = line.split("  ", 1)
        path = directory / name
        assert digest(path) == checksum, name
        files.add(path)
    actual = {p for p in directory.rglob("*") if p.is_file()}
    assert actual - {manifest} == files
    print("verified", manifest, expected, len(files))


def unpack(pipe, expected_input_sha):
    # The worker has no network and no mount of host scratch. Check all bytes before import.
    root = Path("/tmp")
    roots = {"nomad-input", "nomad-overlay", "nomad-overlay.sha256", "wan"}
    with (
        pipe.open("rb") as stream,
        tarfile.open(fileobj=stream, mode="r|", bufsize=1024**2) as archive,
    ):
        for entry in archive:
            assert entry.isdir() or entry.isreg()
            assert entry.name.split("/")[0] in roots
            assert ".." not in Path(entry.name).parts
            archive.extract(entry, path=root, filter="data")
        # Consume the final tar block before closing the FIFO on the sender.
        while stream.read(65536):
            pass
    verify(INPUT, INPUT / "checksums.sha256", expected_input_sha)
    verify(OVERLAY, root / "nomad-overlay.sha256", OVERLAY_SHA)
    code = hashlib.sha256()
    for path in sorted((p for p in (root / "wan").rglob("*") if p.is_file()), key=str):
        code.update(f"{digest(path)}  {path.relative_to(root)}\n".encode())
    assert code.hexdigest() == WAN_TREE_SHA
    print("verified Wan", code.hexdigest())
    sys.path[:0] = [str(OVERLAY), str(root)]


def load_prompt(path, expected_prompt):
    from wan_cpu import PROFILE

    neg_sha = hashlib.sha256(PROFILE["sample_neg_prompt"].encode()).hexdigest()
    with safe_open(path, framework="pt") as store:
        meta = store.metadata()
        assert meta == {
            "prompt": expected_prompt,
            "negative_sha256": neg_sha,
            "umt5_sha256": UMT5_SHA,
        }, meta
        texts = [store.get_tensor(name).cuda() for name in ("positive", "negative")]
    for text in texts:
        assert text.ndim == 2 and text.shape[1] == 4096 and text.dtype == torch.bfloat16
        assert 1 <= text.shape[0] <= 512 and torch.isfinite(text).all()
    print("UMT5 from Atlas", expected_prompt, [list(t.shape) for t in texts])
    return texts


def load_video_and_mask(src_video_path, src_mask_path, count):
    from wan.utils import VaceVideoProcessor

    area = 832 * 480
    reader = VaceVideoProcessor((4, 16, 16), area, area, 16, 16, True, 32760, True)
    if src_mask_path is not None:
        rgb, raw, frames, size, rate = reader.load_video_pair(
            str(src_video_path), str(src_mask_path)
        )
        assert frames == list(range(count)) and rgb.shape == raw.shape == (3, count, 480, 832)
        mask = ((raw[:1] + 1) / 2).clamp(0, 1)
    else:
        rgb, frames, size, rate = reader.load_video(str(src_video_path))
        assert frames == list(range(count)) and rgb.shape == (3, count, 480, 832)
        mask = torch.ones((1, count, 480, 832), dtype=torch.float32)
    print("reader", frames, size, rate, "white per frame", (mask > 0.5).sum((0, 2, 3)).tolist())
    return rgb, mask


def load_ref_images(paths):
    if not paths:
        return None
    refs = []
    for rel in paths:
        img = Image.open(INPUT / rel).convert("RGB")
        arr = np.asarray(img, dtype=np.float32)
        assert arr.shape == (480, 832, 3), arr.shape
        tensor = torch.from_numpy(arr).permute(2, 0, 1).div_(127.5).sub_(1.0).unsqueeze(1).cuda()
        assert torch.isfinite(tensor).all()
        refs.append(tensor)
        print("ref_image", rel, list(tensor.shape), tensor.dtype)
    return refs


def release(stage_name):
    torch.cuda.synchronize()
    print(
        stage_name,
        "peak allocated/reserved",
        torch.cuda.max_memory_allocated(),
        torch.cuda.max_memory_reserved(),
    )
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def execute_profile(job, spec):
    from wan_cpu import Conditioning, denoise, stage

    name = spec["name"]
    count = int(spec["count"])
    steps = int(spec["steps"])
    shift = float(spec.get("shift", 16.0))
    guidance = float(spec.get("guidance", 5.0))
    seed = int(spec.get("seed", 17))
    context_scale = float(spec.get("context_scale", 1.0))
    expected_white = int(spec["expected_white"])
    output_name = spec.get("output_name", "generated.rgb")

    print(
        "=== profile",
        name,
        f"count={count}",
        f"steps={steps}",
        f"shift={shift}",
        f"guidance={guidance}",
        f"seed={seed}",
        f"scale={context_scale}",
        f"refs={spec.get('ref_images', [])}",
        "===",
    )
    torch.manual_seed(seed)
    with stage(f"{name}:reader", 60):
        texts = load_prompt(INPUT / spec["prompt_file"], spec["prompt"])
        mask_rel = spec.get("src_mask")
        rgb, mask = load_video_and_mask(
            INPUT / spec["src_video"],
            (INPUT / mask_rel) if mask_rel is not None else None,
            count,
        )
        assert (mask > 0.5).sum().item() == expected_white, (
            (mask > 0.5).sum().item(),
            expected_white,
        )
        rgb, mask = rgb.cuda(), mask.cuda()
        refs = load_ref_images(spec.get("ref_images", []))
    ref_count = len(refs) if refs else 0
    with stage(f"{name}:one-frame-vae", 90):
        vae = Conditioning(WEIGHTS, "cuda")
        assert vae.vae.dtype == torch.float32
        probe_refs = refs[:1] if refs else None
        first = vae.encode(rgb[:, :1], mask[:, :1], ref_images=probe_refs)
        probe_ref_count = 1 if probe_refs else 0
        check_branch = first[16:32, probe_ref_count:] if mask_rel is None else first[:16, probe_ref_count:]
        check_dec = vae.vae.decode([check_branch])[0]
        assert check_dec.shape == rgb[:, :1].shape and torch.isfinite(check_dec).all()
        assert check_dec.std() > 0
        print("one-frame decode", list(check_dec.shape), check_dec.dtype, check_dec.std().item())
        del first, check_branch, check_dec, probe_refs
    release(f"{name}:one-frame-vae")
    with stage(f"{name}:source-vae"):
        context = vae.encode(rgb, mask, ref_images=refs)
        del vae, rgb, mask, refs
    release(f"{name}:source-vae")
    start = time.monotonic()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        latent = denoise(
            context,
            texts,
            WEIGHTS,
            steps,
            shift=shift,
            guidance=guidance,
            seed=seed,
            context_scale=context_scale,
        )
        del context, texts
    release(f"{name}:denoise")
    print("done denoise", name, round(time.monotonic() - start, 3), "s")
    with stage(f"{name}:output-vae"):
        ref_trim = ([None] * ref_count) if ref_count else None
        decoded = Conditioning(WEIGHTS, "cuda").decode_latent([latent], [ref_trim])[0]
        assert decoded.shape == (3, count, 480, 832) and decoded.dtype == torch.float32
        assert torch.isfinite(decoded).all() and decoded.std() > 0
        print("decoded", name, list(decoded.shape), decoded.dtype, decoded.std().item())
        del latent
    with stage(f"{name}:save", 30), (job / output_name).open("xb") as stream:
        frames = (
            ((decoded + 1) * 127.5)
            .round()
            .clamp(0, 255)
            .byte()
            .permute(1, 2, 3, 0)
            .contiguous()
            .cpu()
            .numpy()
        )
        for i, frame in enumerate(frames):
            print("RGB24", name, i, hashlib.sha256(frame).hexdigest())
            stream.write(frame)
        del decoded, frames
    release(f"{name}:output-vae")


@torch.inference_mode()
def run(job, mode, manifest_sha=None, profile_names=None):
    assert all(name == "lo" for _, name in socket.if_nameindex())
    assert os.environ["HF_HUB_OFFLINE"] == "1" and not Path("/home").exists()
    assert torch.version.cuda == "13.0" and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability() == (8, 9)
    free, total = torch.cuda.mem_get_info()
    print(sys.version, torch.__version__, torch.cuda.get_device_name(), free, total)
    assert free >= 14 * 2**30
    torch.cuda.set_per_process_memory_fraction(0.88)
    torch.manual_seed(17)
    signal.alarm(120)
    expected_sha = manifest_sha or LEGACY_INPUT_SHA
    unpack(job / "inputs", expected_sha)
    from wan_cpu import PROMPT, stage
    from wan_probe import attention

    signal.alarm(0)
    with stage("attention", 60), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        attention(WEIGHTS)
    release("attention")
    for mod_name in ("torch", "numpy", "transformers", "diffusers", "decord", "wan", "wan.modules.t5"):
        module = importlib.import_module(mod_name)
        print(mod_name, getattr(module, "__version__", ""), module.__file__)

    if mode == "suite":
        catalog = json.loads((INPUT / "profiles.json").read_text())
        assert profile_names, "Specify at least one profile name in suite mode"
        for prof_name in profile_names:
            execute_profile(job, catalog[prof_name])
    else:
        count, steps, white = {"diagnostic": (9, 4, 259676), "preview": (81, 50, 2343308)}[mode]
        execute_profile(
            job,
            {
                "name": mode,
                "count": count,
                "steps": steps,
                "shift": 16.0,
                "guidance": 5.0,
                "seed": 17,
                "context_scale": 1.0,
                "src_video": f"{mode}/chart.mp4",
                "src_mask": f"{mode}/mask.mp4",
                "expected_white": white,
                "ref_images": [],
                "prompt_file": "prompt.safetensors",
                "prompt": PROMPT,
                "output_name": "generated.rgb",
            },
        )


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Qualification requires assertions")
    if sys.argv[2] == "suite":
        run(Path(sys.argv[1]), "suite", manifest_sha=sys.argv[3], profile_names=sys.argv[4:])
    else:
        run(Path(sys.argv[1]), sys.argv[2])
