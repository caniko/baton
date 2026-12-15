"""One offline CUDA chart qualification, using the previously measured Atlas UMT5 stage."""

import gc
import hashlib
import os
import signal
import socket
import sys
import tarfile
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

INPUT = Path("/tmp/nomad-input")
WEIGHTS = INPUT / "weights"
OVERLAY = Path("/tmp/nomad-overlay")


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


def unpack(pipe):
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
    verify(
        INPUT,
        INPUT / "checksums.sha256",
        "7026c35e0a8ceb29d37f5be104aa6b7af9123bd92874b919eb1f7fc1575ee26c",
    )
    verify(
        OVERLAY,
        root / "nomad-overlay.sha256",
        "1a5b8dccee9a4814a3c84976eb19dda273ee637a9ff7b3b17254bff90a490d73",
    )
    code = hashlib.sha256()
    for path in sorted((p for p in (root / "wan").rglob("*") if p.is_file()), key=str):
        code.update(f"{digest(path)}  {path.relative_to(root)}\n".encode())
    assert code.hexdigest() == "49094fbb943955cfdb7fa12657d56e4443ed77afcdf601c13124d7df3ed16f80"
    print("verified Wan", code.hexdigest())
    sys.path[:0] = [str(OVERLAY), str(root)]


def prompts():
    from wan_cpu import PROFILE, PROMPT

    with safe_open(INPUT / "prompt.safetensors", framework="pt") as store:
        assert store.metadata() == {
            "prompt": PROMPT,
            "negative_sha256": hashlib.sha256(PROFILE["sample_neg_prompt"].encode()).hexdigest(),
            "umt5_sha256": "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d",
        }
        texts = [store.get_tensor(name).cuda() for name in ("positive", "negative")]
    for text, length in zip(texts, (8, 126), strict=True):
        assert text.shape == (length, 4096) and text.dtype == torch.bfloat16
        assert torch.isfinite(text).all()
    print("UMT5 from Atlas", PROMPT, [list(t.shape) for t in texts])
    return texts


def release(stage):
    torch.cuda.synchronize()
    print(
        stage,
        "peak allocated/reserved",
        torch.cuda.max_memory_allocated(),
        torch.cuda.max_memory_reserved(),
    )
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def run(job, mode):
    assert all(name == "lo" for _, name in socket.if_nameindex())
    assert os.environ["HF_HUB_OFFLINE"] == "1" and not Path("/home").exists()
    assert torch.version.cuda == "13.0" and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability() == (8, 9)
    free, total = torch.cuda.mem_get_info()
    print(sys.version, torch.__version__, torch.cuda.get_device_name(), free, total)
    assert free >= 14 * 2**30
    torch.cuda.set_per_process_memory_fraction(0.88)
    torch.manual_seed(17)
    count, steps, white = {"diagnostic": (9, 4, 259676), "preview": (81, 50, 2343308)}[mode]
    signal.alarm(120)
    unpack(job / "inputs")
    from wan_cpu import Conditioning, denoise, inputs, stage
    from wan_probe import attention

    signal.alarm(0)
    with stage("attention", 60), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        attention(WEIGHTS)
    release("attention")
    with stage("reader", 60):
        texts = prompts()
        rgb, mask = inputs(INPUT / mode, count)
        assert (mask > 0.5).sum().item() == white
        rgb, mask = rgb.cuda(), mask.cuda()
    for name in ("torch", "numpy", "transformers", "diffusers", "decord", "wan", "wan.modules.t5"):
        module = sys.modules[name]
        print(name, getattr(module, "__version__", ""), module.__file__)
    with stage("one-frame-vae", 90):
        vae = Conditioning(WEIGHTS, "cuda")
        assert vae.vae.dtype == torch.float32
        first = vae.encode(rgb[:, :1], mask[:, :1])
        inactive = vae.vae.decode([first[:16]])[0]
        assert inactive.shape == rgb[:, :1].shape and torch.isfinite(inactive).all()
        assert inactive.std() > 0
        print("inactive decode", list(inactive.shape), inactive.dtype, inactive.std().item())
        del first, inactive
    release("one-frame-vae")
    with stage("source-vae"):
        context = vae.encode(rgb, mask)
        del vae, rgb, mask
    release("source-vae")
    start = time.monotonic()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        latent = denoise(context, texts, WEIGHTS, steps)
        del context, texts
    release("denoise")
    print("done denoise", round(time.monotonic() - start, 3), "s")
    with stage("output-vae"):
        decoded = Conditioning(WEIGHTS, "cuda").decode_latent([latent], [None])[0]
        assert decoded.shape == (3, count, 480, 832) and decoded.dtype == torch.float32
        assert torch.isfinite(decoded).all() and decoded.std() > 0
        print("decoded", list(decoded.shape), decoded.dtype, decoded.std().item())
    with stage("save", 30), (job / "generated.rgb").open("xb") as stream:
        frames = (
            ((decoded + 1) * 127.5).round().byte().permute(1, 2, 3, 0).contiguous().cpu().numpy()
        )
        for i, frame in enumerate(frames):
            print("RGB24", i, hashlib.sha256(frame).hexdigest())
            stream.write(frame)
    release("output-vae")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Qualification requires assertions")
    run(Path(sys.argv[1]), sys.argv[2])
