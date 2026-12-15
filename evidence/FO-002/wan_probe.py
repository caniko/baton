"""One-frame VACE prerequisite probe. Run offline via wan-probe.sh, never as an app worker."""

import os
import resource
import socket
import sys
import time
from importlib.metadata import distribution
from pathlib import Path

import torch
from torch.nn import functional as F


def admit():
    assert os.readlink("/proc/self/ns/net") != sys.argv[1]
    assert all(name == "lo" for _, name in socket.if_nameindex())
    assert not Path("/home").exists() and not Path("/run").exists()
    for line in Path("/wan.lock").read_text().splitlines():
        if "==" in line:
            name, version = line.split()[0].split("==")
            package = distribution(name)
            assert package.version == version and package.locate_file("") == Path("/overlay"), name
    assert torch.version.hip and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(":")[0] == "gfx1100"
    free, total = torch.cuda.mem_get_info()
    used = int(Path("/sys/class/drm/renderD128/device/mem_info_vram_used").read_text())
    if min(free, total - used) < 8 * 2**30:
        sys.exit("Need 8 GiB free before loading weights")
    torch.cuda.set_per_process_memory_fraction(0.25)
    print(sys.version, torch.__version__, torch.version.hip, props.gcnArchName, free, total)


def sdpa(q, k, v, *, k_lens=None, window_size=(-1, -1)):
    # Only the two noncausal, global, batch-one VACE 1.3B signatures. No q padding mask.
    if window_size != (-1, -1):
        raise ValueError("Unsupported VACE attention options")
    if q.shape[0] != 1 or k.shape[0] != 1 or v.dtype != torch.bfloat16:
        raise ValueError("Unsupported VACE attention profile")
    length = k.shape[1] if k_lens is None else k_lens.item()
    if not 0 < length <= k.shape[1]:
        raise ValueError("Invalid VACE key length")
    out = F.scaled_dot_product_attention(
        q.to(v.dtype).transpose(1, 2),
        k[:, :length].to(v.dtype).transpose(1, 2),
        v[:, :length].transpose(1, 2),
    )
    return out.transpose(1, 2).to(q.dtype)


def attention(weights_dir=Path("/weights")):
    from safetensors import safe_open
    from wan.modules import attention, model

    assert not attention.FLASH_ATTN_2_AVAILABLE and not attention.FLASH_ATTN_3_AVAILABLE
    print("FA2/FA3 unavailable; testing SDPA at", model.__file__)
    # Replace the direct binding for this isolated process, not Wan's unused fallback.
    setattr(model, "flash_attention", sdpa)
    q = torch.randn(1, 65, 12, 128, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q, dtype=torch.bfloat16)
    # Explicit FP32 reference. Large padding values must not affect any query.
    for length in (65, 60):
        v[:, length:] = 32
        lengths = torch.tensor([length]) if length < 65 else None
        result = model.flash_attention(q, k, v, k_lens=lengths)
        logits = torch.einsum("bqhd,bkhd->bhqk", q.bfloat16().float(), k.bfloat16().float())
        logits[..., length:] = -torch.inf
        expected = torch.einsum("bhqk,bkhd->bqhd", (logits / 128**0.5).softmax(-1), v.float())
        torch.testing.assert_close(result, expected, rtol=0.01, atol=0.005)
        print("reference", length, "max_abs", (result - expected).abs().max().item())

    freqs = torch.cat([model.rope_params(1024, d) for d in (44, 42, 42)], dim=1).cuda()
    x = torch.randn(1, 1560, 1536, device="cuda")
    layers = {"self_attn": model.WanSelfAttention, "cross_attn": model.WanT2VCrossAttention}
    with safe_open(weights_dir / "diffusion_pytorch_model.safetensors", framework="pt") as weights:
        for name, cls in layers.items():
            prefix = f"blocks.0.{name}."
            layer = cls(1536, 12).eval()
            layer.load_state_dict(
                {
                    key.removeprefix(prefix): weights.get_tensor(key)
                    for key in weights.keys()
                    if key.startswith(prefix)
                },
                assign=True,
            )
            layer.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if name == "self_attn":
                    y = layer(x, torch.tensor([1560]), torch.tensor([[1, 30, 52]]), freqs)
                else:
                    y = layer(x, torch.randn(1, 512, 1536, device="cuda"), None)
            assert y.shape == x.shape and torch.isfinite(y).all() and y.std() > 0
            print(name, list(y.shape), y.dtype, "std", y.float().std().item())


def conditioning():
    from wan.modules.tokenizers import HuggingfaceTokenizer
    from wan.modules.vae import WanVAE
    from wan.utils.vace_processor import VaceVideoProcessor
    from wan.vace import WanVace

    tokenizer = HuggingfaceTokenizer(
        name="/weights/google/umt5-xxl", seq_len=512, clean="whitespace"
    )
    ids, mask = tokenizer(["Change the moving circle to matte copper"], return_mask=True)
    print("prompt tokens", ids[mask.bool()].tolist())
    area = 832 * 480
    reader = VaceVideoProcessor((4, 16, 16), area, area, 16, 16, True, 32760, True)
    rgb, raw, frames, size, rate = reader.load_video_pair("/chart.mp4", "/mask.mp4")
    assert frames == list(range(81)) and rgb.shape == raw.shape == (3, 81, 480, 832)
    support = ((raw[:1] + 1) / 2).clamp(0, 1)
    assert support[0, 0, 240, 138] == 1 and support[0, 0, 0, 0] == 0
    count = (support > 0.5).sum().item()
    assert count == 2343308
    print("frames 0..80", size, rate, "white samples", count)
    # Keep one frame, not views backed by the full video. CPU FP32 avoids the GPU
    # Conv3d workspace that exceeded the shared allocator budget.
    x, mask = rgb[:, :1].clone(), support[:, :1].clone()
    del rgb, support, raw

    # Only the VAE methods, not WanVace.__init__ (which loads the whole transformer and T5).
    class Probe(WanVace):
        def __init__(self):
            self.vae_stride = (4, 8, 8)
            self.vae = WanVAE(vae_pth="/weights/Wan2.1_VAE.pth", device="cpu")

    probe = Probe()
    print("VAE", probe.vae.device, probe.vae.dtype, "MKLDNN", torch.backends.mkldnn.is_available())
    z = probe.vace_encode_frames([x], [None], masks=[mask])
    m = probe.vace_encode_masks([mask])
    context = probe.vace_latent(z, m)[0]
    assert context.shape == (96, 1, 60, 104) and torch.isfinite(context).all()
    assert torch.equal(
        context[32:].reshape(8, 8, 1, 60, 104).permute(2, 3, 0, 4, 1).reshape_as(mask), mask
    )
    assert not torch.equal(context[:16], context[16:32])
    print("context", list(context.shape), context.dtype, "white", (m[0] > 0.5).sum().item())
    decoded = probe.vae.decode([context[:16]])[0]
    assert decoded.shape == x.shape and torch.isfinite(decoded).all() and decoded.std() > 0
    print("inactive decode", list(decoded.shape), decoded.dtype, "std", decoded.std().item())


if __name__ == "__main__":
    admit()
    torch.manual_seed(17)
    with torch.inference_mode():
        for stage in (attention, conditioning):
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            print("start", stage.__name__)
            stage()
            torch.cuda.synchronize()
            print("done", stage.__name__, time.monotonic() - start, "s")
            print(
                "allocated/reserved",
                torch.cuda.max_memory_allocated(),
                torch.cuda.max_memory_reserved(),
            )
    for name in ("torch", "numpy", "transformers", "diffusers", "decord", "wan"):
        print(name, sys.modules[name].__file__)
    print("peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
