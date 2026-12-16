"""CPU-only VACE diagnostic. One 9-frame schedule, not the five-second preview profile."""

import gc
import hashlib
import json
import os
import resource
import signal
import socket
import sys
import time
from contextlib import contextmanager
from importlib.metadata import distribution
from pathlib import Path

import torch
from safetensors.torch import load_file
from wan.configs import WAN_CONFIGS
from wan.modules import model
from wan.modules.t5 import umt5_xxl
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.vace_model import VaceWanModel
from wan.modules.vae import WanVAE
from wan.utils import FlowUniPCMultistepScheduler, VaceVideoProcessor
from wan.vace import WanVace
from wan_probe import sdpa

PROFILE = WAN_CONFIGS["vace-1.3B"]
PROMPT = "Change the moving circle to matte copper"
WEIGHTS = Path("/weights")


@contextmanager
def stage(name, deadline=300):
    start = time.monotonic()
    print("start", name, "limit_s", deadline)
    signal.alarm(deadline)
    try:
        yield
    finally:
        signal.alarm(0)
        state = "failed" if sys.exception() else "done"
        elapsed = round(time.monotonic() - start, 3)
        print(state, name, elapsed, "s", resource.getrusage(0).ru_maxrss, "KiB peak RSS")


def check_runtime():
    assert os.readlink("/proc/self/ns/net") != sys.argv[1]
    assert all(name == "lo" for _, name in socket.if_nameindex())
    assert not any(Path(p).exists() for p in ("/home", "/run", "/dev/kfd", "/dev/dri"))
    assert not torch.cuda.is_available() and torch.get_num_threads() <= 6
    for line in Path("/wan.lock").read_text().splitlines():
        if "==" in line:
            name, version = line.split()[0].split("==")
            package = distribution(name)
            assert package.version == version and package.locate_file("") == Path("/overlay"), name
    print(sys.version, torch.__version__, "CPU threads", torch.get_num_threads())
    for name in ("torch", "numpy", "transformers", "diffusers", "wan", "wan.modules.t5"):
        print(name, sys.modules[name].__file__)
    # Use the same batch-one global SDPA binding as the ROCm prerequisite probe.
    setattr(model, "flash_attention", sdpa)
    q = torch.randn(1, 65, 12, 128)
    k = torch.randn_like(q)
    v = torch.randn_like(q, dtype=torch.bfloat16)
    for length in (65, 60):
        v[:, length:] = 32
        lengths = torch.tensor([length]) if length < 65 else None
        result = model.flash_attention(q, k, v, k_lens=lengths)
        logits = torch.einsum("bqhd,bkhd->bhqk", q.bfloat16().float(), k.bfloat16().float())
        logits[..., length:] = -torch.inf
        expected = torch.einsum("bhqk,bkhd->bqhd", (logits / 128**0.5).softmax(-1), v.float())
        torch.testing.assert_close(result, expected, rtol=0.01, atol=0.005)
        print("CPU SDPA", length, "max_abs", (result - expected).abs().max().item())


def inputs(directory, count):
    area = 832 * 480
    reader = VaceVideoProcessor((4, 16, 16), area, area, 16, 16, True, 32760, True)
    rgb, raw, frames, size, rate = reader.load_video_pair(
        str(directory / "chart.mp4"), str(directory / "mask.mp4")
    )
    assert frames == list(range(count)) and rgb.shape == raw.shape == (3, count, 480, 832)
    mask = ((raw[:1] + 1) / 2).clamp(0, 1)
    assert mask[0, 0, 240, 138] == 1 and mask[0, 0, 0, 0] == 0
    print("reader", frames, size, rate, "white per frame", (mask > 0.5).sum((0, 2, 3)).tolist())
    return rgb, mask


def text():
    tokenizer = HuggingfaceTokenizer(
        name="/weights/google/umt5-xxl", seq_len=512, clean="whitespace"
    )
    encoder = umt5_xxl(encoder_only=True, dtype=torch.bfloat16, device="meta").eval()
    state = torch.load(
        "/weights/" + PROFILE["t5_checkpoint"], map_location="cpu", mmap=True, weights_only=True
    )
    encoder.load_state_dict(state, assign=True)
    assert all(p.dtype == torch.bfloat16 and p.device.type == "cpu" for p in encoder.parameters())
    negative = PROFILE["sample_neg_prompt"]
    print("prompt", PROMPT, "negative sha256", hashlib.sha256(negative.encode()).hexdigest())
    ids, mask = tokenizer([PROMPT, negative], return_mask=True, add_special_tokens=True)
    # Both prompts share one encoder traversal. Remove only trailing masked tokens.
    context = encoder(ids, mask)
    assert context.shape == (2, 512, 4096) and torch.isfinite(context).all()
    lengths = mask.sum(1).tolist()
    print("UMT5", list(context.shape), context.dtype, lengths)
    return [row[:n].clone() for row, n in zip(context, lengths, strict=True)]


class Conditioning(WanVace):
    def __init__(self, weights, device):
        self.vae_stride = PROFILE["vae_stride"]
        self.vae = WanVAE(vae_pth=str(weights / PROFILE["vae_checkpoint"]), device=device)

    def encode(self, rgb, mask, ref_images=None):
        refs = ref_images if ref_images else None
        ref_count = len(refs) if refs is not None else 0
        z = self.vace_encode_frames([rgb], [refs], masks=[mask])
        m = self.vace_encode_masks([mask], [refs])
        context = self.vace_latent(z, m)[0]
        count = mask.shape[1]
        depth = (count + 3) // 4
        assert context.shape == (96, ref_count + depth, 60, 104) and torch.isfinite(context).all()
        assert not torch.equal(context[:16, ref_count:], context[16:32, ref_count:])
        if ref_count:
            assert torch.equal(context[32:, :ref_count], torch.zeros_like(context[32:, :ref_count]))
        # Undo 8x8 channel packing and independently check the nearest-exact frame centers.
        indices = [(2 * i + 1) * count // (2 * depth) for i in range(depth)]
        recovered = context[32:, ref_count:].reshape(8, 8, depth, 60, 104).permute(2, 3, 0, 4, 1)
        assert torch.equal(recovered.reshape(1, depth, 480, 832), mask[:, indices])
        white = (m[0] > 0.5).sum((0, 2, 3)).tolist()
        print("conditioning", list(context.shape), context.dtype, "refs", ref_count, white)
        return context

def transformer(weights, device):
    config = json.loads((weights / "config.json").read_bytes())
    with torch.device("meta"):
        net = VaceWanModel(**{k: v for k, v in config.items() if not k.startswith("_")}).eval()
    net.load_state_dict(load_file(weights / "diffusion_pytorch_model.safetensors"), assign=True)
    # The unregistered RoPE buffer isn't in the state dict.
    net.freqs = torch.cat([model.rope_params(1024, d) for d in (44, 42, 42)], dim=1).to(device)
    for layer in net.modules():
        if isinstance(layer, (model.WanLayerNorm, model.WanRMSNorm)):
            layer.float()
    if device.type == "cpu":
        for layer in (net.time_embedding, net.time_projection, net.head):
            layer.forward = torch.autocast("cpu", enabled=False)(layer.forward)
    net.to(device)
    assert all(p.device == device for p in net.parameters())
    print("VACE blocks", len(net.vace_blocks), "base blocks", len(net.blocks))
    return net


def denoise(
    context,
    texts,
    weights,
    steps,
    *,
    shift=16.0,
    guidance=5.0,
    seed=17,
    context_scale=1.0,
):
    device = context.device
    shape = (16, *context.shape[1:])
    with stage("transformer-load", 120):
        net = transformer(weights, device)
        scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=1000, shift=1, use_dynamic_shifting=False
        )
        scheduler.set_timesteps(steps, device=device, shift=shift)
        generator = torch.Generator(device=device).manual_seed(seed)
        latent = torch.randn(shape, generator=generator, dtype=torch.float32, device=device)
        assert len(scheduler.timesteps) == steps
        print(
            "UniPC",
            scheduler.timesteps.tolist(),
            "guidance",
            guidance,
            "shift",
            shift,
            "seed",
            seed,
            "scale",
            context_scale,
        )
    for t in scheduler.timesteps:
        predictions = []
        for branch, embedding in zip(("positive", "negative"), texts, strict=True):
            with (
                stage(f"t={t.item()}:{branch}"),
                torch.autocast(
                    device.type, dtype=torch.bfloat16, cache_enabled=device.type == "cpu"
                ),
            ):
                pred = net(
                    [latent],
                    t=t[None],
                    vace_context=[context],
                    context=[embedding],
                    seq_len=shape[1] * 30 * 52,
                    vace_context_scale=context_scale,
                )[0]
                assert pred.shape == shape and torch.isfinite(pred).all()
                predictions.append(pred)
        positive, negative = predictions
        assert not torch.equal(positive, negative)
        guided = negative + guidance * (positive - negative)
        latent = scheduler.step(
            guided[None], t, latent[None], return_dict=False, generator=generator
        )[0][0]
        assert torch.isfinite(latent).all()
        print("step", t.item(), "latent std", latent.std().item())
    return latent

@torch.inference_mode()
def main():
    torch.manual_seed(17)
    with stage("prerequisites", 60):
        check_runtime()
        rgb, mask = inputs(Path("/"), 9)
    with stage("text"):
        texts = text()
    gc.collect()
    with stage("source-vae", 600):
        context = Conditioning(WEIGHTS, "cpu").encode(rgb, mask)
    gc.collect()
    latent = denoise(context, texts, WEIGHTS, steps=4)
    gc.collect()
    with stage("output-vae", 600):
        decoded = Conditioning(WEIGHTS, "cpu").decode_latent([latent], [None])[0]
        assert decoded.shape == rgb.shape and decoded.dtype == torch.float32
        assert torch.isfinite(decoded).all() and decoded.std() > 0
        print("decoded", list(decoded.shape), decoded.dtype, decoded.std().item())
    with stage("save", 30), open("/generated.rgb", "wb") as out:
        frames = (
            ((decoded + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 3, 0).contiguous().numpy()
        )
        hashes = set()
        for i, frame in enumerate(frames):
            digest = hashlib.sha256(frame).hexdigest()
            print("RGB24", i, digest)
            hashes.add(digest)
            out.write(frame)
        assert len(hashes) == 9


if __name__ == "__main__":
    main()
