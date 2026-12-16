# Candidate profiles · 2026-12-16 · disabled

Atlas ran tracking, depth, the [Wan prerequisite probe](#wan-prerequisites--2026-12-15) and a [nine-frame CPU diagnostic](#nine-frame-cpu-diagnostic--2026-12-15). Nomad completed the [five-second offline preview](#five-second-result) but missed the requested color and size. No approved edit or global restyle. The 2026-12-14 tests used public SAM and Depth Small weights. On December 15 the eight public, ungated Wan files also matched the [SHA-256 inventory](weights.sha256). No terms accepted, private data transferred or paid calls.

| Candidate | Source and evidence | Missing before enabling |
|---|---|---|
| SAM 2.1 Hiera small | [Code](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4), [weights](https://huggingface.co/facebook/sam2.1-hiera-small/tree/ee5bba1d82bb8749febdf90f45e84b687142ba03), Apache-2.0. Tested `sam2.1_hiera_small.pt`, not the still-image service's safetensors profile. | Review all runtime notices. Exercise the application path, irregular objects, cuts, borders, confidence alerts and approval of the effective mask. |
| Wan VACE 1.3B | [CLI](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/generate.py#L499-L550), [mask threshold and reference encoding](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/vace.py#L139-L278), [weights](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B/tree/574e6a744642ce3bee319afc31496b88bde8aac4), Apache-2.0. Diffusion c46a6f5f7d32c453c3983bbc59761ea41cd02ad584fb55d1a7ee2b76145847a2, VAE 38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981, [UMT5](https://huggingface.co/google/umt5-xxl/tree/66cb9e7e85526fe440a945569e42c72fb6cbc0ad) encoder 7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d | Verify tokenizer, encoder, VAE, FlashAttention/runtime notices and exact hashes. Single source video, mask >0.5 reactive, comma-separated references. No independent joint depth and edge arguments. Measure reference counts 1–3, masks, 832×480, 16 fps, 4n+1 including padding. 14B is a different unqualified profile. |
| Structure | [VACE processors](https://github.com/ali-vilab/VACE/tree/48eb44f1c4be87cc65a98bff985a26976841e9f3), [Depth Anything V2 with DINOv2](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf), [Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/03876f8651c73a60fe4c2c48294e09fcb6838fcf) Apache-2.0. Exclude noncommercial Base/Large/Giant. | Review encoder and runtime notices. Test temporal stability and actual use of both depth and Canny edges with references. |

## What ran

[Commands](rocm-smoke.sh) · [Inference and QC](rocm_smoke.py) · [Sanitized results](controls.log). Private inputs and outputs are under `.work/qualification/2026-12-14-feasibility/`. `controls.zip` (SHA-256 `76802b9e0e4293565814130f2d691a73ed007309d85ba4af2ce144807d90ed30`) contains the chart, edges, references, masks and depth, not model weights or generated footage. Use the log for both output MP4 hashes. The included input checksums cover only the original fixture.

On Atlas, set `Q` to a new private directory and `BATON_HOME` to the pilot home with the pinned tools. Stage the two verified weights at the inventory paths and the 12 Python files from the pinned Depth repository under `$Q/depth/depth_anything_v2`. `WORKER_TOML` is the installed `infernix-workerd.service` configuration. Only the SAM adapter's library path is passed through.

```sh
.venv/bin/python -m baton.model_fixture "$Q/inputs"
bash evidence/FO-002/gpu-smoke.sh "$Q/inputs" atlas-7900xtx
bash evidence/FO-002/rocm-smoke.sh "$Q" "$Q/controls3" "$WORKER_TOML"
```

The RX 7900 XTX reported 25,753,026,560 bytes. Canix admitted the shared desktop test. The model process used a shared GPU lock, an 8 GiB free-memory floor and a 25% PyTorch allocator limit. No serving process was evicted. Bubblewrap 0.13.1 exposed the render node and KFD, no external interface or home, read-only inputs and three writable output files. Systemd 262.2 limited RAM to 6 GiB, swap to zero, CPU to four cores' time and runtime to 90 s. These bounds apply to the probe, not the application worker or total GPU memory.

The 24 installed distribution names and versions match the Infernix `6432ba0dc8960eacfdc0525fa040fb5b5961e0e1` SAM adapter lock (SHA-256 `60ef4dfa94d2bb1be975684a2c2791a226d7d3ac4624e38559c29134fee860a8`). Python 3.12.16, Torch 2.14.1+rocm7.2, HIP 7.2.53211, torchvision 0.29.1, NumPy 2.5.4, Pillow 13.0.0. OpenCV 5.1.0 came from the pilot's locked ABI3 wheel. The SAM and Depth license files matched SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`. SAM's separate [cctorch notice](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/LICENSE_cctorch) is BSD-3-Clause, `687d4f65ffe399358b170e22572564a16689e496f85a79dc5385fccf6bbc9558`. This is not a distribution clearance.

- **Media:** [Vulkan transpose](gpu-smoke.sh) matched all 81 CPU frame hashes on RADV. Rejected `hflip_vulkan`: the first frame had a zero column and a one-pixel shift. The [pinned shader](https://github.com/FFmpeg/FFmpeg/blob/0592be14ff/libavfilter/vf_flip_vulkan.c#L107-L120) uses width minus x, not width minus one minus x. Neither GPU filter is in the application pipeline.
- **Tracking:** one frame-zero mask, seed 17, BF16 autocast, JPEG 4:4:4 inputs, no optional hole filling. On 119 propagated frames mean intersection over union was 0.997596, minimum 0.992960 at frame 107. Against decoded source pixels across all 120 frames, 5,112 extra and 3,216 missed pixels. A tracking result is not approved support.
- **Occlusion:** covered the circle on frames 8–15 of a separate 24-frame clip. Zero foreground on all eight in both directions. The default [predictor](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/sam2/sam2_video_predictor.py#L580-L609) recomputed frame 16 without retaining the correction. With `add_all_frames_to_correct_as_cond=true`, the new mask changed 89 pixels and survived reverse propagation. Frame 16 IoU improved from 0.997303 to 0.998583, not every later frame improved. Retain the exact output, not just a seed: the two probe configurations differed at 122 native mask samples.
- **Depth:** Small ViT-S, 518 input setting, FP32, one scale across the clip. The model read the 80 sampled frames in order and the probe repeated the last depth map once. Both control MP4s decoded exactly to their 832×480 gray samples, 81 frames at 16 fps. Source frame 118 maps to the last sample and its pad. No ground-truth depth claim.
- **Resources:** 41.551 s for the isolated process including imports, model loads, QC and correction, excluding JPEG staging and MP4 encoding. Tracking 23.132 s, depth 13.064 s. PyTorch peaks 749,142,528 and 887,094,784 allocated bytes respectively, 1,017,118,720 reserved. Unit RAM peak 2.9G, no swap. One synthetic run is not a throughput estimate.

An earlier combined run failed while serializing NumPy counts. The probe now converts them to Python integers. The log retains two unresolved `(null)` file warnings and the missing optional xFormers warning. Depth used its upstream PyTorch attention path. All four control tensors below were independently checked.

## What the Wan reader consumed

Ran the unmodified [video processor](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/utils/vace_processor.py#L187-L273) (`3fc56687d1d6204cc9603625238f20a8453f7d89f38efff11c3353ac7ab83e36`) in a separate CPU-only network namespace with [Decord 0.6.0](https://pypi.org/project/decord/0.6.0/) (Linux x86-64 wheel `51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976`). `VaceVideoProcessor((4,16,16), 480*832, 480*832, 16, 16, True, 32760, True).load_video_pair` returned IDs 0–80 and `[3,81,480,832]` tensors for chart/mask and separately depth/edges. Undoing normalization reproduced every RGB24 hash. The reader reports **16.099379** from the last frame midpoint, not the 16 fps editorial clock. Keep the explicit sample and crop maps. Pair decoding does not mean the denoiser accepts two structural controls.

## Wan prerequisites · 2026-12-15

**Q1 only.** [Probe](wan-probe.sh) · [attention and VAE checks](wan_probe.py) · [wheel lock](wan.lock) · [result and failed allocation](wan-probe.log). Application baseline `acc88f4`. The probe does not run inside the application or enable a worker.

The final VACE snapshot under `$Q/wan` totals 19,037,052,576 bytes. The local checkpoint hashes match the published LFS hashes. Set `R` to `.work/qualification/2026-12-15-wan`. The [upstream archive](https://codeload.github.com/Wan-Video/Wan2.1/tar.gz/9737cba9c1c3c4d04b33fcad41c111989865d315) has SHA-256 `c3fd208c5b1169023ff024eeb56af6b75e6a4515ade74f871924eeee03e7ebd6`. Extract its `wan/` subtree as `$R/wan` without editing it. The script checks the tree, inventory, chart and mask. On a fresh setup, install into a new private `$R/packages`:

```sh
uv pip install --only-binary=:all: --require-hashes -r evidence/FO-002/wan.lock \
  --python /data/nvme0/models/animation/.venvs/sam2/bin/python --target "$R/packages"
bash evidence/FO-002/wan-probe.sh "$Q" "$R" "$WORKER_TOML"
```

The isolated process loaded NumPy 1.26.4, Transformers 4.51.3 and Diffusers 0.33.1 from the overlay, Torch 2.14.1+rocm7.2 from the read-only SAM runtime and Wan from the pinned tree. No change to serving packages. Wan's `LICENSE.txt` matched the Apache-2.0 hash above. The overlay includes LGPL-3.0 EasyDict and MPL-2.0 Certifi. Local testing is not a full dependency, tokenizer or redistribution clearance.

- Canix admitted a shared desktop probe, not an exclusive job. AMC `tool` limited RAM to 6 GiB and reported a 4 GiB swap ceiling. Bubblewrap exposed no external network, host home or output directory. The PyTorch GPU cap stayed at 25%, with an 8 GiB free floor at launch.
- With both FlashAttention implementations absent, the probe substituted PyTorch SDPA at the actual model binding. Only batch one, global, noncausal attention with BF16 values. Maximum absolute differences against explicit FP32 attention on BF16 inputs were 0.00355 with all keys and 0.00363 with five padding keys excluded. Block zero's checkpoint self- and cross-attention produced finite BF16 `[1,1560,1536]` outputs. Peak GPU allocation: 167,245,312 bytes.
- The first FP32 GPU VAE encode failed in `conv3d` requesting 3.86 GiB. The second probe kept FP32 but placed the VAE on the CPU, used four OpenMP threads instead of two and extended the deadline from 90 to 180 seconds. Peak process RSS: 5,668,696 KiB. Both logs retain upstream warnings in `$R/q1.log` and `$R/q1-host-vae.log`.
- The tokenizer produced eight tokens. The reader returned IDs 0–80 and 2,343,308 white samples. Only frame zero entered both learned VAE branches. Its `[96,1,60,104]` context contained 28,912 white samples. Unpacking the 64 mask channels reproduced the input support exactly. The inactive branch decoded to a finite, nonconstant `[3,1,480,832]` tensor. **No T5 inference, denoising, generated frame, quality measurement or batch benchmark.**

## Nine-frame CPU diagnostic · 2026-12-15

**Atlas CPU diagnostic (Q2).** [Attempt and hashes](cpu-nine.json) · [run log](wan-cpu.log) · [launcher](wan-cpu.sh) · [model](wan_cpu.py) · [composite checks](wan_qc.py). The [nine-frame diagnostic](continuation.json) used the first nine native samples of the synthetic chart and its SAM mask. The circle turned muted brown with a soft rim. It did not convincingly match the requested matte copper. No human review, application approval or final.

The worker ran offline on Atlas with six CPU threads and no GPU devices. AMC admitted one worker for up to 3,000 s. It ran for 367.547 s, reached its 14 GiB memory limit and used up to 1,643,380,736 bytes of swap. The launcher took about 403 s including staging, hashing and media checks. These are diagnostic timings, not a preview or batch estimate. No Nomad run was needed.

- The reader kept IDs 0–8. Use the encoded 16 fps, not the midpoint estimate of 16.941176. UMT5 encoded both prompts in BF16. The FP32 VAE and mask produced a `[96,3,60,104]` context. Unpacking its mask channels reproduced frames 1, 4 and 7 exactly.
- The transformer used CPU BF16 autocast with FP32 norms, time layers and output head. All eight guidance evaluations completed in 220.257 s total across four UniPC steps. Guidance 5, shift 3, seed 17, control scale 1. Learned FP32 decode produced nine distinct 832×480 frames. The lossless MP4 decoded byte-for-byte to the saved RGB24.
- Raw generation changed 8,827,701 sRGB8 channel samples outside the binary mask. The project clock maps those nine frames to `[0,14)` at 24 fps by holding samples. For each project frame, the compositor used that frame's RGB16 parent and project-rate SAM mask. No resize or audio.
- Across 56 stored RGB16 frames, all 63,212,862 zero-alpha channel samples matched their immediate parent exactly. Cases: zero mask, binary mask, dilation 1 with feather 3, and the same feathered patch over a parent graded at +0.25 exposure. The last case reused the patch, not a second model run. Equality applies before delivery encoding.

For playback, open `$R/playback/generated-preview.mp4` (H.264) or `$R/playback/generated-preview.webm` (VP9). Both use 8-bit 4:2:0 and contain the same nine generated frames at 16 fps. Turn on repeat: the clip lasts 0.5625 seconds. Chromium played all nine frames and sought to 0.25 seconds in both copies.

Keep `$R/cpu-nine/generated.mp4` for byte comparisons. Its lossless RGB H.264 profile does not play in every viewer. The masked result is `$R/diagnostic-review/composite.mp4`. In `$R/diagnostic-review/contact.png`, columns show the parent, raw generation and feathered composite at project frames 0, 6 and 12.

To recheck the saved generation without running inference, use a new output directory. The command writes both playback copies and their hashes in `qc.json` alongside the composite checks:

```sh
PYTHONPATH="$PWD" .venv/bin/python evidence/FO-002/wan_qc.py "$Q" "$R/cpu-nine" "$R/recheck"
```

For a new attempt, keep the upstream tree intact. Copy `$R/wan/modules/t5.py` to `$R/cpu-t5.py` and replace only `device=torch.cuda.current_device(),` on line 478 with `device='cpu',` to avoid initializing CUDA at import. The launcher verifies both hashes and mounts the copy read-only. Use the same `BATON_HOME`, runtime and inputs as above and a fresh destination:

```sh
bash evidence/FO-002/wan-cpu.sh "$Q" "$R" "$WORKER_TOML" "$R/new-attempt"
```

## Nomad CUDA qualification · 2026-12-15

Atlas could not admit the full run: its exclusive GPU lock was busy and Hub reported a reconciling claim. The shared desktop probe did not authorize generation. On Nomad, Canix switch `20261215T220541-7cd8cb` activated the attached-only Baton slice and `baton-cuda-python`. The worker requires both compute leases, a 16 GiB RAM limit, zero swap, the exclusive `nomad-4090l` lock and a fresh GPU measurement. No eviction or override.

### Nomad inputs · 2026-12-15

The initial 16 GiB request timed out when Nomad admitted only `phemus` and Hub reported 10 GiB of usable RAM. After activation, Hub advertised `baton` and admitted the [launcher](wan-cuda.sh). A free Hub slot does not imply a free GPU. The installed worker refused a busy device, then a separate 180 s wait expired before Python started. The next launch followed a natural lock release.

Atlas staged the fixed chart prompt separately to avoid loading the 11,361,920,418-byte UMT5 checkpoint on Nomad. The initial 14 GiB request timed out before execution. With an 8 GiB AMC limit and three CPU threads, [the same text encoder](wan_cpu.py) ran offline in 14.803 s with zero swap. The positive and negative BF16 tensors (`[8,4096]` and `[126,4096]`) matched after reload. `prompt.safetensors` has SHA-256 `5e765467d214968e37f7adf4c9c87c6f934172a87b848c28aae042660df4a8ba`. Verify the prompt, negative prompt hash and UMT5 hash in its metadata. Count this as a separate stage, never as a fresh end-to-end benchmark.

`$R/nomad-input` on Atlas contains only the tensors, VAE, diffusion weights, configuration and the two chart/mask pairs. Check `checksums.sha256` (SHA-256 `7026c35e0a8ceb29d37f5be104aa6b7af9123bd92874b919eb1f7fc1575ee26c`) before use. All eight inputs matched on both hosts.

On attached Nomad, use a new private `STAGE` directory from `mktemp -d /var/tmp/baton-wan.XXXXXXXX` in an admitted job. Copy only `nomad-input`, `nomad-overlay` (Decord 0.6.0 and EasyDict 1.13), `nomad-overlay.sha256`, the unmodified `wan` tree and `LICENSE.txt` over the direct link. Keep weights off the backup volume. A FIFO streams the inputs into the offline worker's private tmpfs. The [CUDA script](wan_cuda.py) checks the source, overlay and model hashes before loading them. From a clean Baton checkout on Atlas:

```sh
canix host compute run --nomad-only --project baton --memory 16GiB --wait=90s -- \
  bash evidence/FO-002/wan-cuda.sh "$STAGE" diagnostic
```

**[Nine-frame diagnostic](nomad-nine.json).** Revision `560d8ce`, Python 3.14.8, PyTorch 2.14.1+cu130, RTX 4090 Laptop. Fused PyTorch SDPA matched the explicit reference within 0.00363, including trimmed padding. Both checkpoint attention layers ran. The CUDA FP32 VAE encoded both branches and decoded the inactive frame. The nine-frame mask unpacked to frames 1, 4 and 7. Four UniPC steps with both guidance branches took 10.363 s including transformer load. Learned decode produced nine distinct frames. The circle looked warm gray, not copper.

Copy back the printed `generated.rgb` and verify its SHA-256. Place the matching chart and mask alongside it. Encode the RGB master at 16 fps with the pinned FFmpeg and run the [checker](wan_qc.py) without `--preview` for the diagnostic. Use `preview` instead of `diagnostic` in the launch command only after verifying the short run. Keep each result in a new private `RUN` directory:

```sh
"$BATON_HOME/tools/ffmpeg" -nostdin -v error -xerror -threads 2 -filter_threads 2 \
  -f rawvideo -pix_fmt rgb24 -s 832x480 -r 16 -i "$RUN/generated.rgb" \
  -threads 2 -c:v libx264rgb -crf 0 "$RUN/generated.mp4"
```

### Five-second result

**[Execution complete, edit rejected on inspection](nomad-preview.json).** The request was “Change the moving circle to matte copper.” Wan made a smaller, cream-colored disk. Across 120 frames its bright region measured 130–137 pixels wide against a 193-pixel original. The center differed by up to 9.37 pixels. A faint outline of the original circle remains in the feathered composite. These measurements use the chart's contrasting colors, not a general shape detector or a human rating.

- **Playback:** open `$R/nomad.f473W46w/preview02-qc/composite.mp4` for the masked result or `generated-preview.mp4` and `generated-preview.webm` in the same directory for the raw generation without padding. Chromium 158 played all three to the end and sought to the midpoint without a decode error. `contact.png` shows parent, generation and composite at frames 0, 30, 60, 90 and 119.
- **Runtime:** after a busy-lock timeout, the next admitted job ran from 22:49:29 to 23:17:46 UTC. The 832×480 input needed no resize. FP32 conditioning took 36.381 s. Fifty UniPC steps (100 guidance evaluations, shift 3, guidance 5, seed 17) took 1,583.175 s including transformer load. Learned decode took 32.747 s. Peak PyTorch allocation was 10,933,465,600 bytes. The unit peaked at 11,145,760,768 bytes of RAM with zero swap. This one shot excludes the separate Atlas text stage, transfer and QC. It is not a batch benchmark.
- **Preservation:** the lossless RGB master decoded exactly to all 81 generated frames. Raw generation changed 53,712,509 exterior sRGB8 channel samples. After mapping to 120 project frames, the four stored RGB16 variants preserved all 541,741,830 zero-alpha channel samples. This includes the same patch over a graded parent. It does not imply equality after lossy encoding.

Keep the profile disabled. The run did not test occlusion, references, joint depth and edge control, application approvals or finalization. Test an explicit copper appearance and size reference on the short chart before spending another full schedule. Treat it as a new profile.

### Root-cause diagnosis and conditioning fix · 2026-12-16

Radial and source inspection of the rejected [five-second Nomad preview](nomad-preview.json) (`d250c42`) identified five compounding defects in the initial offline harness:

1. **Wrong flow-matching shift (`shift=3` vs upstream VACE `shift=16`).** [wan_cpu.py](wan_cpu.py) hardcoded `shift=3` (Wan I2V-480p) instead of upstream Wan 2.1 VACE's `shift=16` (`Wan2.1/generate.py:74-75`, `gradio/vace.py:147`). Over 50 UniPC steps, `shift=3` spent too few steps at high noise levels (`t >= 850`), washing the flat masked interior out to cream (`RGB 242, 248, 228`, CIELAB `ΔE ≈ 58` vs matte copper `#B87044`) and letting adjacent background stripes bleed inward across `r ∈ [65, 96)`.
2. **Unpreprocessed RGB in the VACE reactive stream.** `WanVace.vace_encode_frames` splits `src_video` into `inactive = frames * (1 - mask)` and `reactive = frames * mask`. Passing raw `chart.mp4` fed a flat dark charcoal disc (`RGB 51, 59, 67`) into `reactive` rather than a VACE-trained control signal (neutral gray `0.0` for inpainting/removal, or depth/inward-edge structure for geometry-locked repainting). Because VACE trains inpainting on dilated masks, the model shrank the foreground disc to 130–137 px (`diameter_ratio 0.69`, `fill_ratio 0.47`, centroid shift up to `9.37 px`) and filled the outer 28 px ring inside the mask with background stripes. Additionally, 324 of 635 boundary pixels in `edges.mp4` fell outside the binary circle mask and were discarded by `frames * mask`.
3. **Missing reference-image conditioning (`src_ref_images=[None]`).** Upstream `WanVace` prepends VAE-encoded reference stills on a white canvas (`examples/girl.png`, `examples/snake.png`), pads reference mask channels with zeros, extends `seq_len`, and trims `len(refs)` latent frames in `decode_latent`. The earlier script hardcoded `[None]`.
4. **Imperative 8-token prompt.** `"Change the moving circle to matte copper"` is an instruction rather than a descriptive Wan target-scene caption.
5. **Inward-bleeding feathering at the dark circle rim.** Standard `effective(mask, dilation=1, feather=3)` ramps alpha below `1.0` inside `r ∈ [93, 95]`, blending the original dark charcoal rim into the feathered edge.

Implemented fixes and P2 foundations (`baton/generative.py`, [wan_cpu.py](wan_cpu.py), [wan_cuda.py](wan_cuda.py), [wan-cuda.sh](wan-cuda.sh), [wan_qc.py](wan_qc.py), [prepare_fidelity_inputs.py](prepare_fidelity_inputs.py)):

- Default VACE flow-matching shift updated to `shift=16.0` with configurable `shift`, `guidance`, `seed`, and `context_scale`.
- Full `src_ref_images` encoding, zero mask-pad verification, sequence-length accounting, and latent trim on decode in `Conditioning.encode` / `wan_cuda.py` without modifying the hash-verified upstream `wan/` tree.
- Pure VACE reactive conditioning builders in `baton/generative.py` (`inpaint_gray`, `edge` with 100% inward mask boundary contour, `depth`, `depth_edge`, `luma`) composing `src_video = source * (1 - mask) + reactive * mask` so unmodified `WanVace.vace_encode_frames` separates `inactive` and `reactive` cleanly.
- Deterministic white-canvas matte copper reference generator (`build_copper_reference`, `832×480`, radius `96`, median RGB `192, 117, 71`, SHA-256 `e9a98fd58f23a82055b91e8ca8f9bcd06c5c71cb5bc3b1a3dfe43e5bc7ed0158`) and `outward_feather` composite option preserving 100% opacity inside raw support and exact zero-collateral RGB16 exterior equality.
- Fail-closed P2 fidelity, object-removal, temporal-seam, cross-shot character identity, and Resolve archive validators in `baton/generative.py`. Running `measure_masked_edit_fidelity` against the rejected `preview02` frames reproduces every regression (`passed=False`, `max_delta_e=58.058`, `diameter_ratio=0.6885..0.7042`, `min_fill_ratio=0.4678`, `max_centroid_shift_px=8.14`, `max_rim_halo_delta_e=54.437`, `exterior_mismatches=0`).
- Offline Atlas CPU UMT5-XXL BF16 batch staging (`amc admission exec --contract tool --max-ram-usage 8GiB`, 24.573 s, peak RAM 8,590,057,472 bytes) produced verified descriptive prompt tensors:
  - `copper_replace.safetensors` (`[78, 4096]` + `[126, 4096]`): `d47c9cb13e4e1d2d76dd839b4d076bb899ade48b46dc6047b84a01ef4a9eee18`
  - `object_remove.safetensors` (`[59, 4096]` + `[126, 4096]`): `30e070463877c897c645d05f91d46be6568aeafc2780939f4239a5c7b0f6309c`
  - `global_restyle.safetensors` (`[69, 4096]` + `[126, 4096]`): `884ae72862d552dc4648a0a8f3d57d7a4488c81b2fef991fd6824e2f37a84b83`
- Combined 23-file Nomad input manifest (`2026-12-16-wan-fidelity/nomad-input/checksums.sha256`): `37b4c0b34e1773361a9e6c3eed04b57683481d948d7bb7b7ea074457ddacdc8a`.
- **Nomad CUDA execution attempt & admission contention (2026-12-16):** staged all 123 files (7,707,313,887 bytes) to Nomad `/var/tmp/baton-wan.l7BA1guo`, verified manifest `37b4c0b34e1773361a9e6c3eed04b57683481d948d7bb7b7ea074457ddacdc8a` + overlay + unmodified `wan/` tree + fused Flash SDPA attention (`max_abs=0.00363`, `self_attn`/`cross_attn` finite BF16) inside admitted unit `canix-adjacent-baton-1797426779579716752`. That initial suite hit a lazy-import `KeyError: 'decord'` before profile execution (fixed in [wan_cuda.py](wan_cuda.py) via `importlib.import_module`). Subsequent re-execution waited cleanly on Nomad's GPU lock (`llama-server` PID `2310024`, which released naturally at 14:17 UTC) and then queued behind an active exclusive Hub `nixOffload` claim (`1a1940f9-2e39-4036-8ca7-bdd245307154`, holder `remote-prepare:can@atlas:nomad:pid=3695756`, active 14:14:29–14:23:01+ UTC). Honoring exclusive admission without interrupting the active build, temporary Nomad staging `/var/tmp/baton-wan.l7BA1guo` (123 files) was deleted and verified absent (`2026-12-16-wan-fidelity/cleanup.log`). All generative profiles remain **disabled by default**.
- **Re-run once Nomad Hub claim clears:** stage `2026-12-16-wan-fidelity/nomad-input` + `nomad-overlay` + `wan` into a fresh `/var/tmp/baton-wan.XXXXXXXX` on Nomad and run:
  `canix host compute run --nomad-only --project baton --memory 16GiB --wait=10m -- bash evidence/FO-002/wan-cuda.sh "$STAGE" suite 37b4c0b34e1773361a9e6c3eed04b57683481d948d7bb7b7ea074457ddacdc8a diag_copper_depth_edge_ref diag_copper_inpaint_ref diag_copper_edge_ref diag_remove diag_restyle`
  followed by the winning 81-frame `preview_copper_*_ref` profile and `evidence/FO-002/wan_qc.py --preview --outward --reference "$WORK/nomad-input/refs/copper-ref.png"`.

### Checking five-second playback

For `RUN`, use a private directory with the full `chart.mp4`, `mask.mp4`, generated RGB24 `generated.rgb` and its lossless `generated.mp4`. Use a new output directory:

```sh
PYTHONPATH="$PWD" .venv/bin/python evidence/FO-002/wan_qc.py --preview "$Q" "$RUN" "$R/preview-qc"
```

The checker verifies 81 frames, including a final chart and mask sample repeating project frame 118. Playback omits the pad. It writes 80 frames at 16 fps for the generated copies and 120 frames at 24 fps for the masked composite. The nine-frame diagnostic was rejected in this mode. An inverted edge clip exercised the full mapping and all four exterior checks. That clip tests timing and compositing, **not inference**.

### Original 2026-12-14 baseline and proposed preview

The [Wan model](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/model.py#L143-L150) calls [FlashAttention directly](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/attention.py#L93-L116). Neither implementation, Diffusers nor Transformers is installed in this runtime. [Wan requires NumPy below 2](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/requirements.txt), incompatible with the installed adapter's NumPy floor. Do not modify the serving environment. [FlashAttention documents RDNA 3 support](https://github.com/Dao-AILab/flash-attention/blob/0ec99dcc0c12e4f3124f9d7d19931b55a5c8f2b0/README.md#L146-L175), not a tested wheel here.

The shared test's allocator allowance is 6,438,256,640 bytes. The diffusion file alone is 7,146,067,848 bytes, the text encoder 11,361,920,418 and VAE 507,609,880. File sizes are not peak memory estimates. The exclusive Atlas lock was held by a serving tenant. Nomad's CUDA 8.9 laptop GPU reported 14,404 of 16,376 MiB occupied at inspection and did not have a fresh admission verdict. No remote job, transfer or model eviction.

Next: a separate locked environment with reviewed notices, verified Wan bytes, an admitted exclusive window on Atlas and explicit memory limits. Allow 20 GB for the Wan payload alone, plus runtime and scratch. Use the synthetic controls above, no egress, USD 0. Verify the 81 actual frame IDs and review the proposed support before generation. Run the pinned CLI from the unpacked control directory:

```sh
python "$WAN/generate.py" --task vace-1.3B --size '832*480' --frame_num 81 \
  --ckpt_dir "$WEIGHTS" --src_video chart.mp4 --src_mask mask.mp4 \
  --prompt 'Change the moving circle to matte copper' --base_seed 17 --save_file local.mp4
```

Discard padding, restore cadence, composite in RGB16 against the immediate parent and check every zero-alpha sample.

Global experiment: remove `--src_mask mask.mp4`, use `--src_video depth.mp4 --src_ref_images look-0.png --prompt 'Match the reference light and palette; retain the circle and bars' --save_file depth-pass.mp4`. Evaluate a visible second pass using `edges.mp4` as video, a first-pass still and Look Bible as references. Reject the recipe if it loses source motion, either control or reference intent. Compare one, two and three references and runs omitting each control. Keep hashes, peak memory, timings and human assessment. Any fresh generation needs a new final candidate and approval.
