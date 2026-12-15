# Candidate profiles · 2026-12-15 · disabled

Atlas ran tracking, depth and the [Wan prerequisite probe](#wan-prerequisites--2026-12-15). It has not generated an edit or restyle. The 2026-12-14 tests used public SAM and Depth Small weights. On December 15 the eight public, ungated Wan files also matched the [SHA-256 inventory](weights.sha256). No terms accepted, private data transferred or paid calls.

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

## Blocked: actual generation

The exclusive Atlas lock was still busy and Hub reported a reconciling claim. No other workload was stopped. The local desktop admission above does not cover a full model run. Obtain an exclusive allocation and measure placement of the BF16 text encoder and transformer before the [nine-frame diagnostic](continuation.json). Recheck temporal VAE memory and bound SDPA workspace for the longer sequence. Keep the profile disabled until the preview, control, approval and licensing checks pass.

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
