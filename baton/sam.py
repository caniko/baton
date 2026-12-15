"""One opt-in, offline Atlas tracking profile. The API never accepts executable paths."""

import hashlib
import json
import os
import subprocess as sp
import time
import tomllib
from pathlib import Path

import numpy as np
from PIL import Image

from .pixels import DISPLAY, polygon
from .store import Problem, checksum, require, uid

ENV = Path("/data/nvme0/models/animation/.venvs/sam2")
SCRIPT = Path(__file__).with_name("sam.sh")
PREDICTOR = Path(__file__).with_name("sam_predict.py")
WEIGHTS = "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"
TREE = "f92990aa9a9773ae923f9a93c04976e418289115c5fd7ede56f8117ef82e4eff"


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
    return dict(
        tracker="SAM 2.1 Hiera small",
        commit="2b90b9f5ceec907a1c18123530e92e794ad901a4",
        tree=TREE,
        checkpoint=WEIGHTS,
        predictor=checksum(PREDICTOR),
        launcher=checksum(SCRIPT),
        preprocessing=checksum(Path(__file__)),
        support=checksum(SCRIPT.with_name("masks.py")),
        raster=checksum(SCRIPT.with_name("pixels.py")),
        runtime_config=checksum(Path(os.environ["BATON_SAM_CONFIG"])),
        torch="2.14.1+rocm7.2",
        hip="7.2.53211",
        device="atlas-7900xtx",
        precision="BF16 autocast",
        seed=17,
        input="Rec.709 RGB16 to sRGB8 JPEG 4:4:4 quality 98; SAM square 1024",
        output="canonical logits > 0; uint16; dilation then finite Gaussian; clip to picture",
        corrections="all masks conditioning; forward from earliest then reverse; video on CPU",
        max_frames=120,
        max_pixels=1920 * 1080,
        max_area_ratio=3,
        max_centroid_shift=0.25,
    )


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


def propagate(tmp, profile, note, size, frames, stage, check):
    start = time.monotonic()
    require(tracker_profile() == profile, "Tracker changed", "approval_stale", 409)
    stage("verify SAM and prepare exact parent frames")
    model, libs = _assets()
    inputs = tmp / "input"
    images = inputs / "frames"
    images.mkdir(parents=True)
    (inputs / "profile.json").write_text(json.dumps(profile))
    for anchor in note["anchors"]:
        i = anchor["frame"] - note["start"]
        Image.fromarray(polygon(anchor["points"], size)).save(inputs / f"{i:05}.png")
    hashes = []
    for i, rgb in enumerate(frames):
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
    count = note["end"] - note["start"]
    w, h = size
    require(
        receipt["frames"] == count and output.stat().st_size == count * w * h,
        "Incomplete SAM output",
        "output_invalid",
    )
    receipt.update(jpeg_sha256=hashes, elapsed_s=time.monotonic() - start)
    return np.memmap(output, mode="r", dtype=np.uint8, shape=(count, h, w)), receipt
