"""Integration and unit tests for Baton P0/P1 media interchange, selected-only export,
lineage preservation, studio brief / OTIO / EDL Resolve relinking, long-form (>180s)
handling, color-managed BT.2020/ACEScg, chunked SAM tracking, and headless CLI/JSON-RPC.
"""

from __future__ import annotations

import io
import json
import wave
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import rfc8785

from baton import domain
from baton.cli import main as cli_main
from baton.clock import (
    boundary,
    duration,
    frames_to_timecode,
    from_studio_frame_range,
    timecode_to_frames,
    timeline_index,
    to_studio_frame_range,
)
from baton.codec import encode, probe, read_exr, write_exr
from baton.color import (
    convert_rgb16,
    hlg_to_linear,
    linear_to_hlg,
    linear_to_pq,
    pq_to_linear,
)
from baton.contracts import Interpretation
from baton.export import bundle, export_selected_only
from baton.headless import HeadlessWorkspace
from baton.interchange import (
    parse_edl,
    read_timeline,
    verify_resolve_relink,
    wav,
    write_timeline,
)
from baton.masks import inspect as inspect_mask
from baton.media import (
    frame_keys,
    ingest,
    stream_audio_cuts_to_wav,
    video,
    waveform_peaks,
)
from baton.pixels import png, read_png
from baton.rpc import dispatch, serve_stdio
from baton.sam import plan_tracking_chunks, propagate_chunked
from baton.spike import chart
from baton.store import Problem, checksum, digest, keep, put, uid, verified
from baton.studio import (
    export_studio_brief,
    import_lineage,
    import_studio_brief,
    verify_lineage_integrity,
)


def _write_pcm_wav(path: Path, samples: np.ndarray, sample_rate: int, channels: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setparams((channels, 2, sample_rate, 0, "NONE", "uncompressed"))
        wf.writeframes(samples.astype("<i2").tobytes())


def _make_project_state(
    *,
    name: str = "StudioShot",
    rate: str = "30",
    size: list[int] | None = None,
    color_space: str = "rec709",
) -> dict:
    s: dict = {"id": uid(), "revision": 1}
    domain.project(
        s,
        {
            "name": name,
            "rate": rate,
            "size": size or [160, 90],
            "color_space": color_space,
        },
    )
    return s


# ---------------------------------------------------------------------------
# 1. HEVC 1080x1920 @ 30fps (8-bit and 10-bit yuv420p10le) round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pix_fmt", ["yuv420p", "yuv420p10le"])
def test_hevc_1080x1920_30fps_roundtrip(tmp_path: Path, pix_fmt: str):
    size = [1080, 1920]
    rate = "30"
    n_frames = 6
    wav_path = tmp_path / "sync.wav"
    pcm = np.zeros((boundary(n_frames, rate), 2), dtype="<i2")
    pcm[1600, :] = 20000
    _write_pcm_wav(wav_path, pcm, 48000, 2)

    out_mp4 = tmp_path / f"vertical_{pix_fmt}.mp4"
    encode(
        out_mp4,
        (chart(i, size) for i in range(n_frames)),
        size,
        rate,
        n_frames,
        audio=wav_path,
        codec_name="hevc",
        pix_fmt=pix_fmt,
        color_space="rec709",
        preset="ultrafast",
    )

    info = probe(out_mp4)
    v = info["streams"][0]
    assert v["codec_name"] == "hevc"
    assert v["codec_tag_string"] == "hvc1"
    assert v["pix_fmt"] == pix_fmt
    assert [v["width"], v["height"]] == [1080, 1920]
    assert int(v["nb_frames"]) == n_frames
    assert Fraction(v["avg_frame_rate"]) == Fraction(30)
    assert v["color_space"] == "bt709"
    assert v["color_primaries"] == "bt709"
    assert v["color_transfer"] == "bt709"

    # Ingest back into Baton and verify exact decoded metadata & frame count.
    meta, _pts, _end, imgs = video(out_mp4, Interpretation(color="tags").model_dump())
    assert meta["codec"] == "hevc"
    assert meta["pix_fmt"] == pix_fmt
    assert meta["bit_depth"] == (10 if pix_fmt == "yuv420p10le" else 8)
    assert meta["source_size"] == [1080, 1920]
    decoded = list(imgs)
    assert len(decoded) == n_frames
    assert decoded[0].shape == (1920, 1080, 3) and decoded[0].dtype == np.uint16


# ---------------------------------------------------------------------------
# 2. PNG sequence + separate WAV (24 kHz / 48 kHz) ingest & 450-frame selected PNG export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wav_rate,channels", [(24000, 1), (48000, 2)])
def test_png_sequence_plus_wav_ingest_and_450_frame_selected_export(
    tmp_path: Path, wav_rate: int, channels: int
):
    rate = "30"
    size = [128, 72]
    n_frames = 450  # 15.0s @ 30 fps

    # Create 450 numbered PNGs (1-based: frame_0001.png .. frame_0450.png).
    # Reuse 5 distinct content frames so test runs fast while verifying all 450 distinct frame indices.
    palette_blobs = []
    for k in range(5):
        img = np.full((size[1], size[0], 3), 10000 + k * 8000, dtype=np.uint16)
        img[10:20, 10:20, 0] = 60000 - k * 5000
        palette_blobs.append(put(png(img)))

    files = [
        {"name": f"frame_{i:04d}.png", "sha": palette_blobs[(i - 1) % len(palette_blobs)]}
        for i in range(1, n_frames + 1)
    ]

    # Separate standalone WAV with a sharp impulse at t = 2.500s -> sample 120,000 @ 48 kHz.
    wav_samples = int(15.0 * wav_rate)
    impulse_idx_src = int(2.5 * wav_rate)
    if channels == 1:
        audio_arr = np.zeros((wav_samples,), dtype="<i2")
        audio_arr[impulse_idx_src] = 28000
    else:
        audio_arr = np.zeros((wav_samples, 2), dtype="<i2")
        audio_arr[impulse_idx_src, :] = 28000
    wav_file = tmp_path / f"master_{wav_rate}hz.wav"
    _write_pcm_wav(wav_file, audio_arr, wav_rate, channels)
    wav_sha = keep(wav_file)

    s = _make_project_state(name="SeqWav15s", rate=rate, size=size)
    opts = Interpretation(color="srgb", png_rate=rate, audio_file=wav_sha).model_dump()
    src = ingest(
        {"files": files, "kind": "sequence", "options": opts},
        s,
        tmp_path,
        lambda _: None,
    )
    assert src["count"] == n_frames
    assert src["source_frame_origin"] == 1
    assert src["recipe"]["audio"]["sample_rate"] == str(wav_rate)
    assert src["recipe"]["frame_numbers"] == [1, 450]

    # Verify sample-accurate sync at 48 kHz (impulse at sample 120,000).
    pcm_samples = np.frombuffer(verified(src["pcm"]).read_bytes(), dtype="<i2").reshape(-1, 2)
    assert pcm_samples.shape == (boundary(n_frames, rate), 2)
    assert pcm_samples.shape[0] == 720000
    peak_idx = int(np.abs(pcm_samples[:, 0]).argmax())
    assert abs(peak_idx - 120000) <= 2

    # Put source on timeline, select original, and run selected_only lossless PNG + WAV export.
    s["sources"][src["id"]] = src
    sh = domain.new_shot(src["id"], 0, n_frames)
    s["shots"].append(sh)
    domain.edit(s, {"action": "original", "target": sh["id"]})

    export_dir = tmp_path / f"selected_out_{wav_rate}"
    res = export_selected_only(
        s,
        export_dir,
        formats=("png_sequence", "wav"),
        frame_origin=1,
    )
    manifest = res["manifest"]
    assert manifest["frame_count"] == 450
    assert manifest["fps"] == "30"
    assert manifest["audio_sample_rate"] == 48000
    assert manifest["audio_samples"] == 720000

    png_out = next(o for o in manifest["outputs"] if o["role"] == "png_sequence")
    assert png_out["frame_count"] == 450
    assert png_out["first_frame"] == "frames/frame_000001.png"
    assert png_out["last_frame"] == "frames/frame_000450.png"
    exported_pngs = sorted((export_dir / "frames").glob("frame_*.png"))
    assert len(exported_pngs) == 450

    # Verify pixel-exact lossless round-trip on first, middle, and last exported PNGs.
    canonical_keys = frame_keys(src)
    for idx in (0, 224, 449):
        expected_rgb = read_png(verified(canonical_keys[idx]))
        actual_rgb = read_png(export_dir / f"frames/frame_{idx + 1:06d}.png")
        assert np.array_equal(expected_rgb, actual_rgb)

    # Verify exported WAV master sample count and impulse position.
    with wave.open(str(export_dir / "audio/sequence.wav"), "rb") as wf:
        assert wf.getframerate() == 48000
        assert wf.getnchannels() == 2
        assert wf.getnframes() == 720000
        exported_pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2)
    assert abs(int(np.abs(exported_pcm[:, 0]).argmax()) - 120000) <= 2


# ---------------------------------------------------------------------------
# 3. Long-form episode support (>180s — synthetic 210s timeline, streamed)
# ---------------------------------------------------------------------------


def test_long_form_210s_timeline_streamed(tmp_path: Path):
    rate = "30"
    size = [128, 72]
    n_frames = 6300  # 210.0 seconds @ 30 fps (> 180s ceiling!)
    assert duration(n_frames, rate) == Fraction(210)

    # Build a synthetic 210s canonical source (reusing 3 content-addressed PNG frames so disk/RAM stays tiny)
    # and streamed 210s PCM blob (10,080,000 stereo samples = ~40.3 MB, never held as one huge bytearray in export).
    frame_blobs = [
        put(png(np.full((size[1], size[0], 3), v, dtype=np.uint16)))
        for v in (8000, 32000, 56000)
    ]
    all_keys = [frame_blobs[i % 3] for i in range(n_frames)]
    canonical_sha = put(rfc8785.dumps({"frames": all_keys, "recipe": digest("long-210s")}))

    total_samples = boundary(n_frames, rate)
    assert total_samples == 210 * 48000
    pcm_file = tmp_path / "long_210s.pcm"
    # Stream-write 210s of PCM in 1-second chunks (~192 KB/chunk).
    one_sec = np.zeros((48000, 2), dtype="<i2")
    one_sec[:100, :] = 12000
    chunk_bytes = one_sec.tobytes()
    with pcm_file.open("wb") as f:
        for _ in range(210):
            f.write(chunk_bytes)
    pcm_sha = keep(pcm_file)

    s = _make_project_state(name="Episode210s", rate=rate, size=size)
    src_id = uid()
    s["sources"][src_id] = {
        "id": src_id,
        "name": "episode_210s.mp4",
        "kind": "video",
        "files": [],
        "canonical": canonical_sha,
        "pcm": pcm_sha,
        "count": n_frames,
        "rect": [0, 0, size[0], size[1]],
        "color_space": "rec709",
        "source_frame_origin": 0,
        "artifact": canonical_sha,
    }
    # Split into 3 shots: 70s + 70s + 70s = 210s.
    for a, b in ((0, 2100), (2100, 4200), (4200, 6300)):
        sh = domain.new_shot(src_id, a, b)
        s["shots"].append(sh)
        domain.edit(s, {"action": "original", "target": sh["id"]})

    # Verify O(log N) timeline index across >180s.
    idx = timeline_index(s["shots"], rate)
    assert idx.total_frames == 6300
    assert idx.locate(0)["shot_index"] == 0
    assert idx.locate(2100)["shot_index"] == 1
    assert idx.locate(6299) == {
        "shot_index": 2,
        "shot_id": s["shots"][2]["id"],
        "source_id": src_id,
        "timeline_frame": 6299,
        "local_frame": 2099,
        "source_frame": 6299,
        "studio_frame": 6300,
    }

    # Verify streamed waveform peak generation across 210s PCM.
    peaks = waveform_peaks(verified(pcm_sha), buckets=210)
    assert len(peaks) == 210
    assert all(p["max"] > 0.3 for p in peaks)

    # Verify streamed audio_cuts WAV assembly for 210s.
    out_wav = tmp_path / "long_cuts.wav"
    mappings = stream_audio_cuts_to_wav(s, out_wav)
    assert len(mappings) == 3
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnframes() == total_samples

    # Full streamed selected_only export of the 210s (6300-frame) episode to HEVC + WAV + OTIO + EDL!
    out_dir = tmp_path / "export_210s"
    res = export_selected_only(
        s,
        out_dir,
        formats=("hevc", "wav", "otio", "edl"),
        hevc_bit_depth=8,
    )
    assert res["manifest"]["frame_count"] == 6300
    assert res["manifest"]["audio_samples"] == total_samples
    v_stream = probe(out_dir / "delivery/sequence_hevc.mp4")["streams"][0]
    assert v_stream["codec_name"] == "hevc"
    assert int(v_stream["nb_frames"]) == 6300
    relink = verify_resolve_relink(out_dir, rate=rate)
    assert relink["relink_ok"] and relink["total_frames"] == 6300 and relink["clips_verified"] == 3


# ---------------------------------------------------------------------------
# 4. BT.2020 (SDR / PQ / HLG) and ACEScg (EXR/PNG + OCIO) color round-trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cs,expected_trc",
    [
        ("bt2020_sdr", "bt2020-10"),
        ("bt2020_pq", "smpte2084"),
        ("bt2020_hlg", "arib-std-b67"),
    ],
)
def test_bt2020_color_pipeline_roundtrip(tmp_path: Path, cs: str, expected_trc: str):
    size = [160, 90]
    rate = "30"
    n_frames = 4
    # Mid-tone uniform color patch so we can verify pixel fidelity across encode/decode.
    src_frame = np.full((size[1], size[0], 3), [30000, 42000, 22000], dtype=np.uint16)

    mp4_path = tmp_path / f"{cs}.mp4"
    encode(
        mp4_path,
        (src_frame for _ in range(n_frames)),
        size,
        rate,
        n_frames,
        codec_name="hevc",
        pix_fmt="yuv420p10le",
        color_space=cs,
        preset="ultrafast",
    )
    v = probe(mp4_path)["streams"][0]
    assert v["codec_name"] == "hevc"
    assert v["pix_fmt"] == "yuv420p10le"
    assert v["color_primaries"] == "bt2020"
    assert v["color_space"] == "bt2020nc"
    assert v["color_transfer"] == expected_trc
    assert v["color_range"] == "tv"

    # Ingest via color="tags" and verify automatic BT.2020 detection + pixel accuracy.
    meta, _, _, imgs = video(mp4_path, Interpretation(color="tags").model_dump())
    assert meta["color_space"] == cs
    decoded = list(imgs)
    assert len(decoded) == n_frames
    diff = np.abs(decoded[0].astype(np.int32) - src_frame.astype(np.int32)).mean()
    assert diff < 450  # < 0.7% in 16-bit code values after 10-bit HEVC compression

    # Also verify ProRes 422 HQ carries BT.2020 metadata tags cleanly.
    mov_path = tmp_path / f"{cs}.mov"
    encode(
        mov_path,
        (src_frame for _ in range(n_frames)),
        size,
        rate,
        n_frames,
        codec_name="prores",
        color_space=cs,
    )
    vm = probe(mov_path)["streams"][0]
    assert vm["codec_name"] == "prores"
    assert vm["color_primaries"] == "bt2020"
    assert vm["color_space"] == "bt2020nc"
    assert vm["color_transfer"] == expected_trc


def test_acescg_exr_and_ocio_color_pipeline_roundtrip(tmp_path: Path):
    # Verify mathematical transfer & matrix round-trips first.
    x = np.linspace(0.05, 0.9, 16)
    assert np.allclose(pq_to_linear(linear_to_pq(x)), x, atol=1e-5)
    assert np.allclose(hlg_to_linear(linear_to_hlg(x)), x, atol=1e-5)
    patch_709 = np.full((8, 8, 3), [32000, 44000, 26000], dtype=np.uint16)
    to_aces = convert_rgb16(patch_709, "rec709", "acescg")
    back_709 = convert_rgb16(to_aces, "acescg", "rec709")
    assert np.abs(back_709.astype(np.int32) - patch_709.astype(np.int32)).max() <= 3

    # Write 4 linear ACEScg EXR frames, verify float32 EXR round-trip, ingest into ACEScg project.
    size = [128, 72]
    rate = "24"
    linear_patch = np.zeros((size[1], size[0], 3), dtype="<f4")
    linear_patch[:, :, 0] = 0.55
    linear_patch[:, :, 1] = 0.30
    linear_patch[:, :, 2] = 0.15

    exr_files = []
    for i in range(1, 5):
        exr_path = tmp_path / f"shot_{i:04d}.exr"
        write_exr(exr_path, linear_patch)
        rt = read_exr(exr_path)
        assert rt.shape == (size[1], size[0], 3)
        assert np.allclose(rt, linear_patch, atol=1e-5)
        exr_files.append({"name": exr_path.name, "sha": keep(exr_path)})

    s = _make_project_state(name="AcesShot", rate=rate, size=size, color_space="acescg")
    opts = Interpretation(color="acescg", png_rate=rate).model_dump()
    src = ingest(
        {"files": exr_files, "kind": "sequence", "options": opts},
        s,
        tmp_path,
        lambda _: None,
    )
    assert src["color_space"] == "acescg"
    assert src["recipe"]["ocio_profile"]["working_space"] == "ACEScg"
    assert src["recipe"]["ocio_profile"]["is_linear"] is True

    s["sources"][src["id"]] = src
    sh = domain.new_shot(src["id"], 0, 4)
    s["shots"].append(sh)
    domain.edit(s, {"action": "original", "target": sh["id"]})

    out_dir = tmp_path / "aces_handoff"
    res = export_selected_only(
        s,
        out_dir,
        formats=("exr_sequence", "png_sequence", "hevc", "wav", "otio", "edl"),
        hevc_bit_depth=10,
    )
    manifest = res["manifest"]
    assert manifest["color_space"]["color_space"] == "acescg"
    assert manifest["color_space"]["working_space"] == "ACEScg"
    assert manifest["color_space"]["view_transform"] == "ACES 1.0 - SDR Video"
    assert (out_dir / "color/config.ocio").is_file()
    assert "ACEScg" in (out_dir / "color/config.ocio").read_text(encoding="utf-8")

    # Verify exported linear EXR preserves scene-linear values accurately.
    exported_exr = read_exr(out_dir / "exr_frames/frame_000001.exr")
    assert np.allclose(exported_exr, linear_patch, atol=1e-4)

    # Verify delivery HEVC video applied the ACEScg -> Rec.709 view transform and tagged Rec.709.
    hv = probe(out_dir / "delivery/sequence_hevc.mp4")["streams"][0]
    assert hv["codec_name"] == "hevc" and hv["color_space"] == "bt709"


# ---------------------------------------------------------------------------
# 5. Selected-Only Export Zero-Leak Guarantee vs Review Archive
# ---------------------------------------------------------------------------


def test_selected_only_zero_leak_vs_review_archive(tmp_path: Path):
    size = [160, 90]
    rate = "24"
    s = _make_project_state(name="CleanHandoffTest", rate=rate, size=size)

    # Ingest reference image, LUT, and 6-frame source.
    ref_sha = put(png(np.full((32, 32, 3), 25000, dtype=np.uint16)))
    ref_asset = ingest(
        {
            "files": [{"name": "scratch_ref.png", "sha": ref_sha}],
            "kind": "reference",
            "options": Interpretation(color="srgb").model_dump(),
        },
        s,
        tmp_path,
        lambda _: None,
    )
    s["assets"][ref_asset["id"]] = ref_asset

    lut_path = tmp_path / "look.cube"
    lut_path.write_text(
        "LUT_3D_SIZE 2\n"
        + "\n".join(f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)),
        encoding="utf-8",
    )
    lut_asset = ingest(
        {
            "files": [{"name": "look.cube", "sha": keep(lut_path)}],
            "kind": "lut",
            "options": Interpretation().model_dump(),
        },
        s,
        tmp_path,
        lambda _: None,
    )
    s["assets"][lut_asset["id"]] = lut_asset

    seq_files = [
        {"name": f"clip_{i:04d}.png", "sha": put(png(chart(i, size)))}
        for i in range(1, 7)
    ]
    src = ingest(
        {
            "files": seq_files,
            "kind": "sequence",
            "options": Interpretation(color="srgb", png_rate=rate).model_dump(),
        },
        s,
        tmp_path,
        lambda _: None,
    )
    s["sources"][src["id"]] = src
    sh = domain.new_shot(src["id"], 0, 6)
    s["shots"].append(sh)

    # Pin Look Bible + add private internal review note + simulate a rejected take alongside original selection.
    domain.look(
        s,
        {
            "references": [{"id": ref_asset["id"], "role": "palette"}],
            "intent": "SECRET_LOOK_INTENT_DO_NOT_LEAK",
            "preserve": "faces",
        },
    )
    secret_note = "SECRET_REVIEW_NOTE_ACTOR_BLINKED_TAKE_2"
    domain.annotate(
        s,
        sh["id"],
        {
            "text": secret_note,
            "start": 0,
            "end": 6,
            "anchor": 0,
            "primitive": "deterministic",
            "anchors": [],
            "reference": None,
            "grade": {
                "exposure": 0.25,
                "contrast": 1.0,
                "pivot": 0.5,
                "warmth": 0.1,
                "lut": lut_asset["id"],
                "strength": 0.5,
            },
            "feather": 0,
            "dilation": 0,
            "parent": None,
        },
    )
    # Create a real preview plan/auth/version and REJECT it, then select original.
    plan_id = domain.plan(s, "preview", [sh["id"]])
    p_bundle = s["plans"][plan_id]
    p_rec, q_rec = p_bundle["plan"], p_bundle["quote"]
    op = p_rec["operations"][0]
    s["authorizations"][plan_id] = domain.record(
        plan_sha=p_rec["sha"],
        quote_sha=q_rec["sha"],
        spend_limit=0,
        jobs=["rejected-job"],
        owner="owner",
    )
    from baton.media import render as render_version

    rejected_ver = render_version(
        s,
        "preview",
        {"plan": plan_id, "sha": p_rec["sha"], "operation": op["id"]},
        tmp_path,
        lambda _: None,
    )
    s["versions"][rejected_ver["id"]] = {**rejected_ver, "canceled": False}
    domain.review(
        s,
        [
            {
                "version": rejected_ver["id"],
                "artifact": rejected_ver["artifact"],
                "plan_sha": rejected_ver["plan_sha"],
                "stage": "preview",
                "accept": False,
                "reason": "SECRET_REJECTION_REASON_TOO_WARM",
            }
        ],
    )
    domain.edit(s, {"action": "original", "target": sh["id"]})

    # Export in review_archive mode -> MUST retain rejected take, provenance, notes.
    review_dir = tmp_path / "review_archive"
    review_dir.mkdir()
    rev_res = bundle(s, review_dir, lambda _: None, mode="review_archive")
    assert (review_dir / "provenance.json").is_file()
    assert (review_dir / "shots" / sh["id"] / rejected_ver["id"] / "preview.webm").is_file()
    assert secret_note in (review_dir / "provenance.json").read_text(encoding="utf-8")
    assert rev_res["manifest"]["mode"] == "review_archive"

    # Export in selected_only mode -> MUST contain ZERO rejected takes, notes, refs, LUTs, or history!
    sel_dir = tmp_path / "selected_only"
    sel_zip = tmp_path / "selected_only.zip"
    sel_res = export_selected_only(
        s,
        sel_dir,
        formats=("hevc", "png_sequence", "wav", "otio", "edl"),
        archive_path=sel_zip,
    )
    manifest = sel_res["manifest"]
    assert manifest["mode"] == "selected_only"
    assert manifest["project_id"] == s["id"]
    assert manifest["revision_id"] == s["revision"]
    assert manifest["frame_count"] == 6
    assert manifest["selection_id"]

    # Walk EVERY file in selected_only dir and verify zero leakage!
    all_files = [p for p in sel_dir.rglob("*") if p.is_file()]
    rel_names = {p.relative_to(sel_dir).as_posix() for p in all_files}
    assert "handoff-manifest.json" in rel_names
    assert "checksums.sha256" in rel_names
    assert "delivery/sequence_hevc.mp4" in rel_names
    assert "audio/sequence.wav" in rel_names
    assert "timeline.otio" in rel_names
    assert "timeline.edl" in rel_names
    assert "provenance.json" not in rel_names
    assert not any(n.startswith("provenance/") for n in rel_names)
    assert not any(n.endswith((".webm", ".cube")) for n in rel_names)
    assert not any(rejected_ver["id"] in n for n in rel_names)

    for fpath in all_files:
        raw = fpath.read_bytes()
        assert b"SECRET_REVIEW_NOTE" not in raw
        assert b"SECRET_LOOK_INTENT" not in raw
        assert b"SECRET_REJECTION_REASON" not in raw
        assert rejected_ver["id"].encode() not in raw

    # Verify checksums.sha256 & zip archive integrity.
    for line in (sel_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ")
        assert checksum(sel_dir / name) == h
    with ZipFile(sel_zip) as zf:
        assert "handoff-manifest.json" in zf.namelist()
        assert "provenance.json" not in zf.namelist()


# ---------------------------------------------------------------------------
# 6. Frame-origin conversion, Studio Brief, OTIO/EDL round-trip & Resolve relink
# ---------------------------------------------------------------------------


def test_frame_origin_timecode_and_studio_brief_roundtrip():
    # Exact 0-based <-> 1-based inclusive conversion.
    assert to_studio_frame_range(0, 450) == [1, 450]
    assert to_studio_frame_range(59, 150) == [60, 150]
    assert from_studio_frame_range(60, 150) == [59, 150]
    assert from_studio_frame_range(1, 1) == [0, 1]
    with pytest.raises(Problem):
        from_studio_frame_range(0, 10)
    with pytest.raises(Problem):
        from_studio_frame_range(10, 5)

    # SMPTE non-drop & drop-frame timecode round-trips across 1-min and 10-min drop boundaries.
    assert frames_to_timecode(0, "30") == "00:00:00:00"
    assert frames_to_timecode(450, "30") == "00:00:15:00"
    assert timecode_to_frames("00:00:15:00", "30") == 450

    # 29.97 drop-frame: frame 1799 is 00:00:59;29, frame 1800 skips ;00 and ;01 -> 00:01:00;02!
    assert frames_to_timecode(1799, "30000/1001") == "00:00:59;29"
    assert frames_to_timecode(1800, "30000/1001") == "00:01:00;02"
    assert timecode_to_frames("00:01:00;02", "30000/1001") == 1800
    # 10th minute does NOT drop frames: 17982 frames -> 00:10:00;00.
    assert frames_to_timecode(17982, "30000/1001") == "00:10:00;00"
    assert timecode_to_frames("00:10:00;00", "30000/1001") == 17982
    with pytest.raises(Problem):
        timecode_to_frames("00:01:00;00", "30000/1001")  # illegal dropped frame!

    # Import studio-pipeline shot-spec.json v1 fixture (matching exact schema).
    spec = {
        "shotVersion": 1,
        "id": "phase-b-mug-shot",
        "assets": [
            {
                "assetId": "0123456789abcdef0123456789abcdef",
                "revision": 3,
                "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            },
            {
                "assetId": "c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3",
                "revision": 1,
                "sha256": "b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2",
            },
        ],
        "performances": [
            {"sha256": "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"}
        ],
        "beats": [
            {"t": 0.0, "action": "step_1"},
            {"t": 0.9, "action": "step_2"},
            {"t": 1.4, "action": "grasp"},
            {"t": 2.0, "action": "head_turn"},
            {"t": 2.4, "action": "line_1"},
        ],
        "dialogue": [
            {
                "characterId": "0123456789abcdef0123456789abcdef",
                "text": "Maybe Bob brought my mug",
                "audioSha256": "3f2a1b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708",
            }
        ],
        "placements": [
            {
                "assetId": "c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3",
                "translation": [0.05, 0.9, 0.6],
                "rotation": [0, 0, 0, 1],
                "scale": 1,
            }
        ],
        "cameras": [
            {
                "id": "cam_face_closeup",
                "preset": "face_closeup",
                "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.6, 1],
                "lensMm": 85,
                "frameRange": [60, 150],
            }
        ],
        "lighting": {"preset": "room_key_v1"},
        "style": {"preset": "painterly_v1", "version": "1"},
        "duration": 5.0,
        "delivery": {
            "fps": 30,
            "resolution": [1080, 1920],
            "codec": "hevc",
            "container": "mp4",
            "colorspace": "bt709",
        },
        "approvals": {"audio": None, "preview": None},
    }
    s = _make_project_state(name="MugShot", rate="30", size=[1080, 1920])
    brief = import_studio_brief(s, spec)
    assert brief["studio_shot_id"] == "phase-b-mug-shot"
    # cameras[0].frameRange == [60, 150] (1-based inclusive) -> [59, 150] (0-based, 91 frames).
    assert brief["shot_ranges"][0]["source_range_1based_inclusive"] == [60, 150]
    assert brief["shot_ranges"][0]["source_range_0based"] == [59, 150]
    assert brief["shot_ranges"][0]["frame_count"] == 91
    assert [m["name"] for m in brief["markers"]] == [
        "step_1",
        "step_2",
        "grasp",
        "head_turn",
        "line_1",
    ]
    # Add matching source & shot, export studio brief back and verify 1-based inclusive round-trip.
    src_id = uid()
    s["sources"][src_id] = {"id": src_id, "name": "mug.mp4", "count": 150, "source_frame_origin": 1}
    s["shots"].append(domain.new_shot(src_id, 59, 150, studio_shot_id="phase-b-mug-shot"))
    exported = export_studio_brief(s)
    assert exported["shots"][0]["source_range_1based_inclusive"] == [60, 150]
    assert exported["shots"][0]["available_range_1based_inclusive"] == [1, 150]
    assert exported["shots"][0]["source_in_tc"] == "00:00:01:29"
    assert exported["shots"][0]["source_out_tc"] == "00:00:05:00"
    assert exported["upstream_lineage"]["audio_manifests"][0]["sha256"] == spec["dialogue"][0]["audioSha256"]


def test_otio_edl_roundtrip_and_resolve_relink_after_relocation(tmp_path: Path):
    rate = "30000/1001"
    size = [160, 90]
    root = tmp_path / "resolve_pkg"
    (root / "delivery").mkdir(parents=True)
    (root / "audio").mkdir(parents=True)

    total_frames = 36
    wav(root / "audio/sequence.wav", bytes(4 * boundary(total_frames, rate)))
    master = root / "delivery/sequence_prores.mov"
    encode(
        master,
        (chart(i, size) for i in range(total_frames)),
        size,
        rate,
        total_frames,
        root / "audio/sequence.wav",
    )

    cuts = [
        {
            "id": "shot-alpha",
            "reel": "ALPHA01",
            "path": "delivery/sequence_prores.mov",
            "clip_filename": "sequence_prores.mov",
            "source_range": [10, 22],
            "clip_source_start": 0,
            "available_frames": total_frames,
            "frames": 12,
            "timeline_start": 0,
        },
        {
            "id": "shot-beta",
            "reel": "BETA002",
            "path": "delivery/sequence_prores.mov",
            "clip_filename": "sequence_prores.mov",
            "source_range": [0, 24],
            "clip_source_start": 12,
            "available_frames": total_frames,
            "frames": 24,
            "timeline_start": 12,
        },
    ]
    markers = [
        {"frame_0based": 0, "name": "beat_intro", "color": "CYAN"},
        {"frame_0based": 15, "name": "beat_turn", "color": "GREEN"},
    ]
    start_tc = 30 * 3600  # 01:00:00;00-equivalent frame offset
    write_timeline(
        root,
        cuts,
        rate,
        start_tc_frames=start_tc,
        drop_frame=True,
        markers=markers,
        title="ResolveCheck",
    )

    # Relocate the entire folder to a different path to verify zero absolute path drift.
    moved = tmp_path / "relocated_elsewhere" / "resolve_pkg"
    moved.parent.mkdir()
    root.rename(moved)

    report = verify_resolve_relink(moved, expected_cuts=cuts, rate=rate)
    assert report["otio_ok"] and report["edl_ok"] and report["relink_ok"]
    assert report["clips_verified"] == 2
    assert report["markers_verified"] == 2
    assert report["drop_frame"] is True
    assert [c["reel"] for c in report["clips"]] == ["ALPHA01", "BETA002"]

    # Round-trip OTIO & EDL readers directly and confirm exact agreement.
    otio_read = read_timeline(moved / "timeline.otio")
    edl_read = parse_edl(
        (moved / "timeline.edl").read_text(encoding="utf-8"),
        rate,
        start_tc_frames=start_tc,
    )
    assert otio_read["total_frames"] == 36
    assert [c["source_range_1based_inclusive"] for c in otio_read["clips"]] == [[1, 12], [13, 36]]
    assert [m["name"] for m in edl_read["markers"]] == ["beat_intro", "beat_turn"]


# ---------------------------------------------------------------------------
# 7. Reference Lineage & Character Identity Preservation across Edit + Grade + Export
# ---------------------------------------------------------------------------


def test_lineage_preservation_across_edit_grade_and_export(tmp_path: Path):
    size = [128, 72]
    rate = "24"
    s = _make_project_state(name="LineageShot", rate=rate, size=size)

    cast_handoff = {
        "schema_version": 1,
        "decision_id": "11111111-2222-3333-4444-555555555555",
        "project_id": "studio-proj-1",
        "project_name": "Kip",
        "subject_kind": "character_face",
        "target_id": "char-kip",
        "category": "face",
        "candidate_number": 4,
        "candidate_label": "c04",
        "category_label": "Face",
        "batch": "b01",
        "ordered_parents": [],
        "source": {
            "desk_name": "atlas",
            "decision_relpath": "decisions/c04.json",
            "image_relpath": "images/c04.png",
            "sha256": "a" * 64,
        },
        "asset": {
            "path": "assets/kip_face.png",
            "sha256": "b" * 64,
            "stripped_chunks": ["tEXt"],
        },
        "note": "Approved face",
        "decided_at": "2026-12-15T00:00:00Z",
        "supersedes": None,
        "seed": 42,
        "recipe": None,
        "engine_handoff": {"preferred_engine": "blender", "compatible_engines": ["blender"], "metadata": {}},
        "incognito": False,
    }
    lineage_payload = {
        "studio_shot_id": "ep01_sh004",
        "studio_project_id": "studio-proj-1",
        "cast_handoffs": [cast_handoff],
        "characters": [
            {
                "character_id": "char-kip",
                "revision_id": "rev-7",
                "asset_sha256": "c" * 64,
                "identity_constraints": {"eye_color": "amber", "scar_side": "left", "lock_proportions": True},
                "reference_hashes": ["b" * 64, "d" * 64],
            }
        ],
        "audio_manifests": [{"id": "dialogue-01", "character_id": "char-kip", "sha256": "e" * 64, "sample_rate": 48000}],
        "performance_manifests": [{"id": "perf-01", "sha256": "f" * 64}],
        "render_manifests": [
            {"id": "blender-pass-01", "shot_id": "ep01_sh004", "sha256": "1" * 64, "frame_locator_sha256": "2" * 64}
        ],
    }
    lin = import_lineage(s, lineage_payload)
    sealed_sha = lin["upstream_sha256"]

    # Conflicting re-import with mutated asset_sha256 MUST fail closed!
    with pytest.raises(Problem) as exc:
        import_lineage(
            s,
            {
                "characters": [
                    {
                        "character_id": "char-kip",
                        "revision_id": "rev-7",
                        "asset_sha256": "9" * 64,
                        "identity_constraints": {},
                    }
                ]
            },
        )
    assert exc.value.code == "revision_conflict"

    # Ingest 10 frames, perform trim, split, grade, approve final, and export selected_only.
    seq = [{"name": f"f_{i:04d}.png", "sha": put(png(chart(i, size)))} for i in range(1, 11)]
    src = ingest(
        {"files": seq, "kind": "sequence", "options": Interpretation(color="srgb", png_rate=rate).model_dump()},
        s,
        tmp_path,
        lambda _: None,
    )
    s["sources"][src["id"]] = src
    sh = domain.new_shot(src["id"], 0, 10)
    s["shots"].append(sh)

    # Editorial mutations: trim [1, 9) then split at 4 -> [1, 5) and [5, 9).
    domain.edit(s, {"action": "trim", "target": sh["id"], "start": 1, "end": 9})
    domain.edit(s, {"action": "split", "target": sh["id"], "index": 4})
    assert len(s["shots"]) == 2
    sh0, sh1 = s["shots"]

    # Grade shot 0 deterministically and approve preview -> final; keep shot 1 original.
    domain.annotate(
        s,
        sh0["id"],
        {
            "text": "Lift shadows slightly",
            "start": 0,
            "end": 4,
            "anchor": 0,
            "primitive": "deterministic",
            "anchors": [],
            "reference": None,
            "grade": {"exposure": 0.3, "contrast": 1.05, "pivot": 0.5, "warmth": 0.0, "lut": None, "strength": 1.0},
            "feather": 0,
            "dilation": 0,
            "parent": None,
        },
    )
    from baton.media import render as render_version

    p_id = domain.plan(s, "preview", [sh0["id"]])
    p_rec, q_rec = s["plans"][p_id]["plan"], s["plans"][p_id]["quote"]
    s["authorizations"][p_id] = domain.record(
        plan_sha=p_rec["sha"], quote_sha=q_rec["sha"], spend_limit=0, jobs=["j1"], owner="owner"
    )
    pv = render_version(
        s,
        "preview",
        {"plan": p_id, "sha": p_rec["sha"], "operation": p_rec["operations"][0]["id"]},
        tmp_path,
        lambda _: None,
    )
    s["versions"][pv["id"]] = {**pv, "canceled": False}
    domain.review(
        s,
        [{"version": pv["id"], "artifact": pv["artifact"], "plan_sha": pv["plan_sha"], "stage": "preview", "accept": True}],
    )
    f_id = domain.plan(
        s,
        "final",
        [{"version": pv["id"], "artifact": pv["artifact"], "plan_sha": pv["plan_sha"]}],
    )
    fp_rec, fq_rec = s["plans"][f_id]["plan"], s["plans"][f_id]["quote"]
    s["authorizations"][f_id] = domain.record(
        plan_sha=fp_rec["sha"], quote_sha=fq_rec["sha"], spend_limit=0, jobs=["j2"], owner="owner"
    )
    fv = render_version(
        s,
        "final",
        {"plan": f_id, "sha": fp_rec["sha"], "operation": fp_rec["operations"][0]["id"]},
        tmp_path,
        lambda _: None,
    )
    s["versions"][fv["id"]] = {**fv, "canceled": False}
    domain.review(
        s,
        [{"version": fv["id"], "artifact": fv["artifact"], "plan_sha": fv["plan_sha"], "stage": "final", "accept": True}],
    )
    domain.edit(s, {"action": "original", "target": sh1["id"]})

    # Verify upstream hashes are completely untouched and edit_deltas recorded every step.
    verify_lineage_integrity(s["lineage"])
    assert s["lineage"]["upstream_sha256"] == sealed_sha
    delta_kinds = [d_item["kind"] for d_item in s["lineage"]["edit_deltas"]]
    assert delta_kinds == ["trim", "split", "grade", "original"]

    # Export selected_only and verify full lineage survived into handoff-manifest.json.
    out_dir = tmp_path / "lineage_handoff"
    res = export_selected_only(s, out_dir, formats=("hevc", "wav", "otio", "edl"))
    hm = res["manifest"]
    assert hm["studio_shot_id"] == "ep01_sh004"
    assert hm["upstream_lineage"]["upstream_sha256"] == sealed_sha
    assert hm["upstream_lineage"]["upstream"]["casting_decisions"][0]["verified_reference_sha256"] == "b" * 64
    assert hm["upstream_lineage"]["upstream"]["characters"][0]["revision_id"] == "rev-7"
    assert hm["upstream_lineage"]["upstream"]["characters"][0]["identity_constraints"]["scar_side"] == "left"
    assert hm["upstream_lineage"]["upstream"]["audio_manifests"][0]["sha256"] == "e" * 64
    assert hm["upstream_lineage"]["upstream"]["performance_manifests"][0]["sha256"] == "f" * 64
    assert hm["upstream_lineage"]["upstream"]["render_manifests"][0]["frame_locator_sha256"] == "2" * 64
    assert [d_item["kind"] for d_item in hm["upstream_lineage"]["edit_deltas"]] == [
        "trim",
        "split",
        "grade",
        "original",
    ]


# ---------------------------------------------------------------------------
# 8. Chunked Long-Shot SAM Matte Tracking, Checkpoints & Reviewed Boundaries
# ---------------------------------------------------------------------------


def test_chunked_sam_tracking_resume_and_boundary_review(tmp_path: Path):
    size = [64, 48]
    total = 300
    points = [
        {"x": 0.25, "y": 0.25},
        {"x": 0.75, "y": 0.25},
        {"x": 0.75, "y": 0.75},
        {"x": 0.25, "y": 0.75},
    ]
    note = {
        "id": uid(),
        "shot": uid(),
        "sha": "a" * 64,
        "parent_sha": "b" * 64,
        "start": 0,
        "end": total,
        "anchor": 0,
        "anchors": [{"frame": 0, "points": points}],
        "dilation": 0,
        "feather": 0,
    }
    plan = plan_tracking_chunks(0, total, note["anchors"], chunk_frames=120, overlap_frames=8)
    assert len(plan["chunks"]) == 3
    assert [c["range"] for c in plan["chunks"]] == [[0, 120], [112, 232], [224, 300]]
    assert len(plan["seams"]) == 2
    assert [sm["overlap_range"] for sm in plan["seams"]] == [[112, 120], [224, 232]]

    profile = {
        "chunk_frames": 120,
        "overlap_frames": 8,
        "min_seam_iou": 0.85,
        "max_area_ratio": 3.0,
        "max_centroid_shift": 0.25,
    }
    dummy_frame = np.zeros((size[1], size[0], 3), dtype=np.uint16)

    def loader(a, b):
        for _ in range(b - a):
            yield dummy_frame

    # Part A: Interrupt on chunk 2, then resume from checkpoint_dir and confirm chunks 0 & 1 are NOT rerun.
    ckpt_dir = tmp_path / "ckpt_clean"
    calls: list[int] = []

    def runner_crash_on_2(chunk_tmp, chunk_info, anchor_masks, frames_iter):
        idx = chunk_info["index"]
        calls.append(idx)
        list(frames_iter)
        if idx == 2 and len(calls) == 3:
            raise Problem("Simulated worker interruption", "output_invalid")
        seed = (anchor_masks[0] > 0).astype(np.uint8)
        planes = np.repeat(seed[None, :, :], chunk_info["frames"], axis=0)
        return planes, {"simulated": True, "chunk": idx}

    with pytest.raises(Problem, match="Simulated worker interruption"):
        propagate_chunked(
            tmp_path / "run1",
            profile,
            note,
            size,
            loader,
            lambda _: None,
            lambda: None,
            checkpoint_dir=ckpt_dir,
            chunk_runner=runner_crash_on_2,
        )
    assert calls == [0, 1, 2]

    planes, receipt = propagate_chunked(
        tmp_path / "run2",
        profile,
        note,
        size,
        loader,
        lambda _: None,
        lambda: None,
        checkpoint_dir=ckpt_dir,
        chunk_runner=runner_crash_on_2,
    )
    assert calls == [0, 1, 2, 2]  # Only chunk 2 ran on resume!
    assert receipt["resumed_chunks"] == [0, 1]
    assert receipt["chunked"] is True
    assert planes.shape == (300, 48, 64)
    assert len(receipt["boundaries"]) == 2
    assert all(not b["drift_detected"] and b["min_iou"] == 1.0 for b in receipt["boundaries"])

    # Part B: Inject seam drift on chunk 1 -> verify masks.inspect flags it & review_mask enforces boundary review!
    def runner_with_drift(chunk_tmp, chunk_info, anchor_masks, frames_iter):
        list(frames_iter)
        idx = chunk_info["index"]
        seed = (anchor_masks[0] > 0).astype(np.uint8)
        planes = np.repeat(seed[None, :, :], chunk_info["frames"], axis=0)
        if idx == 1:
            # Shift mask away on chunk 1 overlap to trigger seam IoU drift!
            planes = np.roll(planes, shift=20, axis=2)
        return planes, {"chunk": idx}

    drift_planes, drift_receipt = propagate_chunked(
        tmp_path / "run_drift",
        profile,
        note,
        size,
        loader,
        lambda _: None,
        lambda: None,
        checkpoint_dir=tmp_path / "ckpt_drift",
        chunk_runner=runner_with_drift,
    )
    assert drift_receipt["boundaries"][0]["drift_detected"] is True
    assert drift_receipt["boundaries"][0]["status"] == "flagged"

    mask_rec = inspect_mask(
        note,
        size,
        total,
        [0, 0, size[0], size[1]],
        tracked=drift_planes,
        tracking={"plan": uid(), "profile": profile, "receipt": drift_receipt},
    )
    assert mask_rec["unreviewed_boundaries"] == [0, 1]
    seam0_frame = drift_receipt["boundaries"][0]["handoff_frame"]
    assert "boundary drift" in mask_rec["alerts"][str(seam0_frame)]
    assert seam0_frame in mask_rec["blocked"]

    # Build minimal project state to verify domain.review_mask boundary approval gate.
    s = _make_project_state(name="TrackReview", rate="24", size=size)
    sh = domain.new_shot(uid(), 0, total)
    sh["id"] = note["shot"]
    sh["note"] = note["id"]
    sh["mask"] = mask_rec["id"]
    s["shots"].append(sh)
    s["masks"][mask_rec["id"]] = mask_rec

    # Approving without reviewing boundaries MUST fail!
    with pytest.raises(Problem) as e1:
        domain.review_mask(s, mask_rec["id"], {"support_sha": mask_rec["support_sha"], "accept": True})
    assert e1.value.code == "mask_unreviewed"

    # Approving with accept_boundaries=True alone MUST still fail because seam 0 drifted!
    with pytest.raises(Problem) as e2:
        domain.review_mask(
            s,
            mask_rec["id"],
            {"support_sha": mask_rec["support_sha"], "accept": True, "accept_boundaries": True},
        )
    assert e2.value.code == "mask_unreviewed"

    # Explicitly acknowledging reviewed boundaries [0, 1] succeeds cleanly!
    domain.review_mask(
        s,
        mask_rec["id"],
        {
            "support_sha": mask_rec["support_sha"],
            "accept": True,
            "reviewed_boundaries": [0, 1],
        },
    )
    assert mask_rec["unreviewed_boundaries"] == []
    assert all(b["status"] == "reviewed" for b in mask_rec["boundaries"])


# ---------------------------------------------------------------------------
# 9. Headless CLI & JSON-RPC 2.0 Interface (idempotency, receipts, cancellation, E2E)
# ---------------------------------------------------------------------------


def test_headless_cli_and_jsonrpc_end_to_end(tmp_path: Path, capsys):
    ws_dir = tmp_path / "workspace"
    ws = HeadlessWorkspace(ws_dir)

    # JSON-RPC 2.0: idempotent project.create + conflict detection + queued job cancellation.
    r1 = dispatch(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "project.create",
            "params": {
                "name": "OrchestratorShot",
                "rate": "30",
                "size": [160, 90],
                "color_space": "rec709",
                "idempotency_key": "proj-key-001",
            },
        },
        ws,
    )
    r2 = dispatch(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "project.create",
            "params": {
                "name": "OrchestratorShot",
                "rate": "30",
                "size": [160, 90],
                "color_space": "rec709",
                "idempotency_key": "proj-key-001",
            },
        },
        ws,
    )
    assert r1["result"] == r2["result"]
    pid = r1["result"]["project_id"]

    # Same idempotency_key with different payload -> JSON-RPC error with revision_conflict!
    r_conflict = dispatch(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "project.create",
            "params": {
                "name": "DifferentName",
                "rate": "30",
                "size": [160, 90],
                "idempotency_key": "proj-key-001",
            },
        },
        ws,
    )
    assert r_conflict["error"]["data"]["baton_code"] == "revision_conflict"

    # Submit queued job, inspect status, gracefully cancel, verify run_job stays canceled.
    j_sub = dispatch(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "job.submit",
            "params": {
                "project_id": pid,
                "kind": "lineage",
                "payload": {"studio_shot_id": "canceled_shot"},
                "idempotency_key": "job-cancel-001",
                "execute": False,
            },
        },
        ws,
    )
    jid = j_sub["result"]["job_id"]
    assert j_sub["result"]["state"] == "queued"

    j_can = dispatch(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "job.cancel",
            "params": {"project_id": pid, "job_id": jid, "idempotency_key": "cancel-001"},
        },
        ws,
    )
    assert j_can["result"]["state"] == "canceled" and j_can["result"]["canceled"] is True

    # Stdio JSON-RPC server round-trip check.
    in_buf = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 99, "method": "job.status", "params": {"project_id": pid, "job_id": jid}})
        + "\n"
    )
    out_buf = io.StringIO()
    assert serve_stdio(ws, stdin=in_buf, stdout=out_buf) == 0
    stdio_resp = json.loads(out_buf.getvalue().strip())
    assert stdio_resp["id"] == 99 and stdio_resp["result"]["state"] == "canceled"

    # End-to-end CLI workflow: ingest PNG sequence + WAV -> import lineage -> select original -> selected_only export -> verify-resolve!
    seq_dir = tmp_path / "frames_in"
    seq_dir.mkdir()
    for i in range(1, 7):
        (seq_dir / f"frame_{i:04d}.png").write_bytes(png(chart(i, [160, 90])))
    wav_in = tmp_path / "audio_in.wav"
    _write_pcm_wav(wav_in, np.zeros((boundary(6, "30"), 2), dtype="<i2"), 48000, 2)

    lin_file = tmp_path / "lineage.json"
    lin_file.write_text(
        json.dumps(
            {
                "studio_shot_id": "cli_shot_01",
                "audio_manifests": [{"id": "a1", "sha256": checksum(wav_in), "sample_rate": 48000}],
            }
        ),
        encoding="utf-8",
    )

    def run_cli(*args: str) -> dict:
        rc = cli_main(["--workspace", str(ws_dir), *args])
        captured = capsys.readouterr().out
        assert rc == 0, captured
        return json.loads(captured)

    lin_out = run_cli("lineage", "import", "--project", pid, "--file", str(lin_file), "--idempotency-key", "lin-1")
    assert lin_out["studio_shot_id"] == "cli_shot_01"

    ing_out = run_cli(
        "ingest",
        "--project",
        pid,
        "--kind",
        "sequence",
        "--input",
        str(seq_dir),
        "--audio",
        str(wav_in),
        "--fps",
        "30",
        "--color",
        "srgb",
        "--idempotency-key",
        "ing-1",
    )
    assert ing_out["state"] == "succeeded" and ing_out["result"]["count"] == 6

    sel_out = run_cli("timeline", "select-original", "--project", pid, "--idempotency-key", "sel-1")
    assert len(sel_out["selected_shots"]) == 1

    handoff_dir = tmp_path / "cli_handoff"
    exp_out = run_cli(
        "export",
        "--project",
        pid,
        "--output",
        str(handoff_dir),
        "--mode",
        "selected_only",
        "--formats",
        "hevc,png_sequence,wav,otio,edl",
        "--hevc-bit-depth",
        "10",
        "--frame-origin",
        "1",
        "--idempotency-key",
        "exp-1",
    )
    assert exp_out["state"] == "succeeded"
    assert (handoff_dir / "handoff-manifest.json").is_file()
    hm = json.loads((handoff_dir / "handoff-manifest.json").read_text(encoding="utf-8"))
    assert hm["studio_shot_id"] == "cli_shot_01"
    assert hm["frame_count"] == 6

    ver_out = run_cli("verify-resolve", "--path", str(handoff_dir))
    assert ver_out["relink_ok"] is True and ver_out["clips_verified"] == 1
