"""Comprehensive unit, edge-case, and fail-closed tests for Baton P0/P1 modules."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from baton import domain
from baton.cli import main as cli_main
from baton.clock import (
    boundary,
    frames_to_timecode,
    is_drop_frame_rate,
    timecode_to_frames,
    timeline_index,
)
from baton.codec import encode, input_demuxer_args, probe
from baton.color import (
    COLOR_SPACES,
    convert_rgb16,
    normalize_color_space,
    ocio_config_yaml,
    ocio_profile,
    to_display_srgb8,
)
from baton.contracts import Interpretation
from baton.export import assert_clean_handoff, export_selected_only
from baton.headless import HeadlessWorkspace
from baton.interchange import (
    parse_edl,
    reel_name_for,
    verify_resolve_relink,
    wav,
    write_edl,
    write_timeline,
)
from baton.masks import inspect as inspect_mask
from baton.media import ingest, sequence, video
from baton.pixels import png
from baton.rpc import dispatch, serve_stdio
from baton.sam import evaluate_seam, plan_tracking_chunks, propagate_chunked
from baton.spike import chart
from baton.store import Problem, keep, put, uid, verified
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


def _project(*, name: str = "Edge", rate: str = "30", size: list[int] | None = None, cs: str = "rec709") -> dict:
    s: dict = {"id": uid(), "revision": 1}
    domain.project(s, {"name": name, "rate": rate, "size": size or [128, 72], "color_space": cs})
    return s


# ---------------------------------------------------------------------------
# Color pipelines & OCIO metadata edge cases
# ---------------------------------------------------------------------------


def test_color_aliases_ocio_and_display_transforms():
    assert normalize_color_space(None) == "rec709"
    assert normalize_color_space("bt709") == "rec709"
    assert normalize_color_space("Rec.709") == "rec709"
    assert normalize_color_space("bt2020") == "bt2020_sdr"
    assert normalize_color_space("hdr10") == "bt2020_pq"
    assert normalize_color_space("hlg") == "bt2020_hlg"
    assert normalize_color_space("aces-cg") == "acescg"
    with pytest.raises(Problem) as exc:
        normalize_color_space("dci-p3-unknown")
    assert exc.value.code == "unknown_color"

    patch = np.full((12, 16, 3), [30000, 40000, 20000], dtype=np.uint16)
    for cs in COLOR_SPACES:
        prof = ocio_profile(cs)
        assert prof["color_space"] == cs
        yaml_text = ocio_config_yaml(cs)
        assert "ocio_profile_version: 2" in yaml_text
        assert str(prof["working_space"]) in yaml_text
        disp = to_display_srgb8(patch, cs)
        assert disp.shape == (12, 16, 3) and disp.dtype == np.uint8
        assert int(disp.max()) > 0

    # Cross-space round-trips stay accurate.
    bt2020 = convert_rgb16(patch, "rec709", "bt2020_sdr")
    back = convert_rgb16(bt2020, "bt2020_sdr", "rec709")
    assert np.abs(back.astype(np.int32) - patch.astype(np.int32)).max() <= 3

    pq = convert_rgb16(patch, "rec709", "bt2020_pq")
    back_pq = convert_rgb16(pq, "bt2020_pq", "rec709")
    assert np.abs(back_pq.astype(np.int32) - patch.astype(np.int32)).max() <= 60


# ---------------------------------------------------------------------------
# Media ingestion edge cases (inline WAV, audio offset, MKV HEVC, rejections)
# ---------------------------------------------------------------------------


def test_sequence_inline_wav_offsets_and_rejections(tmp_path: Path):
    rate = "30"
    size = [64, 48]
    png_sha = put(png(np.full((size[1], size[0], 3), 20000, dtype=np.uint16)))
    png_files = [{"name": f"img_{i:04d}.png", "sha": png_sha} for i in range(1, 31)]  # 1.0s @ 30fps

    # Shorter WAV (0.5s) with impulse at sample 2400 (0.05s) + positive offset +4800 (+0.10s) -> peak at 7200!
    short_audio = np.zeros((24000, 2), dtype="<i2")
    short_audio[2400, :] = 25000
    wav_path = tmp_path / "short_48k.wav"
    _write_pcm_wav(wav_path, short_audio, 48000, 2)
    wav_sha = keep(wav_path)

    # Pass WAV inline inside `files` list alongside PNGs!
    s = _project(rate=rate, size=size)
    opts = Interpretation(
        color="srgb", png_rate=rate, audio_offset_samples=4800, frame_origin=1
    ).model_dump()
    src = ingest(
        {"files": [*png_files, {"name": "short_48k.wav", "sha": wav_sha}], "kind": "sequence", "options": opts},
        s,
        tmp_path,
        lambda _: None,
    )
    assert src["count"] == 30
    assert src["audio_shift"] == 4800
    pcm = np.frombuffer(verified(src["pcm"]).read_bytes(), dtype="<i2").reshape(-1, 2)
    assert pcm.shape == (48000, 2)  # Sequence duration wins (padded trailing silence)
    assert abs(int(np.abs(pcm[:, 0]).argmax()) - 7200) <= 2

    # Negative offset (-1200 samples) shifts impulse earlier to sample 1200!
    opts_neg = Interpretation(color="srgb", png_rate=rate, audio_offset_samples=-1200).model_dump()
    src_neg = ingest(
        {"files": [*png_files, {"name": "short_48k.wav", "sha": wav_sha}], "kind": "sequence", "options": opts_neg},
        s,
        tmp_path,
        lambda _: None,
    )
    pcm_neg = np.frombuffer(verified(src_neg["pcm"]).read_bytes(), dtype="<i2").reshape(-1, 2)
    assert abs(int(np.abs(pcm_neg[:, 0]).argmax()) - 1200) <= 2

    # Reject unsupported WAV sample rate (44100 Hz).
    bad_wav = tmp_path / "bad_44100.wav"
    _write_pcm_wav(bad_wav, np.zeros((4410, 2), dtype="<i2"), 44100, 2)
    with pytest.raises(Problem, match="24000 or 48000"):
        sequence([*png_files, {"name": "bad_44100.wav", "sha": keep(bad_wav)}], opts)

    # Reject more than one WAV file.
    with pytest.raises(Problem, match="at most one"):
        sequence(
            [*png_files, {"name": "a.wav", "sha": wav_sha}, {"name": "b.wav", "sha": wav_sha}],
            opts,
        )

    # Reject mixing PNG and EXR in a single sequence.
    with pytest.raises(Problem, match="mix PNG and EXR"):
        sequence(
            [{"name": "f_0001.png", "sha": png_sha}, {"name": "f_0002.exr", "sha": png_sha}],
            Interpretation(color="acescg", png_rate=rate).model_dump(),
        )


def test_mkv_hevc_container_and_demuxer_magic(tmp_path: Path):
    size = [128, 72]
    rate = "24"
    mkv = tmp_path / "clip.mkv"
    encode(
        mkv,
        (chart(i, size) for i in range(4)),
        size,
        rate,
        4,
        codec_name="hevc",
        pix_fmt="yuv420p10le",
        color_space="bt2020_hlg",
        preset="ultrafast",
    )
    assert input_demuxer_args(mkv) == ["-f", "matroska"]
    # Extensionless content-addressed blob still resolves to matroska via magic bytes!
    blob = verified(keep(mkv))
    assert input_demuxer_args(blob) == ["-f", "matroska"]
    info = probe(blob)
    assert info["streams"][0]["codec_name"] == "hevc"

    meta, pts, end, imgs = video(blob, Interpretation(color="tags").model_dump())
    assert meta["codec"] == "hevc"
    assert meta["color_space"] == "bt2020_hlg"
    assert len(list(imgs)) == 4
    assert end > pts[-1]


# ---------------------------------------------------------------------------
# Selected-only fail-closed leak guard & format options
# ---------------------------------------------------------------------------


def test_assert_clean_handoff_fail_closed_and_frame_origin_zero(tmp_path: Path):
    # Verify fail-closed rejection on every forbidden file / manifest key.
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "handoff-manifest.json").write_text("{}", encoding="utf-8")
    assert_clean_handoff(clean, {"mode": "selected_only"})

    for bad_key in ("notes", "reviews", "rejected", "plans", "authorizations", "masks", "versions"):
        with pytest.raises(Problem, match="Forbidden review keys"):
            assert_clean_handoff(clean, {bad_key: []})

    for bad_rel in ("provenance.json", "provenance/ref.png", "shots/preview.webm", "look.cube", "mattes/m1.png"):
        d = tmp_path / ("leak_" + bad_rel.replace("/", "_"))
        f = d / bad_rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
        with pytest.raises(Problem, match="Forbidden"):
            assert_clean_handoff(d, {"mode": "selected_only"})

    # Verify selected_only with frame_origin=0, custom pattern, h264 + prores formats, and unapproved rejection.
    size = [128, 72]
    rate = "24"
    s = _project(rate=rate, size=size)
    seq = [{"name": f"f_{i:04d}.png", "sha": put(png(chart(i, size)))} for i in range(4)]
    src = ingest(
        {"files": seq, "kind": "sequence", "options": Interpretation(color="srgb", png_rate=rate).model_dump()},
        s,
        tmp_path,
        lambda _: None,
    )
    s["sources"][src["id"]] = src
    sh = domain.new_shot(src["id"], 0, 4)
    s["shots"].append(sh)

    # Unapproved shot must fail closed.
    with pytest.raises(Problem) as exc:
        export_selected_only(s, tmp_path / "unapproved")
    assert exc.value.code == "final_not_approved"

    domain.edit(s, {"action": "original", "target": sh["id"]})
    out_dir = tmp_path / "origin0"
    res = export_selected_only(
        s,
        out_dir,
        formats=("h264", "prores", "png_sequence", "wav", "otio", "edl"),
        frame_origin=0,
        frame_pattern="shot_%04d.png",
    )
    png_out = next(o for o in res["manifest"]["outputs"] if o["role"] == "png_sequence")
    assert png_out["first_frame"] == "frames/shot_0000.png"
    assert png_out["last_frame"] == "frames/shot_0003.png"
    assert (out_dir / "delivery/sequence.mp4").is_file()
    assert (out_dir / "delivery/sequence_prores.mov").is_file()
    assert verify_resolve_relink(out_dir, rate=rate)["relink_ok"] is True


# ---------------------------------------------------------------------------
# 59.94 drop-frame timecode, TimelineIndex & Resolve relink failure detection
# ---------------------------------------------------------------------------


def test_5994_drop_frame_timecode_and_resolve_relink_negative_checks(tmp_path: Path):
    assert is_drop_frame_rate("60000/1001") is True
    assert is_drop_frame_rate("24000/1001") is False

    # 59.94 DF drops frames 0,1,2,3 every minute except 10th minute.
    assert frames_to_timecode(3599, "60000/1001") == "00:00:59;59"
    assert frames_to_timecode(3600, "60000/1001") == "00:01:00;04"
    assert timecode_to_frames("00:01:00;04", "60000/1001") == 3600
    assert frames_to_timecode(35964, "60000/1001") == "00:10:00;00"
    assert timecode_to_frames("00:10:00;00", "60000/1001") == 35964

    with pytest.raises(Problem, match="Illegal dropped frame"):
        timecode_to_frames("00:01:00;02", "60000/1001")
    with pytest.raises(Problem, match="Drop-frame"):
        frames_to_timecode(10, "24", drop_frame=True)

    # TimelineIndex bounds check.
    idx = timeline_index([{"id": "s1", "source": "src", "start": 5, "end": 10}], "30")
    assert idx.total_frames == 5
    with pytest.raises(Problem, match="out of range"):
        idx.locate(5)

    # Reel name sanitizer.
    assert reel_name_for({"reel": "cam-a_01!!extra"}, 0) == "CAMA01EX"
    assert reel_name_for({}, 3) == "BTON0004"

    # Build valid Resolve package, then mutate EDL/media and assert verify_resolve_relink fails closed.
    rate = "30"
    size = [128, 72]
    root = tmp_path / "pkg"
    (root / "delivery").mkdir(parents=True)
    (root / "audio").mkdir(parents=True)
    wav(root / "audio/sequence.wav", bytes(4 * boundary(6, rate)))
    encode(root / "delivery/master.mp4", (chart(i, size) for i in range(6)), size, rate, 6)
    cuts = [
        {
            "id": "s1",
            "reel": "REEL0001",
            "path": "delivery/master.mp4",
            "clip_filename": "master.mp4",
            "source_range": [0, 6],
            "clip_source_start": 0,
            "available_frames": 6,
            "frames": 6,
            "timeline_start": 0,
        }
    ]
    write_timeline(root, cuts, rate, markers=[{"frame_0based": 2, "name": "hit", "color": "RED"}])
    assert verify_resolve_relink(root, rate=rate)["relink_ok"] is True

    # Tamper EDL reel name -> must detect mismatch!
    edl_path = root / "timeline.edl"
    orig_edl = edl_path.read_text(encoding="utf-8")
    edl_path.write_text(orig_edl.replace("REEL0001", "BADREEL9"), encoding="utf-8")
    with pytest.raises(Problem, match="Reel mismatch"):
        verify_resolve_relink(root, rate=rate)

    # Tamper EDL marker -> must detect mismatch!
    edl_path.write_text(orig_edl.replace("hit", "wrong_marker"), encoding="utf-8")
    with pytest.raises(Problem, match="Marker mismatch"):
        verify_resolve_relink(root, rate=rate)

    # Restore EDL, remove media file -> must detect offline clip!
    edl_path.write_text(orig_edl, encoding="utf-8")
    (root / "delivery/master.mp4").unlink()
    with pytest.raises(Problem, match="offline"):
        verify_resolve_relink(root, rate=rate)

    # Parse standalone EDL directly.
    parsed = parse_edl(
        write_edl(tmp_path / "standalone.edl", cuts, rate, audio_path=None),
        rate,
    )
    assert len(parsed["events"]) == 1 and parsed["events"][0]["reel"] == "REEL0001"


# ---------------------------------------------------------------------------
# Lineage tampering & episode brief edge cases
# ---------------------------------------------------------------------------


def test_lineage_tamper_detection_and_episode_brief_look_bible():
    s = _project(rate="24")
    ref_id = uid()
    s["assets"][ref_id] = {"id": ref_id, "kind": "reference", "sha": "a" * 64, "name": "ref.png"}

    # Look Bible with embedded casting_decisions & characters seals upstream lineage.
    domain.look(
        s,
        {
            "references": [{"id": ref_id, "role": "palette"}],
            "intent": "Consistent character look",
            "preserve": "face identity",
            "casting_decisions": [
                {
                    "decision_id": "dec-1",
                    "decision_sha256": "1" * 64,
                    "target_id": "char-1",
                    "subject_kind": "character_face",
                    "verified_reference_sha256": "a" * 64,
                }
            ],
            "characters": [
                {
                    "character_id": "char-1",
                    "revision_id": "r1",
                    "asset_sha256": "2" * 64,
                    "identity_constraints": {"freckles": True},
                }
            ],
        },
    )
    verify_lineage_integrity(s["lineage"])
    assert s["looks"][-1]["upstream_lineage_sha256"] == s["lineage"]["upstream_sha256"]

    # Reject invalid non-hex SHA-256 hash.
    with pytest.raises(Problem, match="Invalid SHA-256"):
        import_lineage(s, {"performance_manifests": [{"id": "p", "sha256": "not-a-hash"}]})

    # Reject rebinding studio_shot_id to a different ID.
    import_lineage(s, {"studio_shot_id": "shot_A"})
    with pytest.raises(Problem) as exc:
        import_lineage(s, {"studio_shot_id": "shot_B"})
    assert exc.value.code == "revision_conflict"

    # Mutating upstream directly is caught by verify_lineage_integrity.
    tampered = json.loads(json.dumps(s["lineage"]))
    tampered["upstream"]["characters"][0]["asset_sha256"] = "f" * 64
    with pytest.raises(Problem) as exc2:
        verify_lineage_integrity(tampered)
    assert exc2.value.code == "export_incompatible"

    # Multi-shot episode brief import (duration_s + available_range_1based_inclusive) & export.
    s2 = _project(rate="24")
    brief = import_studio_brief(
        s2,
        {
            "id": "ep02",
            "title": "Episode 2",
            "fps": 24,
            "shots": [
                {"studio_shot_id": "ep02_s1", "duration_s": 1.5},
                {
                    "studio_shot_id": "ep02_s2",
                    "source_range_1based_inclusive": [11, 30],
                    "available_range_1based_inclusive": [1, 50],
                },
            ],
            "markers": [{"frame_0based": 12, "name": "beat_mid"}],
        },
    )
    assert brief["total_frames"] == 36 + 20
    assert brief["shot_ranges"][0]["source_range_1based_inclusive"] == [1, 36]
    assert brief["shot_ranges"][1]["source_range_0based"] == [10, 30]
    assert brief["shot_ranges"][1]["available_range_0based"] == [0, 50]
    out_brief = export_studio_brief(s2)
    assert out_brief["studio_shot_id"] == "ep02"
    assert out_brief["markers"][0]["frame_1based"] == 13


# ---------------------------------------------------------------------------
# Chunked SAM tracking boundary edge cases & seam metrics
# ---------------------------------------------------------------------------


def test_tracking_chunk_edge_cases_and_accept_boundaries(tmp_path: Path):
    # Single chunk (<= 120 frames) has zero seams.
    single = plan_tracking_chunks(0, 120, [{"frame": 0}], chunk_frames=120, overlap_frames=8)
    assert len(single["chunks"]) == 1 and single["seams"] == []

    # Tail just slightly over 120 frames (124 frames -> 4 trailing frames <= overlap 8) slides cleanly!
    tail = plan_tracking_chunks(0, 124, [{"frame": 0}], chunk_frames=120, overlap_frames=8)
    assert len(tail["chunks"]) == 2
    assert tail["chunks"][1]["range"] == [112, 124]
    assert tail["seams"][0]["overlap_range"] == [112, 120]

    # evaluate_seam detects area-ratio jump and centroid-shift jump independently.
    left = np.zeros((4, 48, 64), dtype=np.uint8)
    left[:, 10:30, 10:30] = 1  # 20x20 = 400 px
    right_big = np.zeros((4, 48, 64), dtype=np.uint8)
    right_big[:, 2:46, 2:46] = 1  # 44x44 = 1936 px (> 3x area)
    m_area = evaluate_seam(left, right_big, [64, 48], min_seam_iou=0.0, max_area_ratio=3.0)
    assert m_area["drift_detected"] is True and m_area["max_area_ratio"] > 3.0

    # Clean seam (zero drift) allows review_mask with accept_boundaries=True!
    size = [64, 48]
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
        "end": 160,
        "anchor": 0,
        "anchors": [{"frame": 0, "points": points}],
        "dilation": 0,
        "feather": 0,
    }
    profile = {
        "chunk_frames": 100,
        "overlap_frames": 8,
        "min_seam_iou": 0.85,
        "max_area_ratio": 3.0,
        "max_centroid_shift": 0.25,
    }
    dummy = np.zeros((48, 64, 3), dtype=np.uint16)

    def clean_runner(_tmp, chunk_info, anchor_masks, frames_iter):
        list(frames_iter)
        seed = (anchor_masks[0] > 0).astype(np.uint8)
        return np.repeat(seed[None, :, :], chunk_info["frames"], axis=0), {"ok": True}

    planes, receipt = propagate_chunked(
        tmp_path / "clean_track",
        profile,
        note,
        size,
        lambda a, b: (dummy for _ in range(b - a)),
        lambda _: None,
        lambda: None,
        chunk_runner=clean_runner,
    )
    mask_rec = inspect_mask(
        note,
        size,
        160,
        [0, 0, 64, 48],
        tracked=planes,
        tracking={"plan": uid(), "profile": profile, "receipt": receipt},
    )
    assert mask_rec["unreviewed_boundaries"] == [0]
    s = _project(rate="24", size=size)
    sh = domain.new_shot(uid(), 0, 160)
    sh["id"] = note["shot"]
    sh["note"] = note["id"]
    sh["mask"] = mask_rec["id"]
    s["shots"].append(sh)
    s["masks"][mask_rec["id"]] = mask_rec

    domain.review_mask(
        s,
        mask_rec["id"],
        {"support_sha": mask_rec["support_sha"], "accept": True, "accept_boundaries": True},
    )
    assert mask_rec["unreviewed_boundaries"] == []
    assert mask_rec["boundaries"][0]["status"] == "reviewed"


# ---------------------------------------------------------------------------
# Headless JSON-RPC 2.0 error codes & CLI coverage
# ---------------------------------------------------------------------------


def test_rpc_error_codes_and_cli_subcommands(tmp_path: Path, capsys):
    ws = HeadlessWorkspace(tmp_path / "ws")

    # JSON-RPC 2.0 protocol errors.
    assert dispatch({"jsonrpc": "1.0", "id": 1, "method": "x"}, ws)["error"]["code"] == -32600
    assert dispatch({"jsonrpc": "2.0", "id": 2, "method": "baton.capabilities", "params": []}, ws)["error"]["code"] == -32602
    assert dispatch({"jsonrpc": "2.0", "id": 3, "method": "unknown.method"}, ws)["error"]["code"] == -32601
    assert dispatch({"jsonrpc": "2.0", "id": 4, "method": "project.create", "params": {}}, ws)["error"]["code"] == -32602

    # Stdio parse error (-32700) & non-object (-32600).
    out_buf = io.StringIO()
    serve_stdio(ws, stdin=io.StringIO("{bad json\n[1,2,3]\n"), stdout=out_buf)
    lines = [json.loads(line) for line in out_buf.getvalue().splitlines()]
    assert lines[0]["error"]["code"] == -32700
    assert lines[1]["error"]["code"] == -32600

    # CLI error exit code 1 with structured JSON error.
    rc = cli_main(["--workspace", str(tmp_path / "ws"), "project", "create", "--name", "Bad", "--rate", "30", "--size", "not-a-size"])
    err_out = json.loads(capsys.readouterr().out)
    assert rc == 1 and "error" in err_out

    # CLI create -> list -> get -> brief import/export -> queued job submit & run.
    def ok(*args: str) -> dict | list:
        code = cli_main(["--workspace", str(tmp_path / "ws"), *args])
        out = capsys.readouterr().out
        assert code == 0, out
        return json.loads(out)

    created = ok("project", "create", "--name", "CliFull", "--rate", "30", "--size", "160x90", "--idempotency-key", "c-1")
    assert isinstance(created, dict)
    pid = created["project_id"]

    listed = ok("project", "list")
    assert isinstance(listed, list) and len(listed) == 1
    got = ok("project", "get", "--project", pid)
    assert isinstance(got, dict) and got["name"] == "CliFull"

    brief_file = tmp_path / "brief.json"
    brief_file.write_text(json.dumps({"id": "ep99", "rate": "30", "shots": [{"studio_shot_id": "s1", "duration_s": 1.0}]}), encoding="utf-8")
    b_imp = ok("brief", "import", "--project", pid, "--file", str(brief_file), "--idempotency-key", "b-1")
    assert isinstance(b_imp, dict) and b_imp["studio_shot_id"] == "ep99"

    b_out_path = tmp_path / "brief_out.json"
    b_exp = ok("brief", "export", "--project", pid, "--output", str(b_out_path))
    assert isinstance(b_exp, dict) and b_out_path.is_file()

    # Submit queued lineage job (--no-execute equivalent via job submit), list, then run!
    j_sub = ok(
        "job",
        "submit",
        "--project",
        pid,
        "--kind",
        "lineage",
        "--payload",
        json.dumps({"performance_manifests": [{"id": "p1", "sha256": "a" * 64}]}),
        "--idempotency-key",
        "job-0001",
    )
    assert isinstance(j_sub, dict) and j_sub["state"] == "queued"
    j_list = ok("job", "list", "--project", pid)
    assert isinstance(j_list, list) and len(j_list) == 1
    j_run = ok("job", "run", "--project", pid, "--job", j_sub["job_id"])
    assert isinstance(j_run, dict) and j_run["state"] == "succeeded"
    lin = ok("lineage", "get", "--project", pid)
    assert isinstance(lin, dict) and lin["upstream"]["performance_manifests"][0]["sha256"] == "a" * 64
