"""P2 generative finishing, VACE conditioning, fidelity/seam/identity gates, and Resolve relink tests.

Verifies fail-closed generative defaults, VACE reactive conditioning math, FO-002 regression
detection, localized removal/replacement planning, Look Bible global restyle binding,
cross-shot character identity checks, temporal seam checks, and Resolve archive verification.
"""

from __future__ import annotations

import json
import zipfile

import cv2
import numpy as np
import pytest

from baton import domain as d
from baton.cli import main as cli_main
from baton.generative import (
    GENERATIVE_PROFILES,
    MATTE_COPPER_SRGB,
    VACE_SHIFT_DEFAULT,
    build_copper_reference,
    build_global_restyle_spec,
    build_inward_edge_control,
    build_localized_edit_spec,
    build_vace_reactive_frame,
    build_vace_src_frame,
    format_vace_reference,
    measure_masked_edit_fidelity,
    measure_object_removal_fidelity,
    outward_feather,
    profile_digest,
    profile_summary,
    require_qualified_profile,
    validate_cross_shot_identity,
    validate_temporal_seams,
    verify_resolve_folder,
)
from baton.headless import HeadlessWorkspace
from baton.pixels import DISPLAY, composite, effective
from baton.rpc import dispatch
from baton.spike import chart, spike
from baton.store import Problem, digest
from baton.studio import ensure_lineage, import_lineage

SIZE = (832, 480)


def _circle_mask(index: int = 0) -> np.ndarray:
    w, h = SIZE
    mask = np.zeros((h, w), dtype=np.uint8)
    cx = w // 6 + ((index - (index // 5)) * 5) % (2 * w // 3)
    cv2.circle(mask, (cx, h // 2), h // 5, 255, -1)
    return mask


def _synthetic_depth(mask: np.ndarray) -> np.ndarray:
    depth = np.full(mask.shape, 80, dtype=np.uint8)
    depth[mask > 127] = 165
    return depth


def test_generative_profiles_disabled_by_default_and_fail_closed():
    assert d.BLOCKED["localized_edit"]
    assert d.BLOCKED["global_restyle"]
    summary = profile_summary()
    assert set(summary) == {
        "wan21_vace_1_3b_localized_replace",
        "wan21_vace_1_3b_localized_remove",
        "wan21_vace_1_3b_global_restyle",
    }
    for pid, info in summary.items():
        assert info["enabled"] is False
        assert info["qualification_status"] == "disabled_pending_qualification"
        assert info["shift"] == VACE_SHIFT_DEFAULT == 16.0
        assert info["profile_sha256"] == profile_digest(GENERATIVE_PROFILES[pid]["recipe"])
        with pytest.raises(Problem) as exc:
            require_qualified_profile(pid)
        assert exc.value.code == "adapter_unqualified"
        assert exc.value.status == 409

    with pytest.raises(Problem) as exc_unknown:
        require_qualified_profile("nonexistent_profile")
    assert exc_unknown.value.code == "adapter_unqualified"


def test_vace_reactive_conditioning_and_upstream_separation():
    parent = DISPLAY[chart(0, SIZE, 0)]
    mask = _circle_mask(0)
    depth = _synthetic_depth(mask)
    active = mask > 127

    # Pure inpaint gray mode puts exact neutral 128 inside mask and preserves exterior pixel-for-pixel.
    src_inpaint = build_vace_src_frame(parent, mask, mode="inpaint_gray")
    assert np.array_equal(src_inpaint[~active], parent[~active])
    assert np.all(src_inpaint[active] == 128)

    # Inward edge control puts 100% of the boundary contour STRICTLY inside active mask.
    inward_edge = build_inward_edge_control(parent, mask, border_thickness=2)
    assert np.count_nonzero(inward_edge[~active]) == 0
    assert np.count_nonzero(inward_edge[active]) >= 900  # Full 193px circle perimeter

    src_edge = build_vace_src_frame(parent, mask, mode="edge")
    assert np.array_equal(src_edge[~active], parent[~active])
    assert np.count_nonzero(src_edge[active] == 255) >= 900 * 3

    # Depth+edge mode fuses interior depth with crisp inward boundary contour strictly inside mask.
    src_de = build_vace_src_frame(parent, mask, mode="depth_edge", depth_gray=depth)
    assert np.array_equal(src_de[~active], parent[~active])
    assert int(np.median(src_de[active])) == 165
    assert int(src_de[active].max()) == 255

    # Depth modes fail closed if depth map is absent.
    with pytest.raises(Problem):
        build_vace_reactive_frame(parent, mask, mode="depth_edge", depth_gray=None)

    # Copper reference has pure white canvas, matte copper core, and 193px diameter.
    copper = build_copper_reference(SIZE, radius=96)
    assert copper.shape == (480, 832, 3)
    assert tuple(copper[0, 0].tolist()) == (255, 255, 255)
    non_white = np.any(copper < 245, axis=2)
    ys, xs = np.where(non_white)
    assert 191 <= int(xs.max() - xs.min() + 1) <= 195
    assert 191 <= int(ys.max() - ys.min() + 1) <= 195
    med = np.median(copper[non_white], axis=0)
    assert med[0] > med[1] > med[2]  # Warm reddish-brown copper channel ordering

    # Reference letterbox pads non-matching aspect ratios onto pure white canvas.
    square_ref = np.full((200, 200, 3), 120, dtype=np.uint8)
    formatted = format_vace_reference(square_ref, SIZE)
    assert formatted.shape == (480, 832, 3)
    assert tuple(formatted[0, 0].tolist()) == (255, 255, 255)
    assert tuple(formatted[240, 416].tolist()) == (120, 120, 120)


def test_outward_feather_eliminates_dark_rim_while_preserving_zero_collateral():
    parent16 = chart(0, SIZE, 0)
    mask_u8 = _circle_mask(0)
    mask16 = mask_u8.astype(np.uint16) * 257

    std_alpha = effective(mask16, dilation=1, feather=3)
    out_alpha = outward_feather(mask16, dilation=1, feather=3)

    # Raw object interior is 100% opaque in outward_feather (eliminating original dark-rim bleed).
    assert np.all(out_alpha[mask_u8 > 127] == 65535)
    # Fractional feather band still exists strictly outside raw support.
    assert ((out_alpha > 0) & (out_alpha < 65535)).any()
    assert ((std_alpha > 0) & (std_alpha < 65535)).any()

    # Zero-collateral RGB16 exterior invariance holds strictly.
    copper_fill = np.full_like(parent16, 40000)
    comp, qc = composite(parent16, copper_fill, out_alpha)
    assert qc["mismatches"] == 0 and qc["max_difference"] == 0 and qc["samples"] > 0
    assert np.array_equal(comp[out_alpha == 0], parent16[out_alpha == 0])


def test_fidelity_gate_rejects_fo002_cream_shrunk_regression_and_accepts_accurate_copper():
    parents = [chart(i, SIZE, -(i // 5)) for i in (0, 15, 30)]
    masks = [_circle_mask(i) for i in (0, 15, 30)]
    ref = build_copper_reference(SIZE, radius=96)

    # Case 1: Reproduce FO-002 d250c42 failure (shrunk ~67px radius cream disk with background stripe bleed).
    failed_gens = []
    for idx, (p16, m) in enumerate(zip(parents, masks, strict=True)):
        frame = DISPLAY[p16].copy()
        ys, xs = np.where(m > 127)
        cx, cy = int(xs.mean()), int(ys.mean())
        # Fill mask with adjacent background color, then draw shrunk 67px cream disk (shifted 6px).
        frame[m > 127] = (102, 116, 133)
        cv2.circle(frame, (cx + 6, cy), 67, (242, 248, 228), -1)
        failed_gens.append(frame)

    fail_report = measure_masked_edit_fidelity(parents, failed_gens, masks, reference_rgb=ref)
    assert fail_report["passed"] is False
    assert any("Color/material miss" in f for f in fail_report["failures"])
    assert any("geometry drift" in f for f in fail_report["failures"])
    assert any("Insufficient mask fill" in f for f in fail_report["failures"])
    assert any("center drift" in f for f in fail_report["failures"])
    assert fail_report["summary"]["exterior_mismatches"] == 0

    # Case 2: Accurate full-radius matte copper fill passes every threshold cleanly.
    good_gens = []
    for p16, m in zip(parents, masks, strict=True):
        frame = DISPLAY[p16].copy()
        frame[m > 127] = MATTE_COPPER_SRGB
        good_gens.append(frame)

    pass_report = measure_masked_edit_fidelity(
        parents, good_gens, masks, reference_rgb=ref, use_outward_feather=True
    )
    assert pass_report["passed"] is True, pass_report["failures"]
    assert pass_report["summary"]["exterior_mismatches"] == 0
    assert pass_report["summary"]["min_diameter_ratio"] >= 0.98
    assert pass_report["summary"]["min_fill_ratio"] >= 0.98
    assert pass_report["summary"]["max_centroid_shift_px"] <= 1.0
    assert pass_report["summary"]["max_delta_e"] < 10.0


def test_localized_object_removal_fidelity_passes_clean_infill_and_rejects_ghost():
    parents = [chart(i, SIZE, -(i // 5)) for i in (0, 10)]
    masks = [_circle_mask(i) for i in (0, 10)]

    # Clean background reconstruction (vertical stripes continuous without the circle).
    stripe_bg = np.zeros((480, 832, 3), dtype=np.uint8)
    for i, rgb in enumerate(
        ((84, 99, 121), (204, 148, 87), (178, 199, 193), (52, 94, 89), (197, 91, 65))
    ):
        stripe_bg[:, i * 832 // 5 : (i + 1) * 832 // 5] = rgb
    clean_bg = DISPLAY[stripe_bg.astype(np.uint16) * 257]

    good_rep = measure_object_removal_fidelity(parents, [clean_bg, clean_bg], masks)
    assert good_rep["passed"] is True, good_rep["failures"]
    assert good_rep["summary"]["exterior_mismatches"] == 0

    # Unchanged original fails because the dark circle persisted inside the mask.
    ghost_rep = measure_object_removal_fidelity(parents, [DISPLAY[p] for p in parents], masks)
    assert ghost_rep["passed"] is False
    assert any("Removed object persisted" in f for f in ghost_rep["failures"])


def test_temporal_seam_validator_fails_closed_on_luma_chroma_and_double_edge_faults():
    smooth_frames = [np.full((120, 160, 3), 100 + i, dtype=np.uint8) for i in range(10)]
    ok = validate_temporal_seams(smooth_frames, [4, 7])
    assert ok["passed"] is True

    # Inject a sudden luminance/chroma seam jump at frame 5.
    broken = [f.copy() for f in smooth_frames]
    for i in range(5, 10):
        broken[i][:, :, 0] = 190
        broken[i][:, :, 2] = 40
    bad = validate_temporal_seams(broken, [5])
    assert bad["passed"] is False
    assert any("luma_jump" in f and "chroma_jump" in f for f in bad["failures"])


def test_cross_shot_character_identity_validation_lineage_and_appearance():
    ref_copper = build_copper_reference((160, 160), radius=48)
    ref_sha = digest({"ref": "hero-copper"})
    asset_sha = digest({"asset": "hero-v1"})
    s: dict = {}
    ensure_lineage(s)
    lin = import_lineage(
        s,
        {
            "characters": [
                {
                    "character_id": "char_hero",
                    "revision_id": "rev_001",
                    "asset_sha256": asset_sha,
                    "reference_hashes": [ref_sha],
                }
            ]
        },
    )

    crop_a = np.full((64, 64, 3), MATTE_COPPER_SRGB, dtype=np.uint8)
    crop_b = np.full((64, 64, 3), (186, 114, 70), dtype=np.uint8)
    good = validate_cross_shot_identity(
        [
            {
                "shot_id": "sh_01",
                "character_id": "char_hero",
                "revision_id": "rev_001",
                "asset_sha256": asset_sha,
                "reference_sha256": ref_sha,
                "crop_rgb8": crop_a,
                "reference_rgb8": ref_copper,
            },
            {
                "shot_id": "sh_02",
                "character_id": "char_hero",
                "revision_id": "rev_001",
                "asset_sha256": asset_sha,
                "reference_sha256": ref_sha,
                "crop_rgb8": crop_b,
                "reference_rgb8": ref_copper,
            },
        ],
        lineage=lin,
    )
    assert good["passed"] is True, good["failures"]

    # Revision mismatch across shots fails closed.
    bad_rev = validate_cross_shot_identity(
        [
            {
                "shot_id": "sh_01",
                "character_id": "char_hero",
                "revision_id": "rev_001",
                "asset_sha256": asset_sha,
            },
            {
                "shot_id": "sh_02",
                "character_id": "char_hero",
                "revision_id": "rev_002",
                "asset_sha256": asset_sha,
            },
        ],
        lineage=lin,
    )
    assert bad_rev["passed"] is False
    assert any("revision mismatch" in f for f in bad_rev["failures"])

    # Cross-shot visual drift fails closed.
    crop_drift = np.full((64, 64, 3), (40, 190, 220), dtype=np.uint8)
    bad_drift = validate_cross_shot_identity(
        [
            {
                "shot_id": "sh_01",
                "character_id": "char_hero",
                "revision_id": "rev_001",
                "crop_rgb8": crop_a,
            },
            {
                "shot_id": "sh_02",
                "character_id": "char_hero",
                "revision_id": "rev_001",
                "crop_rgb8": crop_drift,
            },
        ],
        lineage=lin,
    )
    assert bad_drift["passed"] is False
    assert any("cross-shot drift" in f for f in bad_drift["failures"])


def test_p2_localized_and_global_restyle_planning_hooks_and_rpc_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("BATON_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(mode=0o700)
    ws = HeadlessWorkspace(tmp_path / "ws")

    caps = dispatch({"jsonrpc": "2.0", "id": 1, "method": "baton.capabilities"}, ws)
    assert caps["result"]["generative_p2_enabled"] is False
    assert all(
        not p["enabled"] for p in caps["result"]["generative_profiles"].values()
    )

    # Direct RPC execution of any generative profile must fail closed.
    exec_resp = dispatch(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "generative.execute",
            "params": {"profile_id": "wan21_vace_1_3b_localized_replace"},
        },
        ws,
    )
    assert "error" in exec_resp
    assert exec_resp["error"]["data"]["baton_code"] == "adapter_unqualified"

    # Build a synthetic project state to test Look Bible global restyle & localized edit spec binding.
    s: dict = {}
    d.project(s, {"name": "P2 Hook Test", "rate": "24", "size": [832, 480], "color_space": "rec709"})
    ref1_sha = digest({"ref": 1})
    ref2_sha = digest({"ref": 2})
    s["assets"]["a" * 32] = {"id": "a" * 32, "kind": "reference", "sha": ref1_sha}
    s["assets"]["b" * 32] = {"id": "b" * 32, "kind": "reference", "sha": ref2_sha}
    src_sha = digest({"src": 1})
    s["sources"]["1" * 32] = {
        "id": "1" * 32,
        "count": 24,
        "canonical": src_sha,
        "rect": [0, 0, 832, 480],
    }
    sh = d.new_shot("1" * 32, 0, 24)
    s["shots"].append(sh)

    # Pin Look Bible with 2 distinct references.
    d.look(
        s,
        {
            "references": [
                {"id": "a" * 32, "role": "palette"},
                {"id": "b" * 32, "role": "lighting"},
            ],
            "intent": "Warm coastal dusk palette with soft amber highlights",
            "preserve": "Exact camera timing, circle geometry, and frame counter",
        },
    )
    d.annotate(
        s,
        sh["id"],
        {
            "text": "Apply coastal dusk cohesion across the full shot",
            "start": 0,
            "end": 24,
            "anchor": 0,
            "primitive": "global_restyle",
            "anchors": [],
            "reference": None,
            "grade": {"exposure": 0.0, "contrast": 1.0, "pivot": 0.5, "warmth": 0.0, "lut": None, "strength": 1.0},
            "feather": 0,
            "dilation": 0,
            "parent": None,
        },
    )
    depth_sha = digest({"ctrl": "depth"})
    edge_sha = digest({"ctrl": "edge"})
    spec_restyle = build_global_restyle_spec(
        s, sh["id"], depth_sha256=depth_sha, edge_sha256=edge_sha
    )
    assert spec_restyle["execution_allowed"] is False
    assert spec_restyle["controls"] == {"depth_sha256": depth_sha, "edge_sha256": edge_sha}
    assert len(spec_restyle["look_bible_references"]) == 2
    assert "Warm coastal dusk palette" in spec_restyle["compiled_prompt"]

    # Localized edit planning requires an approved temporal matte and binds removal vs replacement.
    d.annotate(
        s,
        sh["id"],
        {
            "text": "Replace circle with brushed matte copper",
            "start": 0,
            "end": 24,
            "anchor": 0,
            "primitive": "localized_edit",
            "anchors": [
                {
                    "frame": 0,
                    "points": [
                        {"x": 0.1, "y": 0.3},
                        {"x": 0.3, "y": 0.3},
                        {"x": 0.3, "y": 0.7},
                        {"x": 0.1, "y": 0.7},
                    ],
                }
            ],
            "reference": "a" * 32,
            "grade": {"exposure": 0.0, "contrast": 1.0, "pivot": 0.5, "warmth": 0.0, "lut": None, "strength": 1.0},
            "feather": 3,
            "dilation": 1,
            "parent": None,
        },
    )
    # Without approved mask -> fails closed with mask_unreviewed.
    with pytest.raises(Problem) as exc_mask:
        build_localized_edit_spec(s, sh["id"], operation="replace", depth_sha256=depth_sha)
    assert exc_mask.value.code == "mask_unreviewed"

    # Attach an approved mask and re-plan -> succeeds with execution_allowed=False.
    mask_rec = d.record(
        shot=sh["id"],
        note=sh["note"],
        missing=0,
        blocked=[],
        boundaries=[],
        unreviewed_boundaries=[],
        support_sha=digest({"support": "ok"}),
    )
    s["masks"][mask_rec["id"]] = mask_rec
    sh["mask"] = mask_rec["id"]
    d.review_mask(s, mask_rec["id"], {"support_sha": mask_rec["support_sha"], "accept": True})

    spec_replace = build_localized_edit_spec(
        s,
        sh["id"],
        operation="replace",
        reactive_mode="depth_edge",
        depth_sha256=depth_sha,
        edge_sha256=edge_sha,
    )
    assert spec_replace["execution_allowed"] is False
    assert spec_replace["reference_sha256"] == ref1_sha
    assert spec_replace["reactive_mode"] == "depth_edge"

    # Removal rejects reference binding (fail-closed).
    with pytest.raises(Problem):
        build_localized_edit_spec(s, sh["id"], operation="remove")


def test_resolve_marker_fixture_checksums_av_sync_and_relocation(tmp_path):
    # Reuse pinned tools if already installed in BATON_HOME, otherwise install in tmp_path.
    spike_root = tmp_path / "resolve-markers"
    spike(spike_root)
    relocated = tmp_path / "resolve-markers-relocated"
    report = verify_resolve_folder(relocated)
    assert report["rate"] == "30000/1001"
    assert report["total_frames"] == 54
    assert report["audio_samples"] == 86486
    assert report["cuts"] == [0, 13, 30]
    assert report["flash_frames"] == [0, 12, 13, 29, 30, 53]
    assert report["max_av_sample_offset"] == 0
    assert report["relocation_verified"] is True
    assert report["otio_edl_parity"] is True
    assert report["relocation_edl_verified"] is True
    assert report["g29_live_resolve_passed"] is False


def test_temporal_seam_validator_catches_double_edge_and_shimmer():
    # Smoothly translating circle across frames 0..9.
    frames = []
    for i in range(10):
        f = np.full((120, 160, 3), 90, dtype=np.uint8)
        cv2.circle(f, (40 + i * 3, 60), 22, (180, 110, 68), -1)
        frames.append(f)
    ok = validate_temporal_seams(frames, [5])
    assert ok["passed"] is True

    # Inject a sudden spatial jump / double-edge ghost at seam 5.
    faulted = [f.copy() for f in frames]
    cv2.circle(faulted[5], (95, 60), 22, (230, 230, 230), 3)
    cv2.rectangle(faulted[5], (10, 10), (150, 110), (255, 255, 255), 3)
    bad = validate_temporal_seams(faulted, [5])
    assert bad["passed"] is False
    assert any("edge_discontinuity" in f for f in bad["failures"])


def test_look_bible_revision_changes_restyle_spec_and_character_lineage_fails_closed():
    s: dict = {}
    d.project(s, {"name": "G17 + Lineage", "rate": "24", "size": [832, 480], "color_space": "rec709"})
    ref1_sha = digest({"ref": "look-a"})
    ref2_sha = digest({"ref": "look-b"})
    asset_sha = digest({"char": "hero"})
    s["assets"]["a" * 32] = {"id": "a" * 32, "kind": "reference", "sha": ref1_sha}
    s["assets"]["b" * 32] = {"id": "b" * 32, "kind": "reference", "sha": ref2_sha}
    s["sources"]["1" * 32] = {
        "id": "1" * 32,
        "count": 24,
        "canonical": digest({"src": "s"}),
        "rect": [0, 0, 832, 480],
    }
    sh = d.new_shot("1" * 32, 0, 24)
    s["shots"].append(sh)
    import_lineage(
        s,
        {
            "characters": [
                {
                    "character_id": "hero_a",
                    "revision_id": "rev_1",
                    "asset_sha256": asset_sha,
                    "reference_hashes": [ref1_sha],
                }
            ]
        },
    )
    d.look(
        s,
        {
            "references": [{"id": "a" * 32, "role": "palette"}],
            "intent": "Warm amber look v1",
            "preserve": "Layout and circle motion",
        },
    )
    d.annotate(
        s,
        sh["id"],
        {
            "text": "Apply look v1",
            "start": 0,
            "end": 24,
            "anchor": 0,
            "primitive": "global_restyle",
            "anchors": [],
            "reference": None,
            "grade": {"exposure": 0.0, "contrast": 1.0, "pivot": 0.5, "warmth": 0.0, "lut": None, "strength": 1.0},
            "feather": 0,
            "dilation": 0,
            "parent": None,
        },
    )
    depth_sha = digest({"ctrl": "depth"})
    edge_sha = digest({"ctrl": "edge"})
    spec_v1 = build_global_restyle_spec(s, sh["id"], depth_sha256=depth_sha, edge_sha256=edge_sha)

    # Updating the Look Bible must change look_bible_sha256 and spec_sha256 (G17).
    d.look(
        s,
        {
            "references": [
                {"id": "a" * 32, "role": "palette"},
                {"id": "b" * 32, "role": "lighting"},
            ],
            "intent": "Warm amber look v2",
            "preserve": "Layout and circle motion",
        },
    )
    spec_v2 = build_global_restyle_spec(s, sh["id"], depth_sha256=depth_sha, edge_sha256=edge_sha)
    assert spec_v2["look_bible_sha256"] != spec_v1["look_bible_sha256"]
    assert spec_v2["spec_sha256"] != spec_v1["spec_sha256"]

    # Mutated upstream lineage must fail closed on cross-shot identity check.
    tampered = json.loads(json.dumps(s["lineage"]))
    tampered["upstream"]["characters"][0]["revision_id"] = "tampered_rev"
    with pytest.raises(Problem) as exc:
        validate_cross_shot_identity(
            [{"shot_id": sh["id"], "character_id": "hero_a", "revision_id": "tampered_rev"}],
            lineage=tampered,
        )
    assert exc.value.code == "export_incompatible"


def test_cli_verify_resolve_archive_and_folder(tmp_path, capsys):
    spike_root = tmp_path / "resolve-cli"
    spike(spike_root)
    capsys.readouterr()
    relocated = tmp_path / "resolve-cli-relocated"
    archive = tmp_path / "resolve-bundle.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in sorted(relocated.rglob("*")):
            if f.is_file():
                zf.write(f, f"markers/{f.relative_to(relocated).as_posix()}")

    rc_folder = cli_main(["--workspace", str(tmp_path / "ws"), "verify-resolve", "--path", str(relocated)])
    assert rc_folder == 0
    out_folder = json.loads(capsys.readouterr().out)
    assert out_folder["relink_ok"] is True

    rc_archive = cli_main(
        ["--workspace", str(tmp_path / "ws"), "verify-resolve", "--archive", "--path", str(archive)]
    )
    assert rc_archive == 0
    out_archive = json.loads(capsys.readouterr().out)
    assert out_archive["all_headless_checks_passed"] is True
    assert out_archive["folders"]["markers"]["max_av_sample_offset"] == 0
    assert out_archive["g29_live_resolve_passed"] is False


def test_vace_depth_luma_modes_character_binding_and_casting_decisions(tmp_path, monkeypatch):
    monkeypatch.setenv("BATON_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(mode=0o700)
    parent = DISPLAY[chart(0, SIZE, 0)]
    mask = _circle_mask(0)
    depth = _synthetic_depth(mask)
    active = mask > 127

    src_depth = build_vace_src_frame(parent, mask, mode="depth", depth_gray=depth)
    assert np.array_equal(src_depth[~active], parent[~active])
    assert np.all(src_depth[active] == 165)

    src_luma = build_vace_src_frame(parent, mask, mode="luma")
    assert np.array_equal(src_luma[~active], parent[~active])
    # Grayscale channels are identical inside active mask.
    assert np.array_equal(src_luma[active, 0], src_luma[active, 1])
    assert np.array_equal(src_luma[active, 1], src_luma[active, 2])

    # Validate character binding + casting_decisions ref enforcement + unreviewed boundary fail-closed.
    s: dict = {}
    d.project(s, {"name": "P2 Char", "rate": "24", "size": [832, 480], "color_space": "rec709"})
    cast_ref_sha = digest({"cast_ref": "verified"})
    unpinned_sha = digest({"cast_ref": "rogue"})
    asset_sha = digest({"asset": "hero"})
    import_lineage(
        s,
        {
            "characters": [
                {
                    "character_id": "hero_1",
                    "revision_id": "rev_a",
                    "asset_sha256": asset_sha,
                    "reference_hashes": [],
                }
            ],
            "casting_decisions": [
                {
                    "decision_id": "dec_1",
                    "decision_sha256": digest({"dec": 1}),
                    "target_id": "hero_1",
                    "subject_kind": "character",
                    "verified_reference_sha256": cast_ref_sha,
                }
            ],
        },
    )
    ok_cast = validate_cross_shot_identity(
        [
            {
                "shot_id": "s1",
                "character_id": "hero_1",
                "revision_id": "rev_a",
                "asset_sha256": asset_sha,
                "reference_sha256": cast_ref_sha,
            }
        ],
        lineage=s["lineage"],
    )
    assert ok_cast["passed"] is True

    bad_cast = validate_cross_shot_identity(
        [
            {
                "shot_id": "s1",
                "character_id": "hero_1",
                "revision_id": "rev_a",
                "reference_sha256": unpinned_sha,
            }
        ],
        lineage=s["lineage"],
    )
    assert bad_cast["passed"] is False
    assert any("not pinned in lineage" in f for f in bad_cast["failures"])

    # Unreviewed temporal chunk boundary blocks localized edit spec planning.
    s["sources"]["1" * 32] = {
        "id": "1" * 32,
        "count": 24,
        "canonical": digest({"src": "x"}),
        "rect": [0, 0, 832, 480],
    }
    sh = d.new_shot("1" * 32, 0, 24)
    s["shots"].append(sh)
    d.annotate(
        s,
        sh["id"],
        {
            "text": "Remove circle",
            "start": 0,
            "end": 24,
            "anchor": 0,
            "primitive": "localized_edit",
            "anchors": [
                {
                    "frame": 0,
                    "points": [
                        {"x": 0.1, "y": 0.3},
                        {"x": 0.3, "y": 0.3},
                        {"x": 0.3, "y": 0.7},
                        {"x": 0.1, "y": 0.7},
                    ],
                }
            ],
            "reference": None,
            "grade": {"exposure": 0.0, "contrast": 1.0, "pivot": 0.5, "warmth": 0.0, "lut": None, "strength": 1.0},
            "feather": 3,
            "dilation": 1,
            "parent": None,
        },
    )
    mask_rec = d.record(
        shot=sh["id"],
        note=sh["note"],
        missing=0,
        blocked=[],
        boundaries=[{"seam_index": 0, "handoff_frame": 12, "drift_detected": False}],
        unreviewed_boundaries=[0],
        support_sha=digest({"support": "chunked"}),
    )
    s["masks"][mask_rec["id"]] = mask_rec
    sh["mask"] = mask_rec["id"]
    s["reviews"].append(d.record(mask=mask_rec["id"], reviewer="owner", accept=True, support_sha=mask_rec["support_sha"]))
    with pytest.raises(Problem) as exc_seam:
        build_localized_edit_spec(s, sh["id"], operation="remove")
    assert exc_seam.value.code == "mask_unreviewed"

    # Once boundaries are cleared, removal + character binding succeed with execution_allowed=False.
    mask_rec["unreviewed_boundaries"] = []
    spec_rm = build_localized_edit_spec(s, sh["id"], operation="remove", character_id="hero_1")
    assert spec_rm["execution_allowed"] is False
    assert spec_rm["reactive_mode"] == "inpaint_gray"
    assert spec_rm["character_binding"]["character_id"] == "hero_1"
    with pytest.raises(Problem):
        build_localized_edit_spec(s, sh["id"], operation="remove", character_id="unknown_char")
