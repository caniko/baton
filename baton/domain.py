import itertools
import re
from datetime import UTC, datetime
from time import time

from . import db
from .clock import duration, windows
from .codec import BUILD, preview_size
from .color import normalize_color_space
from .sam import plan_tracking_chunks, tracker_profile
from .store import Problem, digest, require, uid
from .studio import ensure_lineage, import_lineage, record_edit_delta

TARIFF = "local-no-external-spend-v1"
PROFILE = {
    "ffmpeg": BUILD,
    "canonical": "rec709_sdr_rgb16",
    "grade": "rgb-code-values-v1",
    "lut": "cube-trilinear-v1",
    "finalization": "reuse_approved_pixels",
    "destination": "local",
    "review": "vp9-opus-webm-v1",
    "delivery": "prores-hq-pcm24+h264-aac-v1",
}
BLOCKED = {
    "localized_edit": "Wan VACE masked video is not qualified. Tracking supplies a matte only.",
    "global_restyle": "No qualified worker consumes depth, edges and all pinned references.",
}


def now():
    return datetime.now(UTC).isoformat()


def record(**values):
    data = {"id": uid(), "created": now(), **values}
    return {**data, "sha": digest(data)}


def project(s, x):
    data = dict(x)
    cs = normalize_color_space(data.pop("color_space", "rec709"))
    s.update(
        schema_version="1.0",
        **data,
        color_space=cs,
        shots=[],
        sources={},
        assets={},
        notes={},
        looks=[],
        masks={},
        plans={},
        authorizations={},
        versions={},
        reviews=[],
        exports=[],
        artifacts={},
        markers=[],
        studio_brief=None,
        timeline=uid(),
    )
    ensure_lineage(s)


def get(items, key):
    require(key in items, "Item not in this project", "artifact_missing", 404)
    return items[key]


def shot(s, key, editable=True):
    item = next((v for v in s["shots"] if v["id"] == key), None)
    require(item, "Shot has changed", "revision_conflict", 409)
    require(not editable or not item["locked"], "Unlock this shot first", "locked_shot", 409)
    return item


def new_shot(source, a, b, *, studio_shot_id=None, reel=None):
    sh = {
        "id": uid(),
        "revision": uid(),
        "source": source,
        "start": a,
        "end": b,
        "locked": False,
        "note": None,
        "preview": None,
        "selection": None,
    }
    if studio_shot_id is not None:
        sh["studio_shot_id"] = studio_shot_id
    if reel is not None:
        sh["reel"] = reel
    return sh


def extent(sh):
    return sh["end"] - sh["start"]


def snapshot(s):
    return {k: s[k] for k in ("rate", "size", "timeline", "shots")}


def edit(s, x):
    strip = s["shots"]
    key, action = x["target"], x["action"]
    delta_before = None
    delta_after = None
    delta_shot_id = key
    delta_rev = None
    if action == "insert":
        src = get(s["sources"], key)
        created = new_shot(key, 0, src["count"])
        strip.append(created)
        delta_shot_id = created["id"]
        delta_rev = created["revision"]
        delta_after = {"source": key, "range": [0, src["count"]]}
    else:
        sh = shot(s, key)
        i = strip.index(sh)
        delta_before = {"index": i, "source": sh["source"], "range": [sh["start"], sh["end"]]}
        if action == "move":
            j = x["index"]
            require(0 <= j < len(strip), "Invalid destination")
            require(
                not any(a["locked"] for a in strip[min(i, j) : max(i, j) + 1]),
                "Cannot cross a locked shot",
                "locked_shot",
                409,
            )
            strip.insert(j, strip.pop(i))
            delta_rev = sh["revision"]
            delta_after = {"index": j}
        elif action == "remove":
            strip.pop(i)
            delta_rev = sh["revision"]
            delta_after = {"removed": True}
        elif action == "original":
            sh["selection"] = "original"
            sh["preview"] = None
            s["reviews"].append(
                record(
                    shot=key,
                    stage="original",
                    accept=True,
                    revision=sh["revision"],
                    artifact=s["sources"][sh["source"]]["canonical"],
                )
            )
            delta_rev = sh["revision"]
            delta_after = {"selection": "original"}
        elif action == "trim":
            a, b = x["start"], x["end"]
            require(
                b is not None and 0 <= a < b <= s["sources"][sh["source"]]["count"],
                "Invalid source range",
            )
            preserved_studio_id = sh.get("studio_shot_id")
            preserved_reel = sh.get("reel")
            sh.pop("mask", None)
            sh.update(
                new_shot(
                    sh["source"],
                    a,
                    b,
                    studio_shot_id=preserved_studio_id,
                    reel=preserved_reel,
                )
            )
            sh["id"] = key
            delta_rev = sh["revision"]
            delta_after = {"range": [a, b]}
        else:
            marks = [0, *(x["cuts"] if action == "confirm" else [x["index"]]), extent(sh)]
            require(marks == sorted(set(marks)), "Cuts must be distinct interior frames in order")
            preserved_studio_id = sh.get("studio_shot_id")
            new_parts = [
                new_shot(
                    sh["source"],
                    sh["start"] + a,
                    sh["start"] + b,
                    studio_shot_id=preserved_studio_id,
                )
                for a, b in itertools.pairwise(marks)
            ]
            strip[i : i + 1] = new_parts
            delta_after = {
                "splits": [{"shot_id": p["id"], "range": [p["start"], p["end"]]} for p in new_parts]
            }
    duration(sum(map(extent, strip)), s["rate"])
    s["timeline"] = uid()
    if "lineage" in s:
        record_edit_delta(
            s,
            action,
            shot_id=delta_shot_id,
            revision=delta_rev,
            before=delta_before,
            after=delta_after,
        )


def invalidate(sh):
    sh.update(preview=None, selection=None)


def look(s, x):
    refs = [{**r, **get(s["assets"], r["id"])} for r in x["references"]]
    require(
        all(r["kind"] == "reference" for r in refs) and len({r["sha"] for r in refs}) == len(refs),
        "Pin distinct reference images",
    )
    payload = dict(x)
    lineage_in = payload.pop("lineage", None)
    casting_in = payload.pop("casting_decisions", None)
    chars_in = payload.pop("characters", None)
    merged_lineage = None
    if lineage_in or casting_in or chars_in:
        lin_payload = dict(lineage_in or {})
        if casting_in:
            lin_payload.setdefault("casting_decisions", [])
            lin_payload["casting_decisions"] = [*lin_payload["casting_decisions"], *casting_in]
        if chars_in:
            lin_payload.setdefault("characters", [])
            lin_payload["characters"] = [*lin_payload["characters"], *chars_in]
        merged_lineage = import_lineage(s, lin_payload)
    extra = (
        {"upstream_lineage_sha256": merged_lineage["upstream_sha256"]}
        if merged_lineage is not None
        else {}
    )
    item = record(**{**payload, "references": refs, **extra})
    s["looks"].append(item)
    if "lineage" in s:
        record_edit_delta(
            s,
            "look",
            params={
                "look_id": item["id"],
                "look_sha": item["sha"],
                "reference_shas": [r["sha"] for r in refs],
            },
        )
    for sh in s["shots"]:
        if (
            not sh["locked"]
            and sh["note"]
            and s["notes"][sh["note"]]["primitive"] == "global_restyle"
        ):
            invalidate(sh)
    return item["id"]


def annotate(s, key, x):
    from .pixels import polygon

    sh = shot(s, key)
    require(
        0 <= x["start"] <= x["anchor"] < x["end"] <= extent(sh),
        "Anchor must be inside the shot-local note range",
    )
    require(
        len({a["frame"] for a in x["anchors"]}) == len(x["anchors"]),
        "Only one correction per frame",
    )
    parent = x["parent"]
    if parent:
        v = get(s["versions"], parent)
        require(
            v["revision"] == sh["revision"] and not v["canceled"],
            "Parent pixels belong to a different shot",
            "approval_stale",
            409,
        )
    src = s["sources"][sh["source"]]
    asset = s["versions"][parent] if parent else src
    left, top, width, height = asset.get("rect", src["rect"])
    w, h = s["size"]
    for a in x["anchors"]:
        require(x["start"] <= a["frame"] < x["end"], "Correction outside note")
        require(
            all(
                left <= p["x"] * w <= left + width and top <= p["y"] * h <= top + height
                for p in a["points"]
            ),
            "Draw inside the picture, not the bars",
        )
        polygon(a["points"], s["size"])
    if x["reference"]:
        require(get(s["assets"], x["reference"])["kind"] == "reference", "Choose a reference still")
    lut = x["grade"]["lut"]
    if lut:
        require(get(s["assets"], lut)["kind"] == "lut", "Choose a .cube table")
    assets = {i: s["assets"][i]["sha"] for i in (lut, x["reference"]) if i}
    item = record(
        **x,
        shot=key,
        revision=sh["revision"],
        assets=assets,
        parent_sha=asset["canonical"],
    )
    s["notes"][item["id"]] = item
    sh["note"] = item["id"]
    sh.pop("mask", None)
    invalidate(sh)
    if "lineage" in s:
        record_edit_delta(
            s,
            "grade",
            shot_id=key,
            revision=sh["revision"],
            params={
                "primitive": x["primitive"],
                "range": [x["start"], x["end"]],
                "grade": x["grade"],
                "note_sha": item["sha"],
            },
        )
    return item["id"]


def current_mask(s, sh):
    if "mask" in sh:
        return get(s["masks"], sh["mask"])
    # Before tracking, an annotation had at most one authored matte.
    return next((m for m in s["masks"].values() if m["note"] == sh["note"]), None)


def mask_review(s, m):
    if m:
        return next((r for r in reversed(s["reviews"]) if r.get("mask") == m["id"]), None)


def review_mask(s, mask_id, x):
    """Validate and record a mask review, enforcing reviewed temporal boundary seams."""
    m = get(s["masks"], mask_id)
    sh = shot(s, m["shot"])
    require(
        m["support_sha"] == x["support_sha"] and current_mask(s, sh) == m,
        "Support changed",
        "approval_stale",
        409,
    )
    boundaries = m.get("boundaries") or []
    unreviewed = list(m.get("unreviewed_boundaries") or [])
    reviewed_in = set(x.get("reviewed_boundaries") or [])
    accept_boundaries = bool(x.get("accept_boundaries", False))

    if x["accept"]:
        if unreviewed:
            drifted = {int(b["seam_index"]) for b in boundaries if b.get("drift_detected")}
            require(
                drifted.issubset(reviewed_in),
                "Review or anchor drifted chunk boundary seams before approval",
                "mask_unreviewed",
                409,
            )
            remaining = [
                idx
                for idx in unreviewed
                if idx not in reviewed_in and not (accept_boundaries and idx not in drifted)
            ]
            require(
                not remaining,
                "Review all temporal chunk boundaries before approving matte",
                "mask_unreviewed",
                409,
            )
            for b in boundaries:
                b["status"] = "reviewed"
            m["unreviewed_boundaries"] = []
            # Clear blocked flags that came solely from now-reviewed seam drift frames if explicitly reviewed.
            drift_frames = {int(b["handoff_frame"]) for b in boundaries if int(b["seam_index"]) in reviewed_in}
            non_boundary_blocked = [f for f in m.get("blocked", []) if f not in drift_frames]
            require(
                not (m["missing"] or non_boundary_blocked),
                "Correct missing or uncertain frames before approval",
                "mask_unreviewed",
                409,
            )
        else:
            require(
                not (m["missing"] or m.get("blocked")),
                "Correct missing or uncertain frames before approval",
                "mask_unreviewed",
                409,
            )

    s["reviews"].append(record(mask=mask_id, reviewer="owner", **x))
    if sh["selection"] != "original":
        invalidate(sh)


def binding(s, sh):
    note = s["notes"].get(sh["note"])
    look_sha = (
        s["looks"][-1]["sha"]
        if note and note["primitive"] == "global_restyle" and s["looks"]
        else None
    )
    inputs = [
        sh["revision"],
        note["sha"] if note else None,
        look_sha,
        s["size"],
        s["rate"],
        PROFILE,
    ]
    if note and note["primitive"] == "localized_edit":
        mask = current_mask(s, sh)
        if mask:
            inputs.extend([mask["sha"], mask_review(s, mask)])
    return digest(inputs)


def candidate(s, x, stage):
    v = get(s["versions"], x["version"])
    sh = shot(s, v["shot"])
    require(
        v["stage"] == stage
        and not v["canceled"]
        and v["artifact"] == x["artifact"]
        and v["plan_sha"] == x["plan_sha"]
        and binding(s, sh) == v["binding"],
        "This version changed since review",
        "approval_stale",
        409,
    )
    if stage == "final":
        require(
            sh["preview"] == v["preview"] and accepted(s, v["preview"]) == v["acceptance"],
            "Preview approval changed",
            "approval_stale",
            409,
        )
    return v, sh


def accepted(s, key):
    last = next((r for r in reversed(s["reviews"]) if r.get("version") == key), None)
    version = get(s["versions"], key)
    require(
        last
        and last["accept"]
        and last["stage"] == version["stage"]
        and last["artifact"] == version["artifact"]
        and last["plan_sha"] == version["plan_sha"],
        "Accept the exact candidate first",
        "approval_stale",
        409,
    )
    return last["sha"]


def review(s, items):
    conflicts = {}
    for x in items:
        try:
            v, sh = candidate(s, x, x["stage"])
        except Problem as e:
            conflicts[x["version"]] = e.message
            continue
        s["reviews"].append(
            record(
                **x,
                shot=sh["id"],
                binding=v["binding"],
                policy=v["policy"],
                parent=v["parent"],
                reviewer="owner",
            )
        )
        if x["stage"] == "preview":
            if x["accept"] or sh["preview"] == v["id"]:
                sh.update(preview=v["id"] if x["accept"] else None, selection=None)
        elif x["accept"] or sh["selection"] == v["id"]:
            sh["selection"] = v["id"] if x["accept"] else None
    return conflicts


def blockers(s, n):
    primitive = n["primitive"]
    if re.search(
        r"\b(dialogue|soundtrack|audio|voiceover|captions?|every scene|all shots|everywhere|throughout|every matching|say|speech|and then|and|or)\b|[;\n]",
        n["text"],
        re.IGNORECASE,
    ):
        yield "Split compound notes into one supported picture change per plan."
    if primitive == "deterministic":
        if (
            n["anchors"]
            or n["reference"]
            or re.search(
                r"\b(remove|replace|restyle|erase|object|generate|track|inpaint)\b",
                n["text"],
                re.IGNORECASE,
            )
        ):
            yield "A manual grade cannot edit objects, regions or references."
    elif primitive == "localized_edit":
        if not n["anchors"]:
            yield "Draw a region on an exact frame."
        review_rec = mask_review(s, current_mask(s, shot(s, n["shot"], False)))
        if not review_rec or not review_rec["accept"]:
            yield "No reviewed temporal support for this parent."
    elif primitive == "global_restyle":
        if n["anchors"]:
            yield "A region cannot be widened to a whole-frame restyle."
        if not s["looks"]:
            yield "Pin a Look Bible first."
    if primitive in BLOCKED:
        yield BLOCKED[primitive]


def tracking_plan(s, annotation, mask_id, support_sha):
    n = get(s["notes"], annotation)
    sh = shot(s, n["shot"])
    mask = current_mask(s, sh)
    require(
        n["primitive"] == "localized_edit" and n["anchors"],
        "Draw a local region first",
        "mask_unreviewed",
    )
    require(
        sh["note"] == annotation
        and mask
        and mask["id"] == mask_id
        and mask["support_sha"] == support_sha,
        "Matte or annotation changed",
        "approval_stale",
        409,
    )
    profile = tracker_profile()
    w, h = s["size"]
    max_total = int(profile.get("max_total_frames", profile["max_frames"]))
    require(
        n["end"] - n["start"] <= max_total and w * h <= profile["max_pixels"],
        f"Track at most {max_total} frames on a canvas up to 2,073,600 pixels",
        "unsupported_controls",
    )
    chunk_plan = plan_tracking_chunks(
        n["start"],
        n["end"],
        n["anchors"],
        chunk_frames=int(profile.get("chunk_frames", profile["max_frames"])),
        overlap_frames=int(profile.get("overlap_frames", 8)),
    )
    src = s["sources"][sh["source"]]
    parent = s["versions"][n["parent"]] if n["parent"] else src
    op = {
        "id": uid(),
        "helper_kind": "tracking",
        "primitive": n["primitive"],
        "shot": sh["id"],
        "revision": sh["revision"],
        "binding": binding(s, sh),
        "note": n,
        "parent": n["parent"],
        "source": sh["source"],
        "range": [sh["start"], sh["end"]],
        "rect": parent.get("rect", src["rect"]),
        "previous": mask_id,
        "chunks": chunk_plan["chunks"],
        "seams": chunk_plan["seams"],
        "blockers": [],
    }
    return _quote(s, "tracking", [op], [], profile)


def plan(s, stage, targets):
    operations = []
    excluded = []
    for target in targets:
        extra = {}
        if stage == "final":
            v, sh = candidate(s, target, "preview")
            require(sh["preview"] == v["id"], "Preview not selected", "approval_stale", 409)
            extra = {
                "preview": v["id"],
                "acceptance": accepted(s, v["id"]),
                "preview_artifact": v["artifact"],
                "canonical": v["canonical"],
            }
        else:
            sh = shot(s, target, False)
            if sh["locked"]:
                excluded.append(target)
                continue
        n = get(s["notes"], sh["note"])
        require(not any(op["shot"] == sh["id"] for op in operations), "Choose each shot once")
        primitive = n["primitive"]
        reasons = list(blockers(s, n))
        if primitive in BLOCKED:
            extra.update(windows=windows(n["start"], n["end"], extent(sh), s["rate"]), native=None)
        if primitive == "localized_edit":
            mask = current_mask(s, sh)
            extra.update(mask=mask, review=mask_review(s, mask))
        if primitive == "global_restyle":
            extra.update(controls=["depth", "edge"], look=s["looks"][-1] if s["looks"] else None)
        operations.append(
            {
                "id": uid(),
                "shot": sh["id"],
                "revision": sh["revision"],
                "binding": binding(s, sh),
                "note": n,
                "primitive": primitive,
                "parent": n["parent"],
                "source": sh["source"],
                "range": [sh["start"], sh["end"]],
                "blockers": reasons,
                "dependencies": [],
                **extra,
            }
        )
    require(operations, "No unlocked shots", "locked_shot", 409)
    return _quote(s, stage, operations, excluded, PROFILE)


def _quote(s, stage, operations, excluded, profile):
    blocked = any(op["blockers"] for op in operations)
    quote_id = uid()
    plan_rec = record(
        stage=stage,
        operations=operations,
        excluded=excluded,
        timeline=snapshot(s),
        profile=profile,
        view=preview_size(s["size"]) if stage == "preview" else s["size"],
        quote_id=quote_id,
        blocked=blocked,
        project=s["id"],
    )
    cost = None if blocked else 0
    quote = record(
        id=quote_id,
        plan_sha=plan_rec["sha"],
        tariff=TARIFF,
        expires=int(time()) + 900,
        currency="USD",
        low=cost,
        high=cost,
        upper=cost,
        eta=None,
        lines=[
            {"helper_id": op["id"], "upper": cost, "attempts": 1}
            if stage == "tracking"
            else {"operation": op["id"], "upper": cost, "attempts": 1}
            for op in operations
        ],
    )
    s["plans"][plan_rec["id"]] = {"plan": plan_rec, "quote": quote}
    return plan_rec["id"]


def authorize(c, s, key, x):
    bundle_rec = get(s["plans"], key)
    p, q = bundle_rec["plan"], bundle_rec["quote"]
    tracking = p["stage"] == "tracking"
    require(
        not p["blocked"] and p["profile"] == (tracker_profile() if tracking else PROFILE),
        "This recipe is not qualified",
        "adapter_unqualified",
        409,
    )
    require(
        p["sha"] == x["plan_sha"]
        and q["sha"] == x["quote_sha"]
        and q["plan_sha"] == p["sha"]
        and q["tariff"] == TARIFF
        and key not in s["authorizations"]
        and p["timeline"]["timeline"] == s["timeline"],
        "Plan or quote changed",
        "approval_stale",
        409,
    )
    require(q["expires"] > time(), "Review a fresh quote", "quote_expired", 409)
    require(q["upper"] == x["spend_limit"] == 0, "External spend disabled", "budget_exceeded", 403)
    jobs = []
    for op in p["operations"]:
        sh = shot(s, op["shot"])
        require(
            op["primitive"] == ("localized_edit" if tracking else "deterministic")
            and binding(s, sh) == op["binding"],
            "Inputs changed",
            "approval_stale",
            409,
        )
        if tracking:
            running = db.sql(
                c,
                """SELECT 1 FROM jobs WHERE project=:p AND kind='tracking'
                   AND request->>'shot'=:shot AND bucket!='closed' LIMIT 1""",
                p=s["id"],
                shot=sh["id"],
            ).first()
            require(not running, "Tracking already in progress", "revision_conflict", 409)
        if p["stage"] == "final":
            require(
                sh["preview"] == op["preview"] and accepted(s, op["preview"]) == op["acceptance"],
                "Preview changed",
                "approval_stale",
                409,
            )
        jobs.append(
            db.enqueue(
                c,
                s["id"],
                p["stage"],
                {
                    "plan": key,
                    "shot": sh["id"],
                    "sha": p["sha"],
                    **(
                        {"helper_id": op["id"], "helper_kind": "tracking"}
                        if tracking
                        else {"operation": op["id"]}
                    ),
                },
            )
        )
    scope = (
        {"scope": "tracking", "helper_ids": [op["id"] for op in p["operations"]]} if tracking else {}
    )
    s["authorizations"][key] = record(**x, jobs=jobs, owner="owner", **scope)
    return jobs


def _check_lineage(s):
    # The escape hatch includes rejected and superseded takes as well as current selections.
    for v in s["versions"].values():
        bundle_rec = get(s["plans"], v["plan"])
        authorization = get(s["authorizations"], v["plan"])
        plan_rec, quote = bundle_rec["plan"], bundle_rec["quote"]
        op = next((o for o in plan_rec["operations"] if o["id"] == v["operation"]), None)
        src = get(s["sources"], v["source"])
        parent = get(s["versions"], v["parent"]) if v["parent"] else src
        require(
            op
            and op["shot"] == v["shot"]
            and op["revision"] == v["revision"]
            and op["source"] == v["source"]
            and op["parent"] == v["parent"]
            and op["note"]["parent_sha"] == parent["canonical"]
            and op["note"] == get(s["notes"], op["note"]["id"])
            and plan_rec["stage"] == v["stage"]
            and plan_rec["sha"] == v["plan_sha"]
            and authorization["plan_sha"] == quote["plan_sha"] == plan_rec["sha"]
            and authorization["quote_sha"] == quote["sha"]
            and all(get(s["assets"], k)["sha"] == h for k, h in op["note"]["assets"].items()),
            "Incomplete take provenance",
            "export_incompatible",
            409,
        )
        if v["stage"] == "final":
            preview_rec = get(s["versions"], v["preview"])
            require(
                preview_rec["id"] == op["preview"]
                and preview_rec["artifact"] == op["preview_artifact"]
                and preview_rec["canonical"] == op["canonical"] == v["canonical"],
                "Missing approved preview lineage",
                "export_incompatible",
                409,
            )


def selections(s):
    require(s["shots"], "Add shots before exporting")
    _check_lineage(s)
    selected = []
    for sh in s["shots"]:
        key = sh["selection"]
        require(
            key, "Accept each final or choose its unchanged original", "final_not_approved", 409
        )
        if key == "original":
            src = get(s["sources"], sh["source"])
            approval = next(
                (
                    r["sha"]
                    for r in reversed(s["reviews"])
                    if r.get("stage") == "original"
                    and r["shot"] == sh["id"]
                    and r["revision"] == sh["revision"]
                    and r["artifact"] == src["canonical"]
                ),
                None,
            )
            require(approval, "Missing original selection record", "final_not_approved", 409)
        else:
            v = get(s["versions"], key)
            require(
                v["stage"] == "final"
                and v["validated"]
                and v["binding"] == binding(s, sh)
                and v["revision"] == sh["revision"]
                and v["preview"] == sh["preview"]
                and v["acceptance"] == accepted(s, sh["preview"])
                and not v["canceled"],
                "Selection changed",
                "final_not_approved",
                409,
            )
            approval = accepted(s, key)
        selected.append({"shot": sh["id"], "version": key, "approval": approval})
    return selected
