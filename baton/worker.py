import json
import logging

logger = logging.getLogger(__name__)
import tempfile
import threading
import time
from pathlib import Path

from PIL import UnidentifiedImageError

from . import db, domain
from .clock import duration
from .codec import install
from .export import bundle
from .masks import inspect
from .media import detect, frame_keys, frames, ingest, render, space
from .sam import propagate_chunked, tracker_profile
from .store import SCRATCH, Problem, digest, require, sha, uid, verified


def heartbeat(attempt, stop):
    while not stop.wait(7):
        with db.engine.begin() as c:
            updated = db.sql(
                c,
                """UPDATE jobs SET expires=now()+interval '30 seconds'
                WHERE id=:j AND fence=:f AND worker=:w AND expires>clock_timestamp()
                AND state IN ('running_local','cancel_requested')""",
                j=attempt["id"],
                f=attempt["fence"],
                w=attempt["worker"],
            )
            if not updated.rowcount:
                return
            db.sql(c, "UPDATE workers SET heartbeat=now() WHERE id=:w", w=attempt["worker"])


def progress(attempt, stage):
    with db.engine.begin() as c:
        j = db.locked(c, attempt["id"], attempt["project"])
        require(db.owns(j, attempt) and not j["canceled"], "Stopped", "revision_conflict", 409)
        db.transition(c, j, "running_local", stage=stage)


def _tracking_inputs(s, j):
    x = j["request"]
    plan = s["plans"][x["plan"]]["plan"]
    (op,) = plan["operations"]
    sh = domain.shot(s, x["shot"])
    require(
        plan["stage"] == "tracking"
        and plan["sha"] == x["sha"]
        and op["id"] == x["helper_id"]
        and j["id"] in s["authorizations"][plan["id"]]["jobs"]
        and domain.binding(s, sh) == op["binding"]
        and tracker_profile() == plan["profile"],
        "Tracking inputs changed",
        "approval_stale",
        409,
    )
    return plan, op, sh


def _track(s, j, tmp, stage):
    plan, op, sh = _tracking_inputs(s, j)
    if j["result"]:
        stage("recover tracked matte")
        result = j["result"]
        manifest = json.loads(verified(result["support_sha"]).read_bytes())
        require(
            result["tracking"] == plan["id"] and manifest["tracking"]["job"] == j["id"],
            "Tracking receipt mismatch",
            "output_invalid",
        )
        for key in (
            set(manifest["frames"])
            | set(manifest["candidates"].values())
            | set(result["overlays"].values())
        ):
            verified(key)
        return result
    note = op["note"]
    parent = s["versions"][op["parent"]] if op["parent"] else s["sources"][op["source"]]
    require(parent["canonical"] == note["parent_sha"], "Parent changed", "approval_stale")
    offset = 0 if op["parent"] else sh["start"]
    first, end = offset + note["start"], offset + note["end"]
    keys = frame_keys(parent)[first:end]
    require(len(keys) == end - first, "Incomplete parent", "output_invalid")
    space(s["size"], len(keys))

    def check():
        with db.engine.begin() as c:
            row = db.locked(c, j["id"], j["project"])
            require(db.owns(row, j) and not row["canceled"], "Stopped", "revision_conflict", 409)

    def frame_loader(c_start, c_end):
        rel_a = c_start - note["start"]
        rel_b = c_end - note["start"]
        return frames(keys[rel_a:rel_b])

    ckpt_dir = SCRATCH / f"track-ckpt-{j['id']}"
    planes, receipt = propagate_chunked(
        tmp,
        plan["profile"],
        note,
        s["size"],
        frame_loader,
        stage,
        check,
        checkpoint_dir=ckpt_dir,
    )
    result = inspect(
        note,
        s["size"],
        domain.extent(sh),
        op["rect"],
        tracked=planes,
        tracking={
            "plan": plan["id"],
            "job": j["id"],
            "fence": j["fence"],
            "profile": plan["profile"],
            "rate": s["rate"],
            "parent_frames": [first, end],
            "canonical_sha256": keys,
            "receipt": receipt,
        },
    )
    # Persist the completed output under the live fence before advancing the project pointer.
    with db.engine.begin() as c:
        row = db.locked(c, j["id"], j["project"])
        require(db.owns(row, j) and not row["canceled"], "Stopped", "revision_conflict", 409)
        db.transition(c, row, "running_local", stage="tracked matte ready", result=result)
    return result


def execute(j, tmp):
    x = j["request"]
    require(digest(x) == j["fingerprint"], "Job checksum mismatch", "output_invalid")
    with db.engine.connect() as c:
        if j["kind"] == "export":
            row = db.sql(
                c,
                "SELECT payload,sha FROM revisions WHERE project=:p AND rev=:r",
                p=j["project"],
                r=x["revision"],
            ).one()
            require(sha(row.payload) == row.sha, "Invalid export snapshot", "output_invalid")
            s = json.loads(row.payload)
        else:
            s = db.head(c, j["project"])

    def stage(name):
        progress(j, name)

    if j["kind"] == "ingest":
        return ingest(x, s, tmp, stage)
    if j["kind"] == "inspect_mask":
        stage("inspect authored anchors")
        note = s["notes"][x["note"]]
        sh = domain.shot(s, x["shot"])
        require(sh["note"] == note["id"], "Annotation changed", "approval_stale", 409)
        src = s["sources"][sh["source"]]
        parent = s["versions"][note["parent"]] if note["parent"] else src
        return inspect(note, s["size"], x["count"], parent.get("rect", src["rect"]))
    if j["kind"] == "tracking":
        return _track(s, j, tmp, stage)
    if j["kind"] == "detect":
        stage("detect cuts")
        return {key: detect(frame_keys(s["sources"][key])) for key in x["sources"]}
    if j["kind"] == "export":
        mode = x.get("mode", "review_archive")
        export_opts = {
            k: x[k]
            for k in ("formats", "hevc_bit_depth", "frame_origin", "color_space")
            if k in x and x[k] is not None
        }
        return bundle(s, tmp, stage, mode=mode, **export_opts)
    require(j["kind"] in ("preview", "final"), "Worker profile unavailable", "adapter_unqualified")
    return render(s, j["kind"], x, tmp, stage)


def promote(attempt, result=None, error=None):
    p = attempt["project"]
    with db.engine.begin() as c:
        s = db.head(c, p, True)
        j = db.locked(c, attempt["id"], p)
        if not db.owns(j, attempt):
            return False
        kind = j["kind"]
        canceled = j["canceled"]
        if result is not None and (not canceled or kind in ("preview", "final")):
            if kind == "ingest":
                key = result["id"]
                if result["kind"] in ("reference", "lut"):
                    s["assets"][key] = result
                    if "image" in result:
                        s["artifacts"][result["image"]] = "image/png"
                else:
                    count = result["count"]
                    duration(sum(map(domain.extent, s["shots"])) + count, s["rate"])
                    s["sources"][key] = result
                    s["shots"].append(domain.new_shot(key, 0, count))
                    s["timeline"] = uid()
            elif kind == "detect":
                for key, marks in result.items():
                    s["sources"][key]["cuts"] = marks
            elif kind in ("inspect_mask", "tracking"):
                sh = domain.shot(s, result["shot"])
                require(sh["note"] == result["note"], "Annotation changed", "approval_stale", 409)
                if kind == "tracking":
                    _tracking_inputs(s, j)
                sh["mask"] = result["id"]
                if sh["selection"] != "original":
                    domain.invalidate(sh)
                s["masks"][result["id"]] = result
                for key in result["overlays"].values():
                    s["artifacts"][key] = "image/png"
            elif kind == "export":
                manifest = result["manifest"]
                s["exports"].append(
                    {
                        "id": j["id"],
                        "mode": result.get("mode", manifest.get("mode", "review_archive")),
                        "artifact": result["artifact"],
                        "sha": result["sha"],
                        "revision": manifest.get("revision", manifest.get("revision_id")),
                    }
                )
            else:
                s["versions"][result["id"]] = {**result, "canceled": canceled}
            if "artifact" in result:
                s["artifacts"][result["artifact"]] = (
                    "application/zip" if kind == "export" else "video/webm"
                )
            db.save(c, s, kind)
        state = "canceled" if canceled else "failed" if error else "succeeded"
        db.settle(c, j, 0, "local execution")
        db.transition(c, j, state, result=result, error=error, stage=state, expires=None)
        return True


def run_one(worker):
    attempt = db.claim(worker)
    if not attempt:
        return False
    stop = threading.Event()
    beat = threading.Thread(target=heartbeat, args=(attempt, stop), daemon=True)
    beat.start()
    try:
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix=attempt["id"] + "-") as name:
            result = execute(attempt, Path(name))
            promote(attempt, result)
    except Problem as e:
        promote(attempt, error={"code": e.code, "message": e.message})
    except (ValueError, UnidentifiedImageError, KeyError, ZeroDivisionError) as e:
        logger.warning("job=%s invalid media %s", attempt["id"], type(e).__name__)
        promote(
            attempt,
            error={
                "code": "unsupported_media",
                "message": "Invalid media, timing or color metadata.",
            },
        )
    except Exception as e:  # noqa: BLE001
        # A failed job must not terminate the worker or disclose arguments, paths or media.
        logger.error("job=%s failed %s", attempt["id"], type(e).__name__)
        promote(
            attempt,
            error={
                "code": "output_invalid",
                "message": "Worker failed. Check resources and media.",
            },
        )
    finally:
        stop.set()
        beat.join()
    return True


if __name__ == "__main__":
    install()
    worker = uid()
    while True:
        if not run_one(worker):
            time.sleep(0.75)
