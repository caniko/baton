import json
import logging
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
from .media import detect, frame_keys, ingest, render
from .store import SCRATCH, Problem, digest, require, sha, uid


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
        return inspect(s["notes"][x["note"]], s["size"], x["count"])
    if j["kind"] == "detect":
        stage("detect cuts")
        return {key: detect(frame_keys(s["sources"][key])) for key in x["sources"]}
    if j["kind"] == "export":
        return bundle(s, tmp, stage)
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
            elif kind == "inspect_mask":
                s["masks"][result["id"]] = result
                for a in result["anchors"].values():
                    s["artifacts"][a["overlay"]] = "image/png"
            elif kind == "export":
                s["exports"].append(
                    dict(
                        id=j["id"],
                        artifact=result["artifact"],
                        sha=result["sha"],
                        revision=result["manifest"]["revision"],
                    )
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
        promote(attempt, error=dict(code=e.code, message=e.message))
    except (ValueError, UnidentifiedImageError, KeyError, ZeroDivisionError) as e:
        logging.warning("job=%s invalid media %s", attempt["id"], type(e).__name__)
        promote(
            attempt,
            error=dict(
                code="unsupported_media", message="Invalid media, timing or color metadata."
            ),
        )
    except Exception as e:
        # A failed job must not terminate the worker or disclose arguments, paths or media.
        logging.error("job=%s failed %s", attempt["id"], type(e).__name__)
        promote(
            attempt,
            error=dict(code="output_invalid", message="Worker failed. Check resources and media."),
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
