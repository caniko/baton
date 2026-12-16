import hmac
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Body, Depends, FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import contracts as dto
from . import db
from . import domain as d
from .clock import RATES
from .color import COLOR_SPACES, to_display_srgb8
from .generative import profile_summary
from .media import waveform_peaks
from .pixels import png, read_png
from .sam import configured
from .store import HOME, LIMIT, SCRATCH, Problem, digest, publish, require, sha, uid, verified
from .studio import ensure_lineage, export_studio_brief, import_lineage, import_studio_brief

PORT = int(os.getenv("BATON_PORT", "8765"))
ORIGIN = f"http://127.0.0.1:{PORT}"
app = FastAPI(title="Baton", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])


def owner(request: Request):
    token = (HOME / "owner").read_text().strip()
    supplied = request.headers.get("authorization", "").removeprefix(
        "Bearer "
    ) or request.cookies.get("baton", "")
    require(
        token and hmac.compare_digest(token.encode(), supplied.encode()),
        "Enter the local owner key",
        "forbidden",
        403,
    )
    require(
        request.headers.get("origin", ORIGIN) == ORIGIN
        and request.headers.get("sec-fetch-site", "none") in ("same-origin", "none"),
        "Open workspace on loopback",
        "forbidden",
        403,
    )
    if request.method != "GET":
        require(
            request.headers.get("X-Baton") == "1", "Missing owner request header", "forbidden", 403
        )


api = APIRouter(prefix="/api/v1", dependencies=[Depends(owner)])
Key = Annotated[str, Header(alias="Idempotency-Key", min_length=8, max_length=128)]
Rev = Annotated[int, Header(alias="If-Match", ge=1)]


@app.exception_handler(Problem)
async def problem(request: Request, e: Problem):
    return JSONResponse(
        {
            "code": e.code,
            "message": e.message,
            "details": [],
            "retryable": False,
            "correlation_id": uid(),
        },
        status_code=e.status,
    )


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, e: RequestValidationError):
    fields = ", ".join(".".join(map(str, error["loc"])) for error in e.errors()[:4])
    return await problem(request, Problem("Check " + fields))


@api.get("/session")
def session(request: Request, response: Response):
    require("authorization" in request.headers, "Enter the local owner key", "forbidden", 403)
    response.set_cookie(
        "baton",
        (HOME / "owner").read_text().strip(),
        httponly=True,
        samesite="strict",
        path="/api/v1",
    )
    response.headers["Cache-Control"] = "no-store"
    return {"connected": True}


@api.get("/capabilities")
def capabilities():
    with db.engine.connect() as c:
        live = db.sql(
            c, "SELECT EXISTS (SELECT 1 FROM workers WHERE heartbeat>now()-interval '30 seconds')"
        ).scalar()
    return {
        "rates": RATES,
        "color_spaces": sorted(COLOR_SPACES),
        "export_modes": ["review_archive", "selected_only"],
        "worker": live,
        "tracking": configured(),
        "profile": d.PROFILE,
        "unavailable": d.BLOCKED,
        "generative_profiles": profile_summary(),
        "external": False,
        "limit": LIMIT,
        "free": shutil.disk_usage(HOME).free,
        "release": "pilot_incomplete",
    }


def state(p):
    with db.engine.connect() as c:
        return db.head(c, p)


@api.get("/projects")
def projects():
    with db.engine.connect() as c:
        return [
            {"id": r.id, "name": r.name}
            for r in db.sql(
                c,
                """SELECT id,convert_from(payload,'UTF8')::jsonb->>'name' AS name
            FROM projects p JOIN revisions r ON r.project=p.id AND p.rev=r.rev WHERE NOT deleted ORDER BY created DESC""",
            )
        ]


@api.post("/projects", response_model=dto.Receipt)
def create(x: dto.Project, key: Key):
    data = x.model_dump()
    with db.mutation(key, "create", data, None, None) as (_, s, r):
        if s is not None:
            d.project(s, data)
    return r


@api.get("/projects/{project_id}")
def read_project(project_id: str):
    with db.engine.begin() as c:
        s = db.head(c, project_id)
        jobs = db.sql(
            c,
            "SELECT id,kind,state,stage,error,created,updated,canceled FROM jobs WHERE project=:p ORDER BY created DESC",
            p=project_id,
        ).mappings()
        return {**s, "jobs": [dict(j) for j in jobs], "budget": db.budget(c, project_id)}


@api.patch("/projects/{project_id}", response_model=dto.Receipt)
def settings(project_id: str, x: dto.Settings, key: Key, rev: Rev):
    with db.mutation(key, "settings", x.model_dump(), rev, project_id) as (c, s, r):
        if s:
            require(
                not x.external_processing_enabled,
                "External processing is disabled",
                "external_processing_disabled",
                403,
            )
            if x.name:
                s["name"] = x.name
            if x.cap is not None:
                funds = db.budget(c, project_id)
                require(
                    x.cap >= funds["cap"] - funds["available"],
                    "Cap below outstanding costs",
                    "budget_exceeded",
                    409,
                )
                db.sql(c, "UPDATE projects SET cap=:cap WHERE id=:p", p=project_id, cap=x.cap)
    return r


@api.delete("/projects/{project_id}", response_model=dto.Receipt)
def delete(project_id: str, x: dto.Delete, key: Key, rev: Rev):
    with db.mutation(key, "delete", x.model_dump(), rev, project_id) as (c, s, r):
        if s:
            require(s["name"] == x.confirm_name, "Type the project name")
            active = db.sql(
                c, "SELECT 1 FROM jobs WHERE project=:p AND bucket!='closed' LIMIT 1", p=project_id
            ).first()
            require(not active, "Resolve active work first", "submission_unknown", 409)
            db.sql(c, "UPDATE projects SET deleted=true WHERE id=:p", p=project_id)
    return r


@api.post("/projects/{project_id}/lineage", response_model=dto.Receipt)
def post_lineage(project_id: str, x: dto.LineageImport, key: Key, rev: Rev):
    data = x.model_dump(exclude_none=True)
    with db.mutation(key, "lineage", data, rev, project_id) as (_, s, r):
        if s:
            lin = import_lineage(s, data)
            r["resource_id"] = lin["upstream_sha256"]
    return r


@api.get("/projects/{project_id}/lineage")
def get_lineage(project_id: str):
    return ensure_lineage(state(project_id))


@api.post("/projects/{project_id}/studio-brief", response_model=dto.Receipt)
def post_studio_brief(project_id: str, x: dto.StudioBriefImport, key: Key, rev: Rev):
    data = x.model_dump()
    with db.mutation(key, "studio-brief", data, rev, project_id) as (_, s, r):
        if s:
            brief = import_studio_brief(s, data)
            r["resource_id"] = brief["brief_sha256"]
    return r


@api.get("/projects/{project_id}/studio-brief")
def get_studio_brief(project_id: str, start_tc_frames: int = 0, drop_frame: bool | None = None):
    return export_studio_brief(
        state(project_id), start_tc_frames=start_tc_frames, drop_frame=drop_frame
    )


@api.post("/projects/{project_id}/uploads", response_model=dto.Receipt)
def allocate(project_id: str, x: dto.Upload, key: Key):
    with db.mutation(key, "upload", x.model_dump(), None, project_id) as (c, s, r):
        if s:
            require(
                shutil.disk_usage(SCRATCH).free > x.bytes + 256 * 1024**2,
                "Insufficient disk space",
                "unsupported_media",
                413,
            )
            r["resource_id"] = uid()
            db.sql(
                c,
                "INSERT INTO uploads(id,project,name,bytes) VALUES (:i,:p,:n,:b)",
                i=r["resource_id"],
                p=project_id,
                n=x.name,
                b=x.bytes,
            )
    return r


def upload(c, p, key):
    row = (
        db.sql(c, "SELECT * FROM uploads WHERE id=:i AND project=:p", i=key, p=p).mappings().first()
    )
    require(row, "Upload not found", "artifact_missing", 404)
    return row


@api.put("/uploads/{upload_id}/content", response_model=dto.Receipt)
async def content(upload_id: str, project: str, request: Request, key: Key):
    with db.engine.connect() as c:
        expected = upload(c, project, upload_id)["bytes"]
    with tempfile.NamedTemporaryFile(dir=SCRATCH) as f:
        async for part in request.stream():
            require(
                f.tell() + len(part) <= expected,
                "Upload exceeds declared length",
                "unsupported_media",
                413,
            )
            f.write(part)
        require(f.tell() == expected, "Incomplete upload", "unsupported_media")
        blob = publish(f)
    with db.mutation(key, "content/" + upload_id, blob, None, project) as (c, s, r):
        if s:
            row = upload(c, project, upload_id)
            require(
                not row["sha"] or row["sha"] == blob,
                "Upload already sealed",
                "revision_conflict",
                409,
            )
            db.sql(c, "UPDATE uploads SET sha=:b WHERE id=:i", b=blob, i=upload_id)
            r["resource_id"] = blob
    return r


@api.post("/uploads/{upload_id}/complete", status_code=202, response_model=dto.Receipt)
def complete(upload_id: str, project: str, x: dto.Complete, key: Key):
    with db.mutation(key, "complete/" + upload_id, x.model_dump(), None, project) as (c, s, r):
        if s:
            require(not x.others or x.kind == "sequence", "Only sequences take multiple files")
            files = []
            for i in [upload_id, *x.others]:
                row = upload(c, project, i)
                require(
                    row["sha"] and not row["complete"],
                    "Upload incomplete or already used",
                    "revision_conflict",
                    409,
                )
                files.append({"name": row["name"], "sha": row["sha"]})
                db.sql(c, "UPDATE uploads SET complete=true WHERE id=:i", i=i)
            require(x.sha == files[0]["sha"], "Checksum mismatch", "output_invalid")
            r["job_ids"] = [
                db.enqueue(
                    c,
                    project,
                    "ingest",
                    {
                        "files": files,
                        "kind": x.kind,
                        "options": x.model_dump(exclude={"others", "kind", "sha"}),
                    },
                )
            ]
    return r


@api.post("/projects/{project_id}/demo", status_code=202, response_model=dto.Receipt)
def demo(project_id: str, key: Key):
    with db.mutation(key, "demo", {}, None, project_id) as (c, s, r):
        if s:
            r["job_ids"] = [
                db.enqueue(
                    c,
                    project_id,
                    "ingest",
                    {"files": [], "kind": "demo", "options": dto.Interpretation().model_dump()},
                )
            ]
    return r


@api.get("/sources/{source_id}")
def source(source_id: str, project: str):
    src = d.get(state(project)["sources"], source_id)
    return {**src, "timestamp_map": json.loads(verified(src["timestamps"]).read_bytes())}


@api.get("/sources/{source_id}/waveform")
def source_waveform(source_id: str, project: str, buckets: int = 256):
    require(1 <= buckets <= 8192, "Waveform buckets must be between 1 and 8192")
    src = d.get(state(project)["sources"], source_id)
    return {
        "source_id": source_id,
        "sample_rate": 48000,
        "buckets": buckets,
        "peaks": waveform_peaks(verified(src["pcm"]), buckets=buckets),
    }


@api.post("/sources/{source_id}/conform", status_code=202, response_model=dto.Receipt)
def conform(source_id: str, project: str, x: dto.Interpretation, key: Key):
    with db.mutation(key, "conform/" + source_id, x.model_dump(), None, project) as (c, s, r):
        if s:
            src = d.get(s["sources"], source_id)
            r["job_ids"] = [
                db.enqueue(
                    c,
                    project,
                    "ingest",
                    {
                        "files": src["files"],
                        "kind": "sequence" if src["kind"] == "sequence" else "video",
                        "options": x.model_dump(),
                    },
                )
            ]
    return r


def frame(s, asset, index):
    require(0 <= index < asset["count"], "Frame outside media")
    keys = json.loads(verified(asset["canonical"]).read_bytes())["frames"]
    cs = asset.get("color_space", s.get("color_space", "rec709"))
    data = png(to_display_srgb8(read_png(verified(keys[index])), cs))
    h = sha(data)
    source = asset if "rect" in asset else s["sources"][asset["source"]]
    metadata = {
        "frame_index": index,
        "rate": s["rate"],
        "color_space": cs,
        "source_or_parent_sha256": asset["canonical"],
        "media_sha256": h,
        "display_transform_sha256": digest(f"{cs}-to-srgb8-v1"),
        "dimensions": s["size"],
        "content_rectangle": source["rect"],
    }
    return Response(
        data,
        media_type="image/png",
        headers={
            "ETag": f'"{h}"',
            "X-Frame": json.dumps(metadata),
            "Cache-Control": "private, no-store",
        },
    )


@api.get("/sources/{source_id}/frames/{frame_index}")
def original(source_id: str, frame_index: int, project: str):
    s = state(project)
    return frame(s, d.get(s["sources"], source_id), frame_index)


@api.get("/versions/{version_id}/frames/{frame_index}")
def version(version_id: str, frame_index: int, project: str):
    s = state(project)
    return frame(s, d.get(s["versions"], version_id), frame_index)


@api.post("/projects/{project_id}/detect-cuts", status_code=202, response_model=dto.Receipt)
def detect(project_id: str, key: Key):
    with db.mutation(key, "detect", {}, None, project_id) as (c, s, r):
        if s:
            r["job_ids"] = [db.enqueue(c, project_id, "detect", {"sources": list(s["sources"])})]
    return r


@api.post("/projects/{project_id}/timeline-revisions", response_model=dto.Receipt)
def edit(project_id: str, x: dto.Edit, key: Key, rev: Rev):
    with db.mutation(key, "strip", x.model_dump(), rev, project_id) as (_, s, r):
        if s:
            d.edit(s, x.model_dump())
    return r


@api.post("/shots/{shot_id}/lock", response_model=dto.Receipt)
def lock(shot_id: str, project: str, x: dto.Lock, key: Key, rev: Rev):
    with db.mutation(key, "lock/" + shot_id, x.model_dump(), rev, project) as (c, s, r):
        if s:
            sh = d.shot(s, shot_id, False)
            if x.locked:
                running = db.sql(
                    c,
                    "SELECT 1 FROM jobs WHERE project=:p AND request->>'shot'=:shot AND bucket!='closed' LIMIT 1",
                    p=project,
                    shot=shot_id,
                ).first()
                require(
                    not running, "Cancel or finish this render before locking", "locked_shot", 409
                )
            sh["locked"] = x.locked
            s["timeline"] = uid()
            if (
                not x.locked
                and sh["preview"]
                and s["versions"][sh["preview"]]["binding"] != d.binding(s, sh)
            ):
                d.invalidate(sh)
    return r


@api.post("/projects/{project_id}/look-bibles", response_model=dto.Receipt)
def look(project_id: str, x: dto.Look, key: Key, rev: Rev):
    with db.mutation(key, "look", x.model_dump(), rev, project_id) as (_, s, r):
        if s:
            r["resource_id"] = d.look(s, x.model_dump())
    return r


@api.post("/shots/{shot_id}/annotations", response_model=dto.Receipt)
def note(shot_id: str, project: str, x: dto.Note, key: Key, rev: Rev):
    with db.mutation(key, "note/" + shot_id, x.model_dump(), rev, project) as (c, s, r):
        if s:
            r["resource_id"] = d.annotate(s, shot_id, x.model_dump())
            if x.primitive == "localized_edit" and x.anchors:
                request = {
                    "shot": shot_id,
                    "note": r["resource_id"],
                    "count": d.extent(d.shot(s, shot_id)),
                }
                r["job_ids"] = [db.enqueue(c, project, "inspect_mask", request)]
    return r


@api.post("/projects/{project_id}/annotations", response_model=dto.Receipt)
def notes(project_id: str, x: dto.BatchNotes, key: Key, rev: Rev):
    require(
        not x.note.anchors and not x.note.parent,
        "Bind regions and parent versions separately for each shot",
    )
    require(len(set(x.shots)) == len(x.shots), "Choose each shot once")
    with db.mutation(key, "batch-note", x.model_dump(), rev, project_id) as (_, s, r):
        if s:
            for sid in x.shots:
                d.annotate(s, sid, x.note.model_dump())
    return r


@api.post("/annotations/{annotation_id}/tracking-plans", response_model=dto.TrackingPlanResponse)
def tracking(annotation_id: str, project: str, x: dto.TrackingPlanRequest, key: Key, rev: Rev):
    with db.mutation(key, "tracking/" + annotation_id, x.model_dump(), rev, project) as (_, s, r):
        if s:
            r["resource_id"] = d.tracking_plan(s, annotation_id, x.mask, x.support_sha)
            r["helper_id"] = s["plans"][r["resource_id"]]["plan"]["operations"][0]["id"]
    return r


@api.post("/masks/{mask_id}/reviews", response_model=dto.Receipt)
def mask(mask_id: str, project: str, x: dto.MaskReview, key: Key, rev: Rev):
    with db.mutation(key, "mask/" + mask_id, x.model_dump(), rev, project) as (_, s, r):
        if s:
            d.review_mask(s, mask_id, x.model_dump())
    return r


@api.post("/projects/{project_id}/plans", response_model=dto.Receipt)
def preview(project_id: str, x: dto.Plan, key: Key, rev: Rev):
    with db.mutation(key, "plan", x.model_dump(), rev, project_id) as (_, s, r):
        if s:
            r["resource_id"] = d.plan(s, "preview", x.shots)
    return r


@api.post("/projects/{project_id}/final-plans", response_model=dto.Receipt)
def final(project_id: str, x: dto.Finals, key: Key, rev: Rev):
    with db.mutation(key, "final", x.model_dump(), rev, project_id) as (_, s, r):
        if s:
            r["resource_id"] = d.plan(s, "final", x.model_dump()["previews"])
    return r


@api.get("/plans/{plan_id}")
def plan(plan_id: str, project: str):
    s = state(project)
    return {**d.get(s["plans"], plan_id), "authorization": s["authorizations"].get(plan_id)}


@api.post("/plans/{plan_id}/authorizations", status_code=202, response_model=dto.Receipt)
def authorize(plan_id: str, project: str, x: dto.Approval, key: Key, rev: Rev):
    with db.mutation(key, "authorize/" + plan_id, x.model_dump(), rev, project) as (c, s, r):
        if s:
            r["job_ids"] = d.authorize(c, s, plan_id, x.model_dump())
    return r


@api.post("/projects/{project_id}/reviews", response_model=dto.Receipt)
def reviews(project_id: str, x: dto.Reviews, key: Key, rev: Rev):
    with db.mutation(key, "review", x.model_dump(), rev, project_id) as (_, s, r):
        if s:
            r["conflicts"] = d.review(s, x.model_dump()["decisions"])
    return r


@api.post("/projects/{project_id}/exports", status_code=202, response_model=dto.Receipt)
def export(
    project_id: str,
    key: Key,
    rev: Rev,
    x: Annotated[dto.ExportRequest | None, Body()] = None,
):
    body = x.model_dump(exclude_none=True) if x is not None else {}
    with db.mutation(key, "export", body, rev, project_id) as (c, s, r):
        if s:
            req = {"revision": rev, "selections": d.selections(s), **body}
            r["resource_id"] = db.enqueue(c, project_id, "export", req)
            r["job_ids"] = [r["resource_id"]]
    return r


def job_info(project, jid):
    with db.engine.begin() as c:
        db.head(c, project)
        row = (
            db.sql(c, "SELECT * FROM jobs WHERE id=:i AND project=:p", i=jid, p=project)
            .mappings()
            .first()
        )
        require(row, "Unknown job", "artifact_missing", 404)
        return dict(row)


@api.get("/exports/{export_id}")
def package(export_id: str, project: str):
    j = job_info(project, export_id)
    require(j["kind"] == "export", "Not a package")
    return j


@api.get("/jobs/{job_id}")
def job(job_id: str, project: str):
    return job_info(project, job_id)


@api.post("/jobs/{job_id}/cancel", response_model=dto.Receipt)
def cancel(job_id: str, project: str, key: Key):
    with db.mutation(key, "cancel/" + job_id, {}, None, project) as (c, s, r):
        if s:
            db.cancel(c, db.locked(c, job_id, project))
    return r


@api.post("/jobs/{job_id}/reconcile", response_model=dto.Receipt)
def reconcile(job_id: str, project: str, x: dto.Evidence, key: Key):
    with db.mutation(key, "reconcile/" + job_id, x.model_dump(), None, project) as (c, s, r):
        if s:
            db.reconcile(c, db.locked(c, job_id, project), x.receipt_sha, x.settled_micros)
    return r


@api.get("/projects/{project_id}/events")
def events(project_id: str, cursor: int = 0, last_event_id: Annotated[int, Header()] = 0):
    with db.engine.connect() as c:
        db.head(c, project_id)
        rows = db.sql(
            c,
            "SELECT cursor,data FROM events WHERE project=:p AND cursor>:n ORDER BY cursor LIMIT 200",
            p=project_id,
            n=max(cursor, last_event_id),
        )
        payload = "".join(f"id: {row.cursor}\ndata: {json.dumps(row.data)}\n\n" for row in rows)
    return Response(
        "retry: 1500\n\n" + payload,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store"},
    )


@api.get("/artifacts/{artifact_id}")
def artifact(artifact_id: str, project: str):
    mime = d.get(state(project)["artifacts"], artifact_id)
    return FileResponse(
        verified(artifact_id),
        media_type=mime,
        filename="baton.zip" if mime == "application/zip" else None,
        headers={
            "ETag": f'"{artifact_id}"',
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


app.include_router(api)
if Path("ui/web").is_dir():
    app.mount("/", StaticFiles(directory="ui/web", html=True))

if __name__ == "__main__":
    print(json.dumps(app.openapi()))
