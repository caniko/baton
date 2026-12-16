"""Deterministic JSON-RPC 2.0 interface for headless Baton orchestration (Windmill/Infernix)."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from .headless import HeadlessWorkspace
from .store import Problem, uid


def dispatch(request: dict[str, Any], workspace: HeadlessWorkspace) -> dict[str, Any]:
    """Handle one JSON-RPC 2.0 request object and return a deterministic response dict."""
    req_id = request.get("id")
    if request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request"},
        }
    method = request["method"]
    params = request.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: object expected"},
        }

    try:
        if method == "baton.capabilities":
            result: Any = workspace.capabilities()
        elif method == "project.create":
            result = workspace.create_project(
                name=params["name"],
                rate=params["rate"],
                size=params.get("size", [1920, 1080]),
                color_space=params.get("color_space", "rec709"),
                idempotency_key=params.get("idempotency_key"),
            )
        elif method == "project.get":
            result = workspace.get_project(params["project_id"])
        elif method == "project.list":
            result = workspace.list_projects()
        elif method == "lineage.import":
            result = workspace.import_lineage(
                params["project_id"],
                params["lineage"],
                idempotency_key=params.get("idempotency_key"),
            )
        elif method == "lineage.get":
            result = workspace.get_lineage(params["project_id"])
        elif method == "brief.import":
            result = workspace.import_brief(
                params["project_id"],
                params["brief"],
                idempotency_key=params.get("idempotency_key"),
            )
        elif method == "brief.export":
            result = workspace.export_brief(
                params["project_id"],
                start_tc_frames=int(params.get("start_tc_frames", 0)),
                drop_frame=params.get("drop_frame"),
            )
        elif method == "timeline.edit":
            result = workspace.edit_timeline(
                params["project_id"],
                params["edit"],
                idempotency_key=params.get("idempotency_key"),
            )
        elif method == "timeline.select_original":
            result = workspace.select_original(
                params["project_id"],
                shot_id=params.get("shot_id"),
                idempotency_key=params.get("idempotency_key"),
            )
        elif method == "job.submit":
            result = workspace.submit_job(
                params["project_id"],
                params["kind"],
                params.get("payload") or {},
                idempotency_key=params.get("idempotency_key") or uid(),
                execute=bool(params.get("execute", False)),
            )
        elif method == "job.run":
            result = workspace.run_job(params["project_id"], params["job_id"])
        elif method == "job.status":
            result = workspace.get_job(params["project_id"], params["job_id"])
        elif method == "job.list":
            result = workspace.list_jobs(params["project_id"])
        elif method == "job.cancel":
            result = workspace.cancel_job(
                params["project_id"],
                params["job_id"],
                idempotency_key=params.get("idempotency_key"),
            )
        elif method == "export.verify_resolve":
            result = workspace.verify_resolve(params["path"], rate=params.get("rate"))
        elif method == "export.verify_resolve_archive":
            result = workspace.verify_resolve_archive(params["path"])
        elif method == "generative.profiles":
            result = workspace.capabilities()["generative_profiles"]
        elif method == "generative.plan_localized_edit":
            p = {k: v for k, v in params.items() if k not in ("project_id", "shot_id")}
            result = workspace.plan_localized_edit(params["project_id"], params["shot_id"], **p)
        elif method == "generative.plan_global_restyle":
            p = {k: v for k, v in params.items() if k not in ("project_id", "shot_id")}
            result = workspace.plan_global_restyle(params["project_id"], params["shot_id"], **p)
        elif method == "generative.execute":
            result = workspace.require_generative_profile(params["profile_id"])
        elif method == "validation.cross_shot_identity":
            p = {k: v for k, v in params.items() if k not in ("project_id", "shot_observations")}
            result = workspace.validate_identity(
                params["project_id"], params["shot_observations"], **p
            )
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except KeyError as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": f"Missing required parameter: {exc}"},
        }
    except Problem as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32000 - (exc.status % 1000),
                "message": exc.message,
                "data": {"baton_code": exc.code, "status": exc.status},
            },
        }


def serve_stdio(
    workspace: HeadlessWorkspace,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Line-delimited JSON-RPC 2.0 server over stdio."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        else:
            if not isinstance(req, dict):
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request"},
                }
            else:
                resp = dispatch(req, workspace)
        out_stream.write(json.dumps(resp, sort_keys=True) + "\n")
        out_stream.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio(HeadlessWorkspace()))
