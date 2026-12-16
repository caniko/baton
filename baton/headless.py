"""Deterministic file-backed headless workspace and idempotent job engine.

Designed for external orchestrators (Windmill, Infernix, studio-pipeline) invoking
Baton via CLI or JSON-RPC without requiring an interactive UI or separate DB daemon.
"""

from __future__ import annotations

import copy
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import rfc8785

from . import domain as d
from .clock import duration
from .codec import install as ensure_codec_tools
from .color import COLOR_SPACES
from .export import bundle, export_selected_only
from .generative import (
    build_global_restyle_spec,
    build_localized_edit_spec,
    profile_summary,
    require_qualified_profile,
    validate_cross_shot_identity,
    verify_resolve_archive,
)
from .interchange import verify_resolve_relink
from .media import ingest as media_ingest
from .store import HOME, SCRATCH, Problem, digest, keep, prepare, require, sha, uid, verified
from .studio import ensure_lineage, export_studio_brief, import_lineage, import_studio_brief


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


class HeadlessWorkspace:
    """Atomic, idempotent local Baton workspace for headless CLI/JSON-RPC execution."""

    root: Path

    def __init__(self, workspace_dir: Path | str | None = None):
        prepare()
        self.root = Path(workspace_dir).resolve() if workspace_dir else (HOME / "headless")
        for sub in ("projects", "jobs", "receipts"):
            (self.root / sub).mkdir(mode=0o700, parents=True, exist_ok=True)

    def _project_path(self, project_id: str) -> Path:
        return self.root / "projects" / f"{project_id}.json"

    def _job_path(self, project_id: str, job_id: str) -> Path:
        return self.root / "jobs" / project_id / f"{job_id}.json"

    def _receipt_path(self, scope: str) -> Path:
        return self.root / "receipts" / f"{scope}.json"

    def _check_idempotency(
        self, scope_parts: list[Any], fingerprint: str, key: str | None
    ) -> tuple[str | None, dict[str, Any] | None]:
        if not key:
            return None, None
        scope = digest([*scope_parts, key])
        rpath = self._receipt_path(scope)
        if rpath.is_file():
            saved = json.loads(rpath.read_text(encoding="utf-8"))
            require(
                saved["fingerprint"] == fingerprint,
                "Request key used with different data",
                "revision_conflict",
                409,
            )
            return scope, saved["response"]
        return scope, None

    def _save_receipt(
        self, scope: str | None, fingerprint: str, response: dict[str, Any]
    ) -> dict[str, Any]:
        if scope is not None:
            _atomic_write_json(
                self._receipt_path(scope),
                {"fingerprint": fingerprint, "response": response},
            )
        return response

    def _load_project(self, project_id: str) -> dict[str, Any]:
        p = self._project_path(project_id)
        require(p.is_file(), f"Unknown project: {project_id}", "artifact_missing", 404)
        envelope = json.loads(p.read_text(encoding="utf-8"))
        state = envelope["state"]
        require(
            sha(rfc8785.dumps(state)) == envelope["sha"],
            "Project checksum mismatch",
            "output_invalid",
            409,
        )
        return state

    def _save_project(self, state: dict[str, Any]) -> None:
        state["revision"] = int(state.get("revision", 0)) + 1
        raw = rfc8785.dumps(state)
        _atomic_write_json(
            self._project_path(state["id"]),
            {"sha": sha(raw), "revision": state["revision"], "state": state},
        )

    def _load_job(self, project_id: str, job_id: str) -> dict[str, Any]:
        jp = self._job_path(project_id, job_id)
        require(jp.is_file(), f"Unknown job: {job_id}", "artifact_missing", 404)
        return json.loads(jp.read_text(encoding="utf-8"))

    def _save_job(self, job: dict[str, Any]) -> None:
        job["updated"] = _now()
        _atomic_write_json(self._job_path(job["project_id"], job["job_id"]), job)

    def capabilities(self) -> dict[str, Any]:
        return {
            "interface": "headless",
            "workspace": str(self.root),
            "color_spaces": sorted(COLOR_SPACES),
            "export_modes": ["selected_only", "review_archive"],
            "job_kinds": ["ingest", "export", "edit", "lineage", "brief", "select_original"],
            "generative_p2_enabled": False,
            "generative_profiles": profile_summary(),
        }

    def create_project(
        self,
        name: str,
        rate: str,
        size: list[int],
        *,
        color_space: str = "rec709",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        payload = {"name": name, "rate": rate, "size": list(size), "color_space": color_space}
        fp = digest(payload)
        scope, cached = self._check_idempotency(["project.create"], fp, idempotency_key)
        if cached is not None:
            return cached
        state: dict[str, Any] = {"id": uid(), "revision": 0}
        d.project(state, payload)
        self._save_project(state)
        resp = {
            "project_id": state["id"],
            "name": state["name"],
            "rate": state["rate"],
            "size": state["size"],
            "color_space": state["color_space"],
            "revision": state["revision"],
        }
        return self._save_receipt(scope, fp, resp)

    def get_project(self, project_id: str) -> dict[str, Any]:
        return self._load_project(project_id)

    def list_projects(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted((self.root / "projects").glob("*.json")):
            env = json.loads(path.read_text(encoding="utf-8"))
            st = env["state"]
            out.append(
                {
                    "project_id": st["id"],
                    "name": st["name"],
                    "rate": st["rate"],
                    "size": st["size"],
                    "color_space": st.get("color_space", "rec709"),
                    "revision": st["revision"],
                }
            )
        return out

    def import_lineage(
        self,
        project_id: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        fp = digest(payload)
        scope, cached = self._check_idempotency(["lineage.import", project_id], fp, idempotency_key)
        if cached is not None:
            return cached
        s = self._load_project(project_id)
        lin = import_lineage(s, payload)
        self._save_project(s)
        resp = {
            "project_id": project_id,
            "revision": s["revision"],
            "upstream_sha256": lin["upstream_sha256"],
            "studio_shot_id": lin["studio_shot_id"],
        }
        return self._save_receipt(scope, fp, resp)

    def get_lineage(self, project_id: str) -> dict[str, Any]:
        return ensure_lineage(self._load_project(project_id))

    def import_brief(
        self,
        project_id: str,
        brief: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        fp = digest(brief)
        scope, cached = self._check_idempotency(["brief.import", project_id], fp, idempotency_key)
        if cached is not None:
            return cached
        s = self._load_project(project_id)
        norm = import_studio_brief(s, brief)
        self._save_project(s)
        resp = {
            "project_id": project_id,
            "revision": s["revision"],
            "brief_sha256": norm["brief_sha256"],
            "studio_shot_id": norm["studio_shot_id"],
            "shot_ranges": norm["shot_ranges"],
            "markers": norm["markers"],
        }
        return self._save_receipt(scope, fp, resp)

    def export_brief(
        self,
        project_id: str,
        *,
        start_tc_frames: int = 0,
        drop_frame: bool | None = None,
    ) -> dict[str, Any]:
        s = self._load_project(project_id)
        return export_studio_brief(s, start_tc_frames=start_tc_frames, drop_frame=drop_frame)

    def edit_timeline(
        self,
        project_id: str,
        edit_payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        fp = digest(edit_payload)
        scope, cached = self._check_idempotency(["timeline.edit", project_id], fp, idempotency_key)
        if cached is not None:
            return cached
        s = self._load_project(project_id)
        d.edit(s, edit_payload)
        self._save_project(s)
        resp = {
            "project_id": project_id,
            "revision": s["revision"],
            "timeline": s["timeline"],
            "shot_count": len(s["shots"]),
        }
        return self._save_receipt(scope, fp, resp)

    def select_original(
        self,
        project_id: str,
        shot_id: str | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        payload = {"shot_id": shot_id}
        fp = digest(payload)
        scope, cached = self._check_idempotency(
            ["timeline.select_original", project_id], fp, idempotency_key
        )
        if cached is not None:
            return cached
        s = self._load_project(project_id)
        targets = [shot_id] if shot_id else [sh["id"] for sh in s["shots"]]
        require(bool(targets), "No shots to select")
        for sid in targets:
            d.edit(s, {"action": "original", "target": sid})
        self._save_project(s)
        resp = {
            "project_id": project_id,
            "revision": s["revision"],
            "selected_shots": targets,
        }
        return self._save_receipt(scope, fp, resp)

    def submit_job(
        self,
        project_id: str,
        kind: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str,
        execute: bool = False,
    ) -> dict[str, Any]:
        require(bool(idempotency_key) and len(idempotency_key) >= 4, "Provide an idempotency_key")
        require(
            kind in ("ingest", "export", "edit", "lineage", "brief", "select_original"),
            f"Unsupported headless job kind: {kind}",
        )
        self._load_project(project_id)
        fp = digest({"kind": kind, "payload": payload})
        scope, cached = self._check_idempotency(["job.submit", project_id, kind], fp, idempotency_key)
        if cached is not None:
            job = self._load_job(project_id, cached["job_id"])
            if execute and job["state"] == "queued":
                return self.run_job(project_id, job["job_id"])
            return job

        job_id = uid()
        now_s = _now()
        job = {
            "job_id": job_id,
            "project_id": project_id,
            "kind": kind,
            "state": "queued",
            "stage": "queued",
            "idempotency_key": idempotency_key,
            "fingerprint": fp,
            "payload": copy.deepcopy(payload),
            "created": now_s,
            "updated": now_s,
            "canceled": False,
            "result": None,
            "error": None,
        }
        self._save_job(job)
        self._save_receipt(scope, fp, {"job_id": job_id, "project_id": project_id, "kind": kind})
        if execute:
            return self.run_job(project_id, job_id)
        return job

    def get_job(self, project_id: str, job_id: str) -> dict[str, Any]:
        return self._load_job(project_id, job_id)

    def list_jobs(self, project_id: str) -> list[dict[str, Any]]:
        jdir = self.root / "jobs" / project_id
        if not jdir.is_dir():
            return []
        jobs = [json.loads(p.read_text(encoding="utf-8")) for p in jdir.glob("*.json")]
        return sorted(jobs, key=lambda j: j["created"], reverse=True)

    def cancel_job(
        self,
        project_id: str,
        job_id: str,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        fp = digest({"job_id": job_id})
        scope, cached = self._check_idempotency(["job.cancel", project_id, job_id], fp, idempotency_key)
        if cached is not None:
            return self._load_job(project_id, job_id)
        job = self._load_job(project_id, job_id)
        if job["state"] in ("succeeded", "failed", "canceled"):
            return self._save_receipt(scope, fp, job)
        job["canceled"] = True
        if job["state"] == "queued":
            job["state"] = "canceled"
            job["stage"] = "canceled"
        else:
            job["state"] = "cancel_requested"
            job["stage"] = "cancel_requested"
        self._save_job(job)
        return self._save_receipt(scope, fp, job)

    def run_job(self, project_id: str, job_id: str) -> dict[str, Any]:
        job = self._load_job(project_id, job_id)
        if job["state"] in ("succeeded", "failed", "canceled"):
            return job
        if job["canceled"]:
            job["state"] = "canceled"
            job["stage"] = "canceled"
            self._save_job(job)
            return job

        job["state"] = "running"
        job["stage"] = "starting"
        self._save_job(job)

        def stage_cb(name: str) -> None:
            current = self._load_job(project_id, job_id)
            if current["canceled"]:
                raise Problem("Job canceled", "revision_conflict", 409)
            current["stage"] = name
            self._save_job(current)

        try:
            s = self._load_project(project_id)
            kind = job["kind"]
            payload = job["payload"]
            result: dict[str, Any]

            if kind == "ingest":
                ensure_codec_tools()
                files_in: list[dict[str, Any]] = []
                for item in payload.get("files", []):
                    if "sha" in item:
                        verified(item["sha"])
                        files_in.append({"name": item["name"], "sha": item["sha"]})
                    else:
                        p = Path(item["path"]).resolve()
                        require(p.is_file(), f"Input file not found: {p}", "artifact_missing", 404)
                        files_in.append({"name": item.get("name") or p.name, "sha": keep(p)})
                opts = dict(payload.get("options") or {})
                if payload.get("audio_path"):
                    ap = Path(payload["audio_path"]).resolve()
                    require(ap.is_file(), f"Audio WAV not found: {ap}", "artifact_missing", 404)
                    opts["audio_file"] = {"name": ap.name, "sha": keep(ap)}
                opts.setdefault("color", "tags")
                opts.setdefault("png_rate", None)
                opts.setdefault("flatten", None)
                opts.setdefault("audio_stream", None)
                req = {"files": files_in, "kind": payload["kind"], "options": opts}
                with tempfile.TemporaryDirectory(dir=SCRATCH, prefix=f"hl-{job_id}-") as tmp_s:
                    ing = media_ingest(req, s, Path(tmp_s), stage_cb)
                key = ing["id"]
                if ing["kind"] in ("reference", "lut"):
                    s["assets"][key] = ing
                    if "image" in ing:
                        s["artifacts"][ing["image"]] = "image/png"
                else:
                    count = int(ing["count"])
                    duration(sum(map(d.extent, s["shots"])) + count, s["rate"])
                    s["sources"][key] = ing
                    s["shots"].append(d.new_shot(key, 0, count))
                    s["timeline"] = uid()
                self._save_project(s)
                result = {
                    "source_id": key,
                    "kind": ing["kind"],
                    "count": ing.get("count"),
                    "canonical": ing.get("canonical"),
                    "color_space": ing.get("color_space"),
                    "revision": s["revision"],
                }
            elif kind == "export":
                ensure_codec_tools()
                mode = payload.get("mode", "selected_only")
                out_dir = Path(payload["output_dir"]).resolve()
                out_dir.mkdir(parents=True, exist_ok=True)
                if mode == "selected_only":
                    result = export_selected_only(
                        s,
                        out_dir,
                        stage_cb,
                        formats=payload.get("formats"),
                        frame_origin=int(payload.get("frame_origin", 1)),
                        frame_pattern=str(payload.get("frame_pattern", "frame_%06d.png")),
                        hevc_bit_depth=int(payload.get("hevc_bit_depth", 10)),
                        color_space=payload.get("color_space"),
                        archive_path=Path(payload["archive_path"]).resolve()
                        if payload.get("archive_path")
                        else None,
                        keep_archive=bool(payload.get("keep_archive", False)),
                    )
                else:
                    result = bundle(s, out_dir, stage_cb, mode="review_archive")
                s["exports"].append(
                    {
                        "id": job_id,
                        "mode": mode,
                        "sha": result["sha"],
                        "revision": s["revision"],
                        "output_dir": str(out_dir),
                    }
                )
                self._save_project(s)
            elif kind == "edit":
                d.edit(s, payload)
                self._save_project(s)
                result = {"revision": s["revision"], "timeline": s["timeline"], "shots": len(s["shots"])}
            elif kind == "lineage":
                lin = import_lineage(s, payload)
                self._save_project(s)
                result = {"revision": s["revision"], "upstream_sha256": lin["upstream_sha256"]}
            elif kind == "brief":
                norm = import_studio_brief(s, payload)
                self._save_project(s)
                result = {"revision": s["revision"], "brief_sha256": norm["brief_sha256"]}
            elif kind == "select_original":
                shot_id = payload.get("shot_id")
                targets = [shot_id] if shot_id else [sh["id"] for sh in s["shots"]]
                require(bool(targets), "No shots to select")
                for sid in targets:
                    d.edit(s, {"action": "original", "target": sid})
                self._save_project(s)
                result = {"revision": s["revision"], "selected_shots": targets}
            else:
                raise Problem(f"Unsupported job kind: {kind}")

            current = self._load_job(project_id, job_id)
            if current["canceled"]:
                current["state"] = "canceled"
                current["stage"] = "canceled"
            else:
                current["state"] = "succeeded"
                current["stage"] = "succeeded"
                current["result"] = result
            self._save_job(current)
            return current
        except Problem as exc:
            current = self._load_job(project_id, job_id)
            if current["canceled"]:
                current["state"] = "canceled"
                current["stage"] = "canceled"
            else:
                current["state"] = "failed"
                current["stage"] = "failed"
                current["error"] = {"code": exc.code, "message": exc.message}
            self._save_job(current)
            return current

    def verify_resolve(self, export_dir: Path | str, *, rate: str | None = None) -> dict[str, Any]:
        return verify_resolve_relink(Path(export_dir), rate=rate)

    def verify_resolve_archive(self, archive_path: Path | str) -> dict[str, Any]:
        return verify_resolve_archive(Path(archive_path))

    def plan_localized_edit(
        self,
        project_id: str,
        shot_id: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        s = self._load_project(project_id)
        return build_localized_edit_spec(s, shot_id, **kwargs)

    def plan_global_restyle(
        self,
        project_id: str,
        shot_id: str,
        *,
        depth_sha256: str,
        edge_sha256: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        s = self._load_project(project_id)
        return build_global_restyle_spec(
            s, shot_id, depth_sha256=depth_sha256, edge_sha256=edge_sha256, **kwargs
        )

    def require_generative_profile(self, profile_id: str) -> dict[str, Any]:
        return require_qualified_profile(profile_id)

    def validate_identity(
        self,
        project_id: str,
        shot_observations: list[dict[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        s = self._load_project(project_id)
        return validate_cross_shot_identity(shot_observations, lineage=ensure_lineage(s), **kwargs)
