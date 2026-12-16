"""Deterministic headless CLI for Baton finishing, interchange, and selected-only export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .headless import HeadlessWorkspace
from .rpc import serve_stdio
from .store import Problem, uid


def _parse_size(text: str) -> list[int]:
    parts = text.lower().split("x")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise Problem(f"Invalid size '{text}'. Expected WIDTHxHEIGHT (e.g. 1080x1920).")
    return [int(parts[0]), int(parts[1])]


def _load_json_arg(raw: str) -> dict[str, Any]:
    if raw.startswith("@"):
        return json.loads(Path(raw[1:]).read_text(encoding="utf-8"))
    return json.loads(raw)


def _expand_inputs(paths: list[str]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for raw in paths:
        p = Path(raw).resolve()
        if p.is_dir():
            files = sorted(
                f for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".png", ".exr")
            )
            for f in files:
                out.append({"name": f.name, "path": str(f)})
        else:
            out.append({"name": p.name, "path": str(p)})
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="baton",
        description="Baton headless finishing, interchange, and selected-only handoff CLI",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="Path to headless workspace directory (default: $BATON_HOME/headless)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("capabilities", help="Inspect Baton headless capabilities")

    # project
    p_proj = sub.add_parser("project", help="Create or inspect Baton projects")
    p_proj_sub = p_proj.add_subparsers(dest="subcommand", required=True)

    p_create = p_proj_sub.add_parser("create", help="Create a project")
    p_create.add_argument("--name", required=True)
    p_create.add_argument("--rate", required=True, help="Exact rational rate, e.g. 30 or 30000/1001")
    p_create.add_argument("--size", default="1920x1080", help="Canvas WxH, e.g. 1080x1920")
    p_create.add_argument("--colorspace", default="rec709")
    p_create.add_argument("--idempotency-key", default=None)

    p_get = p_proj_sub.add_parser("get", help="Inspect a project")
    p_get.add_argument("--project", required=True)

    p_proj_sub.add_parser("list", help="List projects in workspace")

    # ingest
    p_ing = sub.add_parser("ingest", help="Ingest video, PNG/EXR sequence + optional WAV, reference, or LUT")
    p_ing.add_argument("--project", required=True)
    p_ing.add_argument("--kind", required=True, choices=("video", "sequence", "reference", "lut"))
    p_ing.add_argument("--input", required=True, nargs="+", help="Input file(s) or sequence directory")
    p_ing.add_argument("--audio", default=None, help="Optional standalone 24/48 kHz PCM WAV file")
    p_ing.add_argument("--fps", default=None, help="Exact frame rate for PNG/EXR sequences")
    p_ing.add_argument("--color", default="tags", help="Color interpretation (tags, srgb, bt709-limited, bt2020-pq, bt2020-hlg, bt2020-sdr, acescg)")
    p_ing.add_argument("--frame-origin", type=int, default=None)
    p_ing.add_argument("--audio-offset-samples", type=int, default=0)
    p_ing.add_argument("--flatten", choices=("black", "white"), default=None)
    p_ing.add_argument("--audio-stream", type=int, default=None)
    p_ing.add_argument("--idempotency-key", default=None)
    p_ing.add_argument("--no-execute", action="store_true", help="Queue job without executing immediately")

    # lineage
    p_lin = sub.add_parser("lineage", help="Import or inspect upstream reference & character lineage")
    p_lin_sub = p_lin.add_subparsers(dest="subcommand", required=True)
    p_lin_imp = p_lin_sub.add_parser("import", help="Import upstream lineage JSON")
    p_lin_imp.add_argument("--project", required=True)
    p_lin_imp.add_argument("--file", required=True)
    p_lin_imp.add_argument("--idempotency-key", default=None)
    p_lin_get = p_lin_sub.add_parser("get", help="Read project lineage")
    p_lin_get.add_argument("--project", required=True)

    # brief
    p_brief = sub.add_parser("brief", help="Import or export studio briefs & shot ranges")
    p_brief_sub = p_brief.add_subparsers(dest="subcommand", required=True)
    p_brief_imp = p_brief_sub.add_parser("import", help="Import studio brief / shot-spec JSON")
    p_brief_imp.add_argument("--project", required=True)
    p_brief_imp.add_argument("--file", required=True)
    p_brief_imp.add_argument("--idempotency-key", default=None)
    p_brief_exp = p_brief_sub.add_parser("export", help="Export studio brief JSON (1-based inclusive)")
    p_brief_exp.add_argument("--project", required=True)
    p_brief_exp.add_argument("--output", default=None)
    p_brief_exp.add_argument("--start-tc-frames", type=int, default=0)
    df_group = p_brief_exp.add_mutually_exclusive_group()
    df_group.add_argument("--drop-frame", action="store_true", default=None)
    df_group.add_argument("--non-drop-frame", action="store_true", default=None)

    # timeline
    p_tl = sub.add_parser("timeline", help="Edit timeline or select approved shots")
    p_tl_sub = p_tl.add_subparsers(dest="subcommand", required=True)
    p_tl_ed = p_tl_sub.add_parser("edit", help="Apply timeline revision")
    p_tl_ed.add_argument("--project", required=True)
    p_tl_ed.add_argument("--action", required=True, choices=("trim", "split", "move", "original", "insert", "remove", "confirm"))
    p_tl_ed.add_argument("--target", required=True)
    p_tl_ed.add_argument("--start", type=int, default=0)
    p_tl_ed.add_argument("--end", type=int, default=None)
    p_tl_ed.add_argument("--index", type=int, default=0)
    p_tl_ed.add_argument("--cuts", default="")
    p_tl_ed.add_argument("--idempotency-key", default=None)

    p_tl_sel = p_tl_sub.add_parser("select-original", help="Select unchanged original for shot(s)")
    p_tl_sel.add_argument("--project", required=True)
    p_tl_sel.add_argument("--shot", default=None)
    p_tl_sel.add_argument("--idempotency-key", default=None)

    # export
    p_exp = sub.add_parser("export", help="Export selected_only handoff or review_archive package")
    p_exp.add_argument("--project", required=True)
    p_exp.add_argument("--output", required=True, help="Output directory for deliverables")
    p_exp.add_argument("--mode", default="selected_only", choices=("selected_only", "review_archive"))
    p_exp.add_argument(
        "--formats",
        default=None,
        help="Comma-separated formats (hevc,h264,prores,png_sequence,exr_sequence,wav,otio,edl)",
    )
    p_exp.add_argument("--hevc-bit-depth", type=int, choices=(8, 10), default=10)
    p_exp.add_argument("--frame-origin", type=int, choices=(0, 1), default=1)
    p_exp.add_argument("--frame-pattern", default="frame_%06d.png")
    p_exp.add_argument("--colorspace", default=None)
    p_exp.add_argument("--zip", dest="archive_path", default=None)
    p_exp.add_argument("--idempotency-key", default=None)
    p_exp.add_argument("--no-execute", action="store_true")

    # job
    p_job = sub.add_parser("job", help="Idempotent job submission, execution, inspection, and cancellation")
    p_job_sub = p_job.add_subparsers(dest="subcommand", required=True)

    p_jsub = p_job_sub.add_parser("submit", help="Submit an idempotent job")
    p_jsub.add_argument("--project", required=True)
    p_jsub.add_argument("--kind", required=True)
    p_jsub.add_argument("--payload", required=True, help="JSON string or @path/to/payload.json")
    p_jsub.add_argument("--idempotency-key", required=True)
    p_jsub.add_argument("--execute", action="store_true")

    p_jrun = p_job_sub.add_parser("run", help="Execute a queued job")
    p_jrun.add_argument("--project", required=True)
    p_jrun.add_argument("--job", required=True)

    p_jstat = p_job_sub.add_parser("status", help="Inspect a job receipt")
    p_jstat.add_argument("--project", required=True)
    p_jstat.add_argument("--job", required=True)

    p_jlist = p_job_sub.add_parser("list", help="List project jobs")
    p_jlist.add_argument("--project", required=True)

    p_jcan = p_job_sub.add_parser("cancel", help="Gracefully cancel a job")
    p_jcan.add_argument("--project", required=True)
    p_jcan.add_argument("--job", required=True)
    p_jcan.add_argument("--idempotency-key", default=None)

    # verify-resolve
    p_ver = sub.add_parser("verify-resolve", help="Verify OTIO/EDL parity and DaVinci Resolve relink metadata")
    p_ver.add_argument("--path", required=True)
    p_ver.add_argument("--rate", default=None)
    p_ver.add_argument("--archive", action="store_true", help="Verify a packaged Resolve ZIP archive")

    # rpc
    sub.add_parser("rpc", help="Run line-delimited JSON-RPC 2.0 server on stdio")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ws = HeadlessWorkspace(args.workspace)

    if args.command == "rpc":
        return serve_stdio(ws)

    try:
        if args.command == "capabilities":
            out: Any = ws.capabilities()
        elif args.command == "project":
            if args.subcommand == "create":
                out = ws.create_project(
                    args.name,
                    args.rate,
                    _parse_size(args.size),
                    color_space=args.colorspace,
                    idempotency_key=args.idempotency_key,
                )
            elif args.subcommand == "get":
                out = ws.get_project(args.project)
            else:
                out = ws.list_projects()
        elif args.command == "ingest":
            options = {
                "color": args.color,
                "png_rate": args.fps,
                "flatten": args.flatten,
                "audio_stream": args.audio_stream,
                "frame_origin": args.frame_origin,
                "audio_offset_samples": args.audio_offset_samples,
            }
            payload: dict[str, Any] = {
                "kind": args.kind,
                "files": _expand_inputs(args.input),
                "options": options,
            }
            if args.audio:
                payload["audio_path"] = str(Path(args.audio).resolve())
            out = ws.submit_job(
                args.project,
                "ingest",
                payload,
                idempotency_key=args.idempotency_key or uid(),
                execute=not args.no_execute,
            )
        elif args.command == "lineage":
            if args.subcommand == "import":
                data = json.loads(Path(args.file).read_text(encoding="utf-8"))
                out = ws.import_lineage(args.project, data, idempotency_key=args.idempotency_key)
            else:
                out = ws.get_lineage(args.project)
        elif args.command == "brief":
            if args.subcommand == "import":
                data = json.loads(Path(args.file).read_text(encoding="utf-8"))
                out = ws.import_brief(args.project, data, idempotency_key=args.idempotency_key)
            else:
                df = True if args.drop_frame else (False if args.non_drop_frame else None)
                out = ws.export_brief(
                    args.project, start_tc_frames=args.start_tc_frames, drop_frame=df
                )
                if args.output:
                    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
        elif args.command == "timeline":
            if args.subcommand == "edit":
                cuts = [int(c) for c in args.cuts.split(",") if c.strip()] if args.cuts else []
                edit_payload = {
                    "action": args.action,
                    "target": args.target,
                    "start": args.start,
                    "end": args.end,
                    "index": args.index,
                    "cuts": cuts,
                }
                out = ws.edit_timeline(
                    args.project, edit_payload, idempotency_key=args.idempotency_key
                )
            else:
                out = ws.select_original(
                    args.project, shot_id=args.shot, idempotency_key=args.idempotency_key
                )
        elif args.command == "export":
            formats = [f.strip() for f in args.formats.split(",") if f.strip()] if args.formats else None
            payload = {
                "mode": args.mode,
                "output_dir": str(Path(args.output).resolve()),
                "formats": formats,
                "hevc_bit_depth": args.hevc_bit_depth,
                "frame_origin": args.frame_origin,
                "frame_pattern": args.frame_pattern,
                "color_space": args.colorspace,
                "archive_path": str(Path(args.archive_path).resolve()) if args.archive_path else None,
            }
            out = ws.submit_job(
                args.project,
                "export",
                payload,
                idempotency_key=args.idempotency_key or uid(),
                execute=not args.no_execute,
            )
        elif args.command == "job":
            if args.subcommand == "submit":
                out = ws.submit_job(
                    args.project,
                    args.kind,
                    _load_json_arg(args.payload),
                    idempotency_key=args.idempotency_key,
                    execute=args.execute,
                )
            elif args.subcommand == "run":
                out = ws.run_job(args.project, args.job)
            elif args.subcommand == "status":
                out = ws.get_job(args.project, args.job)
            elif args.subcommand == "list":
                out = ws.list_jobs(args.project)
            else:
                out = ws.cancel_job(
                    args.project, args.job, idempotency_key=args.idempotency_key
                )
        elif args.command == "verify-resolve":
            out = (
                ws.verify_resolve_archive(args.path)
                if args.archive
                else ws.verify_resolve(args.path, rate=args.rate)
            )
        else:
            raise Problem(f"Unknown command: {args.command}")

        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    except Problem as exc:
        print(
            json.dumps(
                {"error": {"code": exc.code, "message": exc.message, "status": exc.status}},
                indent=2,
                sort_keys=True,
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
