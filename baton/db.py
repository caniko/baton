import json
import os
from contextlib import contextmanager

import rfc8785
from psycopg.types.json import Jsonb
from sqlalchemy import URL, create_engine, text

from .store import HOME, digest, require, sha, uid

engine = create_engine(
    os.getenv("BATON_DATABASE_URL")
    or URL.create("postgresql+psycopg", database="postgres", query={"host": str(HOME / "s")}),
    pool_pre_ping=True,
)


def sql(c, statement, **args):
    return c.execute(
        text(statement), {k: Jsonb(v) if isinstance(v, dict) else v for k, v in args.items()}
    )


def event(c, project, **data):
    return sql(
        c, "INSERT INTO events(project,data) VALUES (:p,:d) RETURNING cursor", p=project, d=data
    ).scalar_one()


def head(c, project, lock=False):
    row = (
        sql(
            c,
            "SELECT * FROM projects WHERE id=:p AND NOT deleted" + (" FOR UPDATE" if lock else ""),
            p=project,
        )
        .mappings()
        .first()
    )
    require(row, "Unknown project", "artifact_missing", 404)
    if not row["rev"]:
        return {"id": project, "revision": 0}
    record = sql(
        c, "SELECT payload,sha FROM revisions WHERE project=:p AND rev=:r", p=project, r=row["rev"]
    ).one()
    require(sha(record.payload) == record.sha, "Project checksum mismatch", "output_invalid", 409)
    return json.loads(record.payload)


def save(c, state, action):
    state["revision"] += 1
    p, r = state["id"], state["revision"]
    raw = rfc8785.dumps(state)
    sql(
        c,
        "INSERT INTO revisions(project,rev,sha,payload) VALUES (:p,:r,:s,:b)",
        p=p,
        r=r,
        s=sha(raw),
        b=raw,
    )
    sql(c, "UPDATE projects SET rev=:r WHERE id=:p", p=p, r=r)
    return event(c, p, action=action, revision=r, sha=sha(raw))


@contextmanager
def mutation(key, route, body, expected, project):
    scope = digest([route, project, key])
    fingerprint = digest([body, expected])
    with engine.begin() as c:
        sql(c, "SELECT pg_advisory_xact_lock(hashtextextended(:k,0))", k=scope)
        seen = sql(c, "SELECT * FROM receipts WHERE scope=:s", s=scope).mappings().first()
        if seen:
            require(
                seen["fingerprint"] == fingerprint,
                "Request key used with different data",
                "revision_conflict",
                409,
            )
            yield c, None, seen["response"]
            return
        if project is None:
            project = uid()
            sql(c, "INSERT INTO projects(id) VALUES (:p)", p=project)
        state = head(c, project, True)
        require(
            expected is None or expected == state["revision"],
            "This project changed. Reload and review.",
            "revision_conflict",
            409,
        )
        response = {"resource_id": project, "job_ids": []}
        yield c, state, response
        if route == "upload" or route.startswith("content/"):
            response["event_cursor"] = event(c, project, action=route)
        else:
            response["event_cursor"] = save(c, state, route)
        response["revision"] = state["revision"]
        sql(c, "INSERT INTO receipts VALUES (:s,:f,:r)", s=scope, f=fingerprint, r=response)


def budget(c, p):
    row = (
        sql(
            c,
            """SELECT cap,frozen,
      COALESCE((SELECT sum(amount) FROM ledger WHERE project=:p AND kind='settled'),0)::bigint AS spent,
      COALESCE(sum(allocation) FILTER (WHERE bucket='reserved'),0)::bigint AS reserved,
      COALESCE(sum(allocation) FILTER (WHERE bucket='unknown'),0)::bigint AS unresolved
      FROM projects LEFT JOIN jobs ON jobs.project=projects.id WHERE projects.id=:p GROUP BY projects.id""",
            p=p,
        )
        .mappings()
        .one()
    )
    return dict(
        row,
        currency="USD",
        available=row["cap"] - row["spent"] - row["reserved"] - row["unresolved"],
    )


def entry(c, j, kind, amount, evidence):
    sql(
        c,
        """INSERT INTO ledger(event_key,project,job,kind,amount,evidence)
        VALUES (:k,:p,:j,:kind,:a,:e) ON CONFLICT DO NOTHING""",
        k=j["id"] + ":" + kind,
        p=j["project"],
        j=j["id"],
        kind=kind,
        a=amount,
        e=evidence,
    )


def enqueue(c, p, kind, request, amount=0):
    sql(c, "SELECT id FROM projects WHERE id=:p FOR UPDATE", p=p)
    funds = budget(c, p)
    require(
        amount == 0 or (0 < amount <= funds["available"] and not funds["frozen"]),
        "Insufficient authorized budget",
        "budget_exceeded",
        409,
    )
    j = (
        sql(
            c,
            """INSERT INTO jobs(id,project,kind,request,fingerprint,allocation)
        VALUES (:id,:p,:k,:r,:f,:a) RETURNING *""",
            id=uid(),
            p=p,
            k=kind,
            r=request,
            f=digest(request),
            a=amount,
        )
        .mappings()
        .one()
    )
    entry(c, j, "reserved", amount, j["fingerprint"])
    event(c, p, job=j["id"], state="queued")
    return j["id"]


def locked(c, jid, p):
    j = (
        sql(
            c,
            """SELECT *,expires>clock_timestamp() AS live FROM jobs WHERE id=:j AND project=:p FOR UPDATE""",
            j=jid,
            p=p,
        )
        .mappings()
        .first()
    )
    require(j, "Unknown job", "artifact_missing", 404)
    return j


def transition(c, j, state, **values):
    fields = ", ".join(f"{key}=:{key}" for key in values)
    if fields:
        fields = ", " + fields
    sql(
        c,
        f"UPDATE jobs SET state=:state,updated=now(){fields} WHERE id=:j",
        state=state,
        j=j["id"],
        **values,
    )
    event(c, j["project"], job=j["id"], state=state, fence=j["fence"])


def settle(c, j, actual, evidence):
    require(0 <= actual <= 2**53 - 1, "Invalid charge")
    if j["bucket"] == "closed":
        recorded = sql(
            c, "SELECT amount FROM ledger WHERE job=:j AND kind='settled'", j=j["id"]
        ).scalar_one()
        require(actual == recorded, "Conflicting charge evidence", "revision_conflict", 409)
        return
    entry(c, j, "settled", actual, evidence)
    difference = j["allocation"] - actual
    if difference < 0:
        entry(c, j, "overrun", -difference, evidence)
        sql(c, "UPDATE projects SET frozen=true WHERE id=:p", p=j["project"])
    else:
        entry(c, j, "released", difference, evidence)
    sql(c, "UPDATE jobs SET bucket='closed' WHERE id=:j", j=j["id"])


def unknown(c, j):
    entry(c, j, "unknown", j["allocation"], j["intent"])
    transition(c, j, "submission_unknown", bucket="unknown", expires=None)


def reconcile(c, j, receipt, charge):
    require(
        j["intent"]
        and j["state"] in ("submitting", "submission_unknown", "submitted", "canceled", "failed"),
        "No submission to reconcile",
        "submission_unknown",
        409,
    )
    require(
        not j["provider_receipt"] or j["provider_receipt"] == receipt,
        "Receipt conflict",
        "revision_conflict",
        409,
    )
    if charge is not None:
        settle(c, j, charge, receipt)
        # Financial evidence is not a validated render. Never promote remote bytes here.
        transition(
            c,
            j,
            "canceled" if j["canceled"] else "failed",
            provider_receipt=receipt,
            expires=None,
            stage="reconciled",
        )
    elif not j["provider_receipt"]:
        transition(c, j, "submitted", provider_receipt=receipt, expires=None)


def cancel(c, j):
    if j["state"] in ("succeeded", "canceled", "failed"):
        return
    if j["state"] == "queued":
        settle(c, j, 0, "never started")
        transition(c, j, "canceled", canceled=True)
    else:
        transition(c, j, "cancel_requested" if not j["intent"] else j["state"], canceled=True)


def claim(worker):
    with engine.begin() as c:
        sql(
            c,
            "INSERT INTO workers VALUES(:w,now()) ON CONFLICT(id) DO UPDATE SET heartbeat=now()",
            w=worker,
        )
        j = (
            sql(
                c,
                """SELECT * FROM jobs WHERE state='queued' OR
           (state IN ('running_local','cancel_requested','submitting') AND expires<=now())
           ORDER BY created FOR UPDATE SKIP LOCKED LIMIT 1""",
            )
            .mappings()
            .first()
        )
        if not j:
            return None
        if j["state"] == "submitting":
            unknown(c, j)
            return None
        if j["canceled"] or j["fence"] >= 3:
            settle(c, j, 0, "local lease expired")
            transition(c, j, "canceled" if j["canceled"] else "failed", stage="lease expired")
            return None
        row = (
            sql(
                c,
                """UPDATE jobs SET state='running_local',stage='starting',worker=:w,
            fence=fence+1,expires=now()+interval '30 seconds',updated=now() WHERE id=:j RETURNING *""",
                w=worker,
                j=j["id"],
            )
            .mappings()
            .one()
        )
        sql(
            c,
            "INSERT INTO attempts(job,fence,worker) VALUES (:j,:f,:w)",
            j=j["id"],
            f=row["fence"],
            w=worker,
        )
        event(c, j["project"], job=j["id"], state="running_local", fence=row["fence"])
        return dict(row)


def owns(j, attempt):
    return (
        j["live"]
        and j["worker"] == attempt["worker"]
        and j["fence"] == attempt["fence"]
        and j["state"] in ("running_local", "cancel_requested")
    )


def submission_intent(attempt):
    with engine.begin() as c:
        j = locked(c, attempt["id"], attempt["project"])
        require(
            owns(j, attempt) and not j["canceled"] and not j["intent"],
            "Lost lease or prior submission",
            "submission_unknown",
            409,
        )
        key = uid()
        transition(c, j, "submitting", intent=key)
        return key
