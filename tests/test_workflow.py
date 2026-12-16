import json
import os
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from baton import db, domain, worker
from baton.api import ORIGIN, app
from baton.clock import boundary
from baton.codec import codec, encode, probe
from baton.interchange import validate, wav
from baton.pixels import png
from baton.spike import chart
from baton.store import HOME, SCRATCH, Problem, checksum, uid, verified


@pytest.fixture
def isolated(monkeypatch):
    schema = "test_" + uid()
    old = db.engine
    with old.begin() as c:
        db.sql(c, "CREATE SCHEMA " + schema)
    engine = create_engine(old.url, connect_args={"options": "-c search_path=" + schema})
    monkeypatch.setattr(db, "engine", engine)
    try:
        command.upgrade(Config("alembic.ini"), "head")
        yield schema
    finally:
        engine.dispose()
        with old.begin() as c:
            db.sql(c, "DROP SCHEMA " + schema + " CASCADE")


class Workspace:
    def __init__(self, size=(160, 90)):
        self.client = TestClient(
            app,
            base_url=ORIGIN + "/api/v1/",
            headers={
                "Authorization": "Bearer " + (HOME / "owner").read_text().strip(),
                "X-Baton": "1",
            },
        )
        self.p = self.send("projects", {"name": "Chart", "size": size, "rate": "30000/1001"})[
            "resource_id"
        ]
        self.route = "projects/" + self.p

    def send(self, path, data=None, status=None, rev=None, key=None):
        headers = {"Idempotency-Key": key or uid()}
        if path != "projects":
            headers["If-Match"] = str(self.read()["revision"] if rev is None else rev)
        response = self.client.post(
            path, json=data, headers=headers, params={"project": getattr(self, "p", "")}
        )
        assert response.status_code in ([status] if status else [200, 202]), response.text
        return response.json()

    def read(self):
        response = self.client.get(self.route)
        assert response.status_code == 200, response.text
        return response.json()

    def work(self, n=1):
        for _ in range(n):
            assert worker.run_one("test")
        jobs = self.read()["jobs"][:n]
        assert all(j["state"] == "succeeded" for j in jobs), jobs

    def plan(self, shots, final=False):
        path, body = ("final-plans", {"previews": shots}) if final else ("plans", {"shots": shots})
        key = self.send(self.route + "/" + path, body)["resource_id"]
        return self.read()["plans"][key]

    def run(self, bundle, status=None):
        p, q = bundle["plan"], bundle["quote"]
        return self.send(
            "plans/" + p["id"] + "/authorizations",
            dict(plan_sha=p["sha"], quote_sha=q["sha"], spend_limit=0),
            status,
        )


def bind(v):
    return dict(version=v["id"], artifact=v["artifact"], plan_sha=v["plan_sha"])


def test_G08_G11_G18_G23_G24_G25(isolated, tmp_path):
    w = Workspace((160, 120))
    path = w.route
    w.send(path + "/demo")
    w.work()
    s = w.read()
    src = next(iter(s["sources"].values()))
    verified(src["files"][0]["sha"])
    first = s["shots"][0]["id"]
    strip = path + "/timeline-revisions"
    data = dict(action="confirm", target=first, cuts=[3, 6, 9, 12])
    rev = s["revision"]
    key = uid()
    a = w.send(strip, data, rev=rev, key=key)
    assert w.send(strip, data, rev=rev, key=key) == a
    w.send(strip, {**data, "cuts": [4]}, 409, rev, key)
    w.send(strip, data, 409, rev)
    ids = [sh["id"] for sh in w.read()["shots"]]
    assert len(ids) == 5
    lock = f"shots/{ids[1]}/lock"
    w.send(lock, {"locked": True})
    for action in ("split", "trim", "remove", "original", "move"):
        assert w.send(strip, dict(action=action, target=ids[1]), 409)["code"] == "locked_shot"
    w.send(strip, dict(action="move", target=ids[0], index=2), 409)
    w.send(lock, {"locked": False})
    note = dict(
        text="Warm grade",
        primitive="deterministic",
        start=0,
        end=3,
        anchor=1,
        grade={"warmth": 0.4},
    )
    for primitive, text in [
        ("localized_edit", "Remove sign"),
        ("global_restyle", "Sunset"),
        ("deterministic", "Change dialogue"),
        ("deterministic", "Replace it everywhere"),
        ("deterministic", "Remove sign and warm shot"),
    ]:
        w.send("shots/" + ids[0] + "/annotations", {**note, "primitive": primitive, "text": text})
        p = w.plan(ids[:1])
        assert p["plan"]["blocked"]
        w.run(p, 409)
    assert len(w.read()["jobs"]) == 1
    w.send(strip, dict(action="move", target=ids[0], index=2))
    assert w.read()["shots"][2]["note"] and w.read()["shots"][2]["id"] == ids[0]
    w.send(strip, dict(action="move", target=ids[0], index=0))
    w.send(path + "/annotations", dict(shots=ids, note=note))
    old = w.plan(ids)
    w.send(lock, {"locked": True})
    assert w.plan(ids)["plan"]["excluded"] == ids[1:2]
    w.run(old, 409)
    w.send(lock, {"locked": False})
    batch = w.plan(ids)
    w.run(batch)
    w.run(batch, 409)
    w.work(5)
    db.engine.dispose()
    versions = list(w.read()["versions"].values())
    versions.sort(key=lambda v: ids.index(v["shot"]))
    previews = list(map(bind, versions))
    w.send(path + "/final-plans", dict(previews=previews[:1]), 409)
    bad = w.send(
        path + "/reviews", dict(decisions=[dict(**previews[0], accept=True, stage="final")])
    )
    assert bad["conflicts"]
    w.send(
        path + "/reviews",
        dict(
            decisions=[dict(**v, accept=i < 2, stage="preview") for i, v in enumerate(previews[:3])]
        ),
    )
    for v in previews[2:]:
        w.send(path + "/final-plans", dict(previews=[v]), 409)
    w.send(lock, {"locked": True})
    w.send(path + "/final-plans", dict(previews=previews[:2]), 409)
    w.send(lock, {"locked": False})
    w.run(w.plan(previews[:2], True))
    w.work(2)
    finals = [v for v in w.read()["versions"].values() if v["stage"] == "final"]
    assert len(finals) == 2 and all(
        v["artifact"] != s_preview["artifact"] and v["validated"]
        for v in finals
        for s_preview in [w.read()["versions"][v["preview"]]]
    )
    for route in (
        f"sources/{src['id']}",
        f"versions/{finals[0]['preview']}",
        f"versions/{finals[0]['id']}",
    ):
        response = w.client.get(f"{route}/frames/0", params={"project": w.p})
        assert json.loads(response.headers["X-Frame"])["content_rectangle"] == [0, 15, 160, 90]
    for sid in ids[2:]:
        w.send(strip, dict(action="original", target=sid))
    w.send(path + "/exports", status=409)
    w.send(
        path + "/reviews",
        dict(decisions=[dict(**bind(v), accept=True, stage="final") for v in finals]),
    )
    for table, key in (
        ("plans", finals[0]["plan"]),
        ("authorizations", batch["plan"]["id"]),
        ("versions", finals[0]["preview"]),
    ):
        incomplete = w.read()
        del incomplete[table][key]
        with pytest.raises(Problem) as e:
            domain.selections(incomplete)
        assert e.value.code == "artifact_missing"
    changed = w.read()
    changed["versions"][finals[0]["id"]]["artifact"] = "0" * 64
    with pytest.raises(Problem, match="exact candidate"):
        domain.selections(changed)
    print("G24 refused missing plan, authorization, preview and substituted final hash")
    w.send(path + "/exports")
    w.work()
    s = w.read()
    archive = verified(s["exports"][0]["artifact"])
    with ZipFile(archive) as z:
        z.extractall(tmp_path)
        assert (HOME / "owner").read_bytes().strip() not in z.read("provenance.json")
        assert str(HOME).encode() not in z.read("manifest.json")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    validate(tmp_path, manifest["cuts"], s["rate"])
    assert [c["version"] for c in manifest["cuts"]] == [sh["selection"] for sh in s["shots"]]
    assert (tmp_path / "shots" / ids[2] / versions[2]["id"] / "preview.webm").is_file()
    for line in (tmp_path / "checksums.sha256").read_text().splitlines():
        key, name = line.split("  ")
        assert checksum(tmp_path / name) == key
    assert probe(tmp_path / "delivery/sequence_prores.mov")["streams"][0]["profile"] == "HQ"
    assert probe(tmp_path / "delivery/sequence.mp4")["streams"][1]["codec_name"] == "aac"
    assert checksum(tmp_path / "provenance" / (src["id"] + ".timestamps.json")) == src["timestamps"]
    assert (
        probe(tmp_path / "shots" / ids[2] / versions[2]["id"] / "picture.mov")["streams"][0][
            "nb_frames"
        ]
        == "3"
    )
    assert checksum(verified(src["files"][0]["sha"])) == src["files"][0]["sha"]
    w.send("shots/" + ids[0] + "/annotations", {**note, "grade": {"exposure": 1}})
    w.send(path + "/final-plans", dict(previews=previews[:1]), 409)
    w.send(path + "/exports", status=409)
    print(
        "G24/G25 source",
        src["files"][0]["sha"],
        "bundle",
        checksum(archive),
        "frames",
        manifest["frames"],
        "samples",
        manifest["samples"],
    )


def test_G25_mixed_resolve_fixture(isolated, tmp_path):
    """Prepare the second G29 import. SDK/media checks, not a Resolve observation."""
    size, rate = [640, 360], "30000/1001"
    w = Workspace(size)
    flashes = (0, 8, 20, 23)
    pcm = np.zeros((boundary(24, rate), 2), "<i2")
    for frame in flashes:
        start = boundary(frame, rate)
        pcm[start : start + 32] = 24000
    wav(tmp_path / "clicks.wav", pcm.tobytes())

    def picture():
        for i in range(24):
            image = chart(i, size)
            if i in flashes:
                image[:32, :32] = 65535
            yield image

    a, b = tmp_path / "clicks.mov", tmp_path / "silent.mp4"
    encode(a, picture(), size, rate, 24, tmp_path / "clicks.wav")
    encode(b, (chart(i, size, offset=32) for i in range(24)), size, rate, 24)
    for path in (a, b):
        body = dict(name=path.name, bytes=path.stat().st_size)
        key = w.send(w.route + "/uploads", body)["resource_id"]
        response = w.client.put(
            f"uploads/{key}/content",
            params={"project": w.p},
            content=path.read_bytes(),
            headers={"Idempotency-Key": uid()},
        )
        assert response.status_code == 200
        # The ProRes bitstream carries Rec.709 metadata but no decoded range flag.
        color = "bt709-limited" if path == a else "tags"
        w.send(f"uploads/{key}/complete", dict(sha=checksum(path), kind="video", color=color))
        w.work()

    strip = w.route + "/timeline-revisions"
    first, silent = w.read()["shots"]
    w.send(strip, dict(action="insert", target=first["source"]))
    repeat = w.read()["shots"][-1]["id"]
    w.send(strip, dict(action="move", target=first["id"], index=2))
    w.send(strip, dict(action="move", target=repeat, index=0))
    w.send(strip, dict(action="original", target=first["id"]))
    w.send(f"shots/{first['id']}/lock", {"locked": True})
    for sid, start, end in [(repeat, 8, 21), (silent["id"], 2, 19)]:
        w.send(strip, dict(action="trim", target=sid, start=start, end=end))
        w.send(
            f"shots/{sid}/annotations",
            dict(
                primitive="deterministic",
                text="Warm grade",
                grade={"warmth": 0.5},
                start=0,
                end=end - start,
                anchor=0,
            ),
        )
    targets = [repeat, silent["id"]]
    for stage in ("preview", "final"):
        w.run(w.plan(targets, final=stage == "final"))
        w.work(2)
        targets = [bind(v) for v in w.read()["versions"].values() if v["stage"] == stage]
        decisions = [dict(**v, stage=stage, accept=True) for v in targets]
        assert not w.send(w.route + "/reviews", dict(decisions=decisions))["conflicts"]
    w.send(w.route + "/exports")
    w.work()
    s = w.read()
    assert s["shots"][-1]["locked"]
    archive = s["exports"][0]["artifact"]
    original, moved = tmp_path / "export", tmp_path / "relocated"
    with ZipFile(verified(archive)) as z:
        z.extractall(original)
    original.rename(moved)
    manifest = json.loads((moved / "manifest.json").read_text())
    cuts = manifest["cuts"]
    validate(moved, cuts, rate)
    assert [c["shot"] for c in cuts] == [repeat, silent["id"], first["id"]]
    assert [c["source_range"] for c in cuts] == [[8, 21], [2, 19], [0, 24]]
    assert [c["timeline_start"] for c in cuts] == [0, 13, 30]
    assert [c["version"] for c in cuts] == [sh["selection"] for sh in s["shots"]]
    assert {c["version"] for c in cuts[:2]} == {v["version"] for v in targets}
    assert cuts[2]["version"] == "original"
    observed = []
    for cut in cuts:
        movie = moved / cut["path"]
        assert checksum(movie) == cut["baked"]
        with codec(["-i", movie, "-vf", "crop=8:8:8:8,format=gray", "-f", "rawvideo", "-"]) as pipe:
            patch = np.frombuffer(pipe.read(), np.uint8).reshape(-1, 64)
        assert len(patch) == cut["frames"]
        observed.extend(np.flatnonzero(patch.mean(axis=1) > 220) + cut["timeline_start"])
    assert observed == [0, 12, 30, 38, 50, 53]
    with wave.open(str(moved / "audio/sequence.wav")) as audio:
        actual = np.frombuffer(audio.readframes(audio.getnframes()), "<i2").reshape(-1, 2)
    # B(8)..B(21) of A, B(30)-B(13) samples of silence, then all of A.
    expected = np.concatenate((pcm[12813:33634], np.zeros((27227, 2), "<i2"), pcm))
    assert np.array_equal(actual, expected)
    print("G25 mixed-source ZIP", archive, "54 frames, 86486 samples; G29 needs Resolve")


def test_G20_G21_G22(isolated):
    w = Workspace()
    with db.engine.begin() as c:
        db.sql(c, "UPDATE projects SET cap=100 WHERE id=:p", p=w.p)

    def submit(_):
        try:
            with db.engine.begin() as c:
                return db.enqueue(c, w.p, "fault", {}, 70)
        except Problem as e:
            return e.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(submit, range(2)))
        assert outcomes.count("budget_exceeded") == 1
        claimed = list(filter(None, pool.map(db.claim, ["a", "b"])))
    assert len(claimed) == 1
    j = claimed[0]
    db.submission_intent(j)

    def expire():
        with db.engine.begin() as c:
            db.sql(c, "UPDATE jobs SET expires=now()-interval '1 minute'")

    expire()
    db.engine.dispose()
    assert not db.claim("new") and not db.claim("retry")
    w.send("jobs/" + j["id"] + "/cancel")
    funds = w.read()["budget"]
    assert funds["unresolved"] == 70 and funds["reserved"] == 0 and funds["available"] == 30
    assert w.read()["jobs"][0]["state"] == "submission_unknown"
    w.send("jobs/" + j["id"] + "/reconcile", dict(receipt_sha="f" * 64))
    db.engine.dispose()
    assert w.read()["jobs"][0]["state"] == "submitted" and not db.claim("no-resubmit")
    assert w.read()["budget"]["unresolved"] == 70
    w.send("jobs/" + j["id"] + "/reconcile", dict(receipt_sha="a" * 64, settled_micros=55), 409)
    for _ in range(2):
        w.send("jobs/" + j["id"] + "/reconcile", dict(receipt_sha="f" * 64, settled_micros=55))
    assert w.read()["budget"]["spent"] == 55 and w.read()["budget"]["available"] == 45
    assert not worker.promote(j, {"late": True})
    with db.engine.begin() as c:
        job = db.enqueue(c, w.p, "ingest", {})
    old = db.claim("old")
    expire()
    current = db.claim("current")
    assert current["fence"] > old["fence"] and not worker.promote(old, {"late": True})
    w.send("jobs/" + job + "/cancel")
    assert worker.promote(current, {"late": True}) and not w.read()["shots"]
    assert w.read()["jobs"][0]["state"] == "canceled"
    w.send(w.route + "/demo")
    w.send("jobs/" + w.read()["jobs"][0]["id"] + "/cancel")
    assert not db.claim("canceled")


def test_G20_quote_and_rollback(isolated, monkeypatch):
    w = Workspace()
    w.send(w.route + "/demo")
    w.work()
    sh = w.read()["shots"][0]
    w.send(
        "shots/" + sh["id"] + "/annotations",
        dict(text="Lift", start=0, end=1, anchor=0, primitive="deterministic"),
    )
    bundle = w.plan([sh["id"]])
    monkeypatch.setattr(domain, "time", lambda: bundle["quote"]["expires"])
    assert w.run(bundle, 409)["code"] == "quote_expired"
    monkeypatch.setattr(domain, "TARIFF", "different")
    assert w.run(bundle, 409)["code"] == "approval_stale"
    with pytest.raises(Problem), db.engine.begin() as c:
        db.enqueue(c, w.p, "local", {})
        db.enqueue(c, w.p, "paid", {}, 1)
    assert len(w.read()["jobs"]) == 1 and not w.read()["authorizations"]


def test_G30(isolated, caplog):
    w = Workspace()
    assert TestClient(app, base_url=ORIGIN).get("/api/v1/projects").status_code == 403
    assert w.client.get(w.route, headers={"origin": "https://example.org"}).status_code == 403
    x = w.send(w.route + "/uploads", dict(name="foo.mov", bytes=1))["resource_id"]
    other = Workspace()
    url = f"uploads/{x}/content"
    for p, status in [(other.p, 404), (w.p, 413)]:
        r = w.client.put(
            url, params={"project": p}, content=b"12", headers={"Idempotency-Key": uid()}
        )
        assert r.status_code == status
    assert (
        w.client.patch(
            w.route,
            headers={"If-Match": str(w.read()["revision"]), "Idempotency-Key": uid()},
            json={"external_processing_enabled": True},
        ).status_code
        == 403
    )
    receipt = w.client.put(
        url, params={"project": w.p}, content=b"x", headers={"Idempotency-Key": uid()}
    )
    w.send(f"uploads/{x}/complete", dict(sha=receipt.json()["resource_id"], kind="video"))
    assert worker.run_one("corrupt-input")
    failed = w.read()["jobs"][0]
    assert failed["state"] == "failed" and failed["error"]["code"] == "unsupported_media"
    output = caplog.text + json.dumps(failed)
    assert (HOME / "owner").read_text().strip() not in output and str(HOME) not in output
    print("G30 rejected cross-project and oversized uploads; malformed input:", failed["error"])
    w.send(w.route + "/demo")
    w.work()
    (source,) = w.read()["sources"].values()
    for route in [f"sources/{source['id']}/frames/0", f"artifacts/{source['artifact']}"]:
        assert w.client.get(route, params={"project": other.p}).status_code == 404
        assert w.client.get(route, params={"project": w.p}).status_code == 200
    w.send(w.route + "/timeline-revisions", dict(action="insert", target=source["id"]))
    first, second = w.read()["shots"]
    w.send(
        f"shots/{second['id']}/annotations",
        dict(text="Match", primitive="global_restyle", start=1, end=3, anchor=2),
    )
    w.send(w.route + "/timeline-revisions", dict(action="move", target=second["id"], index=0))
    w.send(w.route + "/timeline-revisions", dict(action="trim", target=first["id"], start=2, end=4))
    a, b = w.read()["shots"]
    assert (
        a["note"]
        and a["revision"] == second["revision"]
        and not b["note"]
        and b["revision"] != first["revision"]
    )


def test_G07_G09_G10_G17_matte_archive(isolated):
    w = Workspace()

    def upload(name, value):
        body = png(np.full((90, 160, 3), value, np.uint16))
        target = w.send(w.route + "/uploads", dict(name=name, bytes=len(body)))["resource_id"]
        response = w.client.put(
            f"uploads/{target}/content",
            params={"project": w.p},
            content=body,
            headers={"Idempotency-Key": uid()},
        )
        assert response.status_code == 200
        key = response.json()["resource_id"]
        assert verified(key).read_bytes() == body
        return target, key

    ref, key = upload("reference.png", 32000)
    w.send(f"uploads/{ref}/complete", dict(kind="reference", sha=key, color="srgb"))
    w.work()
    asset = next(iter(w.read()["assets"]))
    look = dict(references=[dict(id=asset, role="palette")], intent="Warm light", preserve="Faces")
    w.send(w.route + "/look-bibles", look)
    images = [upload(f"frame_{i:04}.png", v) for i, v in enumerate([0, 0, 65535])]
    first, key = images[0]
    request = dict(kind="sequence", color="srgb", png_rate="24", others=[k for k, _ in images[1:]])
    w.send(f"uploads/{first}/complete", dict(**request, sha="0" * 64), 422)
    w.send(f"uploads/{first}/complete", dict(**request, sha=key))
    w.work()
    s = w.read()
    (sh,) = s["shots"]
    assert sh["end"] == 4 and s["sources"][sh["source"]]["cuts"] == [3]
    sid = sh["id"]
    route = f"shots/{sid}/annotations"
    w.send(
        route, dict(text="Match reference", primitive="global_restyle", start=0, anchor=0, end=4)
    )
    old = w.plan([sid])["plan"]["operations"][0]
    w.send(w.route + "/look-bibles", {**look, "intent": "Cold light"})
    new = w.plan([sid])["plan"]["operations"][0]
    assert old["binding"] != new["binding"] and old["look"]["intent"] == "Warm light"
    assert new["controls"] == ["depth", "edge"] and new["blockers"]
    points = [dict(x=x, y=y) for x, y in [(0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)]]
    note = dict(
        text="Repair sign",
        primitive="localized_edit",
        start=0,
        anchor=0,
        end=2,
        anchors=[dict(frame=0, points=points)],
        feather=2,
    )
    w.send(route, note)
    w.send(f"shots/{sid}/lock", dict(locked=True), 409)
    w.work()
    (partial,) = w.read()["masks"].values()
    assert partial["missing"] == 1

    def review(m, status):
        return w.send(
            "masks/" + m["id"] + "/reviews", dict(accept=True, support_sha=m["support_sha"]), status
        )

    assert review(partial, 409)["code"] == "mask_unreviewed"
    tracking = f"annotations/{partial['note']}/tracking-plans"
    request = dict(mask=partial["id"], support_sha=partial["support_sha"])
    assert w.send(tracking, {**request, "support_sha": "0" * 64}, 409)["code"] == "approval_stale"
    bound = w.send(route, {**note, "end": 1})["resource_id"]
    assert w.send(tracking, request, 409)["code"] == "approval_stale"
    w.work()
    assert review(partial, 409)["code"] == "approval_stale"
    complete = next(m for m in w.read()["masks"].values() if m["note"] == bound)
    review(complete, 200)
    plan = w.plan([sid])
    assert plan["plan"]["operations"][0]["review"]["accept"]
    w.run(plan, 409)
    strip = w.route + "/timeline-revisions"
    w.send(strip, dict(action="original", target=sid))
    w.send(w.route + "/exports")
    w.work()
    with ZipFile(verified(w.read()["exports"][0]["artifact"])) as archive:
        assert json.loads(archive.read("manifest.json"))["mattes"][0]["applied"] is False

        def matte(i):
            data = archive.read(f"mattes/{complete['id']}/frame_{i:06}.png")
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)

        assert matte(0)[32, 64] == 65535 and matte(0)[0, 0] == 0
        assert not any(matte(i).any() for i in [1, 2, 3])
    w.send(strip, dict(action="confirm", target=sid, cuts=[3]))
    shots = w.read()["shots"]
    assert [(sh["start"], sh["end"], sh["note"]) for sh in shots] == [(0, 3, None), (3, 4, None)]
    review(complete, 409)
    print(
        "G07/G10 two shots at 3; missing and stale support refused, accepted support",
        complete["support_sha"],
    )


def test_G10_support_at_boundaries():
    from baton.masks import inspect

    note = dict(
        id=uid(),
        sha=uid(),
        shot=uid(),
        parent_sha=uid(),
        start=1,
        end=7,
        anchors=[dict(frame=1)],
        dilation=2,
        feather=3,
    )
    planes = np.zeros((6, 90, 160), np.uint8)
    planes[[0, 2, 4], :28, :12] = 1
    planes[3, 60:, 140:] = 1
    planes[5] = 1
    tracking = dict(plan=uid(), profile=dict(max_area_ratio=3, max_centroid_shift=0.25))
    result = inspect(note, [160, 90], 8, [0, 15, 160, 60], tracked=planes, tracking=tracking)
    manifest = json.loads(verified(result["support_sha"]).read_bytes())
    frames = [cv2.imread(str(verified(k)), cv2.IMREAD_UNCHANGED) for k in manifest["frames"]]
    assert not any(frames[i].any() for i in [0, 2, 7])
    assert all(not a[:15].any() and not a[75:].any() for a in frames)
    # The outer Gaussian tap reaches past the two-pixel dilation at the picture edge.
    assert 0 < frames[1][15, 0] < frames[1][16, 0] == 65535
    assert 0 < frames[1][16, 14] < 65535
    assert "edge" in result["alerts"]["1"] and "absent" in result["alerts"]["2"]
    assert "reappeared" in result["alerts"]["3"] and "position jump" in result["alerts"]["4"]
    assert "whole picture" in result["alerts"]["6"] and result["blocked"] == [3, 4, 5, 6]


@pytest.mark.skipif(os.getenv("BATON_TEST_SAM") != "1", reason="requires admitted Atlas SAM")
def test_G10_G22_tracking_recovery(isolated, worker_root):
    w = Workspace((160, 120))
    w.send(w.route + "/demo")
    w.work()
    sid = w.read()["shots"][0]["id"]
    strip = w.route + "/timeline-revisions"
    w.send(strip, dict(action="trim", target=sid, start=2, end=14))
    route = f"shots/{sid}/annotations"
    w.send(
        route,
        dict(
            text="Lift",
            primitive="deterministic",
            start=0,
            anchor=0,
            end=12,
            grade=dict(exposure=0.5),
        ),
    )
    w.run(w.plan([sid]))
    w.work()
    (parent,) = w.read()["versions"].values()
    points = [dict(x=x / 160, y=y / 120) for x, y in [(14, 42), (50, 42), (50, 78), (14, 78)]]
    note = dict(
        text="Track the disk",
        primitive="localized_edit",
        parent=parent["id"],
        start=1,
        end=9,
        anchor=4,
        anchors=[dict(frame=4, points=points)],
        dilation=2,
        feather=3,
    )
    annotation = w.send(route, note)["resource_id"]
    w.work()
    (manual,) = w.read()["masks"].values()

    def prepare(m):
        receipt = w.send(
            f"annotations/{annotation}/tracking-plans",
            dict(mask=m["id"], support_sha=m["support_sha"]),
        )
        return w.read()["plans"][receipt["resource_id"]]

    plan = prepare(manual)
    other = prepare(manual)
    w.run(plan)
    w.run(plan, 409)
    assert w.run(other, 409)["code"] == "revision_conflict"
    first = db.claim("initial")
    result = worker.execute(first, worker_root)
    assert w.read()["shots"][0]["mask"] == manual["id"]
    # Lose the worker after recording its output but before advancing the active matte.
    with db.engine.begin() as c:
        db.sql(c, "UPDATE jobs SET expires=now()-interval '1 minute' WHERE id=:j", j=first["id"])
    second = db.claim("recovery")
    assert not worker.promote(first, result)
    recovered = worker.execute(second, worker_root)
    assert recovered == result and worker.promote(second, recovered)
    assert w.run(other, 409)["code"] == "approval_stale"
    manifest = json.loads(verified(result["support_sha"]).read_bytes())
    track = manifest["tracking"]
    keys = json.loads(verified(parent["canonical"]).read_bytes())["frames"]
    assert track["canonical_sha256"] == keys[1:9] and track["receipt"]["anchors"] == [3]
    assert manifest["rect"] == [0, 15, 160, 90] and manifest["parent"] == parent["canonical"]
    assert not result["missing"] and not result["blocked"]
    for i, key in enumerate(manifest["frames"]):
        alpha = cv2.imread(str(verified(key)), cv2.IMREAD_UNCHANGED)
        assert bool(alpha.any()) == (1 <= i < 9)
        assert not alpha[:15].any() and not alpha[105:].any()
    with db.engine.connect() as c:
        charge = db.sql(
            c, "SELECT amount FROM ledger WHERE job=:j AND kind='settled'", j=first["id"]
        ).scalar_one()
        assert charge == 0
    stale = prepare(result)
    w.send(f"masks/{result['id']}/reviews", dict(accept=True, support_sha=result["support_sha"]))
    assert w.run(stale, 409)["code"] == "approval_stale"
    w.run(prepare(result))
    attempt = db.claim("canceled")
    work = worker_root / "second"
    work.mkdir()
    late = worker.execute(attempt, work)
    w.send("jobs/" + attempt["id"] + "/cancel")
    assert worker.promote(attempt, late)
    state = w.read()
    assert state["jobs"][0]["state"] == "canceled" and late["id"] not in state["masks"]
    assert state["shots"][0]["mask"] == result["id"] and not state["budget"]["reserved"]
    print("G10 recovered", first["id"], result["support_sha"], "late cancel", attempt["id"])


@pytest.fixture
def worker_root():
    with TemporaryDirectory(dir=SCRATCH) as path:
        yield Path(path)


def test_G14_G22_G23_process_loss(isolated, worker_root):
    w = Workspace()
    w.send(w.route + "/demo")
    w.work()
    sh = w.read()["shots"][0]
    w.send(w.route + "/timeline-revisions", dict(action="trim", target=sh["id"], start=7, end=10))
    w.send(
        "shots/" + sh["id"] + "/annotations",
        dict(text="Retain color", primitive="deterministic", start=0, anchor=0, end=3),
    )
    w.run(w.plan([sh["id"]]))
    # The child has its own connection and dies after publishing bytes but before promotion.
    script = """import os,sys,json
from pathlib import Path
from baton import db, worker
j=db.claim('before-crash')
result=worker.execute(j,Path(sys.argv[1]))
print(json.dumps(result),flush=True)
os._exit(73)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(worker_root)],
        env={**os.environ, "PGOPTIONS": "-c search_path=" + isolated},
        capture_output=True,
        timeout=10,
    )
    assert proc.returncode == 73, proc.stderr
    result = json.loads(proc.stdout)
    verified(result["artifact"])
    assert not w.read()["versions"]
    with db.engine.begin() as c:
        db.sql(c, "UPDATE jobs SET expires=now()-interval '1 minute' WHERE state='running_local'")
    db.engine.dispose()
    w.work()
    state = w.read()
    (version,) = state["versions"].values()
    src = state["sources"][sh["source"]]
    assert version["canonical"] == result["canonical"]
    assert (
        json.loads(verified(version["canonical"]).read_bytes())["frames"]
        == json.loads(verified(src["canonical"]).read_bytes())["frames"][7:10]
    )
    w.send(
        w.route + "/reviews", dict(decisions=[dict(**bind(version), accept=True, stage="preview")])
    )
    w.run(w.plan([bind(version)], True))
    attempt = db.claim("late")
    finaldir = worker_root / "late"
    finaldir.mkdir()
    final = worker.execute(attempt, finaldir)
    w.send("jobs/" + attempt["id"] + "/cancel")
    assert w.read()["jobs"][0]["state"] == "cancel_requested"
    assert worker.promote(attempt, final)
    db.engine.dispose()
    state = w.read()
    assert (
        state["versions"][final["id"]]["canceled"] and state["shots"][0]["preview"] == version["id"]
    )
    assert not state["shots"][0]["selection"]
    w.send(w.route + "/exports", status=409)
    print(
        "G14/G22/G23 crash before promotion, identical canonical retry",
        version["canonical"],
        "late final retained but not selected",
    )


def test_api_selected_only_lineage_brief_and_waveform(isolated, tmp_path):
    w = Workspace((160, 90))
    w.send(w.route + "/demo")
    w.work()
    s = w.read()
    src = next(iter(s["sources"].values()))
    sh = s["shots"][0]

    # Streamed waveform endpoint
    wf_resp = w.client.get(f"sources/{src["id"]}/waveform", params={"project": w.p, "buckets": 16})
    assert wf_resp.status_code == 200
    assert len(wf_resp.json()["peaks"]) == 16

    # Lineage import + read endpoint
    lin_payload = {
        "studio_shot_id": "api_ep01_sh001",
        "characters": [
            {
                "character_id": "char-01",
                "revision_id": "2",
                "asset_sha256": "a" * 64,
                "identity_constraints": {"palette": "warm"},
                "reference_hashes": ["b" * 64],
            }
        ],
        "audio_manifests": [{"id": "aud-1", "sha256": "c" * 64, "sample_rate": 48000}],
    }
    w.send(w.route + "/lineage", lin_payload)
    lin_get = w.client.get(w.route + "/lineage").json()
    assert lin_get["studio_shot_id"] == "api_ep01_sh001"
    sealed = lin_get["upstream_sha256"]

    # Studio brief import + export endpoint (1-based inclusive)
    brief_in = {
        "id": "api_ep01_sh001",
        "rate": "30000/1001",
        "shots": [{"studio_shot_id": "api_ep01_sh001", "frameRange": [1, 12]}],
        "markers": [{"frame_1based": 3, "name": "beat_a", "color": "CYAN"}],
    }
    w.send(w.route + "/studio-brief", brief_in)
    brief_out = w.client.get(w.route + "/studio-brief").json()
    assert brief_out["shots"][0]["source_range_1based_inclusive"] == [1, sh["end"]]
    assert brief_out["markers"][0]["name"] == "beat_a"

    # Trim, select original, and trigger selected_only export through API + worker
    w.send(w.route + "/timeline-revisions", {"action": "trim", "target": sh["id"], "start": 2, "end": 10})
    w.send(w.route + "/timeline-revisions", {"action": "original", "target": sh["id"]})
    w.send(
        w.route + "/exports",
        {
            "mode": "selected_only",
            "formats": ["hevc", "png_sequence", "wav", "otio", "edl"],
            "hevc_bit_depth": 10,
            "frame_origin": 1,
        },
    )
    w.work()
    s2 = w.read()
    exp = s2["exports"][-1]
    assert exp["mode"] == "selected_only"
    archive = verified(exp["artifact"])
    with ZipFile(archive) as z:
        names = set(z.namelist())
        assert "handoff-manifest.json" in names
        assert "timeline.otio" in names
        assert "timeline.edl" in names
        assert "delivery/sequence_hevc.mp4" in names
        assert "provenance.json" not in names
        assert not any(n.endswith(".webm") for n in names)
        hm = json.loads(z.read("handoff-manifest.json"))
    assert hm["mode"] == "selected_only"
    assert hm["studio_shot_id"] == "api_ep01_sh001"
    assert hm["frame_count"] == 8
    assert hm["upstream_lineage"]["upstream_sha256"] == sealed
    assert [d["kind"] for d in hm["upstream_lineage"]["edit_deltas"]] == ["trim", "original"]


def test_api_capabilities_keeps_generative_p2_disabled_by_default(isolated):
    w = Workspace((160, 90))
    resp = w.client.get("capabilities")
    assert resp.status_code == 200, resp.text
    caps = resp.json()
    assert "localized_edit" in caps["unavailable"]
    assert "global_restyle" in caps["unavailable"]
    assert caps["external"] is False
    profiles = caps["generative_profiles"]
    assert set(profiles) == {
        "wan21_vace_1_3b_localized_replace",
        "wan21_vace_1_3b_localized_remove",
        "wan21_vace_1_3b_global_restyle",
    }
    assert all(p["enabled"] is False for p in profiles.values())
    assert all(p["shift"] == 16.0 for p in profiles.values())
