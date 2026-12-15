import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowDownToLine,
  ArrowLeft,
  ArrowRight,
  Check,
  ChevronRight,
  Clapperboard,
  FolderOpen,
  Layers,
  Lock,
  LockOpen,
  Plus,
  Scissors,
  Upload,
  X,
} from "lucide-react";
import {
  base,
  binding,
  importFiles,
  media,
  money,
  request,
  send,
  still,
  timecode,
  type Bundle,
  type DTO,
  type Note,
  type Project,
  type Shot,
  type Take,
} from "./client";
import { Viewer } from "./Viewer";
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "./style.css";

const rates = ["24", "25", "30", "50", "60", "24000/1001", "30000/1001", "60000/1001"];
const ongoing = (j: Project["jobs"][number]) => !["succeeded", "failed", "canceled"].includes(j.state);
const serial = (n: number) => String(n + 1).padStart(2, "0");
function Dialog({ title, children, close }: { title: string; children: ReactNode; close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog ref={ref} onCancel={close}>
      <div className="row">
        <h2>{title}</h2>
        <span className="flex" />
        <button aria-label="Close" onClick={close}>
          <X />
        </button>
      </div>
      {children}
    </dialog>
  );
}
function Start({ open }: { open: (id: string) => void }) {
  const [projects, set] = useState<{ name: string; id: string }[]>([]),
    [auth, ok] = useState(false),
    [error, report] = useState("");
  const [name, rename] = useState(""),
    [rate, setRate] = useState("24"),
    [size, resize] = useState("1920×1080");
  async function load() {
    const items = await request<typeof projects>("projects");
    set(items);
    ok(true);
    report("");
  }
  useEffect(() => {
    load().catch(() => ok(false));
  }, []);
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    try {
      if (!auth) {
        const token = new FormData(e.currentTarget).get("token");
        await request("session", { headers: { Authorization: `Bearer ${token}` } });
        await load();
        return;
      }
      const r = await send("projects", { name, rate, size: size.split("×").map(Number) });
      open(r.resource_id);
    } catch (error) {
      report(String(error));
    }
  }
  return (
    <main className="start">
      <div className="welcome">
        <div className="row">
          <strong className="brand">Baton</strong>
          <small>Local finishing workspace</small>
        </div>
        <form className="stack" onSubmit={submit}>
          {auth ? (
            <>
              {projects.length > 0 && (
                <>
                  <h2>Recent projects</h2>
                  {projects.map((p) => (
                    <button type="button" className="project" key={p.id} onClick={() => open(p.id)}>
                      <FolderOpen />
                      {p.name}
                      <span className="flex" />
                      <ChevronRight />
                    </button>
                  ))}
                </>
              )}
              <h1>New project</h1>
              <label>
                Project name
                <input
                  autoFocus
                  required
                  value={name}
                  onChange={(e) => rename(e.target.value)}
                  placeholder="Untitled sequence"
                />
              </label>
              <div className="pair">
                <label>
                  Canvas
                  <select value={size} onChange={(e) => resize(e.target.value)}>
                    {["1920×1080", "1080×1920", "1280×720", "854×480", "832×480", "1080×1080"].map((x) => (
                      <option key={x}>{x}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Frames per second
                  <select value={rate} onChange={(e) => setRate(e.target.value)}>
                    {rates.map((x) => (
                      <option key={x}>{x}</option>
                    ))}
                  </select>
                </label>
              </div>
              <small>Rec. 709 SDR · 180 seconds maximum. Format stays fixed after creation.</small>
              <button className="primary">
                <Plus />
                Create project
              </button>
            </>
          ) : (
            <>
              <h1>Open workspace</h1>
              <p>Enter the owner key from the file shown at startup. Media stays on this machine.</p>
              <label>
                Owner key
                <input autoFocus type="password" name="token" autoComplete="current-password" required />
              </label>
              <button className="primary">Connect</button>
            </>
          )}
          {error && <p role="alert">{error}</p>}
        </form>
      </div>
    </main>
  );
}

function emptyNote(s: Shot): Note {
  return {
    text: "",
    primitive: "deterministic",
    start: 0,
    end: s.end - s.start,
    anchor: 0,
    grade: { exposure: 0, contrast: 1, pivot: 0.5, warmth: 0, strength: 1 },
    anchors: [],
    feather: 0,
    dilation: 0,
  };
}
function fromNote(n: Note): Note {
  return {
    text: n.text,
    primitive: n.primitive,
    start: n.start,
    end: n.end,
    anchor: n.anchor,
    anchors: n.anchors,
    grade: n.grade,
    feather: n.feather,
    dilation: n.dilation,
    reference: n.reference,
    parent: n.parent,
  };
}
type Action = (path: string, data?: object) => Promise<DTO["Receipt"]>;
type Run = (work: () => Promise<unknown>) => void;
function Import({
  p,
  run,
  close,
  message,
  reference,
}: {
  p: Project;
  run: Run;
  close: () => void;
  message: (s: string) => void;
  reference: boolean;
}) {
  const [kind, as] = useState<DTO["Complete"]["kind"]>(reference ? "reference" : "video"),
    [color, interpret] = useState<DTO["Complete"]["color"]>("tags"),
    [flatten, bg] = useState<DTO["Complete"]["flatten"]>(null);
  const [rate, setRate] = useState<DTO["Complete"]["png_rate"]>(null),
    [audio, setAudio] = useState(""),
    [files, select] = useState<File[]>([]);
  function choose(input: FileList | null) {
    select(
      Array.from(input ?? []).sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true })),
    );
  }
  return (
    <Dialog title="Import media" close={close}>
      <div className="stack">
        <label>
          Import as
          <select
            value={kind}
            onChange={(e) => {
              as(e.target.value as typeof kind);
              select([]);
            }}
          >
            <option value="video">Video clips · MP4 / MOV</option>
            <option value="sequence">Numbered PNG sequence</option>
            <option value="reference">Look reference · sRGB</option>
            <option value="lut">3D LUT · .cube</option>
          </select>
        </label>
        <label
          className="drop"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            choose(e.dataTransfer.files);
          }}
        >
          <Upload />
          Drop files or browse
          <input key={kind} type="file" multiple onChange={(e) => choose(e.target.files)} />
        </label>
        {files.length > 0 && (
          <small>
            {files.length} selected · {files[0].name} {files.length > 1 && `… ${files.at(-1)?.name}`}
          </small>
        )}
        {kind === "video" && (
          <>
            <label>
              SDR interpretation
              <select value={color} onChange={(e) => interpret(e.target.value as typeof color)}>
                <option value="tags">Read Rec. 709 tags</option>
                <option value="bt709-limited">Confirm Rec. 709 · limited</option>
                <option value="bt709-full">Confirm Rec. 709 · full</option>
              </select>
            </label>
            <label>
              Audio stream index (optional)
              <input type="number" min="0" value={audio} onChange={(e) => setAudio(e.target.value)} />
            </label>
          </>
        )}
        {kind === "sequence" && (
          <label>
            PNG rate · sRGB
            <select value={rate ?? ""} onChange={(e) => setRate(e.target.value as typeof rate)}>
              <option value="">Choose rate</option>
              {rates.map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </label>
        )}
        {(kind === "sequence" || kind === "reference") && (
          <label>
            Transparency
            <select
              value={flatten ?? ""}
              onChange={(e) => bg((e.target.value || null) as typeof flatten)}
            >
              <option value="">Reject alpha</option>
              <option value="black">Flatten on black</option>
              <option value="white">Flatten on white</option>
            </select>
          </label>
        )}
        <button
          className="primary"
          disabled={!files.length || (kind === "sequence" && !rate)}
          onClick={() =>
            run(async () => {
              close();
              for (const group of kind === "sequence" ? [files] : files.map((f) => [f]))
                await importFiles(
                  p,
                  group,
                  {
                    kind,
                    color: kind === "video" ? color : "srgb",
                    flatten,
                    png_rate: rate,
                    audio_stream: audio ? +audio : null,
                  },
                  message,
                );
            })
          }
        >
          Import {files.length || ""}
        </button>
      </div>
    </Dialog>
  );
}

function Look({ p, run, act, add }: { p: Project; run: Run; act: Action; add: () => void }) {
  const latest = p.looks.at(-1);
  const [refs, pin] = useState<DTO["Reference"][]>(
    latest?.references.map(({ id, role }) => ({ id, role })) ?? [],
  );
  const [intent, aim] = useState(latest?.intent ?? ""),
    [preserve, keep] = useState(latest?.preserve ?? "");
  return (
    <div className="stack">
      <h2>Look Bible · r{p.looks.length}</h2>
      <small>Pin one to three stills. New revisions invalidate affected restyles.</small>
      {Object.values(p.assets)
        .filter((a) => a.kind === "reference")
        .map((a) => {
          const r = refs.find((r) => r.id === a.id);
          return (
            <div key={a.id} className="row">
              <img className="ref" src={media(p, a.image)} alt={a.name} />
              <button
                disabled={!r && refs.length === 3}
                aria-pressed={!!r}
                onClick={() =>
                  pin(r ? refs.filter((v) => v !== r) : [...refs, { id: a.id, role: "overall" }])
                }
              >
                {r ? "Pinned" : "Pin"}
              </button>
              {r && (
                <select
                  aria-label="Reference role"
                  value={r.role}
                  onChange={(e) =>
                    pin(refs.map((v) => (v === r ? { ...v, role: e.target.value as typeof r.role } : v)))
                  }
                >
                  {["overall", "palette", "texture", "lighting"].map((k) => (
                    <option key={k}>{k}</option>
                  ))}
                </select>
              )}
            </div>
          );
        })}
      <button onClick={add}>
        <Upload />
        Import reference
      </button>
      <label>
        Visual intent
        <textarea value={intent} onChange={(e) => aim(e.target.value)} />
      </label>
      <label>
        Preserve
        <textarea value={preserve} onChange={(e) => keep(e.target.value)} />
      </label>
      <button
        className="primary"
        disabled={!refs.length || !intent || !preserve}
        onClick={() =>
          run(() => act(`projects/${p.id}/look-bibles`, { references: refs, intent, preserve }))
        }
      >
        Pin revision
      </button>
    </div>
  );
}

function PlanView({
  p,
  b,
  run,
  act,
  close,
  authorized,
}: {
  p: Project;
  b: Bundle;
  run: Run;
  act: Action;
  close: () => void;
  authorized: () => void;
}) {
  const { plan, quote } = b;
  const tracking = plan.stage === "tracking";
  return (
    <Dialog title={tracking ? "Tracking plan" : plan.stage === "preview" ? "Preview plan" : "Finish accepted"} close={close}>
      <div className="stack">
        <small>
          Local only · {plan.view.join("×")} → {p.size.join("×")} delivery · {p.rate} fps
        </small>
        {plan.operations.map((o) => (
          <div className="operation" key={o.id}>
            <b>
              Shot {serial(p.shots.findIndex((s) => s.id === o.shot))} · {o.primitive.replace("_", " ")}
            </b>
            <p>
              {o.note.text} · [{o.note.start}, {o.note.end})
            </p>
            {tracking ? (
              <small>
                SAM 2.1 Hiera small · Atlas GPU · {o.note.anchors?.length} anchors ·
                {" "}{o.note.dilation}px dilation · {o.note.feather}px feather
              </small>
            ) : o.windows ? (
              <small>
                {o.windows.length} proposed windows · {o.controls?.join(" + ") ?? "tracked mask"} ·
                native size unverified
              </small>
            ) : (
              <small>
                Exposure {o.note.grade.exposure} EV · contrast {o.note.grade.contrast} · warmth{" "}
                {o.note.grade.warmth} · {o.note.grade.lut ? "3D LUT" : "no LUT"}
              </small>
            )}
            {o.blockers.map((reason) => (
              <p role="alert" key={reason}>
                {reason}
              </p>
            ))}
          </div>
        ))}
        {plan.excluded.length > 0 && <p>{plan.excluded.length} locked shots excluded</p>}
        <p>
          {plan.blocked
            ? "Cost unknown · submission blocked"
            : "Estimate $0.00 · reserve $0.00 · local compute time not measured"}
        </p>
        <small>
          Valid until {new Date(quote.expires * 1000).toLocaleTimeString()} ·{" "}
          {tracking
            ? "Up to 90 seconds of GPU time. Inspect the new matte before approval. No picture generation."
            : plan.stage === "final"
            ? "Reuses approved canonical pixels. Review each new encode."
            : "Creative review only. Finals need separate authorization."}
        </small>
        <details>
          <summary>Inputs and hashes</summary>
          <pre>{JSON.stringify(b, null, 2)}</pre>
        </details>
        <button
          className="primary"
          disabled={plan.blocked || !!p.authorizations[plan.id]}
          onClick={() =>
            run(async () => {
              await act(`plans/${plan.id}/authorizations`, {
                plan_sha: plan.sha,
                quote_sha: quote.sha,
                spend_limit: 0,
              });
              if (!tracking) authorized();
              close();
            })
          }
        >
          {tracking ? "Run tracking" : plan.stage === "preview" ? "Run previews" : "Render final candidates"}
        </button>
      </div>
    </Dialog>
  );
}

function App() {
  const [id, open] = useState(location.hash.slice(1)),
    [data, update] = useState<Project>(),
    [error, report] = useState(""),
    [busy, message] = useState("");
  const [worker, online] = useState(false);
  const [tracking, setTracking] = useState(false);
  const latest = useRef(0);
  async function refresh() {
    if (!id) return;
    const ticket = ++latest.current;
    const [p, c] = await Promise.all([
      request<Project>("projects/" + id),
      request<{ worker: boolean; tracking: boolean }>("capabilities"),
    ]);
    if (ticket === latest.current) {
      update(p);
      online(c.worker);
      setTracking(c.tracking);
    }
  }
  useEffect(() => {
    if (!id) return;
    let pending: number | undefined;
    const reload = () =>
      refresh().catch((e) => {
        report(String(e));
        if (String(e).includes("owner key")) open("");
      });
    reload();
    const stream = new EventSource(`${base}projects/${id}/events`);
    stream.onmessage = () => {
      clearTimeout(pending);
      pending = window.setTimeout(reload, 60);
    };
    const timer = setInterval(reload, 5000);
    return () => {
      latest.current++;
      stream.close();
      clearInterval(timer);
      clearTimeout(pending);
    };
  }, [id]);
  function navigate(to: string) {
    location.hash = to;
    update(undefined);
    open(to);
    report("");
  }
  useEffect(() => {
    const back = () => open(location.hash.slice(1));
    window.addEventListener("hashchange", back);
    return () => window.removeEventListener("hashchange", back);
  }, []);
  const run: Run = async (work) => {
    if (busy) return;
    message("Saving…");
    report("");
    try {
      await work();
    } catch (e) {
      report(String(e));
    } finally {
      message("");
      refresh().catch((e) => report(String(e)));
    }
  };
  if (!id) return <Start open={navigate} />;
  if (!data || data.id !== id)
    return (
      <main className="start">
        {error ? <button onClick={() => navigate("")}>{error} · Projects</button> : "Loading project…"}
      </main>
    );
  return (
    <>
      <Workspace
        key={id}
        p={data}
        exit={() => navigate("")}
        run={run}
        message={message}
        worker={worker}
        tracking={tracking}
      />
      {(busy || error) && (
        <div className="toast" role="status">
          {busy || error}
          {error && (
            <button onClick={() => report("")}>
              <X />
            </button>
          )}
        </div>
      )}
    </>
  );
}

function Workspace({
  p,
  exit,
  run,
  message,
  worker,
  tracking,
}: {
  p: Project;
  exit: () => void;
  run: Run;
  message: (s: string) => void;
  worker: boolean;
  tracking: boolean;
}) {
  const [current, focus] = useState(""),
    [selected, select] = useState<string[]>([]),
    [frame, seek] = useState(0);
  const [panel, show] = useState("Note"),
    [dialog, modal] = useState(""),
    [planId, setPlan] = useState("");
  const [drafts, draft] = useState<Record<string, Note>>({}),
    [takeId, compare] = useState(""),
    [reason, comment] = useState("");
  const [waiting, waitFor] = useState("");
  const [reviewSet, check] = useState<string[]>([]);
  const s = p.shots.find((v) => v.id === current) ?? p.shots[0],
    src = s && p.sources[s.source];
  const position = p.shots.indexOf(s),
    count = s ? s.end - s.start : 0;
  const index = Math.min(frame, Math.max(0, count - 1));
  const mask =
    s?.note && !drafts[s.revision]
      ? s.mask
        ? p.masks[s.mask]
        : Object.values(p.masks).find((m) => m.note === s.note)
      : undefined;
  const maskReview = mask && p.reviews.findLast((r) => r.mask === mask.id);
  const note = s && (drafts[s.revision] ?? (s.note ? fromNote(p.notes[s.note]) : emptyNote(s)));
  const setNote = (n: Note) => draft({ ...drafts, [s.revision]: n });
  const takes = Object.values(p.versions)
    .filter((v) => v.shot === s?.id)
    .sort((a, b) => b.created.localeCompare(a.created));
  const take =
    panel === "Review"
      ? takes.find(
          (v) =>
            v.revision === s?.revision && (takeId ? v.id === takeId : !waiting || v.plan === waiting),
        )
      : undefined;
  // Pin the visible artifact. New results must not move an accept button to another take.
  useEffect(() => {
    if (take && !takeId) {
      compare(take.id);
      waitFor("");
    }
  }, [take?.id, takeId]);
  const path = `projects/${p.id}`;
  const act: Action = (route, body) => send(route, body, p);
  const strip = (action: string, data?: object) =>
    run(async () => {
      await act(path + "/timeline-revisions", { target: s.id, action, ...data });
      seek(0);
      select([]);
      compare("");
      waitFor("");
    });
  const choose = (sh: Shot) => {
    focus(sh.id);
    seek(0);
    compare("");
    waitFor("");
    comment("");
  };
  const group = p.shots.filter((sh) => (selected.length ? selected.includes(sh.id) : sh === s));
  const accepted = group
    .filter((sh) => sh.preview && !sh.locked)
    .map((sh) => binding(p.versions[sh.preview!]));
  const total = p.shots.reduce((a, b) => a + b.end - b.start, 0);
  const active = p.jobs.filter(ongoing),
    failed = p.jobs.filter((j) => j.error);
  const refs = Object.values(p.assets).filter((a) => a.kind === "reference");
  const last = p.exports.at(-1);
  const save = () =>
    run(async () => {
      const targets = group.filter((sh) => !sh.locked);
      if (targets.length === 1 && targets[0] === s) await act(`shots/${s.id}/annotations`, note);
      else await act(path + "/annotations", { shots: targets.map((sh) => sh.id), note });
      draft((old) =>
        Object.fromEntries(
          Object.entries(old).filter(([k]) => !targets.some((sh) => sh.revision === k)),
        ),
      );
    });
  function review(accept: boolean, list: Take[]) {
    run(async () => {
      await act(path + "/reviews", {
        decisions: list.map((v) => ({ ...binding(v), stage: v.stage, accept, reason })),
      });
      check([]);
      comment("");
    });
  }
  function build(final: boolean) {
    run(async () => {
      const r = await act(
        path + (final ? "/final-plans" : "/plans"),
        final ? { previews: accepted } : { shots: group.map((v) => v.id) },
      );
      setPlan(r.resource_id);
      show("Review");
    });
  }
  const status = (v: Take) => {
    const decision = p.reviews.findLast((r) => r.version === v.id);
    const op = p.plans[v.plan].plan.operations.find((o) => o.shot === s.id);
    if (v.canceled) return "Canceled";
    if (
      v.revision !== s.revision ||
      op?.note.id !== s.note ||
      (v.stage === "final" && s.preview !== v.preview)
    )
      return "Stale";
    return decision ? (decision.accept ? "Accepted" : "Rejected") : "Ready";
  };
  const reviewItems = reviewSet.map((k) => p.versions[k]).filter(Boolean);
  return (
    <main className="workspace">
      <header className="row">
        <button onClick={exit} title="Projects">
          <FolderOpen />
          <strong className="brand">Baton</strong>
        </button>
        <strong className="name">{p.name}</strong>
        <small>
          {p.size.join("×")} · {p.rate} fps
        </small>
        <span className="flex" />
        <button onClick={() => modal("jobs")}>
          <Layers />
          {active.length
            ? `${active.length} active`
            : failed.length
              ? `${failed.length} failed`
              : worker
                ? "Worker ready"
                : "Offline"}{" "}
          · {money(p.budget.available)} available
        </button>
        {last && (
          <a href={media(p, last.artifact)} download title={`Download export r${last.revision}`}>
            <ArrowDownToLine /> ZIP
          </a>
        )}
        <button
          className="primary"
          disabled={!s || p.shots.some((v) => !v.selection)}
          onClick={() => modal("export")}
        >
          Export
        </button>
      </header>
      <div className="desk">
        {s ? (
          <Viewer
            key={s.revision + panel + (take?.id ?? "")}
            p={p}
            s={s}
            take={take}
            note={note}
            setNote={setNote}
            frame={index}
            seek={seek}
            editing={panel === "Note"}
            mask={panel === "Note" ? mask : undefined}
          />
        ) : (
          <section className="empty">
            <Clapperboard size={36} />
            <h1>Start the shot strip</h1>
            <p>Import a clip or numbered PNGs. Source audio travels with every cut.</p>
            <div className="row">
              <button className="primary" onClick={() => modal("import")}>
                <Upload />
                Import media
              </button>
              <button onClick={() => run(() => act(path + "/demo"))}>Try synthetic clip</button>
            </div>
            {p.jobs[0] && <p>{p.jobs[0].error?.message ?? p.jobs[0].stage}</p>}
          </section>
        )}
        <aside>
          <nav>
            {["Note", "Look Bible", "Review"].map((tab) => (
              <button key={tab} onClick={() => show(tab)} aria-pressed={panel === tab}>
                {tab}
              </button>
            ))}
          </nav>
          <div className="inspector">
            {panel === "Look Bible" ? (
              <Look p={p} run={run} act={act} add={() => modal("import")} />
            ) : !s ? (
              <div className="stack">
                <h2>Project format</h2>
                <p>
                  {p.size.join(" × ")} · {p.rate} fps
                  <br />
                  Rec. 709 SDR · 48 kHz stereo
                </p>
                <small>
                  Local grades and delivery. {tracking ? "SAM tracking available." : "Manual mattes only."}
                  {" "}Generation disabled.
                </small>
              </div>
            ) : panel === "Note" ? (
              <div className="stack">
                <div className="row">
                  <h2>Shot {serial(position)}</h2>
                  <span className="flex" />
                  <button
                    onClick={() => run(() => act("shots/" + s.id + "/lock", { locked: !s.locked }))}
                  >
                    {s.locked ? <Lock /> : <LockOpen />}
                    {s.locked ? "Unlock" : "Lock shot edits"}
                  </button>
                </div>
                <fieldset disabled={s.locked} className="stack">
                  <label>
                    Revision note
                    <textarea
                      value={note.text}
                      onChange={(e) => setNote({ ...note, text: e.target.value })}
                      placeholder="Describe one change"
                    />
                  </label>
                  <div className="pair">
                    {(["start", "end"] as const).map((k) => (
                      <label key={k}>
                        {k === "start" ? "In frame" : "Out · exclusive"}
                        <input
                          type="number"
                          min={0}
                          max={count}
                          value={note[k]}
                          onChange={(e) => setNote({ ...note, [k]: +e.target.value })}
                        />
                      </label>
                    ))}
                  </div>
                  <div className="row">
                    <button onClick={() => setNote({ ...note, anchor: index })}>
                      Anchor here · {note.anchor}
                    </button>
                    <small>{note.end - note.start} frames</small>
                  </div>
                  <label>
                    Operation
                    <select
                      value={note.primitive}
                      onChange={(e) =>
                        setNote({ ...note, primitive: e.target.value as Note["primitive"] })
                      }
                    >
                      <option value="deterministic">Deterministic grade</option>
                      <option value="localized_edit">Localized edit · matte only</option>
                      <option value="global_restyle">Global restyle · blocked</option>
                    </select>
                  </label>
                  {note.primitive === "deterministic" ? (
                    <>
                      <small>Only these controls change pixels. Text is a review note.</small>
                      {(["exposure", "contrast", "warmth"] as const).map((k) => (
                        <label className="slider" key={k}>
                          {k}
                          <input
                            type="range"
                            min={k === "contrast" ? 0 : k === "exposure" ? -5 : -1}
                            max={k === "exposure" ? 5 : k === "contrast" ? 3 : 1}
                            step={0.05}
                            value={note.grade[k]}
                            onChange={(e) =>
                              setNote({ ...note, grade: { ...note.grade, [k]: +e.target.value } })
                            }
                          />
                          <code>{note.grade[k].toFixed(2)}</code>
                        </label>
                      ))}
                      <label>
                        3D LUT
                        <select
                          value={note.grade.lut ?? ""}
                          onChange={(e) =>
                            setNote({ ...note, grade: { ...note.grade, lut: e.target.value || null } })
                          }
                        >
                          <option value="">None</option>
                          {Object.values(p.assets)
                            .filter((a) => a.kind === "lut")
                            .map((a) => (
                              <option value={a.id} key={a.id}>
                                {a.name}
                              </option>
                            ))}
                        </select>
                      </label>
                    </>
                  ) : (
                    <small>
                      {note.primitive === "localized_edit"
                        ? `${note.anchors?.length || 0} anchors · ${tracking ? "SAM tracking available" : "manual matte only"}. Generation blocked.`
                        : "Look Bible + depth + edge required. No qualified joint recipe."}
                    </small>
                  )}
                  {note.primitive === "localized_edit" && (
                    <>
                      <div className="pair">
                        {(["feather", "dilation"] as const).map((k) => (
                          <label key={k}>
                            {k} · px
                            <input
                              type="number"
                              min="0"
                              max="64"
                              value={note[k]}
                              onChange={(e) => setNote({ ...note, [k]: +e.target.value })}
                            />
                          </label>
                        ))}
                      </div>
                      {mask && (
                        <>
                          {tracking && (
                            <button
                              disabled={s.locked || !worker || active.some((j) => j.kind === "tracking")}
                              onClick={() => run(async () => {
                                const request: DTO["TrackingPlanRequest"] = {
                                  mask: mask.id,
                                  support_sha: mask.support_sha,
                                };
                                const r = await act(`annotations/${mask.note}/tracking-plans`, request);
                                setPlan(r.resource_id);
                              })}
                            >
                              {mask.tracking ? "Track again" : "Plan tracking"}
                            </button>
                          )}
                          <small>
                            {mask.tracking ? "SAM 2.1 · green: tracked" : "Green: anchor"} · amber: expanded support.
                            {" "}{mask.missing} untracked frames.{" "}
                            {maskReview && (maskReview.accept ? "Accepted" : "Rejected")}
                          </small>
                          {!!mask.blocked?.length && (
                            <p role="alert">
                              Tracking needs a correction near frame {mask.blocked[0]}. Draw on Parent,
                              save the note and track again.
                            </p>
                          )}
                          {mask.alerts && Object.keys(mask.alerts).length > 0 && (
                            <label>
                              Check tracking
                              <select value="" onChange={(e) => seek(+e.target.value)}>
                                <option value="">Jump to a flagged frame</option>
                                {Object.entries(mask.alerts).map(([k, alerts]) => (
                                  <option key={k} value={k}>Frame {k} · {alerts.join(", ")}</option>
                                ))}
                              </select>
                            </label>
                          )}
                          <div className="row">
                            {[...new Set([
                              ...Object.keys(mask.anchors).map(Number),
                              ...(mask.tracking ? [note.start, Math.floor((note.start + note.end) / 2), note.end - 1] : []),
                            ])].sort((a, b) => a - b).map((k) => (
                              <button key={k} onClick={() => seek(+k)}>
                                Frame {k}
                              </button>
                            ))}
                          </div>
                          <div className="row">
                            {[false, true].map((accept) => (
                              <button
                                key={String(accept)}
                                disabled={s.locked || (accept && (mask.missing > 0 || !!mask.blocked?.length))}
                                onClick={() =>
                                  run(() =>
                                    act(`masks/${mask.id}/reviews`, {
                                      accept,
                                      support_sha: mask.support_sha,
                                    }),
                                  )
                                }
                              >
                                {accept ? "Accept matte" : "Reject matte"}
                              </button>
                            ))}
                          </div>
                        </>
                      )}
                    </>
                  )}
                  {!!note.anchors?.length && (
                    <button onClick={() => setNote({ ...note, anchors: [] })}>Reset all regions</button>
                  )}
                  {refs.length > 0 && (
                    <label>
                      Reference
                      <select
                        value={note.reference ?? ""}
                        onChange={(e) => setNote({ ...note, reference: e.target.value || null })}
                      >
                        <option value="">None</option>
                        {refs.map((a) => (
                          <option key={a.id} value={a.id}>
                            {a.name}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                  {takes.length > 0 && (
                    <label>
                      Parent
                      <select
                        value={note.parent ?? ""}
                        onChange={(e) =>
                          setNote({ ...note, parent: e.target.value || null, anchors: [] })
                        }
                      >
                        <option value="">Original</option>
                        {takes
                          .filter((v) => v.revision === s.revision && !v.canceled)
                          .map((v) => (
                            <option key={v.id} value={v.id}>
                              {v.stage} · {v.id.slice(0, 8)}
                            </option>
                          ))}
                      </select>
                    </label>
                  )}
                </fieldset>
                <div className="note-actions">
                  <button
                    disabled={s.locked || !note.text.trim() || !group.some((sh) => !sh.locked)}
                    onClick={save}
                  >
                    Save note · {group.filter((sh) => !sh.locked).length}
                  </button>
                  <button
                    className="primary"
                    disabled={
                      !group.some((sh) => !sh.locked) ||
                      group.some((sh) => !sh.locked && (!sh.note || drafts[sh.revision]))
                    }
                    onClick={() => build(false)}
                  >
                    Review plan
                    <ChevronRight />
                  </button>
                </div>
                <small>
                  {group.filter((sh) => sh.locked).length} locked exclusions ·{" "}
                  {s.selection ? "Selected for export" : "No delivery choice"}
                </small>
              </div>
            ) : (
              <div className="stack">
                <h2>Shot {serial(position)} · takes</h2>
                {!takes.length && (
                  <p>
                    {active.length
                      ? "Rendering. You can continue editing."
                      : "Save a note and review its plan to render a preview."}
                  </p>
                )}
                {takes.map((v) => (
                  <div key={v.id} className="row">
                    <input
                      type="checkbox"
                      aria-label={`Select take ${v.id}`}
                      checked={reviewSet.includes(v.id)}
                      onChange={(e) =>
                        check(
                          e.target.checked ? [...reviewSet, v.id] : reviewSet.filter((k) => k !== v.id),
                        )
                      }
                    />
                    <button
                      className="take"
                      aria-pressed={take === v}
                      disabled={v.revision !== s.revision}
                      onClick={() => compare(v.id)}
                    >
                      {v.stage} · {v.id.slice(0, 6)}
                      <span className="flex" />
                      {status(v)}
                    </button>
                  </div>
                ))}
                {take && (
                  <>
                    <p>{p.plans[take.plan].plan.operations.find((o) => o.shot === s.id)?.note.text}</p>
                    <small>
                      {take.view.join("×")} · {take.artifact.slice(0, 12)} ·{" "}
                      {take.stage === "preview" ? "Creative review" : "Delivery review"}
                    </small>
                    <label>
                      Decision note
                      <input value={reason} onChange={(e) => comment(e.target.value)} />
                    </label>
                    <div className="row">
                      <button disabled={s.locked || take.canceled} onClick={() => review(false, [take])}>
                        <X />
                        Reject
                      </button>
                      <button
                        className="primary"
                        disabled={s.locked || take.canceled}
                        onClick={() => review(true, [take])}
                      >
                        <Check />
                        Accept {take.stage}
                      </button>
                    </div>
                  </>
                )}
                {reviewItems.length > 0 && (
                  <>
                    <small>{reviewItems.map((v) => `${v.stage} ${v.id.slice(0, 6)}`).join(" · ")}</small>
                    <div className="row">
                      <button onClick={() => review(false, reviewItems)}>Reject checked</button>
                      <button onClick={() => review(true, reviewItems)}>Accept checked</button>
                    </div>
                  </>
                )}
                <button disabled={!accepted.length} onClick={() => build(true)}>
                  Finish accepted · {accepted.length}
                </button>
                <button disabled={s.locked} onClick={() => strip("original")}>
                  Choose unchanged original
                </button>
                <small>
                  {s.selection ? `Delivery: ${s.selection.slice(0, 12)}` : "Not selected for delivery"}
                </small>
                {Object.values(p.plans)
                  .reverse()
                  .map((b) => (
                    <button key={b.plan.id} onClick={() => setPlan(b.plan.id)}>
                      {b.plan.stage} plan · {b.plan.id.slice(0, 6)} ·{" "}
                      {b.plan.blocked
                        ? "blocked"
                        : p.authorizations[b.plan.id]
                          ? "authorized"
                          : "quoted"}
                    </button>
                  ))}
              </div>
            )}
          </div>
        </aside>
      </div>
      <section className="strip">
        <div className="row tools">
          <strong>Shot strip</strong>
          <code>{timecode(total, p.rate)}</code>
          <small>
            {total} fr · {selected.length} selected
          </small>
          <span className="flex" />
          {s && (
            <>
              <button
                title="Move earlier with audio"
                disabled={s.locked || !position}
                onClick={() => strip("move", { index: position - 1 })}
              >
                <ArrowLeft />
              </button>
              <button
                title="Move later with audio"
                disabled={s.locked || position === p.shots.length - 1}
                onClick={() => strip("move", { index: position + 1 })}
              >
                <ArrowRight />
              </button>
              <button disabled={s.locked || !index} onClick={() => strip("split", { index })}>
                <Scissors />
                Split
              </button>
              <button disabled={s.locked} onClick={() => modal("trim")}>
                Trim / cuts
              </button>
              <button onClick={() => strip("insert", { target: s.source })}>Repeat source</button>
            </>
          )}
          <button onClick={() => modal("import")}>
            <Plus />
            Import
          </button>
        </div>
        <div className="film">
          {p.shots.map((sh, i) => {
            const source = p.sources[sh.source];
            return (
              <div key={sh.id} className={sh === s ? "cell active" : "cell"}>
                <input
                  type="checkbox"
                  aria-label={`Select shot ${i + 1}`}
                  checked={selected.includes(sh.id)}
                  onChange={(e) =>
                    select(e.target.checked ? [...selected, sh.id] : selected.filter((k) => k !== sh.id))
                  }
                />
                <button onClick={() => choose(sh)}>
                  <img alt="" src={still(p, sh, 0)} loading="lazy" />
                  <span>
                    {serial(i)} · {sh.end - sh.start}f · {source.recipe.codec}
                  </span>
                  <small>
                    {sh.locked ? "Locked · " : ""}
                    {sh.selection
                      ? "Selected"
                      : sh.preview
                        ? "Accepted"
                        : sh.note
                          ? "Noted"
                          : source.name}
                  </small>
                </button>
                {sh === s && <i style={{ left: `${(100 * index) / count}%` }} />}
              </div>
            );
          })}
        </div>
        <small>
          Source audio follows edits, including embedded music. ·{" "}
          {active.length ? active[0].stage : "Local pilot · generation disabled"}
        </small>
      </section>
      {dialog === "import" && (
        <Import
          p={p}
          reference={panel === "Look Bible"}
          run={run}
          close={() => modal("")}
          message={message}
        />
      )}
      {dialog === "trim" && s && (
        <Dialog title="Source range" close={() => modal("")}>
          <form
            className="stack"
            onSubmit={(e) => {
              e.preventDefault();
              const f = new FormData(e.currentTarget);
              strip("trim", { start: Number(f.get("start")), end: Number(f.get("end")) });
              modal("");
            }}
          >
            <div className="pair">
              <label>
                Source in
                <input type="number" name="start" defaultValue={s.start} />
              </label>
              <label>
                Out · exclusive
                <input type="number" name="end" defaultValue={s.end} />
              </label>
            </div>
            <small>{src.count} source frames · new cuts retire existing notes and approvals.</small>
            <button>Apply trim</button>
          </form>
          <h3>Suggested cuts</h3>
          <Cuts
            marks={src.cuts.filter((n) => n > s.start && n < s.end)}
            s={s}
            p={p}
            apply={(cuts) => {
              strip("confirm", { cuts });
              modal("");
            }}
          />
        </Dialog>
      )}
      {dialog === "jobs" && (
        <Dialog title="Jobs and costs" close={() => modal("")}>
          <p>
            Reserved {money(p.budget.reserved)} · spent {money(p.budget.spent)} · unresolved{" "}
            {money(p.budget.unresolved)}
          </p>
          <small>External processing disabled · local time not measured</small>
          {p.jobs.map((j) => (
            <div key={j.id} className="operation">
              <p>
                {j.kind} · {j.state} · {j.stage}
              </p>
              {j.error && <p role="alert">{j.error.message}</p>}
              {ongoing(j) && (
                <button onClick={() => run(() => act("jobs/" + j.id + "/cancel"))}>
                  Request cancel
                </button>
              )}
            </div>
          ))}
        </Dialog>
      )}
      {dialog === "export" && (
        <Dialog title="Export sequence" close={() => modal("")}>
          <p>
            {total} frames · {p.size.join("×")} · {p.rate} fps
          </p>
          <p>
            H.264, ProRes HQ, linked PCM, retained takes and editable OTIO. Resolve compatibility
            unverified.
          </p>
          <button
            className="primary"
            onClick={() =>
              run(async () => {
                await act(path + "/exports");
                modal("");
              })
            }
          >
            Build package
          </button>
        </Dialog>
      )}
      {planId && p.plans[planId] && (
        <PlanView
          p={p}
          b={p.plans[planId]}
          run={run}
          act={act}
          close={() => setPlan("")}
          authorized={() => {
            compare("");
            waitFor(planId);
            comment("");
          }}
        />
      )}
    </main>
  );
}
function Cuts({
  marks,
  s,
  p,
  apply,
}: {
  marks: number[];
  s: Shot;
  p: Project;
  apply: (cuts: number[]) => void;
}) {
  const [cuts, set] = useState(marks);
  return (
    <div className="stack">
      {marks.length ? (
        marks.map((n) => (
          <label key={n} className="row">
            <input
              type="checkbox"
              checked={cuts.includes(n)}
              onChange={(e) => set(e.target.checked ? [...cuts, n] : cuts.filter((x) => x !== n))}
            />
            {n}
            <img className="ref" src={still(p, s, n - s.start - 1)} alt="Before" />
            <img className="ref" src={still(p, s, n - s.start)} alt="After" />
          </label>
        ))
      ) : (
        <small>No suggested boundaries. Split at the playhead to add a cut.</small>
      )}
      <button
        disabled={!cuts.length}
        onClick={() => apply(cuts.map((n) => n - s.start).sort((a, b) => a - b))}
      >
        Confirm cuts
      </button>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
