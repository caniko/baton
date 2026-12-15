import { useEffect, useRef, useState, type PointerEvent } from "react";
import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw, Scan, ZoomIn } from "lucide-react";
import {
  fps,
  media,
  still,
  timecode,
  type Project,
  type Note,
  type Shot,
  type Take,
  type Point,
} from "./client";

type Props = {
  p: Project;
  s: Shot;
  take?: Take;
  note: Note;
  setNote: (n: Note) => void;
  frame: number;
  seek: (n: number) => void;
  editing: boolean;
  mask?: Project["masks"][string];
};
export function Viewer({ p, s, take, note, setNote, frame, seek, editing, mask }: Props) {
  const [mode, modeTo] = useState<"original" | "parent" | "candidate" | "wipe">(
    take ? "candidate" : "parent",
  );
  const [wipe, setWipe] = useState(50),
    [zoom, setZoom] = useState(1),
    [playing, play] = useState(false);
  const [loaded, ready] = useState(""),
    [failure, fail] = useState(""),
    [rectangle, box] = useState(false);
  const [draft, draw] = useState<Point[]>([]),
    [available, resize] = useState([640, 360]);
  const canvas = useRef<HTMLCanvasElement>(null),
    stage = useRef<HTMLDivElement>(null),
    movie = useRef<HTMLVideoElement>(null);
  const count = s.end - s.start,
    rate = fps(p.rate),
    src = p.sources[s.source];
  const parent = (take ? take.parent : note.parent) || "";
  const candidate = mode === "parent" ? p.versions[parent] : mode === "original" ? undefined : take;
  const range = candidate ? 0 : s.start;
  const exact = still(p, s, frame, candidate);
  const overlay = mask?.overlays?.[frame] ?? mask?.anchors[frame]?.overlay;
  const [painted, paint] = useState("");
  const mattePlayback = mode === "parent" && !!mask?.tracking;
  const anchor = editing && mode === "parent" ? note.anchors?.find((a) => a.frame === frame) : undefined;
  const enabled =
    editing &&
    !s.locked &&
    loaded === exact &&
    !playing &&
    note.primitive === "localized_edit" &&
    mode === "parent" &&
    frame >= note.start &&
    frame < note.end;
  const [w, h] = p.size;
  const scale = Math.min(available[0] / w, available[1] / h) * zoom;
  const [x, y, cw, ch] = candidate?.rect ?? src.rect;
  const step = (n: number) => {
    play(false);
    seek(Math.min(count - 1, Math.max(0, n)));
  };
  useEffect(() => {
    const observer = new ResizeObserver(([e]) => resize([e.contentRect.width, e.contentRect.height]));
    observer.observe(stage.current!);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        !(e.target instanceof HTMLElement) ||
        e.target.closest("input,textarea,select,button,dialog") ||
        document.querySelector("dialog[open]")
      )
        return;
      if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
        e.preventDefault();
        step(frame + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1));
      }
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  useEffect(() => {
    draw([]);
  }, [exact, mode, playing]);
  // Wait for both exact stills. A video timeupdate cannot identify the decoded frame.
  useEffect(() => {
    if (!playing || !mattePlayback || loaded !== exact || (overlay && painted !== overlay)) return;
    const timer = setTimeout(() => {
      if (frame + 1 >= note.end) play(false);
      else seek(frame + 1);
    }, 125);
    return () => clearTimeout(timer);
  }, [playing, mattePlayback, loaded, exact, painted, overlay, frame, note.end, seek]);
  useEffect(() => {
    const layer = canvas.current!,
      ctx = layer.getContext("2d")!;
    ctx.clearRect(0, 0, w, h);
    const points = draft.length ? draft : anchor?.points;
    if (!points?.length || playing) return;
    ctx.beginPath();
    points.forEach(({ x, y }, i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h)));
    ctx.closePath();
    ctx.lineWidth = Math.max(1, 2 / scale);
    ctx.strokeStyle = "#c8ef77";
    ctx.fillStyle = "rgba(200,239,119,0.2)";
    ctx.fill("evenodd");
    ctx.stroke();
  }, [anchor, draft, w, h, playing, scale]);
  function point(e: PointerEvent<HTMLCanvasElement>) {
    const r = e.currentTarget.getBoundingClientRect();
    return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
  }
  function mark(e: PointerEvent<HTMLCanvasElement>) {
    if (!enabled || !draft.length) return;
    const a = draft[0],
      end = point(e);
    end.x = Math.min((x + cw) / w, Math.max(x / w, end.x));
    end.y = Math.min((y + ch) / h, Math.max(y / h, end.y));
    if (rectangle) draw([a, { x: end.x, y: a.y }, end, { x: a.x, y: end.y }]);
    else if (draft.length < 512 && Math.hypot(end.x - draft.at(-1)!.x, end.y - draft.at(-1)!.y) > 0.004)
      draw([...draft, end]);
  }
  function finish() {
    if (enabled && draft.length >= 3)
      setNote({
        ...note,
        anchor: frame,
        anchors: [...(note.anchors ?? []).filter((a) => a.frame !== frame), { frame, points: draft }],
      });
    draw([]);
  }
  function pause() {
    if (movie.current) step(Math.floor(movie.current.currentTime * rate) - range);
    play(false);
  }
  return (
    <section className="monitor">
      <div className="row tools">
        <div className="segmented">
          {(["original", "parent", "candidate", "wipe"] as const).map((m) => (
            <button
              key={m}
              disabled={!take && (m === "candidate" || m === "wipe")}
              aria-pressed={mode === m}
              onClick={() => {
                play(false);
                modeTo(m);
              }}
            >
              {m[0].toUpperCase() + m.slice(1)}
            </button>
          ))}
        </div>
        <span className="flex" />
        <button onClick={() => setZoom(zoom === 1 ? 2 : 1)}>
          {zoom === 1 ? <ZoomIn /> : <Scan />}
          {zoom === 1 ? "2×" : "Fit"}
        </button>
      </div>
      <div className="stage" ref={stage}>
        <div className="raster" style={{ width: w * scale, height: h * scale }}>
          {playing && !mattePlayback ? (
            <video
              ref={movie}
              src={media(p, candidate?.artifact ?? src.artifact)}
              onError={() => {
                fail("Playback unavailable. Step through exact frames.");
                play(false);
              }}
              onLoadedMetadata={(e) => {
                e.currentTarget.currentTime = (range + frame) / rate;
                e.currentTarget.play().catch(() => {
                  fail("Playback unavailable. Step through exact frames.");
                  play(false);
                });
              }}
              onEnded={pause}
              onTimeUpdate={(e) => {
                const n = Math.floor(e.currentTarget.currentTime * rate) - range;
                if (n >= count) pause();
                else seek(Math.max(0, n));
              }}
            />
          ) : (
            <>
              <img
                key={exact}
                src={exact}
                draggable={false}
                onLoad={() => {
                  ready(exact);
                  fail("");
                }}
                onError={() => {
                  play(false);
                  fail("Frame unavailable. Reload the shot.");
                }}
                alt={`Frame ${frame}`}
              />
              {overlay && loaded === exact && mode === "parent" && (
                <img
                  key={overlay}
                  src={media(p, overlay)}
                  alt={mask?.tracking ? "Tracked matte and expanded support" : "Authored matte and expanded support"}
                  onLoad={() => paint(overlay)}
                  onError={() => {
                    play(false);
                    fail("Matte unavailable. Check the stored frames.");
                  }}
                />
              )}
              {mode === "wipe" && (
                <>
                  <img
                    src={still(p, s, frame, p.versions[parent])}
                    alt="Parent"
                    draggable={false}
                    style={{ clipPath: `inset(0 ${100 - wipe}% 0 0)` }}
                  />
                  <i style={{ left: `${wipe}%` }} />
                </>
              )}
            </>
          )}
          <canvas
            ref={canvas}
            width={w}
            height={h}
            style={{ pointerEvents: enabled ? "auto" : "none" }}
            aria-label="Region on canonical frame"
            onPointerDown={(e) => {
              const a = point(e);
              if (a.x * w < x || a.x * w > x + cw || a.y * h < y || a.y * h > y + ch) {
                fail("Start inside the picture, not the bars.");
                return;
              }
              fail("");
              e.currentTarget.setPointerCapture(e.pointerId);
              draw([a]);
            }}
            onPointerMove={mark}
            onPointerUp={finish}
            onPointerCancel={() => draw([])}
          />
        </div>
      </div>
      {failure && <p role="alert">{failure}</p>}
      {mode === "wipe" && (
        <label className="row">
          Wipe
          <input type="range" value={wipe} onChange={(e) => setWipe(+e.target.value)} />
        </label>
      )}
      {editing && note.primitive === "localized_edit" && (
        <div className="row tools">
          <button onClick={() => box(!rectangle)}>{rectangle ? "Rectangle" : "Lasso"}</button>
          <button
            disabled={!anchor}
            onClick={() => setNote({ ...note, anchors: note.anchors?.filter((a) => a !== anchor) })}
          >
            <RotateCcw />
            Clear anchor
          </button>
          <small>
            {enabled ? (mattePlayback ? "Draw to correct this frame" : "Draw inside picture") : "Pause on Parent inside note range"}
          </small>
        </div>
      )}
      <div className="transport">
        <input
          aria-label="Scrub frame"
          type="range"
          min={0}
          max={count - 1}
          value={frame}
          onChange={(e) => step(+e.target.value)}
        />
        <div className="row">
          <code>{timecode(frame, p.rate)}</code>
          <span className="flex" />
          <button title="Previous frame" onClick={() => step(frame - 1)} disabled={frame === 0}>
            <ChevronLeft />
          </button>
          <button
            title={playing ? "Pause" : "Play"}
            disabled={mode === "wipe"}
            onClick={() => {
              if (playing) pause();
              else {
                if (mattePlayback) {
                  if (frame < note.start || frame >= note.end - 1) seek(note.start);
                } else if (frame === count - 1) seek(0);
                play(true);
              }
            }}
          >
            {playing ? <Pause /> : <Play />}
          </button>
          <button title="Next frame" onClick={() => step(frame + 1)} disabled={frame === count - 1}>
            <ChevronRight />
          </button>
          <span className="flex" />
          <label className="row">
            Frame
            <input
              className="number"
              type="number"
              value={frame}
              min={0}
              max={count - 1}
              onChange={(e) => step(+e.target.value)}
            />
          </label>
          <small> / {count - 1}</small>
        </div>
      </div>
    </section>
  );
}
