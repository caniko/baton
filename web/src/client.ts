import type { components } from "./contract";
export type DTO = components["schemas"];
export type Note = DTO["Note"];
export type Point = DTO["Point"];
export type Shot = {
  id: string;
  revision: string;
  source: string;
  start: number;
  end: number;
  locked: boolean;
  note: string | null;
  mask?: string;
  selection: string | null;
  preview: string | null;
};
export type Take = {
  id: string;
  shot: string;
  stage: "preview" | "final";
  artifact: string;
  plan_sha: string;
  revision: string;
  plan: string;
  preview: string | null;
  parent: string | null;
  rect?: number[];
  view: number[];
  canceled: boolean;
  created: string;
  range: number[];
};
type Source = {
  name: string;
  artifact: string;
  count: number;
  cuts: number[];
  rect: number[];
  recipe: { codec: string };
};
type Asset = { id: string; name: string; kind: "reference" | "lut"; image: string };
type Job = { id: string; kind: string; state: string; stage: string; error?: { message: string } };
export type Bundle = {
  plan: {
    id: string;
    stage: string;
    sha: string;
    excluded: string[];
    blocked: boolean;
    view: number[];
    operations: {
      id: string;
      shot: string;
      primitive: string;
      note: Note & { id: string };
      blockers: string[];
      windows?: unknown[];
      controls?: string[];
    }[];
  };
  quote: { sha: string; expires: number; upper: number | null };
};
type Mask = {
  id: string;
  note: string;
  support_sha: string;
  missing: number;
  tracking?: string;
  alerts?: Record<string, string[]>;
  blocked?: number[];
  overlays?: Record<string, string>;
  anchors: Record<string, { overlay: string }>;
};
export type Project = DTO["Project"] & {
  id: string;
  revision: number;
  shots: Shot[];
  sources: Record<string, Source>;
  versions: Record<string, Take>;
  notes: Record<string, Note>;
  looks: DTO["Look"][];
  assets: Record<string, Asset>;
  jobs: Job[];
  plans: Record<string, Bundle>;
  authorizations: Record<string, unknown>;
  masks: Record<string, Mask>;
  reviews: (DTO["Decision"] & { mask?: string })[];
  exports: { artifact: string; revision: number }[];
  budget: { available: number; reserved: number; spent: number; unresolved: number };
};
export const base = "/api/v1/";
export const binding = (v: Take): DTO["Binding"] => ({
  version: v.id,
  artifact: v.artifact,
  plan_sha: v.plan_sha,
});
export const money = (n: number) => `$${(n / 1e6).toFixed(2)}`;
export function fps(rate: string) {
  const [p, q = "1"] = rate.split("/");
  return Number(p) / Number(q);
}
export function timecode(frame: number, rate: string) {
  const f = Math.round(fps(rate));
  return [
    Math.floor(frame / f / 3600),
    Math.floor(frame / f / 60) % 60,
    Math.floor(frame / f) % 60,
    frame % f,
  ]
    .map((v) => String(v).padStart(2, "0"))
    .join(":");
}
export const url = (p: Project, path: string) => `${base}${path}?project=${p.id}`;
export const media = (p: Project, key: string) => url(p, "artifacts/" + key);
export const still = (p: Project, s: Shot, i: number, v?: Take) =>
  url(p, v ? `versions/${v.id}/frames/${i}` : `sources/${s.source}/frames/${s.start + i}`);
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(base + path, init);
  const data = await r.json();
  if (!r.ok) throw Error(data.message || `Request failed (${r.status})`);
  return data;
}
export async function send(
  path: string,
  body?: object,
  project?: Project,
  method = "POST",
  revision?: number,
) {
  const headers: Record<string, string> = { "Idempotency-Key": crypto.randomUUID(), "X-Baton": "1" };
  if (project) {
    headers["If-Match"] = String(revision ?? project.revision);
    path += `?project=${project.id}`;
  }
  if (!(body instanceof File)) headers["Content-Type"] = "application/json";
  const result = await request<DTO["Receipt"]>(path, {
    method,
    headers,
    body: body instanceof File ? body : JSON.stringify(body),
  });
  const conflicts = Object.values(result.conflicts);
  if (conflicts.length) throw Error(conflicts.join(" · "));
  return result;
}
export async function importFiles(
  p: Project,
  files: File[],
  options: Omit<DTO["Complete"], "sha">,
  progress: (msg: string) => void,
) {
  const ids: string[] = [];
  let sha = "";
  for (const [i, file] of files.entries()) {
    progress(`Uploading ${i + 1} / ${files.length} · ${file.name}`);
    const { resource_id: id } = await send(
      `projects/${p.id}/uploads`,
      { name: file.name, bytes: file.size },
      p,
    );
    const result = await send(`uploads/${id}/content`, file, p, "PUT");
    if (!i) sha = result.resource_id;
    ids.push(id);
  }
  await send(`uploads/${ids[0]}/complete`, { ...options, sha, others: ids.slice(1) }, p);
}
