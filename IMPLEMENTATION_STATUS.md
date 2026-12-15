# Baton · pilot_incomplete · 2026-12-15

**V1 has not passed.** The five-second test reached real SAM tracking and matte approval through the UI. The exported picture remains the original with the reviewed matte alongside it. The [offline CUDA preview](evidence/FO-002/qualification.md#five-second-result) plays for five seconds but shows a smaller cream disk instead of the requested matte copper circle. No generated application preview or final, human panel scores or Resolve import. No external generation, provider upload, release or charge.

Worktree `feature/finishing-workspace`. Baseline `0acc37453d01a5715731ce8f8903a6e457356c522e547ec01082739540cf6f61` contained only a README. The supplied untracked `finishing-orchestrator-v1/` remains unchanged. First implementation `b1cc236d1a395205704a60a7f0ebb5a01a0fe86738417df8a5c3ab088618ffc6`. Tested source `3bd14cb210c862994efbd9c5d4a61ce359a169a96e8419317f5ecb057f7e6951` adds lineage checks and real viewport, cut and resource tests. [Runbook](README.md) · [Decision](docs/adr/001-contracts.md) · [Ticket dependencies and evidence](evidence/backlog.json) · [All 32 gates](evidence/gates.json).

## What works

- FO-001, 006–009, 011–014, 016–017, 020, 026: local startup, PostgreSQL revisions and durable worker, immutable source/object store, exact SDR conform, source-attached PCM, manual strip and cut corrections, ranged notes, Look Bible, grade/LUT plans and individual preview/final review. Reviewed or unchanged media can leave as an editable one-video/one-audio-track OTIO folder plus delivery encodes.
- FO-005, 010, 015, 018–019, 021–022, 027–029, 032 are partial. The app generates strict command DTOs but uses its own project snapshots. Text is a note, not a planner. Window maps are proposals. Grades are the only runnable picture changes. They reuse approved pixels and require final review. The ledger supports intent, unresolved exposure and settlement, not live provider lookup. There is no automatic eviction, hard disk reservation or whole-worker sandbox.
- FO-002–004, 023–025, 030–031 are blocked. The [December 14 inventory](evidence/FO-002/continuation.json) predates the [Wan results](evidence/FO-002/qualification.md). A useful localized edit, license review, combined control consumption, generated comparisons, independent scores and actual Resolve import remain outstanding.

## [Unreleased]

- Baton now runs as a native Wayland app or in a browser. Both use the same Rust GPUI interface. Run `./run setup` to build both clients with Harbor.
- Drop media into a project to review the import settings. On Wayland, press Ctrl+O to open the import sheet and again to choose files. Escape discards the selection before upload.
- Preview and final frames now report the conformed picture bounds instead of including the bars.
- On a configured Atlas worker, you can track a region with SAM 2.1, correct it and export the reviewed matte separately from the picture.
- The [offline review tool](evidence/FO-032/external-protocol.md#c--blind-style-review-g28) freezes the source material and brief before generation, prepares five blinded packets, checks returned forms and reports each candidate alongside its original.
- The [offline Wan diagnostic](evidence/FO-002/qualification.md#nine-frame-cpu-diagnostic--2026-12-15) writes MP4 and WebM playback copies. Its `--preview` mode checks all 81 native frames and restores exactly five seconds at 24 fps. It does not enable generation in Baton.
- The [Nomad CUDA launcher](evidence/FO-002/wan-cuda.sh) runs the offline diagnostic and five-second chart through Canix admission. Use the 4:2:0 playback copies rather than the lossless RGB master.

### Pre-migration checkpoint

[Verification and handoff](evidence/FO-032/continuation.json) covers the application committed as `1fbbc0c`, tested at `5e16f43` plus the recorded delta. The [independent read-only review](evidence/FO-032/s1-closure.json) confirmed the version-frame bounds fix. Its PASS applies only to S1.

- [SAM 2.1 tracking](evidence/FO-022/tracking.json): 120 frames at 24 fps. The job took 19.29 s from queue to success on Atlas. In a separate occlusion test, frames 8–15 stayed empty and frame 16 blocked approval until correction. A 36-frame textured clip triggered edge warnings with zero support in the conformed bars. Human review is pending. These are tracking results, not generation latency.
- `BATON_TEST_SAM=1 ./run check`: 35 passed, including a trimmed, graded parent, bidirectional propagation, receipt recovery, stale authorization and late cancellation. Chromium and Firefox completed the grade workflow. Chromium also verified lasso coordinates at 1× and 2× and persisted SAM reviews after restart.
- The Canix evaluation lease cleared. The Harbor runtime built and saw the GPU. `requireFile` still needs the registered Free 21.1.2 Linux ZIP. The two OTIO fixtures passed SDK and sample checks only.

## Earlier local checks

Linux x86-64, AMD Navi 31 (25,753,026,560 bytes reported VRAM; not a model qualification), CPU media processing. Python 3.13.14, PostgreSQL 19.0, Node 24.22.3, Vite 7.3.8, OTIO 0.18.1, GPL FFmpeg/ffprobe `n8.0.1-48-g0592be14ff-20260116`. Exact dependencies in `uv.lock` and `web/package-lock.json`. Synthetic inputs only. [Fixture and generator hashes](evidence/FO-032/fixtures.sha256). UI decisions labeled `owner` in these records came from Playwright, not a human quality panel.

1. `./run setup`: frozen Python environment, FFmpeg hashes, generated OpenAPI and TypeScript, `tsc --noEmit` and Vite build passed. All 31 required method/path pairs present, plus four local routes. Route presence does not imply a functioning tracking worker. `.venv/bin/ruff check --select F,E9,I baton tests migrations`, `.venv/bin/ruff format --check baton tests migrations`, `shellcheck run`, `uv lock --check` and `git diff --check` passed.
2. `./run check` in a new private data home with just the pinned tools copied in: [32 passed](evidence/FO-032/fresh.log). With the test database running, `.venv/bin/pytest -q -s --tb=short tests/test_clock.py tests/test_media.py tests/test_workflow.py tests/test_qualification.py`: [32 passed](evidence/FO-032/pytest.log). Coverage includes expiry, duplicate receipts, concurrent reservations, a worker exiting between byte publication and promotion, stale fencing, late cancellation, missing lineage, decoder cutoff and malformed media. The arithmetic tests are not model benchmarks.
3. Start `./run` in a disposable home. In another shell using the same home: `.venv/bin/python tests/browser.py` and `.venv/bin/python tests/annotations.py`. [Chromium 158 and Firefox 162](evidence/FO-032/browser.log) ran playback, file upload, pinning, manual support review, reload, wipe, both approvals and ZIP. Widths 390, 1280 and 1440. Firefox needed the host GTK library path via `FIREFOX_LIBS`. [Chromium lasso and cut checks](evidence/FO-032/annotations.log) matched the effective mask at both DPR/zoom pairs and retired a note after cut correction. [1×](evidence/FO-014/lasso-1-1.png) · [2×](evidence/FO-014/lasso-2-2.png) · [Cut selection](evidence/FO-014/cuts-1-1.png).
4. Five-shot test: accepted two previews, rejected one, left two undecided, authorized only the accepted pair, then approved both finals and chose three unchanged originals. The 30000/1001 package had 60 frames and 96096 samples. [Separate browser export](evidence/FO-028/selected.json): 48 frames, 96000 samples, all checksums verified. `./run backup "$BACKUP"` followed by `BATON_HOME="$FRESH" ./run restore "$BACKUP"`: [476 object hashes, 13 heads, seven readable ZIPs, final selection and budget verified](evidence/FO-032/restore.log). The test services were stopped.
5. `.venv/bin/python -m baton.spike "$BATON_HOME/resolve-final"`: [three-shot ProRes/PCM fixture](evidence/FO-004/spike.json), 54 frames, 86486 samples. SDK readback after relocation and `sha256sum -c checksums.sha256` passed. The fixture was produced on the first implementation; the later change did not touch the spike or codec. No Resolve observation.
6. `.venv/bin/python finishing-orchestrator-v1/tools/validate_package.py` and `.venv/bin/python finishing-orchestrator-v1/verification/reference_checks.py` passed (15 positive, three negative examples; 18 reference tests). These validate the original handoff, not this application.

## Resumed feasibility checks

Resumed at `82bd966f481a7e167e3c44f126434d7c71e1265dc38e8813aa3e6068f23fac57`. Read-only reconciliation found 47 successful jobs, no provider intents, receipts or cancellations, no outstanding cost and 13 zero-budget projects. Verified 476 live and snapshot object hashes. No work resubmitted or approvals changed. The 32-test results and fixture inventory above describe the original tested revision.

- **FO-002:** `e3aed77` added synthetic inputs, GPU media checks and the mixed-source fixture. `e0e7ab6` ran SAM 2.1 and Depth Anything V2 Small in isolation on Atlas's RX 7900 XTX. Mean propagated IoU 0.997596 on 119 frames. Eight occluded frames stayed empty in both directions. A correction at frame 16 changed 89 pixels. [Measurements, failures and hashes](evidence/FO-002/controls.log). ShellCheck, Ruff check and format, and `ty` against the separate probe environment passed.
- **FO-003:** the pinned VACE reader returned all 81 expected frame IDs. The source, mask, depth and edge tensors matched their decoded hashes. Only the chart and mask entered the [nine-frame CPU diagnostic](evidence/FO-002/cpu-nine.json). Four UniPC steps and learned decode completed. The admitted process took 367.547 s and reached its 14 GiB limit. The circle looked brown with a soft rim, not convincingly copper.
- **FO-003 on Nomad:** the [Atlas probe](evidence/FO-002/qualification.md#wan-prerequisites--2026-12-15) tested checkpoint attention and one frame through the VAE. Nomad then ran the [CUDA diagnostic](evidence/FO-002/nomad-nine.json) and [50-step preview](evidence/FO-002/nomad-preview.json) offline with the same chart, mask and separately staged Atlas text. The 80 playable frames mapped to 120 project frames. Color and size missed the note. No final equivalence or batch claim.
- **FO-004:** `.venv/bin/pytest -qs --tb=short tests/test_workflow.py` in a separate private database: [seven passed](evidence/FO-004/workflow.log). Verified all 43 files in the relocated two-folder archive, both timelines, cuts and click positions. Target: Resolve Free 21.1.2 build 10 on Atlas, NixOS 27.05. The Canix flake evaluated and the Harbor launcher detected AMD OpenCL and OpenGL. The installer check stopped at the missing registered ZIP. [Import and relink procedure](evidence/FO-032/external-protocol.md#d--resolve-g25-g29).

## Release decision and next step

The [live ledger](evidence/gates.json) has 32 required cases: 16 passed, 16 blocked, none failed or unrun. No failed benchmark was replaced by a synthetic success.

| Promise | Result and missing evidence |
|---|---|
| Zero collateral damage | G12–13 blocked. The diagnostic preserved all 63,212,862 exterior RGB16 samples across four composite checks. The five-second preview preserved all 541,741,830. No generated application final, resize or chained model result. |
| Five five-second shots under three minutes | G27 blocked. Zero fresh real batches. No p95, cold start, model memory or cost claim. |
| Mixed-source cohesion | G28 blocked. [Three sequences and deterministic grades](evidence/FO-032/external-protocol.md#frozen-coastal-study--2026-12-15) are ready. No generated comparisons or independent scores. |
| Clean escape hatch | G25 passed locally. G29 blocked pending actual Resolve import and moved-folder relink. |

G03, G10, G15–17, G19, G21, G23, G26, G31 and G32 also need real adapter, recovery, workflow or deployment evidence. See [the external protocol](evidence/FO-032/external-protocol.md) for fixtures, measurements, scoring and acceptance limits.

Next: test a copper appearance and size reference on the short chart as a new profile. Keep the current generator disabled. [Nomad admission and the CUDA runtime](evidence/FO-002/qualification.md#nomad-inputs--2026-12-15) worked at USD 0. The eight `wan/` entries in [weights.sha256](evidence/FO-002/weights.sha256) match locally. Resolve is deferred until the owner supplies the registered [Linux ZIP](https://www.blackmagicdesign.com/support/download/8b9041dd175d4245b5a19a03a7700e77/Linux). Verify its recursive hash and follow the [import and relocation procedure](evidence/FO-032/external-protocol.md#d--resolve-g25-g29).
