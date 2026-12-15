# External qualification handoff · no release benchmarks yet

Do not enable a profile from this checklist. Keep the application revision, immutable configuration and input hashes, command line, hardware, runtime lock, model/processor notices, resource ceiling, operator, date and raw results with each run. Keep media and notes private. No paid work or footage transfer is authorized. See [the disabled candidate matrix](../FO-002/qualification.md).

## A · local preservation (G10, G12–13, G15–16, G19, G31)

Start with the matrix's five-second synthetic chart. Verify the checkpoint bytes and the complete dependency and licensing chain before execution. On an isolated worker, record SAM corrections through occlusion, disappearance, borders and scene cuts. Freeze and approve the actual full-size alpha sequence including feather, dilation, resampling footprint and all frames outside the edit. Do not invent missing frames. Verify consumed masks and controls, not just request fields. Include short and multi-window shots. Inspect motion, luminance, layout, double edges and shimmer at every seam. Fail any unsafe seam rather than blending it away.

Decode the immediate canonical RGB16 parent and actual lossless result for every frame before delivery encoding. Compare all channels at zero alpha. Archive counts, maximum absolute difference, hashes, sample coordinates for any failure, plus movie and timeline frame maps. Each mismatch count and maximum must be zero. Include an all-zero mask, binary and feathered masks, resized inference, moving borders, two successive local changes and a grade followed by local work. No original-equality claim through a global transform. Run fresh final inference separately and require approval for its exact output. Exercise cancellation, unavailable controls, submission loss and reconciliation against the real worker. The pixel arithmetic tests do not do this.

## B · five-shot turnaround (G27)

Obtain compute approval first. On one deployment freeze two configurations: five localized edits including tracking, and five restyles with the same pinned Look Bible and actual depth plus edge/motion consumption. Use five rights-cleared five-second 24 fps inputs per batch. Freeze source size, files, notes, references, model hashes, steps, native dimensions/rate, concurrency, retries, cache policy and preview encode. Require fresh inference at the advertised cheap native profile and all five validated, indexed, seekable 480-short-edge previews. Preserve every batch including failures. Collect 20 warm and at least three cold batches per configuration, with no silent precomputation or selection.

Keep a JSON array of `Batch` records as defined in `baton/qualification.py`. Hash the frozen configuration and each separate receipt. Use one monotonic millisecond clock from the start of tracking/control preparation, through authorization, until all five outputs are actually scrubbable. Record import separately. Subtract only documented non-overlapping human review pauses before authorization. Include upload, queue, preprocessing, inference, download, composite, validation, encode and indexing spans, retries, memory, actual charged USD micros and failure reason. Preserve individual receipts and stage logs.

Run `.venv/bin/python -m baton.qualification latency batches.json`. Nearest rank is `ceil(p*n)` (one-based); a failure counts as infinite latency on both clocks. For each workload, warm p95 for both clocks must be strictly less than 180000 ms with at least 95% correct. Report cold numbers separately. Arithmetic cannot certify freshness or quality.

## C · blind style review (G28)

Freeze at least three rights-cleared sequences before generation. Each includes actual Unreal, Blender and live-action/stock material. Pin one to three references with palette, texture, lighting and preservation constraints. Randomize opaque playback labels independently for five reviewers who did not implement the recipe. Keep the label key separate. Show complete, unlabeled videos against the same references. Include originals, all candidates and the deterministic comparator when used. Do not discard poor outputs.

Before unblinding, each reviewer answers: Does this feel like one project? Does it follow the reference? Does it preserve camera timing, composition, identity and layout? Score each 1 (fails), 2 (major departures), 3 (mixed), 4 (minor issues), 5 (fully meets). Record time, severity and disposition of flicker, seams, deformation, text/logo changes and other violations. A severe issue breaks a must-preserve constraint or prevents delivery.

Archive individual forms and randomization, then unblind to a JSON array of `Rating` records. Run `.venv/bin/python -m baton.qualification cohesion ratings.json`. Each sequence requires four of five **same** reviewers at 4+ on both cohesion and alignment, median structural score 4+, and no unresolved severe defect. Include the baseline even when it wins.

Use the [offline panel tool](../../baton/panel.py) with the pilot's pinned tools and scratch directory. Keep all paths private. `schema` prints the input and completed-form schemas.

Before generation, put each sequence in its own folder under `intake/`. Use at least three folders. Each needs:

- `original.mp4`: the upright, tagged Rec.709 assembly. Use 8-bit 4:2:0 H.264 (Baseline, Main or High) for every playback file, including later comparisons.
- `unreal.*`, `blender.*`, `live.*`: one distinct source file each. Include one `rights.*` record covering the sources and references.
- One to three canonical RGB16 PNG references named `look-*.png` and a neutral `brief.json` with four text fields: `palette`, `texture`, `lighting`, `preserve`.

Run `.venv/bin/python -m baton.panel freeze intake frozen` before generating any comparisons. It checks original playback, copies the inputs by SHA-256 and prints the hash of `frozen/study.json`. In the commands below, use `frozen/study.json` for `study.json` and `frozen/vault` for `vault`.

```sh
.venv/bin/python -m baton.panel schema
.venv/bin/python -m baton.panel prepare study.json takes.json vault handoff
.venv/bin/python -m baton.panel collect handoff/private returns results
.venv/bin/python -m baton.qualification cohesion results/ratings.json
```

1. Check the rights and contents yourself. The tool verifies bytes, not licensing or source provenance. Keep the frozen `study.json` and `vault/` private.
2. Record the printed hash as `study_sha` in `takes.json`. Include every attempt's playback file, original hash, distinct model/settings receipt and cost in USD micros. Name each added file in the vault by its lowercase SHA-256 without an extension. Archive failures without movies separately. Check for burned-in names. `prepare` removes audio, chapters, metadata and H.264 SEI, then checks geometry, interpretation and frame times. Keep source files unchanged.
3. Use a new handoff directory. Keep `private/` and the reviewer roster away from reviewers. With authorization, give each independent reviewer only one different ZIP from `packets/`. Follow `playlist.json` in order. Collect only the five completed packet JSON files in `returns/`, retaining names, bindings and answer order. Use zero-based frame numbers for defects.
4. `collect` checks all five forms against the frozen inputs and label key. It archives the original forms, including defect logs, before writing individual ratings and `summary.json` in a new results directory. Each `candidate:<receipt hash>` is scored separately. A declaration cannot verify a person's independence. No score updates the release ledger.

### Frozen coastal study · 2026-12-15

The private study is in `.work/qualification/2026-12-15-wan/coast-frozen/`. `study.json` has SHA-256 `a5953954c59066d3643cf7961587962240e9274fcc5336eae245bbaa195531f7`. Each of three silent edits has 144 frames at 24 fps, 832×480, Rec.709. Each uses a different shot order, with shots starting at 0, 48 and 96. Two RGB16 stills and a brief define each look.

- Unreal: Gianluca Scattarella (monk3y_85), [Ocean Cliff](https://www.youtube.com/watch?v=iPoxXBgmunE). The creator permits Creative Commons reuse. The [Commons copy](https://commons.wikimedia.org/wiki/File:Unreal_Engine_5_Custom_Map_-_Ocean_Cliff_Environment_animation.webm) lists CC BY 3.0 with review pending. Excerpts start at 26, 35 and 53 seconds.
- Blender: three original Cycles shots from *Tide*: a buoy, a lighthouse and a sailboat.
- Live action: Andy Reago and Chrissy McClarren, [Ring-necked Duck at Carondelet Park](https://commons.wikimedia.org/wiki/File:Ring-necked_Duck_at_Carondelet_Park.webm), CC BY 2.0. Excerpts start at 1, 7 and 14 seconds.

Keep `coast-study/credits.json` with authorized screenings. It includes the source credits, licenses and modification notices without the label key or reference recipes. Keep the detailed `rights.json` records private. The web clips were cropped, resized and conformed to 24 fps. No soundtrack was used.

After freezing, Baton applied each reference grade to all 144 frames of its original. The three deterministic movies and receipts are in the vault. The adjacent `coast-baselines/deterministic.json` (SHA-256 `c72f81b3958f67a65fca24d822c2696fff03cf79f7b9a24b93b5bd6039727690`) contains just these takes, not a complete comparison set. All six movies played to the end and sought to four seconds in Chromium. Add the generated takes to a new manifest before `prepare`. No packets or scores yet.

## D · Resolve (G25, G29)

**Target, not installed:** DaVinci Resolve free 21.1.2, Linux x86-64 build 10 on Atlas, NixOS 27.05. [Blackmagic's catalogue](https://www.blackmagicdesign.com/api/support/us/downloads.json) lists Linux download `8b9041dd175d4245b5a19a03a7700e77` with registration required. Canix `73a4f7c2c0c463a12356b618f63d2fefd6f72dea` exposes `legacyPackages.x86_64-linux.atlas-davinci-resolve`. It uses [Harbor](https://github.com/caniko/harbor/tree/3f7aeb91a4494e195bac665cf3e76b4de8c322d7)'s [command environment](https://github.com/caniko/harbor-meta/blob/1daef83747fe5723dfd41ba055b0397b136d921b/lib/runtime.nix) and [the pinned Nixpkgs package](https://github.com/NixOS/nixpkgs/blob/e713fda5ec9fad59317d86214b1ee646a11896ea/pkgs/by-name/da/davinci-resolve/package.nix), replacing its registration POST with an owner-supplied ZIP.

The flake evaluated. The Harbor runtime built locally without publication. `clinfo -l` under that wrapper saw AMD `gfx1100`, and `glxinfo -B` saw the RX 7900 XTX on XWayland. The source build stopped with the expected missing-file message. No host switch. The [Linux codec table](https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_21_Supported_Codec_List.pdf) is not evidence for this NixOS and AMD combination.

On 2026-12-15 the Canix target still evaluated to 21.1.2 with the same recursive ZIP hash. The registered file was absent from Downloads and the expected store path. The archive below passed all 41 listed checksums across 43 files including the checksum lists. Both timelines read back through OTIO with cuts at 0, 13 and 30 and an end at 54. This does not verify Resolve playback or relinking.

The owner registers with [Blackmagic](https://www.blackmagicdesign.com/support/download/8b9041dd175d4245b5a19a03a7700e77/Linux) and keeps `DaVinci_Resolve_21.1.2_Linux.zip` intact. Only the owner accepts any terms. From the Canix checkout, with the path to the ZIP in `ZIP`:

```sh
test "$(nix hash path "$ZIP")" = 'sha256-NBLM7UyaVEwG4801p9fXWpeKgPPaG/p1pFJZFhXQnq0=' &&
  nix store add --mode nar "$ZIP" &&
  canix cache binary build .#legacyPackages.x86_64-linux.atlas-davinci-resolve --no-push --max-jobs 1 --cores 2
```

Launch `bin/davinci-resolve` under the resulting store path. Confirm edition and build in About. Unpack the private `resolve-imports.zip` (SHA-256 `8a100425ad10c8b8b66e3ac8d61d58ff24aa639ae9855eb934e84f4193048d1d`), then use **File → Import → Timeline** on each `timeline.otio` ([Blackmagic import instructions](https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_18.5_New_Features_Guide.pdf), p. 10). Before moving either folder, record initial links and A/V offsets.

In each folder, verify `sha256sum -c checksums.sha256`. The marker fixture uses Timeline.1, Track.1, Clip.2, ExternalReference.1 with zero media origins, relative ProRes 422 HQ media and a continuous PCM16 stereo WAV. At 30000/1001 fps, verify cuts at 0, 13, 30; total 54 frames and 86486 samples. Compare flashes and clicks at frames 0, 12, 13, 29, 30 and 53 against [the spike receipt](../FO-004/spike.json). To regenerate just that fixture, run `.venv/bin/python -m baton.spike "$BATON_HOME/markers"` once against a new path and check `markers-relocated`.

The `mixed` folder came from [the application workflow](../FO-004/workflow.log), not the standalone writer. The first and last shots use the same ProRes/PCM source, trimmed `[8,21)` and `[0,24)`. The middle shot is silent H.264 `[2,19)`. Check that the first two use their approved versions, the last the locked original. Same sequence length and cuts as `markers`. Expect flashes at frames 0, 12, 30, 38, 50 and 53 and click starts at samples 0, 19219, 48048, 60861, 80080 and 84885. No click in the silent shot.

Check every selected version, online link, cut and total against the manifest. Measure beginning, cut and end A/V offsets (within one frame, no drift). Move the whole folder, make the old location unavailable, relink from the new root if prompted and repeat. Keep screenshots, measured offsets, relink steps, limitations and reviewer sign-off. A different interchange format or SDK-only check cannot pass G29.
