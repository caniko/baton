# baton

Local shot finishing for one owner. **Pilot, not qualified V1.** Grades, editorial changes, review and delivery run locally. You can pin a Look Bible, draw mattes and, on a configured Atlas worker, track them with SAM 2.1. Object edits and conditioned restyling remain blocked. No media goes to an inference service.

## Start

On Linux x86-64, use a regular account with Bash, `uv`, Nix with flakes enabled, curl, `flock`, `prlimit`, GNU coreutils and PostgreSQL server/client tools on `PATH` (`initdb`, `pg_ctl`, `pg_dump`, `pg_restore`). Tested with PostgreSQL 19. Keep the same major version for an existing cluster.

```sh
./run setup   # build the Rust GPUI clients with Harbor
./run         # serve the WebAssembly client on loopback
./run native  # alternatively, open the Wayland client
```

In a browser with WebGPU or WebGL 2, open http://127.0.0.1:8765. The native window requires Wayland and Vulkan; it does not fall back to X11. Install an XDG desktop portal with a file chooser for native open and save dialogs. `./run native` can also attach to a running launcher using the same home and port. In either client, enter the key from the owner file named at startup. Keep that file private.

The launcher creates a mode-0700 data directory at `~/.local/share/baton`, starts a Unix-socket-only database there, migrates it, and starts the web API and a separate worker. Use a short local path for the PostgreSQL socket. To change it, export `BATON_HOME` before starting. Other settings are in [.env.example](.env.example).

First use needs network access for Python 3.13, the locked Rust and Python dependencies, Harbor and the pinned Linux FFmpeg/ffprobe archive. [Codec setup](baton/codec.py) checks the archive and both executable hashes. The build is GPL and includes x264; review distribution terms before shipping binaries. There is no model download. Keep the checkout, `.venv`, `ui/web` and `ui/native` links, their Nix store targets and the data directory on the same host for subsequent offline starts.

## Try a revision

1. Create a 24 fps project. Choose **Try synthetic clip** or drop a progressive SDR H.264 or ProRes MP4/MOV into the project. On Wayland, Ctrl+O opens **Import media**. Press it again to choose files. Nothing uploads until you confirm the import. Confirm Rec. 709 range for missing tags. Convert HDR, log and alpha video first. For consecutive numbered sRGB PNGs, set the exact rate and choose a background if needed. Default upload limit: 2 GiB per file.
2. Use **Trim / cuts** to inspect suggestions. Split at the playhead for other cuts. Frames start at zero and the out frame is excluded. Source audio moves with the shot. Splitting or trimming retires previous notes and approvals. The strip cannot exceed 180 seconds.
3. Use the frame field or arrow keys outside form controls for precise edits. Playback is a proxy, not the frame authority. For a grade, enter a short note such as “Lift shadows”, set exposure, contrast, warmth or an imported unit-domain 3D `.cube` LUT, then **Save note**. Text alone does not set grade parameters. Check shots to apply the same range and grade in a batch.
4. **Review plan** shows the inputs, locked exclusions, output size and quote. **Run previews** authorizes only this batch. Compare against the original or parent, wipe, and accept particular previews. **Finish accepted** creates another plan. The deterministic final reuses the approved canonical pixels. Inspect and accept its full-size candidate separately. Alternatively choose the unchanged original for a shot.
5. Once every shot has a delivery choice, select **Export → Build package**. Download the ZIP. Inspect `manifest.json` and run `sha256sum -c checksums.sha256` from the extracted folder. The ZIP includes notes, references and alternative takes, including rejected material. Review before sharing.

For a spatial note, select **Localized edit**, pause on **Parent** and draw a lasso or rectangle. Save to inspect the effective support. Frames without anchors inside the range remain unknown until tracked. **Look Bible** pins one to three stills with intent and preservation notes. A blocked generation plan shows the missing controls or worker instead of substituting a filter.

## Track a matte on Atlas

Tracking is opt-in. The [pinned SAM profile](baton/sam.py) uses the existing Infernix SAM environment on Atlas, its library configuration, the verified Hiera small checkpoint, Canix GPU admission, systemd user units and Bubblewrap. With the [staged assets](evidence/FO-002/weights.sha256), set both variables before starting the API and worker:

```sh
export BATON_SAM_CHECKPOINT="$(realpath .work/qualification/2026-12-14-feasibility/sam/sam2.1_hiera_small.pt)"
export BATON_SAM_CONFIG="$(systemctl show infernix-workerd.service -p ExecStart --value | grep -oE '/[^ ]+\.toml')"
./run
```

Save a region on one shot, then **Plan tracking → Run tracking**. The local quote covers tracking only: up to 120 frames, 2,073,600 canvas pixels and 90 seconds in the GPU unit. A busy GPU can refuse the job. No model is downloaded. Import the original picture without baked-in bars so Baton knows where the picture ends.

On **Parent**, play or step through the note range. Green shows the mask, amber the extra support from dilation and feathering. Use **Check tracking** to jump to flagged frames. Reject an incorrect matte, draw a correction on that frame, save and track again. Incomplete or ambiguous tracks cannot be accepted. A new revision needs its own review. Accepted mattes export as 16-bit PNGs alongside the selected picture, not applied to it. Tracking never authorizes generation.

## Media and interchange

Canonical frames are Rec. 709 RGB16. Grades apply exposure and channel gains, pivot contrast, then the optional trilinear LUT in normalized code values. The UI uses sRGB exact-frame stills and VP9/Opus WebM playback. Previews have a 480-pixel short edge. Delivery includes H.264/AAC MP4 and ProRes 422 HQ/PCM MOV. Neither delivery encode promises sample equality.

Keep the extracted folder intact. Import `timeline.otio` with `shots/` and `audio/` beside it. One video track links baked per-shot ProRes files at frame zero. One audio track links the continuous 48 kHz stereo WAV. After moving, relink from the new root if necessary. Check every cut against the manifest and verify audio at the beginning, cuts and end. **Resolve compatibility is unverified.** The ZIP is not a project backup.

## Operate and recover

- Stop with Ctrl-C. Reopen with `./run` and select the project. Saved revisions and jobs persist; unsaved drafts do not. Open **Jobs** to inspect work and costs. Cancellations take effect at worker checkpoints. An expired 30-second local lease can be reclaimed, up to three attempts. A lost external submission must be reconciled, never resubmitted blindly. This build cannot submit paid work.
- Use a private, trusted workstation. Do not expose the port, share the owner account or use untrusted media. The managed database trusts connections through its private socket. Decoder limits do not sandbox the whole worker. Use one launcher per library. Budget disk for originals, lossless frame caches, alternatives and delivery; 1080p RGB16 before compression takes about 12.4 MB per frame. There is no automatic object eviction. Project deletion hides a project rather than erasing its media or history.
- Stop the app before a backup or upgrade. Back up to a **new** directory outside the data directory. Restore only from a trusted copy into a **new**, empty private home. The restored library gets a new owner key. The commands below apply to the managed database, not `BATON_DATABASE_URL`.

```sh
./run backup "$HOME/baton-backup"
export BATON_HOME="$HOME/baton-restored"
./run restore "$HOME/baton-backup"
./run
```

For an upgrade, back up, change to the new revision, run `./run setup` to refresh dependencies, OpenAPI and both clients, then `./run` to migrate. For rollback, use the previous code and a fresh restore of its backup. Never overwrite the only working library or delete individual objects.

## Verify

Use an isolated `BATON_HOME`. `./run check` runs clock, media, qualification arithmetic and PostgreSQL workflow tests, including forced worker exit. Tests create temporary schemas and write synthetic objects. With the app running in that same disposable home, run `.venv/bin/python tests/browser.py` and `.venv/bin/python tests/annotations.py` from a second shell with the same environment. They need `chromium` on `PATH` and Playwright Firefox (`.venv/bin/playwright install firefox`) with system libraries and WebGL 2 or WebGPU. The walkthroughs create projects and screenshots. See [implementation status](IMPLEMENTATION_STATUS.md) and [the gate ledger](evidence/gates.json) for historical qualification.

For client development, use `./run develop`, then `cd ui` and run `cargo run --locked` against the running API or `trunk build` for WebAssembly. The launcher runs `nix develop` from a snapshot of the flake inputs so it works in a SHA-256 Git checkout. To serve a local Trunk build instead of the packaged client, point `ui/web` at `dist` with `ln -sfn dist web` from `ui/` before starting the API. `./run setup` restores the packaged client.

For the real bidirectional tracking, recovery and cancellation test, use `BATON_TEST_SAM=1 ./run check` in the disposable home with the Atlas variables above and GPU admission. Run the browser walkthroughs separately so an occupied worker does not delay their media jobs.
