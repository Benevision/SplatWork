# SplatWork plan and roadmap

Written 2026-11-17 from `main` at `b275a1e`, after a full review of the code, the history (298 commits in 11 days),
the open issues and current research. It replaces the release-only roadmap of 2026-11-15; that plan's phases are
kept as milestones 7 and 8. [STATUS.md](STATUS.md) says what is tested today.

This file is the working plan for every development session. Read **Rules** before changing anything, pick work
from the **first unfinished milestone**, and update the **Issue register** and the tick boxes in the same commit as
the work.

## 1. The goal

SplatWork is an easy but powerful Gaussian-splat suite: the best result the research allows, trained as fast as the
hardware allows, with processing shared across the machines on a network, plus a few unusual sources (drone, 360°,
stereo, home video). The comparison is Spirula Studio, LichtFeld Studio and Postshot.

"On track" means all four of these hold, and each has a number in `tools/eval/baselines.json` (milestone 0):

| Pillar | Measured by |
|---|---|
| Quality | Held-out PSNR / SSIM / LPIPS and a novel-view score on the benchmark scenes; photos placed by the solve |
| Speed | Minutes from photos to a finished splat per preset; steps per second; solve time; peak memory |
| Easy | A first-time user gets a good splat with no settings; no preset can produce a broken result |
| Networked | A block run on N devices is faster than one device and scores within 0.3 dB of a single-device run |

## 2. Review verdict

**Strong:** the Metal trainer is GPU-resident and fast; defaults carry their measurements in comments; failure
safeguards (colour guard, memory guard, pose sanity) are thoughtful; the worker isolates trainers in subprocesses
with atomic writes and resumable jobs; the Vulkan kernels are checked against a double-precision reference;
STATUS.md is honest about what is untested.

**What has gone wrong:**

1. **Quality stopped being measured.** Held-out numbers appear in commits until 2026-11-09; after that almost
   none. There is no regression benchmark for quality or speed, in CI or by hand. Haze, floaters, block seams and
   novel-view consistency have only ever been judged by eye. Four options shipped "off, to be measured"
   (progressive resolution, decoupled SSIM, error-driven densify, background shell) and never were.
2. **The same problems are fixed repeatedly.** Colour correction taking over (4 fixes, still open), camera solves
   (about 12), memory exhaustion (5 incidents, each patched in one stage), GPU queueing (7 Linux releases in 3
   days, one fixing a regression from another), capture blur (5).
3. **Breadth outran depth.** Five apps, three hand-ported trainers (Metal, gsplat, Vulkan) with three sets of
   defaults and no test that they agree. Windows, the Vulkan trainer, ROCm, RTX 50, stereo capture and
   multi-machine block runs shipped without a written real-hardware run. About 49 Linux versions in 11 days.
4. **Networked training is the weakest pillar where it should be the signature one.** Blocks are merged by a hard
   crop on splat centres, each block normalises colour on its own, outer blocks keep everything to infinity, and
   nothing has measured a block run against a single-device run.
5. **Security is further behind than the old roadmap said:** the 2026-11-09 scan has 55 findings (2 high, 29
   medium, 24 low); 5 are fixed, about 50 open. The old plan counted 25.

## 3. Rules (every session)

1. **Measure before and after.** Any change to training, solving, defaults or presets runs the benchmark
   (milestone 0) and puts the before / after table in the commit message. No number, no merge. Never judge
   quality by eye alone.
2. **One default change per commit**, never flipped and reverted the same day. Options that have no measurement
   are measured or deleted, not left "off, to be measured".
3. **Experimental means off by default** until there is a written run on real hardware in `docs/dev/`. Say
   "untested on real hardware" in the UI text and STATUS.md until then.
4. **Scope freeze until milestones 0–2 are done:** no new platforms, capture sources or trainers. Bug fixes and the
   milestone work only. New ideas go in section 8, not into code.
5. **Three trainers, one specification.** A training change lands in the shared defaults and all three trainers in
   the same piece of work, or it is explicitly marked single-trainer in the settings catalogue.
6. **Fix the class, not the instance.** For a repeat problem (memory, uploads, stuck jobs, colour, solves), find
   the earlier fixes in the Issue register first and replace them with one mechanism.
7. **Releases:** Linux versions are batched (at most one a day, normally weekly) after a soak run of a real mixed
   queue on the RTX 4080. `main` must build every target, including the iPhone app.
8. Standing project rules still apply: push every commit; never quit or replace the running Mac app (use
   `mac/scripts/update_local.sh`); the fixed identifiers in STATUS.md never change; Spirula and LichtFeld are
   GPL-3.0 and most paper code derives from the non-commercial Inria code — take ideas from papers, reference only
   Apache-2.0 code (gsplat, NVIDIA 3dgrut); never commit footage; ask before submitting jobs to the PC while the
   user's own jobs run.

## 4. Milestones

Do them in order. Each has a "done when" that can be checked.

### Milestone 0 — Measure (first; about a week)

- [x] **Benchmark suite** `tools/eval/bench.py`: stdlib-only runner accepting `.splatcapture` bundles (zero-copy
      symlinks) and prepared datasets across `smoke`, `balanced`, and `high` profiles, scoring ordinary held-out and
      `--low-split` views, reopen-PLY parity, LiDAR depth/normal geometry, splat shape indicators (faint share,
      needles), wall time, steps/s, and peak memory footprint. *Done 2026-12-21 for Metal; PC worker support still
      to wire.*
- [x] `tools/eval/baselines.json` committed with today's Mac (Metal, `smoke` profile on room and van ordinary + low
      splits) numbers. `--check` fails when quality drops more than 0.3 dB, reopen PLY diverges > 0.15 dB, or time
      rises more than 10 %. *(RTX 4080 gsplat/Vulkan rows still to add from the PC.)*
- [ ] Runs by hand before every default change and release; nightly on the RTX 4080 when the queue is idle.
- [x] **Divergence guard** in all three trainers (Metal `MetalTrainer.swift`, gsplat `trainer.py`, Vulkan
      `trainer.cpp`): stops with an actionable error instead of exporting a collapsed splat when loss is non-finite,
      when training PSNR falls > 4 dB below its running best for two consecutive 500-step checks (after step 2,000),
      or when > 50 % of sampled splats drift beyond 10 × `sceneExtent`. *Done 2026-12-21.*
- [x] Measure or delete the four unmeasured options. *Measured 2026-12-22 on Mac Metal (`smoke`, 2,000 steps, 1600 px,
      600 k cap, ordinary split):*
      - `progressiveResolution`: **clear speed win with equal/better quality** — room `19.11 → 19.15 dB` (`+0.04`),
        `98s → 90s` (`−8 %`); van `19.59 → 19.60 dB` (`+0.01`), AbsRel `0.1010 → 0.0987`, `120s → 105s` (`−12.5 %`).
        Candidate to enable by default in a dedicated commit after a 15k-step check.
      - `errorDrivenDensify` (Mac-only): flat (`room −0.02 dB / +4s`, `van +0.02 dB / +0s`); stays off (superseded
        by Milestone 3 hybrid strategy).
      - `backgroundShell = 4000`: slightly hurts indoor/close-range captures (`room −0.07 dB / +5s`, `van −0.06 dB`,
        AbsRel `0.1010 → 0.1100`); stays `0` (opt-in for open aerial/outdoor scenes without skybox).
      - `decoupledSSIM` (Linux/Vulkan only): active only when per-photo colour correction runs (auto-off on locked
        exposure); keep off pending drone run on RTX 4080.

Done when: the baseline table exists for both machines and `--check` passes twice in a row.

### Milestone 1 — Stop the known quality losses (1–2 weeks)

Each item is a known defect with evidence; fix, measure, tick.

- [ ] **MCMC collapse above about 1 M splats** (Issue Q1): see the register for evidence and the order of tests.
      Then choose the cap from the scene (points, photos, pixels) so a preset can't ask for 3 M splats on a scene
      that needs 400 k.
- [ ] **Off-angle views break up** (Q11, the user's top priority with Q1): surfaces that look right from the
      capture direction smear into needles and see-through streaks from other angles. First make it measurable
      (holdout-sector PSNR and a needle count in the benchmark), then test in this order, one change each:
      (a) splats flattened onto surfaces (flatness is weighted 0 today) with a tighter long-axis limit;
      (b) depth and normal consistency between neighbouring views, PGSR style, using the LiDAR depth where it
      exists; (c) view-dependent colour held back (lower SH degree until late, a penalty on the higher bands) so
      colour can't stand in for geometry; (d) opacity pushed to solid or gone late in training; (e) pruning by
      contribution across views. Windows and other reflective surfaces are expected to stay the hardest case.
      *2026-11-17: measurable now (`novel_views.py sector`); the main cause on the Mac was a pruning rule, fixed
      (+2.8 dB on the van sector). (a), (c), (d), (e) and a higher LiDAR depth weight measured: no gain beyond noise.
      Still to do: (b) proper, between neighbouring views. Tables in [Q11_OFF_ANGLE.md](Q11_OFF_ANGLE.md).*
      *2026-11-18: views from below the capture still smear with the repaired trainer. New score
      `novel_views.py sector --by low`: van low views 16.76 dB against 22.07 ordinary held-out; needle limit,
      SH degree 1, depth weight 0.5, solid-or-gone and a depth-spread term (removed) all within noise or worse.*
      *Coverage test (`--thin 2`): with half the low cameras back in training the other half score 20.22 dB
      (from 16.74), so about two thirds of the gap is missing coverage, not the trainer. Next: capture guidance
      (low and high passes) and a coverage warning.*
      *(b) built as per-pixel neighbouring-view photo consistency: 20.22 → 20.35 / 20.32 / 20.47 dB at weights
      0.3 / 1 / 10, within noise, removed. Object Capture on the same photos: sharper than the splat on matte
      surfaces, broken on glossy bodywork, and its own SfM mis-placed 126 of 295 photos.*
      *Second room (little glass): the same pattern. Coverage returns 2.2 of 2.8 dB, consistency 0.0 dB, and
      the mesh keeps fine texture the splat blurs. What remains after coverage is softness; next test is the
      splat budget on these views.*
      *Splat budget: no gain. Cap 2,000,000 and the High preset score within 0.15 dB of Balanced on the low
      views of both scenes (van 20.22 → 20.33 / 20.23, bedroom 20.05 → 19.99 / 20.02); the van does not even
      use the extra budget (815,515 splats). What is left is the general gap between training and held-out views.*
      *Other trainers, same split: the softness is in all three. Metal is behind: van low views Metal 20.22,
      gsplat 19.85 (480,577 splats), Vulkan 21.21; bedroom 20.05 / 20.75 / 20.82. Next: find what Vulkan does
      differently from Metal on the van (needles 23 % against 40 %).*
      *Explained: Metal resets opacities every 3,000 steps (the other two never do) and runs the colour grid on
      locked-exposure captures (the other two switch correction off). Metal with both off matches Vulkan: van
      low views 20.22 → 21.24 (Vulkan 21.21), needles 39.5 % → 22.1 %; bedroom 20.05 → 20.68 (Vulkan 20.82).
      Grid off when exposure is locked: done on the Mac (measured as predicted). Resets: off by default on the Mac (van low views 20.62 → 21.26, needles 39 % → 22 %; benchmark scene 28.88 → 30.20); opacity decay measured, same as no reset, not added.
      Web research: no published training-side change recovers more than 0.2 dB on extrapolated views (Mind
      the Gap, arXiv 2607.01556); coverage and generative repair (Difix3D+) do. Warped pseudo-views from LiDAR
      depth, measured: van 16.79 → 16.83, bedroom 17.84 → 17.63 on unseen low views, ordinary views −0.4 to
      −0.5 dB; not adopted.
      Research review of 16 supplied documents: ranked tests in Q11_OFF_ANGLE.md.*
- [x] **Fog in exports** (Q2): automatic lossless invisible-splat clean (`peakContributionLive(trainOnly: true)`,
      threshold `1/255`) now runs at the end of Metal training before `snapshot()` (escape hatch
      `SPLAT_NO_EXPORT_CLEAN=1`; never peeks at held-out views). Measured on Mac Metal (`smoke`, 2,000 steps,
      600 k cap):
      `room/ordinary` `589,236 → 493,849` splats (`−16.2 %`, faint `25.8 % → 19.2 %`, PSNR `19.05` vs `19.10`,
      reopen Δ `0.00`, `89 s`), `room/low` `589,405 → 493,870` (`18.64` vs `18.63`), `van/ordinary` `592,700 →
      543,184` (`−8.4 %`, faint `14.1 % → 11.3 %`, `19.62` vs `19.62`), `van/low` `591,800 → 539,670` (`19.03` vs
      `19.01`). Also measured interactive Auto Clean `thr = 0.02` (`−30` to `−40 %` splats, faint `26 % → 7.8 %` /
      `14.2 % → 5.5 %`, `0.00` to `−0.05 dB`). *Done 2026-12-22 on Metal; Linux worker & post-block-merge census
      still to wire.*
- [ ] **Presets leave too little refinement** (Q3): `densifyStop` stored as a fraction of the steps (about 0.5) in
      every preset; the Mac inspector rescales it when steps change, as the CLI already does.
- [x] **Resume loses optimiser state on the Mac** (Q4): checkpoint Adam moments, step count and colour grids
      atomically alongside the checkpoint PLY (`checkpoint.ply.opt`). Linux (gsplat and Vulkan): write resume state
      periodically every 5 minutes (`SPLAT_RESUME_INTERVAL_SEC`), not only on pause. *Done 2026-12-21.*
- [ ] **Remote solve differs from local** (Q5): one recipe on both sides (the Mac uses COLMAP SIFT locally but
      SIFT + LightGlue + pycolmap remotely); show the alignment and refinement lines on the Mac. *(2026-12-21: fixed
      `linux/splatworker/processing.py` returning `None` for `stats` because `run_request` returns the stats dict
      directly.)*
- [x] **Pose refinement can move single frames 20–28 cm** (Q6): own pose solver (`tools/splatprep/pose_ba.py`) held to
      the recorded path, per-frame moves in `splatprep.log`, and the Mac says whether refinement was accepted.
      *Done 2026-12-18, measured on the Mac with three iPhone captures (section 5 notes, "Q6"); not yet run on the
      Linux worker.*
- [ ] **Colour correction taking over** (Q7): reproduce on the van and drone sets with the benchmark; decide on
      one design (see milestone 3, appearance) instead of a fifth patch.
- [ ] Held-out photos are folded into the last steps of training (they are never trained on today).
- [x] Mac release builds use `-O`, not `-Ounchecked`; fix security finding F1 (symlinks in a worker's output zip
      can write anywhere on the Mac). *Done 2026-12-21: `mac/Package.swift` uses `-O`, `ZipUtil.unzip` uses
      `ZipReader.extract` on macOS too with resolved-path containment checks, and `RemoteFrameExtraction` rejects
      symlinks before moving entries.*
- [x] The worker's `Region` docstring matches the code (splats are not confined to the region). *Done 2026-12-21.*

Done when: every item is ticked with numbers, and the van capture trains to within 0.5 dB of its best known result
on every strategy and trainer.

### Milestone 2 — One trainer specification (1–2 weeks)

- [x] One defaults file (`shared/training_defaults.json`) checked in CI against `TrainingConfig.swift` (`swift test`),
      `config.py` and `presets.py` (`pytest`), and `linux/vktrain/src/config.h` (`pytest`); 57 shared keys + 4 presets
      verified verbatim. *Done 2026-12-22.*
- [ ] Golden-config tests: the same small synthetic scene and seed through all three trainers; losses and
      gradients agree within tolerance. The Vulkan self-test already has the reference; extend it to gsplat and
      Metal.
- [ ] Cross-trainer parity in the benchmark: the same scene scores within 0.3 dB on Metal, gsplat and Vulkan. A
      trainer that can't hold parity is labelled experimental and is never a default.
- [x] A Mac test target (`swift test` — `SplatStudioTests`) in CI (`mac-dev.yml`): config parity against
      `shared/training_defaults.json`, tolerant decoding, `ZipReader` traversal/symlink security (F1), streaming PLY
      + `antialiased` round-trip (Q13), `PoseRefiner` math/chain-rule gradients (D3), `AutoClean` parity with Linux,
      `BlockPartitioner` completeness/disjointness/cameras, `BlockMerger` overlap removal, `CropRegion` geometry/rays,
      `GaussianCloud` invariants, and `MetalTrainer.relocation` MCMC math (`13/13` passing). *Done 2026-12-22.*
- [x] Split testable loss/guard helpers out of `trainer.py` (`DivergenceGuard`, `compute_depth_edge_weights` removing
      duplicate edge-weight work, `compute_regularization_loss`) and stateless queue/slot scheduling out of
      `server.py`'s `JobManager` (`linux/splatworker/scheduler.py`), with standalone unit tests in
      `linux/tests/test_scheduler_and_guard.py` and `linux/tests/test_train_helpers.py`. *Done 2026-12-22.*

Done when: a training change can't land in one trainer without a failing test in the others.

### Milestone 3 — Quality from current research (3–4 weeks)

Adopt in this order; each is one measured change. Reimplement from the papers.

- [ ] **One capped hybrid densification strategy** replacing the MCMC / adaptive choice: error-guided growth,
      MCMC-style relocation of dead splats, AbsGS-style splitting, and exchange at the cap (free the least
      important splats so growth can continue). This is where Spirula and LichtFeld have both converged. MCMC as
      shipped trails adaptive by about 3 dB on the van even when stable.
- [ ] **Mip-Splatting 3D smoothing filter** (the trainers have only the 2D dilation), and an initial-scale clamp.
      *2026-12-21: implemented on Metal (`filter3D`, off by default, baked into exported PLY scales/opacities) with
      analytic backward and GPU `compute_filter3d`. Measured on 445-photo room capture (2,000 steps, 600 k):
      `19.09` vs `19.10 dB` held-out (reopen exact `19.09 dB`, same `1m 38s` wall time, `2,208 MB` peak, depth
      AbsRel `0.0444`, normal median `10.4°`). Still to measure at 30k steps / close-up views and port to gsplat
      and Vulkan before enabling.*
- [ ] **Appearance:** evaluate PPISP (physically based per-image correction, in gsplat and 3dgrut) against the
      bilateral grid; keep one. It must not be able to absorb scene colour (Q7), and block runs need one shared
      reference.
- [ ] **Depth and normal priors applied only where views disagree** ("In Depth We Trust", 2026), not everywhere;
      normalise depth error by depth so the weight doesn't depend on scene units.
- [ ] **Pose refinement during training** on by default for capture-pose and video datasets, once the benchmark
      shows a gain. *2026-12-22: ported `PoseRefiner` to the Mac Metal trainer (`PoseRefiner.swift`, exact SH direction
      gradient + striped SIMD-reduced pose gradients in `preprocess_backward`, `SWOPT001` checkpoint persistence),
      matching gsplat and Vulkan across all three trainers. Measured on ARKit LiDAR captures (2,000 steps, 1600 px,
      600 k, `poseRefinementStart = 500`): room ordinary `19.10 → 19.08 dB` (`79s → 78s`, AbsRel `0.0446 → 0.0436`),
      room low `18.63 → 18.70 dB`, van ordinary `19.62 → 19.54 dB`, van low `19.01 → 19.01 dB`. Zero runtime/RAM
      overhead, but well-posed LiDAR captures are already within ±0.08 dB (below the +0.5 dB threshold), so
      `poseRefinement` stays `false` by default (opt-in for noisy SfM / video solves).*
- [ ] **Dense initialisation** (in progress in its own session): finish, measure against sparse initialisation
      (EDGS reports reaching 3DGS quality in a quarter of the time), make it the default only on a measured win.
- [ ] **Novel-view consistency** (the sliding-door and haze reports): opacity binarisation late in training and
      contribution-based pruning, judged by the novel-view score.
- [ ] In-run evaluation reports SSIM and LPIPS, not only PSNR.

Done when: every benchmark scene improves or holds on held-out and novel-view scores, with no scene worse by more
than 0.3 dB, and drone held-out PSNR (16–18 dB throughout the history) is above 22 dB or its cause is written down.

### Milestone 4 — Speed (2–3 weeks)

- [ ] **Mac:** remove the two waits per step (`waitUntilCompleted` after preprocess and after Adam): over-allocate
      the tile lists and read the count a step late. Move densification and the colour-grid optimiser to the GPU.
- [ ] **Vulkan:** densification on the GPU (every refine moves all parameters and both Adam moments through the
      CPU today). gsplat: stop running `torch.unique` over all splats each refine.
- [ ] **Schedules:** DashGaussian-style resolution and splat-count scheduling (about 45 % less time reported; it is
      only a scheduler). Then visible-only (sparse) Adam and FastGS-style loss-gated densification.
- [x] **Data:** stream or cache photos compressed on the Mac instead of holding all of them decoded (about 19 GB
      for 1,250 photos at 2400 px). *Done 2026-12-21: `ViewImageStore` bounded LRU (`256 MB` Mac / `64 MB` iOS) with
      reusable `MTLBuffer` pool + background prefetch, per-step/eval `autoreleasepool`, reused `renderOut`, filtered
      `snapshot()`, and 4 MB streaming PLY export. 445-photo room capture (2,000 steps, 1600 px): images-loaded
      `3,431 → 91 MB`, peak footprint `8,384 → 2,054 MB` (flat, no save spike), same `1m 32s` wall time, held-out
      `18.90 → 19.01 dB`. Confirmed at 30,000 steps (`High` preset, 681-camera van, 86 held-out views, M4 Pro):
      peak memory footprint dropped `27.71 GiB → 3.62 GiB` (`7.66×` lower, matching Spirula Studio's `3.61 GiB` at
      `1.5×` the splat cap), wall time `29m 40s → 26m 13s` (`4.96×` faster than Spirula's `2h 10m`), held-out PSNR
      `21.02 → 21.87 dB` (`+0.85 dB` vs old SplatWork, `+1.80 dB` vs Spirula's `20.07 dB`), surviving splats
      `383,914 → 654,779` (faint share `15.3 % → 4.6 %`).*
- [ ] **Solve:** global mapper first, incremental only when registration is poor (today `auto` runs both up to
      1,000 images); batch LightGlue pairs; keep descriptors on disk (the 9,824-view set needs about 40 GB in
      RAM); essential-matrix verification when intrinsics are known; a learned global descriptor for pair
      retrieval by default.
- [ ] **One memory budget** shared by every stage (decode, extraction, matching, training, upload), replacing the
      five separate guards, with a stress test on a large set and on low RAM.

Done when: each preset's time on the baseline machines drops by at least 30 % with quality held, and no stage can
exceed the memory budget in the stress test.

### Milestone 5 — Networked processing done properly (3–4 weeks)

- [ ] **Block split by visibility**, not only by box: each block gets its cameras plus a ring of outside cameras
      that see into it; outer blocks are clipped to robust scene bounds instead of reaching to infinity.
- [ ] **Merge v2:** drop splats by extent across the cut, not by centre; one shared appearance reference and one
      skybox for all blocks; a short joint fine-tune of the merged scene. Spirula reports 0.1 dB lost on a 3-part
      merge and admits exposure seams — beat that.
- [ ] **Block benchmark:** 1, 2 and 4 blocks on one scene, single device versus several; seam score (held-out
      photos that straddle a cut). Blocks trained on different trainers must hold parity (milestone 2).
- [ ] **Transfers:** one path for every upload — chunked, resumable, checksummed (the worker still takes a single
      POST of up to 20 GB); a test above 16 batches and with a dropped connection.
- [ ] **Worker housekeeping:** free-space check before accepting work, orphan clean-up after cancel (known leak),
      a retention policy for datasets and jobs.
- [ ] **Scheduler soak test:** a scripted mixed queue (process, train, blocks, cancel, pause, migrate) on the RTX
      4080 + Radeon 610M before each Linux release. Slow GPUs take processing and decode, and training only when
      the user chooses.
- [ ] **Transport security** (findings F10, F22, F17, F18, F27, F11): TLS with a certificate pinned at pairing,
      tokens bound to it, `--serve-worker` authenticated.

Done when: a 2-device block run is at least 1.6× faster than one device, within 0.3 dB, with no visible or measured
seam, and the soak test passes three times.

### Milestone 6 — Easy to use (2–3 weeks)

- [ ] **Easy mode is the product:** three presets, no numbers. The app picks splat cap, image size, steps, blocks
      and devices from the scene and the hardware. Learning rates and the other 40-odd raw settings sit behind an
      expert switch, with validation between them.
- [ ] **No silent bad results:** the divergence guard, the colour guard, low photos-placed and a blurry capture
      each stop with one sentence on what happened and what to try.
- [ ] **Capture guidance** (iPhone): per-frame blur score carried into training weights; a motion gate in Stereo
      mode; coverage feedback from the LiDAR mesh for rooms.
      *2026-12-18: live coverage feedback built (Coverage overlay by viewing direction, height bar and hints,
      summary on Capture saved; audit E1). Not yet field-tested; the blur weights and Stereo motion gate remain.*
      *2026-12-18, asked for by the user ahead of the scope freeze: dots behind surfaces hidden, live 3D preview with the
      weakest areas marked, continued LiDAR scans, ultra-wide photos added to a finished capture (placed by
      `tools/splatprep/extra_photos.py`, notes "Added photos" in section 5) and cropping. Built and tested on recorded
      captures; none of it has run on a phone yet.*
- [ ] **GTK parity** in this order: LiDAR depth from capture bundles, Easy mode, the preparation screen, then the
      rest of old phase 2.
- [ ] First run: hardware check, model downloads with sizes and licences, **Try a sample**.
- [ ] Copy diagnostics in every app.

Done when: a new user on each platform gets a good splat from the sample and from their own capture with no
settings changed.

### Milestone 7 — Hardening (old phase 1; can run beside 5 and 6)

- [ ] Re-check all 55 scan findings against `main`; fix every high and medium (untrusted files: PLY / ZIP bounds,
      symlinks, `..`; authentication everywhere; pairing-code limits). Fresh scan afterwards.
- [ ] Fuzz the parsers for a night without a crash.
- [ ] Commercially safe defaults: ALIKED or SIFT + LightGlue instead of SuperPoint; a permissive sky mask; depth
      priors only from Apache-2.0 weights (Depth Anything 3 BASE / SMALL / METRIC-LARGE; not GIANT / LARGE).
- [ ] Written real-hardware passes: Windows + NVIDIA, a discrete AMD card, RTX 50, iPhone, a three-device block
      run.

### Milestone 8 — Distribution and public beta (old phases 3–5)

Signing and notarization (Mac, Windows), a real Flatpak id and Flathub, TestFlight, download pages, capture guide,
troubleshooting, accessibility, localizable strings, then a 10–20 tester beta and 2.0 after two quiet weeks.
Unchanged from the 2026-11-15 plan; the user's decisions in section 7 gate it.

## 5. Issue register

Update this table whenever an issue is touched. "Fixes so far" is there so the next fix replaces them.

| ID | Issue | Evidence | Fixes so far | State |
|---|---|---|---|---|
| Q1 | MCMC training collapses above about 1 M splats | Van capture, block of 322 photos at 2400 px, cap 3.1 M: PSNR 19 → 11 dB near step 8,000 on **both** gsplat and Vulkan (2026-11-17); splats leave the block region, 94 % cut at export. Capped at 1 M: stable at 18–20 dB. Adaptive (430 k): 24–27 dB. | none | **Open.** Test in this order: (a) cap 3.1 M with depth, normal, colour correction and long-axis split off — done 2026-11-17, it collapsed earlier, see below; (b) `noiseLR` 0, then scaled by 1 / extent²; (c) noise gated to zero outside the region and relocation sampling limited to splats inside it; (d) long-axis split off alone (it shrinks the long axis a second time after relocation). Add the divergence guard regardless. |
| Q2 | Low-opacity fog and floaters in exports | Mean opacity 0.12–0.16 on the van; Auto clean's census says invisible splats are "often most of the file" | 2026-12-22: automatic lossless `peak < 1/255` export clean on Metal (`trainOnly`, `−8.4` to `−16.2 %` splats, `+0.00 dB`, `0.00` reopen Δ); `thr = 0.02` measured (`−30` to `−40 %` splats, `0.00` to `−0.05 dB`) | Improved on Mac; Linux export & post-block-merge census open (milestone 1, 3) |
| Q3 | Presets densify until near the end | Balanced 12 k of 15 k, Preview 4 k of 5 k; High measured better at 14 k of 30 k | 2026-12-21: Mac inspector and CLI now rescale `densifyStop` proportionally when `iterations` changes | Partly solved: preset ratios still to measure & update |
| Q4 | Resume restarts the optimiser (Mac); crash loses the run (Linux) | Adam moments zeroed on load; resume state written only on pause | 2026-12-21: Mac checkpoints `SWOPT001` Adam moments + grids atomically with PLY; Linux gsplat & Vulkan save resume state every 5 min | Fixed |
| Q5 | Remote and local solves differ | Different features and engines; stats and log lines dropped | 2026-12-21: fixed `processing.py` `stats` key (`result.get("stats", result)`) | Partly solved: unified recipe & Mac log display open |
| Q6 | Pose refinement outliers | 17 of 431 cameras differ by 20–28 cm between two solves of one capture. COLMAP's bundle adjuster ignores the recorded poses, so a tenth fewer matches moved cameras up to 27 cm | PoseSanity; 2026-12-18: own solver replaces COLMAP's adjuster | Fixed on the Mac (2026-12-18, notes below): at most 12 cm, 6 cameras over 5 cm instead of 59. Linux worker not measured |
| Q7 | Colour correction absorbs scene colour | Drone held-out 14.9 → 9.3 dB; fired on both collapsed van blocks | 4 (off when exposure locked, opt-in, on by default, safeguard) | Open: needs one design. 2026-11-17: the safeguard fired on every Mac adaptive run because it ran on the step of an opacity reset (fixed: waits 500 steps). With the grid then staying on, ordinary held-out PSNR is about 1 dB lower on the van and 0.5 dB on the bedroom than with it off ([Q11_OFF_ANGLE.md](Q11_OFF_ANGLE.md)). 2026-11-18: the grid is on by default only on the Mac, and the Mac's locked-exposure rule does not cover it, so on SplatWork Capture data Metal trains with it while gsplat and Vulkan train with no correction; grid off gives +0.55 to +0.65 dB on low views and +0.4 to +0.6 dB on ordinary held-out views (van, bedroom). Done 2026-11-18 (Mac): the locked-exposure rule switches the grid off too (van 20.22 / 22.33 → 20.62 / 22.73, bedroom 20.05 / 20.90 → 20.67 / 21.58). Still open for captures with varying exposure |
| Q8 | Block seams and per-block colour | Hard crop by centre; per-block grid mean; sky from one block | none; never measured | Open (milestone 5) |
| Q9 | Camera solve fragility (video, fisheye, drone) | About 12 fix commits; drone places 904 of 1,225 photos | many | Partly solved; needs benchmark numbers |
| Q11 | Off-angle views smear into needles and streaks | Van capture, adaptive, 2026-11-17: clean from the capture direction, broken lettering and streaks from a side angle; earlier sliding-door report. Measured with the holdout-sector score (`tools/eval/novel_views.py sector`, [Q11_OFF_ANGLE.md](Q11_OFF_ANGLE.md)): van sector 15.04 dB against 19.99 dB for ordinary held-out photos | 1 that worked (2026-11-17): the Mac's adaptive strategy pruned every splat drawn wider than 10 % of a photo, deleting close-range surfaces while it densified; removed, with no reset on the last densify step and no evaluation right after a reset → van sector 17.84 dB (+2.8), ordinary 22.24 (+2.3); bedroom sector +1.3, ordinary +0.9. 2 more on 2026-11-18, both Mac-only departures from the other trainers: the colour grid ran on locked-exposure captures (off now: +0.4 to +0.6 dB), and opacity resets (off now: van low views +0.6 dB, needles 39 % → 22 %, benchmark scene +1.3 dB). Measured and not adopted (all within ±0.3 dB noise): larger splat budget and the High preset, neighbouring-view photo consistency, warped pseudo-views from LiDAR depth, opacity decay, needle limit 4, flatness, LiDAR depth weight 0.5, SH degree 1, SH band penalty, solid-or-gone opacity (kept as an off-by-default Mac option: 38 % fewer splats), contribution pruning (40 % fewer splats, same scores); `opacityReg` 0.001 earlier | **Open, improved.** Sector views are still 4.4 dB below ordinary ones. Next: multi-view depth / normal consistency (PGSR style, not yet implemented); how much of the gap is missing coverage; the same sector split on gsplat and Vulkan |
| Q12 | gsplat Adaptive barely densifies | Van block 1, gsplat 1.6.0, 2026-11-18: 33,060 splats and 18.60 dB held-out, against 375,000 splats for the Vulkan trainer on the same settings. gsplat after 1.5.3 resets opacities every 3,000 steps (1.5.3 never did, through a precedence bug the Vulkan trainer copies), and each reset halves the count | 1 (2026-12-02) | **Fixed in Linux 1.7.19, confirming run owed.** No resets: 20.69 dB held-out, 504,859 splats (`j6280a5d014b`). `opacityReset` is off by default in all three trainers |
| Q13 | Saved PLYs drawn without anti-aliasing | All three trainers train anti-aliased by default; the Mac PLY writer and reader and the Linux trainers' PLY output dropped the flag, so a reopened `.ply` (and every `.ply` scored by `tools/eval/novel_views.py`, which does not pass `--aa`) was drawn without opacity compensation: drone 22.47 → 20.64 dB, room 22.18 → 21.98 dB. Found by the parallel Codex audit ([AUDIT_2026-12-17.md](AUDIT_2026-12-17.md)) | 1 (2026-12-17): every PLY writer records `comment splatstudio_antialiased 1`, the Mac reads it | **Fixed.** Absolute numbers in Q11_OFF_ANGLE.md are understated by 0.2–1.8 dB; re-score the reference runs with `--aa` |
| Q14 | Stereo captures: wrong lens offset, size and focal lengths | Three faults in one solve: Apple's `extrinsicMatrix` was read the wrong way round (ultra-wide on the wrong side of the wide), the factory lens values were saved but never sent to the solver, and COLMAP's rig mapper returns an arbitrary size although it knows the metres between the lenses. Bedroom against its LiDAR scan: 5.4 times too large, only 52 of 92 checked photos within 10 cm | 1 (2026-12-18): offset turned round, factory values sent (`K`), size measured from the lens pairs (`tools/splatprep/rig_scale.py`) | **Fixed on the Mac** (notes below): 94 of 94 photos within 3 cm, 3 % too large. Re-prepare older stereo projects. Not measured: a trained splat, and stereo video on SplatWork for Linux, which now takes the size step too |
| Q10 | Capture blur | Earlier limits were undone by ARKit | 5; confirmed at 1/250 s on a phone 2026-11-16 | Solved for LiDAR mode; Stereo mode has no motion gate |
| R1 | Memory exhaustion | 5 incidents incl. two kernel panics; 30k-step Mac runs spiked to 29–34 GB (swap/disk full) | 5 local guards; 2026-12-21: Mac streaming `ViewImageStore` + per-step/eval `autoreleasepool` + reused `renderOut` + streaming PLY export (`8,384 → 2,054 MB` on 445-photo room, flat) | Improved on Mac; unified cross-stage budget still open (milestone 4) |
| R2 | GPU slots, queueing, migration | 7 releases in 3 days; a job queued for ever beside an idle GPU (fixed 1.7.15) | 1.7.3 – 1.7.15 | Works on the RTX 4080 + 610M (migration confirmed 2026-11-17); needs the soak test |
| R3 | Uploads | 400 above 16 batches; single 20 GB POST on the worker | resumable batches, compose fix | Open: one transfer path |
| R6 | A full disk ends the app or leaves files behind | Mac, 2026-12-20: 6.6 GB into an iPhone capture the disk filled; `FileHandle.write(_:)` raises an Objective-C exception Swift can't catch, so SplatWork quit and left the file | Capture receiver: space checked first (`507`), `write(contentsOf:)`, leftovers removed; same call replaced in the prepare log and mask editor. Checked on a 200 MB disk: five cases, no crash, nothing left behind | Solved for receiving on the Mac. Open: no space check before preparing or training; SplatWork for Linux reports a full disk but doesn't check first |
| R4 | Cancelled multi-device run leaves photos on workers | STATUS.md | — | Open |
| R5 | The integrated Radeon 610M is about 60× slower than the RTX 4080 for training | 0.9 steps/s | "slow slot" + migration | Keep it for decode / processing; training only by choice |
| S1 | Security findings | 55 found, about 50 open; F1 high | 5 fixed | Open (milestones 1, 5, 7) |
| P1 | Vulkan matching (`splatwork-vk-match`) | 2.7× OpenCV on a Steam Deck; matching is seconds per capture | stage 1 shipped | Closed: stage 2 not worth it |

**Q1 test (a), 2026-11-17 (job `j71f8a9b1859`, Vulkan trainer, RTX 4080):** with depth, normal, colour correction
and long-axis split all off, MCMC collapsed **earlier** — 16.0 dB at step 4,000, 12.1 dB at step 5,500 with only
416 k splats, 13.1 dB at step 10,000. So those terms are not the cause; depth supervision was holding the run
together. The fault is in the MCMC core on this scene (position noise, relocation, opacity regulariser, or splats
leaving the region; scene extent 5.1). Tests (b) and (c) are next; (d) is ruled out as the main cause.

**Q1 test (b), 2026-11-17 (gsplat trainer, RTX 4080, block 1 settings, cap 3.1 M, 12,000 steps; training-view
PSNR from the job log):** position noise is the cause.

| `noiseLR` | Job | At 5,500 | On reaching the cap | At 12,000 |
|---|---|---|---|---|
| 5e5 (default) | `j5d00d5c21b4` | 19.5 at 3,700, then falling | 11.7 at 9,400 | cancelled |
| 5e4 | `jbd57a121036` | 19.8 | 19.9 at 10,500 | 20.4 |
| 0 | `jd8bc12e5ce8` | 20.2 at 5,700 | 20.9 at 9,700 | 21.5 |

The 5e4 and 0 runs used a 12,000-step schedule (faster learning-rate decay), so they are not like for like with
the default run. Control `j250032af5bb`: `noiseLR` 0 with the original 60,000-step schedule stayed at 18.3–20.8 dB
through step 13,500 (cap reached at about 9,700). So the noise is necessary for the collapse.

Fix under test: `noiseMaxSigma` (all three trainers, off by default, Linux 1.7.16) limits the noise step along
each axis to that many of the splat's own standard deviations.

**Q1 fix measured, 2026-11-18: the limit does not work, and neither does weaker noise.** Same settings, gsplat,
RTX 4080, 60,000-step schedule, Linux 1.7.16:

| Run | Job | Result |
|---|---|---|
| `noiseMaxSigma` 1 | `jc21df0ca64d` | 18.7 dB at 6,500 → 12.8 at 8,500; out of memory at 8,900 |
| `noiseMaxSigma` 0.1 | `jc990f8d89cd` | 17.4 at 8,500 → 15.2 at 9,200 → 12.0 at 11,000 |
| `noiseLR` 5e4 | `j31519490805` | 19.1 at 7,500 → 15.3 at 9,000; out of memory at 10,400 |
| `noiseLR` 0 (control) | `j250032af5bb` | 18.3–20.8 through 13,500 |

So large jumps are not the mechanism: any noise collapses the run once the count passes about 1 M, only later
when it is weaker. The collapsed runs run out of GPU memory in the rasteriser at a count that fits when healthy,
so splats cover far more screen than normal (very near cameras, or very large); which one is not known.
`noiseMaxSigma` did not help and should be removed (rule 2) unless the next step finds a use for it.
Next: stop testing blind. Log splat statistics during an MCMC run (share with the noise gate open, scale
percentiles, distance to the nearest camera, tile intersections per splat) and compare a healthy and a
collapsing run at the same step; this is part of milestone 0's divergence guard.

**Q1 splat statistics, 2026-11-18 (Linux 1.7.17, same settings; sizes and distances as a share of the scene
extent):** with noise, most splats go nearly transparent and drift away from the scene; they do not grow.

| At step 9,500 | Default noise (`j029164f6dbf`, 11.4 dB) | Noise off (`jab6e1567c87`, 18–19 dB) |
|---|---|---|
| Opacity under 0.005 (noise gate open, counted dead by relocation) | 73.0% (15.9% at 4,500) | 22.0% (17.2% at 6,000) |
| Opacity under 0.05 | 96.0% | 71.1% |
| Median distance to the nearest camera | 0.72 (0.19 at 4,500; 0.88 at 10,000) | 0.16 |
| Median size | 0.0077 | 0.0026 |
| Largest screen radius in one render | 19,446 px (44,934 at 10,000) | 3,445 px |

Reading (not yet tested): a runaway. Faint splats get full noise, walk off the surfaces to where no photo
constrains them, stay faint, and are relocated onto the live splats, whose opacity is shared out among the
copies; 5% growth per 100 steps adds to it. Above some share of faint splats the live ones are diluted faster
than training restores them. A few splats that end up next to a camera explain the out-of-memory failures.
Fix candidates, to measure one at a time: (1) no growth while the faint share is high (for example over 30%);
(2) no noise for a splat no training camera sees; (3) a cap that follows what the scene needs rather than
`maxGaussians` (the hybrid capped strategy of milestone 3). `noiseMaxSigma` is still to be removed.

**Q1 candidate (1) measured, 2026-11-18: the growth pause slows the collapse and does not stop it.**
`mcmcGrowthMaxFaint` 0.3, default noise, Linux 1.7.18 (which also removed `noiseMaxSigma`), job `j1c80070b164`:
growth paused from step 8,000 at about 1.22 M splats; 19.3 dB at 6,500, 16.3 at 8,500, 15.6 at 9,000,
12.3 at 13,100 with 1.28 M splats. The splats did not drift (median camera distance 0.21 at 9,000, faint share
held near 30%), but the share under opacity 0.05 kept rising (76% at 6,500, 87% at 9,000) and the largest splats
grew (99th percentile size 0.052 → 0.106). So the drift is a symptom, not the cause, and the collapse is not a
matter of the count passing the cap either: it happens at 1.28 M. `mcmcGrowthMaxFaint` was removed in Linux
1.7.19. Three fixes have now failed (noise limit, weaker noise, growth pause); the only stable
configuration measured at this cap is `noiseLR` 0. Open: whether a 1 M cap with default noise is stable on gsplat
too (it was on Vulkan, `j02233f519bc`), and how a full noise-off run scores on held-out views against Adaptive.

**Q1 full run with noise off, 2026-11-18 (job `j1aea8a07ae5`, gsplat, RTX 4080, block 1, cap 3.1 M, `noiseLR` 0,
60,000 steps):** it trains to the end without collapsing. Training-view PSNR, mean of the logged steps: 22.9 dB
at 20,000–25,000, 24.2 at 30,000–35,000, 25.9 over the last 5,000 (25.3 at step 60,000). Adaptive on the same
block (`j1db72b4612d`, 375 k splats while training, 211 k written): 22.6, 23.0 and 24.5 (24.0 at step 60,000). So
noise-off MCMC is about 1.4 dB higher on training views, with three caveats. (1) The dataset has no held-out
photos, and training-view scores favour the run with more splats, so this does not show it is better from new
angles. (2) Most of the budget is wasted: at step 60,000, 74% of the splats are under opacity 0.005 and the
median size is zero (18% at 15,000, 28% at 20,000, 73% at 50,000). Without noise, dead splats are never moved
anywhere useful once relocation stops at step 19,000, so about 0.8 M of the 3.1 M do the work. (3) It took
8,435 s against 2,905 s, and the file holds all 3.1 M splats. Next: the same pair with a held-out set, and a
noise-off run capped near 1 M, which should match this one at a third of the cost if the dead share is the
whole story.

**Correction, 2026-11-20:** the Adaptive reference above (`j1db72b4612d`) ran on the **Vulkan** trainer, not gsplat,
so that 25.9 against 24.5 dB compares two trainers as well as two strategies. It is not like for like.

**Q1 held-out comparison, 2026-11-18 (gsplat, RTX 4080, Linux 1.7.18, block 1, 322 training photos, 44 held-out
photos: every eighth photo whose two neighbours are in the block; 60,000 steps):**

| Run | Job | Held-out PSNR | Held-out SSIM | Training PSNR (last 5,000) | Splats | Time |
|---|---|---:|---:|---:|---:|---:|
| MCMC, `noiseLR` 0, cap 1 M | `j510d2cfa149` | 20.82 dB | 0.612 | 25.0 dB | 1,000,000 | 6,872 s |
| Adaptive | `j483670f28fd` | 18.60 dB | 0.576 | 21.5 dB | 33,060 | 5,933 s |

Held-out PSNR along the way (MCMC / Adaptive): 18.9 / 16.3 at 10,000, 20.1 / 17.1 at 20,000, 20.5 / 18.3 at
30,000, 20.7 / 18.5 at 40,000. Noise-off MCMC at 1 M is stable and 2.2 dB ahead on held-out views, but the
baseline is weak: **gsplat's Adaptive strategy ends with 33,060 splats on this block** (it starts from 38,144
points, peaks near 67,000 and is pruned back), where the Vulkan trainer's Adaptive reached 375,000 and 24.5 dB on
training views. That under-densification is a separate fault in the gsplat trainer and needs its own entry before
this pair says anything about MCMC against Adaptive in general. The 1 M cap costs 0.9 dB on training views
against the 3.1 M run (25.0 against 25.9), so the dead splats are not the whole story; 65% of the 1 M are still
under opacity 0.005 at the end. The gap between training and held-out views is 4.2 dB for MCMC. Next: find why
gsplat Adaptive does not densify here, then repeat this pair; a Vulkan Adaptive run with the same 44 held-out
photos would give the missing cross-trainer number.

**Q1 on the Mac, 2026-12-18 (Metal trainer, `SplatStudio --train`, High preset: 30,000 steps, cap 1.5 M, 1600 px;
iPhone LiDAR capture of a room corner, 262 photos with ARKit poses, every eighth photo held out = 33 views):**

| Strategy | Held-out PSNR | Held-out SSIM | Training PSNR (step 30,000) | Splats trained / exported | Peak memory |
|---|---:|---:|---:|---:|---:|
| MCMC (shipped default) | **23.75 dB** | **0.758** | 26.5 dB | 1,500,000 / 840,878 | 15.7 GB |
| Adaptive | 23.44 dB | 0.749 | 27.1 dB | 1,500,000 / 1,500,000 | 17.1 GB |

Held-out PSNR along the way (MCMC / Adaptive): 20.8 / 21.3 at 2,000, 22.7 / 23.1 at 10,000, 23.8 / 23.3 at
20,000. Adaptive leads until 12,000 and is behind from 14,000; it wins 14 of the 33 views, and the worst view
(000232, a close look along the cabinet) drops from 15.9 to 14.1 dB. MCMC did not collapse at 1.5 M on the Metal
trainer here: held-out PSNR climbed to 23.8 dB by 24,000 and then stayed within 0.1 dB. Both trained at about 20
it/s once at the cap (MCMC 25 min wall clock; Adaptive's 50 min wall clock is twice what its step rate implies,
so the run was held up, probably by the Mac sleeping, and is not a timing). **So this scene does not support
making Adaptive the default for High on the Mac**: it is 0.3 dB and 0.009 SSIM behind, with 78 % more splats in
the file. This is one scene and one run of each; every-eighth-photo views do not score off-angle quality (Q11),
and it does not test the van capture, where the gsplat and Vulkan trainers collapsed at a 3.1 M cap (2026-11-17).
**Decision, 2026-12-18: MCMC stays the default in all three trainers;** the uncommitted change to Adaptive was
undone. Q1 itself stays open.

**Q1 / Q11 low views on the Mac, 2026-12-18 (same capture and High preset; `novel_views.py sector --by low`: the 26
lowest photos held out as well as every eighth photo, 206 training photos):**

| Strategy | Low PSNR | Low SSIM | Ordinary PSNR | Ordinary SSIM | Splats | Needles | Opacity < 0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MCMC | 19.48 dB | **0.693** | **23.70 dB** | **0.760** | 832,664 | 16.7 % | 17.3 % |
| Adaptive | 19.61 dB | 0.681 | 23.43 dB | 0.753 | 1,500,000 | 27.0 % | 10.6 % |

On the low views PSNR is a tie (Adaptive +0.1 dB, ahead on 16 of 26) and SSIM favours MCMC on 24 of 26. Both lose
about 4 dB against ordinary held-out views, so on this scene the strategy is not what limits low views. One run
each. The test is mild: the held-out low cameras are a median 6 cm, at most 23 cm, from a training camera. Training
times (48 and 30 min) are not comparable: the Mac went from battery to mains power between or during the runs. The
decision to keep MCMC stands.

**Q1 visible-only MCMC regularisation, 2026-12-21 (Metal, gsplat and Vulkan trainers):** applying MCMC `opacityReg`
and `scaleReg` to every Gaussian on every step decayed unseen splats on >90 % of steps on large captures (~74 % dead
by step 30,000 on the ambulance capture). Limiting both regularisers to splats visible in the current camera
(`tilesTouched > 0` on Metal and Vulkan, `info["radii"] > 0` on gsplat, keeping the `1/N` and `1/(3N)` scaling) was
measured on Metal:

- **Ambulance capture (30,000 steps, 1.5 M cap, 86 held-out views):** `20.97 → 21.82 dB` (`+0.85 dB`), surviving splats
  `387,906 → 873,998` (`2.25×`), faint share before step 14,000 `<2 %` vs. `53 %`. Late relocation (`20.49 dB`) and
  linear opacity-reg decay (`21.00 dB`) did not beat baseline and were removed.
- **Room capture `2026-11-17 17.22.00` (2,000 steps, 600 k cap, 1600 px, 56 held-out views, with the memory overhaul):**
  held-out PSNR `18.90 → 19.10 dB` (`+0.20 dB`, ahead at all four eval points: `18.35 / 18.61 / 18.91 / 19.10` vs.
  `18.13 / 18.23 / 18.58 / 18.90`), depth-normal loss `0.226 → 0.196`, surviving splats `488,972 → 589,236`
  (`81.5 % → 98.2 %` alive), peak footprint `8,384 → 2,230 MB`.

Ported to gsplat (`linux/splatworker/trainer.py`) and Vulkan (`linux/vktrain/shaders/reg_grad.comp`, `gpu_splat.cpp`,
`trainer.cpp`, `selftest.cpp` with a new `visOnly` kernel check); confirming gsplat / Vulkan runs on the RTX 4080
(including testing whether this also fixes the >1 M MCMC collapse) are next.

**Q6 pose refinement, 2026-12-18 (Mac, COLMAP 4.2.1 matches and triangulation).** Same solver database for old and new,
15 % of the point tracks withheld from both, three runs each with a different further 10 % removed. "Error" is the
distance of the withheld matches to their epipolar lines, cut off at 3 px (mean of the three runs); "spread" is how far
a camera moves between runs after a best fit:

| Capture | Phone poses | Old error | New error | Old spread p90 / max | New spread p90 / max | Cameras over 5 cm, old / new | Time old / new |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ambulance, 431 photos | 1.670 px | 0.860 px | **0.825 px** | 9.3 / 26.6 cm | 1.2 / 11.9 cm | 59 / 6 | 13 / 20 s |
| Room corner, 262 | 1.542 px | 0.774 px | **0.762 px** | 0.1 / 0.7 cm | 0.1 / 0.6 cm | 0 / 0 | 13 / 20 s |
| Bedroom, 445 | 1.787 px | 0.713 px | **0.692 px** | 0.2 / 1.3 cm | 0.2 / 1.9 cm | 0 / 0 | 39 / 54 s |

With identical input both solvers repeat exactly; the spread comes from which matches there are. The weighting of the
first alignment step was chosen on these same withheld matches, so the error column flatters the new solver slightly.

Training the ambulance (Metal, Balanced, MCMC, `novel_views.py sector --by low`: 43 lowest photos and every eighth photo
held out, the same photos in every run):

| Camera poses | Ordinary PSNR (49) | Ordinary SSIM | Low PSNR (43) | Low SSIM |
|---|---:|---:|---:|---:|
| Phone, not refined | 23.10 dB | 0.710 | 16.56 dB | 0.583 |
| Old refinement, two runs | 23.68 / 23.62 dB | 0.724 / 0.726 | 18.44 / 18.54 dB | 0.617 / 0.613 |
| New refinement | **24.25 dB** | **0.736** | 18.75 dB | 0.615 |

Ordinary views gain 0.6 dB on average but only 0.2–0.3 dB at the median: photo 000384 alone gained 8.8 dB, because the
old code had put it 17 cm off. Low views are a tie (21 and 27 of 43 better). Each photo is scored from its own refined
pose, so the numbers judge poses and splat together. **The phone's tracking really does jump:** photos 388–396 were
recorded 14 cm and 2° off. A first version of the solver held them there (withheld matches to other photos 15 px off, photo
000392 5.9 dB worse) because triangulating from recorded poses discards the matches that show the jump.
`align_to_matches` now runs first, on the matches themselves: 24 px with phone poses, 1 px old, 0.56 px new. Not measured:
the Linux worker (pycolmap engine checked on a 25-photo capture only) and training on the other two captures.

**Added photos, 2026-12-18 (`extra_photos.py`, Mac, COLMAP 4.2.1).** 24 wide and 24 ultra-wide photos from a stereo capture of
the bedroom (2400 px, no lens-distortion correction) placed in 223 photos of its LiDAR scan. The two lenses are a fixed
1.93 cm apart, which the solver is not told, and the stated focal lengths were set 4 % too long and 3 % too short on
purpose:

| Version | Placed | Focal length factors found (right: 0.962 / 1.031) | Lens offset error, median / p90 / max | Rotation between the lenses, median |
|---|---:|---:|---:|---:|
| Matches chosen once, with the stated focal length | 48 of 48 | 0.993 / 1.005 | about 10 cm | 1.04° |
| Matches chosen again as the focal length moves | 48 of 48 | 0.951 / 1.046 | **0.64 / 1.12 / 1.36 cm** | 0.33° |

Through the whole Mac path, with 24 ultra-wide photos only and focal lengths 3 % off: 22 of 24 placed, the other two left
out. Not measured: whether a splat trained with such photos is better, and photos taken with the app itself.

**Crop before training, 2026-12-18 (Metal, Balanced, 7,000 steps, cap 800,000, MCMC; the December room corner, box 1.43 × 1.14 ×
0.93 m).** Cropping goes through the photos' masks, so no trainer changed. Scored on the pixels of held-out photos whose LiDAR
surface lies in the box (14 photos with enough of them), both results cut to the box:

| Trained on | Photos | Splats in the box | Mean PSNR there | Time |
|---|---:|---:|---:|---:|
| Whole room, cut afterwards | 262 | 175,599 | 32.93 dB | 390 s |
| The box | 161 | 392,994 | **33.61 dB** | 406 s |

Better in 12 of 14 photos (+0.7 dB on average, from −0.1 to +2.5). The score counts masked pixels as perfect, so only the
differences mean anything. One scene and one run of each; not measured on gsplat or Vulkan, which read the same masks.

**Stereo captures, 2026-12-18 (`rig_scale.py`, Mac, COLMAP / pycolmap 4.2.1, Q14).** Lens offset: in 12 pairs from each of nine
captures (iPhone 16 Pro Max), 0.5 % of the matches lie in front of both cameras with the matrix read the old way, 99 % read as
the camera's pose. Bedroom capture (196 pairs), compared with up to 94 of its photos placed separately in the LiDAR scan of the same
room:

| Version | Solved size / real | Within 10 cm | Position error, median / p90 | Photos left out |
|---|---:|---:|---:|---:|
| Before | 5.4 | 52 of 92 | 6.7 / 46.8 cm | 24 of 392 |
| Offset turned round only | 103 | 62 of 94 | 5.9 / 44.6 cm | 2 |
| and the size step, without the factory lens values | 79 (flagged: its parts differ) | 65 of 94 | 2.2 / 47.6 cm | – |
| Offset, factory lens values and size step (the app) | **1.03** | **94 of 94** | **1.0 / 1.7 cm** | 2 |

The factory lens values matter most: without them the solve falls into parts of different sizes, which no single factor can
repair (a second capture took the wide lens for 1,503 px; the factory says 1,144). The size step rejects such a solve and says so. Holding the
factory values fixed throughout gave 2.1 cm, freeing them after mapping 1.4–1.8 cm, so they are freed. The size step took 35 s on
the bedroom. One capture has a reference; the reference photos were placed with the same factory lens values, so only size and
position against the LiDAR scan are independent.

**Why gsplat Adaptive stays small (Issue Q12), 2026-11-20:** the installed gsplat decides whether opacities are
reset. gsplat 1.5.3's `DefaultStrategy` tests `step % reset_every == 0 & step > 0`, which Python reads as a
chained comparison that is always false, so it never resets; the Vulkan trainer copies that on purpose. Later
gsplat (the PC has 1.6.0; `linux/pyproject.toml` allows `gsplat>=1.4,<2`) writes `and`, so it resets every
`opacityResetInterval` (3,000) steps. In `j483670f28fd` the count halves after every reset: 79,693 at 2,900 →
30,570 at 3,300; 68,225 at 8,200 → 38,308 at 9,300; 78,725 at 12,000 → 44,939 at 13,100; 83,974 at 18,000 →
27,881 at 18,700, and densification stops at 19,000 before it recovers. The reset sets opacity to
2 × `pruneOpacity`, the Mac sends `opacityReg` 0.01, and the next refinement 100 steps later prunes whatever
has fallen under `pruneOpacity`. So "the other two never reset" (milestone note above) is true only of gsplat
≤ 1.5.3. Tests queued on the PC, same block and held-out set: `opacityResetInterval` 100,000 (`j6280a5d014b`:
106,478 splats at step 4,193 where the reset run had about 43,000) and resets with `opacityReg` 0
(`je690eb042f1`). Results, read 2026-12-02 (60,000 steps, 44 held-out photos):

| Run | Job | Held-out PSNR | SSIM | Training PSNR (last 5,000) | Splats |
|---|---|---:|---:|---:|---:|
| Resets, `opacityReg` 0.01 (as shipped) | `j483670f28fd` | 18.60 dB | 0.576 | 21.5 dB | 33,060 |
| No resets (`opacityResetInterval` 100,000) | `j6280a5d014b` | 20.69 dB | 0.609 | 24.5 dB | 504,859 |
| Resets, `opacityReg` 0 | `je690eb042f1` | 20.25 dB | 0.589 | 24.2 dB | 324,284 |
| MCMC, `noiseLR` 0, cap 1 M (from above) | `j510d2cfa149` | 20.82 dB | 0.612 | 25.0 dB | 1,000,000 |

**Fixed in Linux 1.7.19 (`ee08592`):** new `opacityReset` setting, off by default; the gsplat trainer skips the
reset whatever gsplat is installed, and the Vulkan trainer reads the same key. All three trainers now agree. The
measured run also skipped large-splat pruning, which the fix keeps, so one confirming run on 1.7.19 is owed. With
the baseline repaired, Adaptive at 505 k splats is within 0.13 dB of noise-off MCMC at 1 M on held-out views.

No default has changed. Next: find why the default noise diverges on this scene and not at a 1 M cap (the noise
is scaled by each splat's covariance and by low opacity, so large faint splats move furthest), then fix the form
of the noise (for example a cap on the step relative to the splat's size or the scene extent) in all three
trainers and measure it on the benchmark. Test (c) is needed only if a noise fix leaves splats outside the region.

## 6. Research to adopt, and when

| Area | Adopt | Milestone | Notes |
|---|---|---|---|
| Densification | Hybrid: error-guided growth + relocation + AbsGS split + exchange at cap | 3 | Both GPL competitors converged here; implement from papers |
| Anti-aliasing | Mip-Splatting 3D filter | 3 | Low cost |
| Opacity | No periodic reset in the adaptive strategy | done 2026-11-18 | All three trainers now agree; decay (Hahlbohm et al.) measured the same as no reset and was not added |
| Pruning | Contribution pruning, max α × transmittance under 0.01 (RadSplat) | 1 (Q2, Q11) | Paper: no quality loss with a third fewer splats |
| Training loop | Several photos per step (MVGS) | 3 | Paper: +0.6 dB, up to 8× time; try 2 per step |
| Rasteriser | Perspective-correct splat evaluation, sorted first-16 blending (Hahlbohm et al.) | after 6 | New rasterisers in every trainer and viewer; gain is at close range and in motion |
| Appearance | PPISP vs bilateral grid | 3 | Apache-2.0 references in gsplat / 3dgrut |
| Geometry | Depth / normal priors only on inconsistent regions; PGSR-style multi-view planar consistency later | 3, later | Mesh export depends on this |
| Initialisation | Dense matcher / MVS / depth-fusion init | 3 | In progress |
| Speed | DashGaussian scheduling, sparse Adam, FastGS loss-gated growth | 4 | FastGS claims about 100 s per scene on a 4090-class card |
| Solve | Global mapper first; feed-forward poses (VGGT / π3 class) as a fallback when SfM fails, then bundle adjustment | 4, later | Check weights' licences; several are non-commercial |
| Large scenes | Visibility partition, ownership merge, shared appearance; LoD / out-of-core later | 5, later | The networked pillar |
| Lenses | 3DGUT (fisheye, 360°, rolling shutter without undistortion) | after 6 | Now standard in Spirula, LichtFeld, gsplat; a new projection path in each trainer |
| Delivery | SPZ v4, SOG, glTF `KHR_gaussian_splatting` (check ratification), HTML export | after 6 | Low cost; users value it |
| Mesh | Splat-to-mesh export | after 6 | The most-valued competitor feature SplatWork lacks |
| 4D / feed-forward splats | Watch only | — | Not mature for a best-quality product |

## 7. Scope: what is core

| Tier | What | Rule |
|---|---|---|
| Core | Mac app (Metal trainer, viewer, prep); Linux worker with gsplat on NVIDIA; splatprep photo / video / iPhone-LiDAR solves; Mac ↔ worker offload and block training | Every milestone serves these first |
| Secondary | Linux GTK studio; drone / GPS; 360° video; editing and Auto clean; SplatWork Capture LiDAR mode | Kept working; improved in milestones 3–6 |
| Experimental (frozen until milestone 2 is done) | Windows app; Vulkan trainer and AMD / Intel runtimes; home video (VHS); stereo and fisheye sources; Capture Stereo mode; `splatwork-vk-match`; Steam Frame | Off by default or labelled; bug fixes only |

After milestone 6, in this order: 3DGUT lenses, mesh export, SPZ / SOG / glTF export, Steam Frame capture,
multi-source datasets, 4D.

## 8. Decisions for the user

1. **Scope freeze:** agreed by the user on 2026-11-17 — Windows, the Vulkan trainer, VHS and stereo get bug fixes
   only until milestones 0–2 are done. The user's top priorities are Q1 (MCMC) and Q11 (off-angle views).
2. **One strategy:** replace the MCMC / adaptive choice with a single hybrid strategy (milestone 3), keeping the
   old ones only behind the expert switch.
3. **Commercial use by default** (permissive models), or best models by default with licences shown.
4. Apple Developer Program, Windows signing and a new Flatpak id (milestone 8), as in the earlier plan.
5. Who it is for: people who download apps, or people who build from source. This sizes milestones 6 and 8.

## 9. Sources for this review

Five read-only reviews on 2026-11-17 (Mac app, Linux worker and trainers, prep and capture, project history,
research survey), the diagnostic jobs on the RTX 4080 the same day, CHANGELOG.md, STATUS.md and the security scan
in `CLAUDE-SECURITY-20261109-064902/`. Research items marked with claims are from the papers' own numbers and
were not reproduced here.
