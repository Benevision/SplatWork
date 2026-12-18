# Prompt: build a Gaussian-splat app for Linux from scratch (clean-room comparison)

For a local model running on the Linux PC. Paste everything below the line into it. Replace the `<...>` paths
first, after copying the three datasets onto the PC.

Do not give the model access to the SplatWork repository or to SplatWork for Linux's files: the point is to see
which approach it takes on its own. The evaluation protocol in section 7 matches SplatWork's, so the numbers it
reports can be compared with SplatWork for Linux (gsplat on the RTX 4080) and with the Mac.

---

You are building a Linux desktop application, from an empty folder, that turns photos, video and iPhone LiDAR
captures into 3D Gaussian splats that hold up when viewed from angles the camera never visited. Work in stages.
At the end of each stage, stop and report what you built, what you measured and what you would do next.

## 1. Goal

An easy but powerful Gaussian-splat tool for a Linux PC with an NVIDIA GPU. A first-time user drops in a
capture, presses one button, and gets a splat that looks right from the capture positions **and from new
positions**: lower, higher, or from the other side of an object. The quality bar is the best open research.
Speed comes second.

The most important property is **novel-view robustness**. A splat that matches the training photos but smears into
streaks, needles, fog or see-through patches when the viewer moves to a new height or angle is a failure, however
good its training-view score.

## 2. The machine, and what is already on it

- GPUs: an **NVIDIA RTX 4080 (16 GB)** for training, and an **integrated AMD Radeon 610M** that shares system
  memory, which is far too slow for training but usable for decoding or light processing. Find the distribution,
  driver version, CUDA version, system RAM and free disk yourself (`nvidia-smi`, `free -g`, `df -h`,
  `/etc/os-release`), report them, and size everything to them.
- **Another splat application is installed and may be running on this PC**: a Flatpak worker that serves GPU jobs
  to other machines on the network. Leave it alone:
  - do not stop, restart, update or uninstall it, and do not read or write its data directory
    (`~/.var/app/com.example.SplatWorker/`) or its projects (`~/Documents/SplatWork/`);
  - do not use its network port 7878 or its mDNS service names `_splatworker._tcp` and `_splatcapture._tcp`.
    Pick your own;
  - before every training or benchmark run, check `nvidia-smi` for other GPU processes. If the GPU is busy, wait
    and say so. Never kill another process;
  - install nothing system-wide and never use `sudo`. Use a virtual environment or similar inside your own folder.
- Licences: the result must be usable commercially. You may use Apache-2.0, MIT or BSD code and models (for
  example gsplat, NVIDIA 3dgrut, COLMAP, GLOMAP, pycolmap, OpenCV, PyTorch). Do **not** copy code from the
  original Inria 3DGS repository or anything derived from it (non-commercial licence), or from GPL projects. You
  may implement ideas from papers yourself. List each dependency with its licence, including the libraries
  behind them (HEIC decoding is one to check).
- Never modify the input data. Write all outputs under your own project folder.
- Memory: a stage must never exhaust system RAM or GPU memory. Estimate and cap memory before loading images or
  splats. A run that dies of out-of-memory is a bug, not a result.

## 3. Inputs the app must accept

1. **A folder of photos** (JPEG or HEIC), no poses. You must solve the cameras.
2. **A video file.** Pick sharp, well-spaced frames, then solve the cameras.
3. **An iPhone LiDAR capture bundle** (`.splatcapture` folder), the most important input:
   - `manifest.json`: `imageWidth`, `imageHeight` (4032 × 3024), `depthWidth`, `depthHeight` (256 × 192),
     `coordinateSystem: "arkit"`, and `frames[]`. Each frame has:
     - `image`: `images/NNNNNN.heic`;
     - `depth`: `depth/NNNNNN.bin`, float16 little-endian metres, row-major, `depthWidth × depthHeight`;
     - `confidence`: `confidence/NNNNNN.bin`, uint8, same size; ARKit levels 0 = low, 1 = medium, 2 = high;
     - `intrinsics`: `[fx, fy, cx, cy]` in pixels at the full image size; focal length varies 3–5 % per frame
       with autofocus;
     - `cameraToWorld`: 16 floats, a 4 × 4 matrix stored **column-major**, ARKit convention: metres, y up,
       camera x right, y up, looking down −z;
     - `exposureDuration`, `iso` (exposure is locked for the whole capture), `trackingState`, `timestamp`.
   - `points.ply`: a fused LiDAR point cloud in the same world frame (x, y, z float; red, green, blue uchar).

   The ARKit poses are good but not perfect: expect drift of about a degree over a room, and centimetre-level
   disagreement between frames. Whether and how to refine them is your decision. Measure the effect.

## 4. What the app does

Build the core as a command-line tool first. Add the server and the GUI only in the later stages.

1. **Prepare:** decode, select frames, solve or refine cameras, produce a dataset in a documented format.
2. **Train** on the RTX 4080: optimise a Gaussian-splat model. Choose the representation, rasteriser,
   densification method, losses and schedule yourself, and justify them. Using gsplat as a library is allowed;
   it is not required.
3. **View:** an interactive viewer with free camera movement, which renders exactly as the trainer does.
4. **Export:** standard 3DGS `.ply` (readable by other viewers), plus one compressed format. Anything the
   renderer needs to reproduce the trained result, such as anti-aliasing or filter settings, must travel with the
   file and be honoured when reopened. Test that a saved and reopened model scores the same as before saving.
5. **Evaluate:** the protocol in section 7, built in from the first stage, not added later.
6. **Diagnose:** tell the user, in one sentence, when a result is likely to fail from some viewpoints and why
   (for example "nothing was photographed from below this table"), before they find out in the viewer.
7. **Job server (later stage):** one long-running local process owns the GPUs and runs prepare and train jobs
   from a queue, so the GUI and, later, other machines on the network share them fairly. It must survive a
   crashed job, report progress (step, loss, held-out score, splat count, time left), allow cancel and resume,
   and keep a job from waiting forever beside an idle GPU. Decide whether the integrated GPU takes any work.
8. **Desktop GUI (last stage):** GTK 4 or another toolkit you justify. New project from the three inputs, a
   one-button default, training progress with a live preview, the viewer, simple editing (crop box, delete
   selection, remove faint splats) and export.

Not needed now: multi-machine training, 360° and stereo footage, mobile apps, Windows, packaging.

## 5. Problems you must address in DESIGN.md

These are the hard parts. For each, say what you will do, why, and how you will measure it. Cite papers where you
use them.

1. **Extrapolation.** Phone captures are taken from a narrow band of heights; 88–95 % of photos look level or
   downward. How does your method behave for views from a new height or direction? What can training do about
   it, and what must come from capture guidance or other sources?
2. **Geometry versus appearance.** A splat can reproduce every training photo while its 3D structure is wrong
   (semi-transparent layers, needles along view rays, colour standing in for geometry). How will you keep
   surfaces where they really are? Will you use the LiDAR depth? What will you do for photo-only captures?
3. **Densification and stability.** How do you grow and prune splats so that training never collapses, never
   leaves most splats near-invisible, and never deletes real surfaces or background?
4. **Camera accuracy.** How will you get poses and intrinsics consistent enough? Consider lens distortion,
   rolling shutter and autofocus breathing on phone images.
5. **Floaters and fog** that are invisible from training views and visible from elsewhere.
6. **Memory and time** on a 16 GB GPU with 400–650 photos at up to 4032 × 3024.
7. **Defaults.** One preset must work well with no settings changed. Every default must be measured, not
   assumed.
8. **Robustness of the server:** GPU out-of-memory, a killed trainer, a full disk, a cancelled job.

## 6. Datasets

Copy these to the PC first:

- `<ROOM_CAPTURE>`: an iPhone LiDAR capture of a room, 445 frames.
- `<VAN_CAPTURE>`: an iPhone LiDAR capture around and inside a van, 431 frames, with glossy paintwork.
- `<PHOTO_SCENE>`: a 48-photo outdoor scene without poses, for the photo-only path.

## 7. Evaluation protocol (use exactly this, so results can be compared)

For every dataset:

- **Ordinary held-out:** cameras whose index `i` satisfies `i % 8 == 4` are never trained on.
- **Low-view band:** a second run holds out the lowest 15 % of cameras by height (world up axis) in addition to
  the ordinary held-out set. This measures views from a height the training set lacks.
- Render held-out views at 1600 px on the longest side. Report PSNR, SSIM and LPIPS (state which network).
- For LiDAR captures, also report depth error on held-out views against the sensor depth, using only confidence-2
  pixels between 0.25 and 5 m: mean absolute relative error, and the share of pixels within 5 %.
- Report splat count, the share of splats with opacity below 0.05, the share of "needles" (longest axis more than
  5 × the middle one), training time, steps per second, and peak system RAM and GPU memory.
- One run is noisy. Repeat the headline configuration with a second seed and report both.
- Also run the two LiDAR captures **without** the depth maps and the point cloud (poses and images only), to show
  how much your method depends on LiDAR.
- Write all of this to `results.json`, one record per dataset × configuration, with these keys:
  `dataset, config, seed, split, psnr, ssim, lpips, depthAbsRel, depthWithin5, splats, faintShare, needleShare,
  trainSeconds, stepsPerSecond, peakRamGB, peakVramGB, notes`.

## 8. Stages

1. **Design.** Write `DESIGN.md`: the machine as you found it, architecture, every dependency with its licence,
   the data formats, your answers to section 5, and the default settings with the reason for each. Stop and
   report.
2. **Data and evaluation first.** Loaders for all three inputs, the dataset format, camera solving and
   refinement, and the evaluation harness, tested on a trivial model such as the initial point cloud as splats.
   Stop and report the camera solve quality: reprojection error, and how far each frame moved from its ARKit pose.
3. **Baseline trainer.** The simplest trainer that works on the RTX 4080. Run section 7 on all datasets. Stop and
   report the table.
4. **Improvements,** one change at a time. Each gets a before / after row in `results.json` and a sentence in
   `CHANGELOG.md`. Keep a change only if it wins on the low-view band without losing more than 0.3 dB on the
   ordinary held-out split. Record changes that did not help too.
5. **Viewer and export,** with the reopen test from section 4.
6. **Job server,** with tests for a crashed job, cancel, resume and GPU out-of-memory.
7. **GUI** with one-button defaults, and the diagnosis messages from section 4.

## 9. Rules

- Measure before you claim. Never judge quality by eye alone, and never report a number you did not produce.
- One change per experiment, so each result can be attributed.
- Write tests for formats, conventions and maths: camera conventions are the commonest source of silent errors.
  Include a round-trip test from ARKit pose to your convention and back, and a synthetic scene with known
  geometry. Tests must run without a GPU where possible.
- Prefer a small working system you understand to a large one you cannot test.
- At the end, write `FINDINGS.md`: what worked, what did not, the final `results.json` table, and what you would
  try next. Include anything that surprised you.
