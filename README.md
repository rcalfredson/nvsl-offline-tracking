# nvsl-offline-tracking

Independent, experimental classical fly detection for four-slot large-chamber
recordings. Uses NumPy and OpenCV; no runtime imports or assets from `reference/`.
Measurements remain in saved-video pixel coordinates. Classical detection runs
frame by frame and leaves unresolved positions as NaN. A separate learned-center
pilot is described below.

The implementation provides four commands:

- `audit`: fully decode the video; check original trajectory/event alignment;
  estimate median, high-quantile background and temporal MAD noise maps from
  evenly spaced grayscale frames.
- `inspect`: export original frames, calibration/candidate overlays, signed
  residuals, masks, noise maps, candidate tables and a blank annotation worksheet.
- `track`: write a new experimental companion `.trx` after a successful audit.
  Reject ambiguous or crop-truncated detections; leave unresolved values NaN.
- `compare`: inspect synchronized original/offline ellipses in an interactive
  player, or export a comparison snapshot/clip without a display.

Use Python 3.10+ with NumPy and OpenCV. Install with
`python -m pip install -e '.[test]'`, then use `nvsl-offline`. With an existing
environment, `PYTHONPATH=src python -m nvsl_offline` runs directly without installing
the package. This session used
`/home/tracking/miniconda3/envs/analysis3.13/bin/python` (OpenCV 4.12.0, NumPy 2.2.6).

To review the existing normalized result immediately, run this from the repository
root in a desktop terminal:

```bash
PYTHONPATH=src /home/tracking/miniconda3/envs/analysis3.13/bin/python -m nvsl_offline compare \
  runs/c51-baseline/c51.normalized.offline.trx --fly 0 --start 4800
```

The player starts paused, just before the example tracking loss. Original
measurements are yellow on the left; the selected variant is green on the right.
Each panel uses the **same decoded video frame and fixed crop**, with identical
pixel magnification. Missing values have no ellipse or held position. Provenance
(`OBSERVED`, `RECOVERED`, `INTERPOLATED`, `MISSING`) and missing-detection reasons
come from the saved companion, without running detection or analysis again.
Interpolation, if present in a future file, is shown in pink and excluded from
the new-tracking navigation. Shape-equivalent raw OpenCV ellipses are drawn using
the original axis/angle values; no head/tail correction or interpolation is applied.

| Control | Action |
|---|---|
| Space | Play/pause; resume at the beginning after reaching the end |
| `,` / `.` | Previous/next saved frame; pauses playback |
| Type `5500`, then `g` or Enter | Seek to that exact zero-based saved frame |
| Type `12:13.33`, then `g` | Seek by nominal video time (MM:SS or HH:MM:SS) |
| Backspace / Escape | Edit / clear typed seek command |
| Frame slider | Seek within the recording; respects `--start`/`--end` limits |
| `n` / `p` | Next/previous original missing-run start |
| `r` / `b` | Next/previous new finite-run start where original was missing; known interpolations excluded |
| `f` / `a` | Cycle physical chamber slots / show all slots |
| `e` / `c` | Toggle ellipse outlines / center crosses on both panels |
| `+` / `-` | Double/halve playback speed |
| `s` | Save comparison PNG and source/frame JSON to `runs/comparison-snapshots/` |
| `q` or close window | Exit |

Gap/recovery shortcuts use the selected physical slot; in all-slot view they
include individual run boundaries from every slot. Playback visits each saved
frame; if rendering cannot keep up, it slows rather than skipping samples.
`--start` is inclusive and `--end` exclusive, as saved frames or video clock times.
The banner separately shows the original acquisition timestamp. Default image
magnification is 2× for one chamber and 1× for the full frame; override with
`--scale`. The resizable window may additionally scale the displayed image to
fit your screen. Use `e` and `c` to inspect the underlying pixels without markers.
Switch variants by selecting a different companion path, e.g.
`runs/c51-baseline/c51.absolute.offline.trx`; `--label` supplies a custom panel title.

Interactive playback requires a GUI-enabled OpenCV build (`opencv-python`, now
the package dependency). Do not install it alongside `opencv-python-headless` in
the same environment. The existing `analysis3.13` environment has a Qt5 GUI build.
Headless environments can still render/export with their existing headless build:

```bash
PYTHONPATH=src python -m nvsl_offline compare \
  runs/c51-baseline/c51.normalized.offline.trx --fly 0 --start 5500 \
  --snapshot runs/comparison/frame5500.png

PYTHONPATH=src python -m nvsl_offline compare \
  runs/c51-baseline/c51.normalized.offline.trx --fly 0 --start 4800 --end 5000 \
  --output runs/comparison/gap-onset.mp4
```

Export visits every frame in the selected interval; `--speed` changes the encoded
frame rate, not the trajectory index or sample count. Exports and screenshots
refuse to replace existing files. Source paths are inferred from the companion's
metadata and checked against the acquisition files; original/variant frame shapes
and timestamps must agree exactly. For legacy variants without source metadata,
provide `--video`, optionally `--original` and `--data`; use `--layout large2`
for chamber crops. Finite values without quality metadata are labeled with
unknown provenance, including in new-finite-run navigation. No tracking correctness
is inferred from file presence.

Local example artifacts (not checked in): a [comparison snapshot](runs/comparison/normalized_slot0_frame5500.png)
and [gap-onset clip](runs/comparison/normalized_slot0_gap_onset.mp4) were generated
from the real recording. The clip has 200 consecutive saved frames (4800–4999)
at 7.5 fps. The interactive controls were tested without creating a desktop
window; frame seeking, rendering and MP4 export were also exercised on actual data.

To label a benchmark, first use `compare` to choose saved frames. Make a
selection CSV with one row per frame and physical fly slot (both zero-based).
Companion paths may be absolute or relative to the selection CSV. Optional
columns such as `split`, `window`, and `notes` are copied to the output.

```csv
companion,fly,frame,split,window
/path/to/c62.body-core.offline.trx,2,45934,tune,ambiguous-gap
/path/to/c62.body-core.offline.trx,2,90375,evaluation,wall-lock
```

```bash
PYTHONPATH=src python scripts/annotate_benchmark.py selection.csv \
  --output runs/benchmark/labels.csv
```

Click the visible body center in the crop, or press `a` for no fly and `u`
for unclear. Coordinates are saved in the original full-frame pixel system.
Each label is saved immediately. Press `n` or `p` to navigate targets, `,`
or `.` to view nearby frames, and `t` to return to the target. Labels can
only be entered on the target frame. Tracker centers are hidden by default.
Press `o` to show them temporarily, `x` to clear a label, or `q` to quit.
This requires a desktop with GUI-enabled OpenCV. Use `--scale 1` if the window
is too large for your display.

Rerun the same command with the same selection and output to resume at the
first unlabeled row. An empty `status` means pending, while `no_fly` and
`unclear` are explicit labels. Use one annotation session per output CSV.
For gap pilot selections, add `--case 157` to open the first unlabeled frame
in workbook case 157. If the case is complete, the annotator opens its first
frame. Use `--item 120` to open exactly item 120 in the displayed sequence.

## Learned center backup pilot

Review proposals from a scored gap pilot in the interactive player:

```bash
PYTHONPATH=src python -m nvsl_offline review-gaps path/to/scored
```

The player opens each sampled gap at its midpoint, paused, with 12 saved
frames of context on each side. Use `n`/`p` to change cases, `,`/`.` to
step, `m` to return to the midpoint, and Space to play. Green marks the
saved offline center or its neighboring anchor positions, pink marks a
learned proposal, and amber marks a proposal held for motion review. Press
`v` to show the rival peak and `o` to hide or show the markers.
`--batch comparison` opens the longer gaps. `--batch targeted` opens the
targeted audit at each selected frame. Use the separate blind selection
with `annotate_benchmark.py` for accuracy labels before viewing the proposals.

The pilot reads a saved offline companion and attempts a center only for
selected frames with a missing offline position. Each input is one
native-resolution chamber slot from `compare`, including the calibrated
sidewall margin.
The small single-frame U-Net takes raw grayscale pixels scaled to [0, 1].
Its full-resolution heatmap is supervised by a 3-pixel Gaussian around
each manually marked body center. A separate score learns whether the
intended fly can be localized. Absent and unclear frames contribute to
the score loss only. Centers map back to the saved frame by adding the
crop origin. The pilot writes a checkpoint and review CSV under `runs/`.

Open the prepared selection from the repository root in a desktop terminal.
Click a visible fly's body center, use `a` when the intended fly is absent,
and `u` when its identity or center is unclear. Tracker overlays start
hidden. Finish labels before opening the pilot predictions for review.

```bash
PYTHONPATH=src /home/tracking/miniconda3/envs/analysis3.13/bin/python \
  scripts/annotate_benchmark.py runs/learned-center-pilot/benchmark/selection.csv \
  --output runs/learned-center-pilot/benchmark/labels.csv
```

Once you've added labels, rerun the fit from the same seed with the updated
CSV. Use a fresh output directory for each run. For a separate training
environment, the optional install is `python -m pip install -e '.[learned]'`.

```bash
PYTHONPATH=src /home/tracking/miniconda3/envs/py3.13-torch/bin/python \
  scripts/learned_center_pilot.py train runs/learned-center-pilot/benchmark/selection.csv \
  --labels runs/learned-center-pilot/benchmark/labels.csv \
  --output runs/learned-center-pilot/after-annotation
```

`summary.json` compares the saved real-time tracker, the saved offline
companion and the offline result with backup on the same manual labels.
It reports median and 90th-percentile errors for returned centers, a
localization count within 10 saved pixels with all labeled visible frames
as the denominator, and returned-center counts for `no_fly` and `unclear`
separately. The offline-missing subset measures the backup's contribution.
For that subset the threshold retains as many validation centers within
10 pixels as possible with zero accepted absent or unclear validation
examples. If calibration lacks either class or no correct recovery meets that
criterion, the checkpoint abstains on every gap.
The localizability score can be high even when the heatmap picks the wrong
feature. On the labeled pilot, the backup recovered all 12 sampled c51
gaps within 10 pixels and returned the upper well rim for all 12 sampled
c31 dark-wall gaps. Use the saved predictions for review.

`review.csv` is keyed by source video, zero-based physical slot (`fly`),
and zero-based saved frame (`frame`). It includes the two saved centers,
the manual status, the offline rejection reason, the candidate and
localizability score on gaps, and the accepted backup center if available.
Pending rows appear in the CSV and contribute no accuracy metrics.
To apply a checkpoint to another annotator-style selection, use the same
PyTorch environment from the repository root.

```bash
PYTHONPATH=src python scripts/learned_center_pilot.py predict SELECTION.csv \
  --checkpoint CHECKPOINT.pt --output runs/NEW
```

### Comparing neighboring frames

`--context-step N` supplies grayscale crops from saved frames
`frame - N`, `frame`, and `frame + N` as three input channels. At a
recording boundary the closest saved frame is repeated. Only the target
frame needs a manual label. All three models use the same seeded
initialization for the target-frame weights. The neighboring channels
start with zero weights. The default `--context-step 0` uses the target alone.
Each run calibrates its own cutoff on the same validation split. Prediction
reads the spacing from the saved checkpoint.

Run these commands in the PyTorch environment used for the single-frame
pilot. The two settings compare adjacent images with images 15 saved frames
away, about two seconds on either side at 7.5 saved frames per second.

```bash
PYTHONPATH=src python scripts/learned_center_pilot.py train \
  runs/learned-center-pilot/benchmark/selection.csv \
  --labels runs/learned-center-pilot/benchmark/labels.csv \
  --context-step 1 --output runs/learned-center-pilot/context-adjacent

PYTHONPATH=src python scripts/learned_center_pilot.py train \
  runs/learned-center-pilot/benchmark/selection.csv \
  --labels runs/learned-center-pilot/benchmark/labels.csv \
  --context-step 15 --output runs/learned-center-pilot/context-spaced
```

### Using context from outside a gap

`--gap-context` adds two grayscale crops from the same chamber slot. For a
missing target, it looks back and forward to the closest frames with saved
offline measurements. Where the companion has provenance, it uses observed
and recovered measurements and skips interpolated positions. The model
receives the images only. If a side has no usable frame, that channel repeats
the target image. For training targets with a saved center, the same search
looks strictly before and after the target as if just that frame were missing.

Use the same benchmark to compare the two modes. The first uses only the
target and the two frames found by the search. The second also includes
the fixed ±15-frame crops from the previous experiment. Both runs keep
the existing 12-epoch schedule and validation cutoff rule.

```bash
PYTHONPATH=src python scripts/learned_center_pilot.py train \
  runs/learned-center-pilot/benchmark/selection.csv \
  --labels runs/learned-center-pilot/benchmark/labels.csv \
  --gap-context --report-every 1 --output runs/learned-center-pilot/gap-anchors

PYTHONPATH=src python scripts/learned_center_pilot.py train \
  runs/learned-center-pilot/benchmark/selection.csv \
  --labels runs/learned-center-pilot/benchmark/labels.csv \
  --gap-context --context-step 15 --report-every 1 \
  --output runs/learned-center-pilot/gap-anchors-plus-spaced
```

To test more images from outside the gap, add `--anchor-offsets 0 2 5`.
This samples the anchor and aims for frames two and five saved indices
farther outward on each side. It advances to the next usable measurement
at or beyond each offset. If no usable measurement reaches an offset,
it uses the farthest usable image on that side. The run uses seven input channels,
including the target.

```bash
PYTHONPATH=src python scripts/learned_center_pilot.py train \
  runs/learned-center-pilot/benchmark/selection.csv \
  --labels runs/learned-center-pilot/benchmark/labels.csv \
  --gap-context --anchor-offsets 0 2 5 --report-every 1 \
  --output runs/learned-center-pilot/gap-three-anchors
```

`--report-every 1` prints training loss each epoch plus validation gap
metrics for candidate accuracy before cutoff, accepted recoveries,
accepted errors, and accepted absent or unclear frames. Validation
metrics are also saved in `summary.json`. The final epoch supplies
the saved model and cutoff. Held-out targets are scored at the end for
`review.csv`, which includes the anchor frame indices and the selected
context indices from nearest to farthest on each side.

### Adding a recording-wide background residual

`--background-residual` adds a signed residual channel for the target
frame. It uses the recording-wide background from the companion's audit,
applies the existing global brightness correction, then divides the
result by 32 gray levels and clips it to [-1, 1]. Positive values mean
the current image is darker than the corrected background. The raw target
and context images stay in the input. The run checks that each saved
audit matches its companion and records the background hashes in
`summary.json`. Prediction reads the option from the checkpoint and
uses the audits for the selected companions.

```bash
PYTHONPATH=src python scripts/learned_center_pilot.py train \
  runs/learned-center-pilot/benchmark/selection.csv \
  --labels runs/learned-center-pilot/benchmark/labels.csv \
  --gap-context --anchor-offsets 0 2 5 --background-residual --report-every 1 \
  --output runs/learned-center-pilot/gap-three-anchors-residual
```

Add `--unclipped-residual` to preserve values beyond ±32 gray levels.
The divisor stays at 32, so this changes only the values that would
have been clipped. The checkpoint records the clipping mode. Existing
residual checkpoints use the original clipped mode.

```bash
PYTHONPATH=src python scripts/learned_center_pilot.py train \
  runs/learned-center-pilot/benchmark/selection.csv \
  --labels runs/learned-center-pilot/benchmark/labels.csv \
  --gap-context --anchor-offsets 0 2 5 --background-residual --unclipped-residual \
  --report-every 1 --output runs/learned-center-pilot/gap-three-anchors-residual-unclipped
```

### Running the learned backup on a complete recording

`scripts/run_learned_gap_backup.py` scores missing positions in a saved
classical companion. The default range covers the whole recording and all
physical slots. `--fly`, `--start`, and `--stop` can narrow a pilot run.
Progress reports count missing positions scored and proposals accepted.

```bash
PYTHONPATH=src python scripts/run_learned_gap_backup.py \
  runs/flat-ar-control-two-rule/10-c31__2025-07-20__21-08-45/attempt-001/c31__2025-07-20__21-08-45.body-core.offline.trx \
  --checkpoint runs/learned-center-pilot/gap-three-anchors-residual-unclipped/checkpoint.pt \
  --cutoff 0.9365968108177185 \
  --output runs/learned-center-pilot/full-recordings/c31-july20
```

The output directory must be new. A completed run has `review.csv` with
one row per missing position and `summary.json` with per-slot coverage
counts. Accepted proposals have `backup_x` and `backup_y` coordinates.
Other rows record abstention or an audited reason for skipping the frame.
An interrupted run leaves `review.csv.partial`. To continue, use a new
output directory and set `--start` to the first saved frame to rerun.
When combining the two CSVs, keep only rows before that frame from the
partial file. Audited skips are written before scoring and may include
later frames. The summaries measure coverage, and manual review measures
the accuracy of accepted centers.

### Evaluating a second pass across gap frames

`scripts/evaluate_temporal_centers.py` compares the normal cutoff with a
path through the frozen detector's top and alternate peaks. An alternate
must be more than 20 pixels from the top peak. The path trades off heatmap
rank, travel distance and speed, and abstention. It keeps the frame-level
cutoff and only changes choices on offline gaps. It uses nearby offline
anchors when an adjacent measurement supports them. With neither anchor,
it considers the top peak only. Skipped frames stay blank.

The command evaluates complete gaps up to 180 frames long. For longer
gaps it links windows within 12 frames of each label, merging overlapping
windows. The first pilot uses a 25-pixel-per-frame travel limit and a
quadratic speed cost of 0.004, explored on the known playback clips.
`frame-review.csv` records the center and anchor choices, and
`summary.json` counts changes on manually labeled frames.

```bash
PYTHONPATH=src python scripts/evaluate_temporal_centers.py \
  --checkpoint runs/learned-center-pilot/gap-three-anchors-residual-unclipped/checkpoint.pt \
  --cutoff 0.9365968108177185 \
  --batch runs/learned-center-pilot/benchmark/selection.csv \
          runs/learned-center-pilot/benchmark/labels.csv \
  --batch runs/learned-center-pilot/verifier-scout/selection.csv \
          runs/learned-center-pilot/verifier-scout/labels.csv \
  --batch runs/learned-center-pilot/verifier-hard-case-scout/selection.csv \
          runs/learned-center-pilot/verifier-hard-case-scout/labels.csv \
  --batch runs/learned-center-pilot/verifier-disagreement-scout/selection.csv \
          runs/learned-center-pilot/verifier-disagreement-scout/labels.csv \
  --output runs/learned-center-pilot/temporal-linking-pilot-speed
```

To regenerate the batch in a fresh directory, run the following command.
It groups recordings by acquisition date and reserves the July 20 c31 and
July 25 c51 cases for evaluation. It reuses existing manual labels with their
original benchmark companions and uses the loss inventory's companions for
new recordings. Artifact and ambiguity tags identify frames to inspect.

```bash
PYTHONPATH=src /home/tracking/miniconda3/envs/analysis3.13/bin/python \
  scripts/prepare_center_benchmark.py \
  /home/tracking/code/YL/nvsl-analysis/exports/offline-frame-loss-review/trajectories.csv \
  --manual-labels runs/agarose-ar-control-body-core/qa/benchmark_labels.csv \
  --output runs/learned-center-pilot/benchmark-rebuilt
```

## Classical tracking example

The following commands use the reviewed 39 mm large-chamber recording.

```bash
PYTHONPATH=src python -m nvsl_offline audit \
  '/media/Synology4/Yang Chen/2025-05-30/afternoon/c51__2025-05-30__19-22-58.avi' \
  --layout large2 --samples 129 --output runs/c51-baseline

PYTHONPATH=src python -m nvsl_offline inspect runs/c51-baseline \
  --frames 4827,4900,5500,6200,6967,6968,10000 \
  --mode both --output runs/c51-review-baseline

PYTHONPATH=src python -m nvsl_offline track runs/c51-baseline \
  --mode absolute --output runs/c51-baseline/c51.absolute.offline.trx

PYTHONPATH=src python -m nvsl_offline track runs/c51-baseline \
  --mode normalized --output runs/c51-baseline/c51.normalized.offline.trx

python -m pytest -q
```

For an H.264 AVI with an independently verified damaged interval, `audit`
accepts `--decode-gap START STOP RESUME_PACKET_POS SHA256`. Use original
zero-based frame numbers with an exclusive stop, the byte offset of the
resuming H.264 packet payload, and the SHA-256 of the exact source AVI.
The gap must be bounded by independent IDR frames. This mode requires
FFmpeg and FFprobe. The audit estimates the background from readable frames
and saves the gap in its manifest. Pass that audit directory to `track`
as usual. The companion preserves the original frame count and timestamps
and marks the gap missing. Use `inspect` for frame-aligned overlays from
the recovery audit. The ordinary playback command uses a different decoder.

An experimental lighting correction is available on `inspect` and `track` with
`--illumination global_offset` (default: `none`). It estimates a shared additive
brightness change from spatially distributed chamber pixels, adjusts the stored
background, then applies the existing thresholds and candidate-selection rules.
It uses only the current image and stored background; no position prediction or
interpolation is involved. See the [illumination pilot](docs/illumination_pilot.md)
for the method, selected-interval results, and limitations. Full companions record
the setting and one offset/tile-disagreement value per saved frame in
`tracking_quality`. Existing audits/backgrounds can be reused; write a new companion.

Experimental body-core segmentation is available with `--segmentation body_core`
(default: `components`), using `--core-radius 2 --core-growth 2`. It removes thin
attachments using distance-transform seeds and bounded foreground growth, then
recalculates the weighted center and ellipse before candidate selection. It uses
no well-location prior or trajectory interpolation and requires weighted-moment
geometry. See the [body-core pilot](docs/body_core_pilot.md) for results, controls,
and remaining small-body/ambiguity failures. The previous detector remains default.

Two opt-in candidate rules are available for `inspect` and `track` with
`--segmentation body_core`:

- `--min-concentration 0.90 --concentration-radius 10` requires at least
  90% of the squared positive residual weight to fall inside one 10-pixel
  disk centered on a core pixel. Candidates are screened before ranking.
- `--ambiguity-darkness-ratio 2` lets the largest remaining candidate
  resolve an area-based ambiguity if its median positive residual is at
  least twice as high as the median of every candidate that could veto it.
  A single candidate does not need to pass a contrast comparison.

These options use the body mask and the lighting-corrected residual when
illumination correction is enabled. They can be enabled independently.
Inspection CSVs report the screening counts and the candidate scores used.

Output directories and companion filenames must be new. Acquisition video,
`.trx`, and `.data` files are read-only inputs. Load only trusted acquisition
pickles. `audit` discovers `experiment.trx`/`.data` or `experiment.avi.trx`/`.data`,
rejecting ambiguous sidecars unless explicit `--trx`/`--data` paths are given.
The layout must be explicit: `large` is the older 35 mm layout; `large2` is 39 mm.
The saved template transform is reused without re-registration. Visually confirm
the floor and sidewall search bounds before accepting measurements.

Background defaults are 129 samples, pixelwise 80th percentile, temporal
`1.4826 * MAD`, noise smoothing sigma 3 pixels, and noise floor 3 grayscale levels.
Samples are stored as a disk-backed array; quantiles are computed in row tiles.
For 720×720 video, 129 grayscale samples occupy about 64 MiB on disk; the background
estimator's working memory scales with tile height and sample count. Trajectory
and quality storage still scale with saved-frame count. `--quantile .5` tests the
median background. A single background assumes sufficient unobstructed samples
and comparable illumination; stationary contamination and lighting drift remain
limitations. The noise map includes temporal illumination variation, not just
sensor noise. There is no gain/offset or LED-state correction yet.

Absolute detection uses `background - gray > 25`. Normalized detection requires
both an absolute difference above 6 and `(background - gray) / noise > 4`.
Because the noise floor is 3, this can amount to lowering the raw threshold to
12 in stable regions. To isolate the value of spatial normalization, include an
absolute-threshold-12 control, rather than crediting all gains to normalization:

```bash
PYTHONPATH=src python -m nvsl_offline inspect runs/c51-baseline \
  --frames 4827,4900,5500,6200,6967,6968,10000 \
  --mode absolute --threshold 12 --output runs/c51-review-threshold12
```

All modes share chamber ROIs, contour filters (40–1000 px² and at least five
contour points), and OpenCV `minAreaRect` body estimates. The largest surviving
candidate is rejected if the second is at least half its area, or if it touches
the search ROI boundary. `--largest-only` and `--allow-truncated` explicitly
disable these checks for control experiments. These are experimental rejection
rules, not calibrated correctness guarantees. The search extends 24 saved-image
pixels beyond each floor, clipped to its chamber partition and image bounds.
The initial 12-pixel margin clipped the dark-edge fly in the development example;
24 is an inspected development choice, not a universal sidewall calibration.
This absolute control differs from acquisition in background and spatial/rejection
rules; it does not reproduce camera-time detection exactly.

Default body geometry: `inspect` and `track` use `--shape-fit weighted_moments`.
This leaves foreground segmentation, contour filters, candidate selection and
accepted x/y centers unchanged. Within the accepted component, it weights pixels
by squared positive background difference and estimates an ellipse from second
moments about that same center. Weak peripheral pixels have less influence than
in an enclosing rectangle. No temporal smoothing, position interpolation, extra
detections or missing-value filling is introduced. Numerically unresolved shape
estimates fall back to the original rectangle; per-frame `tracking_quality`
records the chosen method. Explicit `--shape-fit box` selects the initial method.
Existing companion files retain the geometry and configuration they were generated
with; changing the default does not rewrite them. The original baseline results
above used box geometry. To reproduce those exact comparisons, specify
`--shape-fit box`. Foreground-thresholding defaults have not changed.

Moment ellipses use w as minor diameter, h as major diameter, and theta modulo
180 degrees in the existing OpenCV convention. Canonicalizing equivalent box
axes before evaluating angle changes avoids mistaking width/height swaps for
real rotation. Neither method resolves head/tail direction, and orientation is
intrinsically uncertain for nearly circular silhouettes. Smaller or steadier
ellipses are not necessarily anatomically more accurate; weighted moments can
underrepresent faint real body parts. It is now the working default following
visual review, while quantitative anatomical validation remains outstanding.

```bash
PYTHONPATH=src python -m nvsl_offline track runs/c51-baseline \
  --mode normalized --shape-fit weighted_moments \
  --output runs/c51-baseline/c51.normalized.moments.offline.trx

PYTHONPATH=src python scripts/shape_pilot.py runs/c51-baseline \
  --output runs/shape-pilot-review
```

The second command compares shapes on explicit development windows, checks
identical masks/decisions/centers, and exports paired shape views plus statistics.
Use repeatable `--interval START:STOP` arguments to choose other windows. Results
and interpretation are in [the geometry pilot](docs/geometry_pilot.md).
The [weighted-moment explanation](docs/weighted_moment_notes.md) develops the
mathematics, conventions and rationale in a log-ready form.

Review overlays show original ellipses in red, accepted candidates in green,
and candidate contours in orange. Raw `_frame.png` images contain no predictions
and should be used for manual labeling. `annotations.csv` has one blank row per
physical slot and requested frame. Record visibility (`visible`, `ambiguous`,
`occluded`, `empty`), image-plane center x/y, full major/minor body diameters, and
body-axis `axis_theta` in degrees modulo 180: 0 vertical/up, 90 horizontal/right.
Exclude extended legs/wings and detached reflections consistently. Do not force
a center/angle on an unlocalizable body. Body outlines and temporal review may
be needed to adjudicate sidewall postures. These small development reviews are
not a held-out benchmark or annotation-completion claim.

Companions preserve `x,y,w,h,theta,ts`, physical slot ordering and source timestamps.
`tracking_metadata` records configuration, source identities, package-code hash,
version/commit, calibration and background checksum. Source sidecars are SHA-256
hashed; video identity uses path/size/mtime unless `audit --hash-video` is selected.
Sources and background checksums are rechecked before processing/publishing.
Event index N is allowed as a shutdown endpoint because acquisition records the
next saved index; values outside [0,N] fail. Repeated/nonmonotonic timestamps are
reported and retained. Inconsistent source geometry masks or invalid diameters
fail rather than being repaired.

`tracking_quality.status` uses uint8 codes: observed=0, recovered=1,
interpolated=2 (reserved, never emitted), missing=3. “Recovered” means an accepted
image-based candidate where original x was NaN; it is not proof of correct
localization. Reasons, candidate counts, runner-up area ratios and changes from
original finite measurements are retained. Position/shape/orientation uncertainty
is explicitly uncalibrated and unknown, not zero. The default processes every
slot; use `track --exclude-slots 3` if occupancy/exclusion is independently known.
Fully missing original slots are not automatically treated as empty.

The existing analysis does not automatically select these companions or honor
their quality metadata. Keep them separate until explicit source selection and
measurement validation are added. No acquisition events are changed.

Investigation and proposed development plan: [offline tracking investigation](docs/offline_tracking_investigation.md).

Implementation evidence and limitations: [first baseline run](docs/baseline_first_run.md).

False-positive testing with the tracker held fixed: [jump screening and image
review](docs/false_positive_testing.md). `scripts/scan_suspicious_jumps.py` ranks
the large-chamber section of the local experiment list without decoding videos;
`scripts/compare_jump_trajectories.py` compares completed companions. Both retain
raw and analysis-interpolated diagnostic counts. Neither changes source data or
fills tracking gaps. A suspicious jump is a review cue, not a false-positive label.
The [three-recording full-length check](docs/full_recording_check.md) evaluates
the optional illumination correction, documents remaining startup segmentation
errors, and compares standard behavioral outputs using isolated tracking sources.
The comparator also reports full-set totals, frame-weighted missingness and
per-slot improvements/regressions; its aggregate includes every supplied paired
slot and requires one companion per recording to avoid double-counted exposure.

Supporting evidence: [recording probes](docs/recording_probe.json) and [inspection contact sheet](docs/inspection_contact_sheet.png).
