# Phase 4: virtual floor calibration and homography

**Synthetic ground truth only. No physical calibration or real-world accuracy
claim.** This adds an isolated planar geometry experiment; capture, detection,
tracking, their CLI defaults and previous benchmark results remain unchanged.
Existing CCTV tracks are still in pixels. No velocity, trajectory prediction
or collision logic is implemented.

## Run

From `C:\Users\KIIT\FactoryShield`:

```powershell
.\.venv\Scripts\python.exe scripts/calibrate_virtual_warehouse.py

# Reproduce into a NEW directory; existing results cannot be overwritten.
.\.venv\Scripts\python.exe scripts/calibrate_virtual_warehouse.py --output outputs/phase4_repeat --trials 20 --seed 42

.\.venv\Scripts\python.exe -m unittest tests.test_calibration -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

No downloads, model weights, training, external services, GPU or GUI are
required. OpenCV and NumPy are already installed; requirements are unchanged.
The runner supports 1–50 trials per angle/control-noise setting (default 20).

Outputs under `outputs/phase4/`:

- `plan.json`: declared geometry, noise, seed, bounds and prior artifact hashes.
- `report.json`: all 27 conditions, acceptance/rejection counts, metric errors,
  independent held-out pixel reprojection errors, camera matrices and demo positions.
- `report.md`: human-readable complete result table.
- `trials.json`: every fitted/rejected calibration, observed marks, matrices,
  per-trial point errors and rejection reasons.
- `perspective.png`: synthetic warehouse floor, calibration marks and object contacts.
- `birds_eye.png`: metric top-down grid with true and estimated positions.
- `tests.txt`: complete regression-test output for the completed run.

## Geometry decisions

World coordinates are right-handed, **x/y in metres, z up**, with the flat
floor at **z=0**, origin at one corner and extent **12 × 18 m**. Floor tiles are
1 m; colored bay rectangles are schematic floor footprints. Object labels and
glyphs are assigned synthetic markers, not detector classifications or realistic
forklift models. Each object has a known ground-plane reference/contact point;
its elevated head/body is never used as a metric floor observation.

The virtual pinhole camera has a 1280×720 image, fx=fy=700px, principal point
(640,360), no lens distortion and no camera motion. It looks at floor center
(6,9,0) from a fixed 22m slant distance. Test elevations are **20°, 40°, 60°
above the floor**, not angles from vertical. Increasing elevation also changes
height and projected scale; the experiment does not isolate tilt alone.
Exact intrinsics, position and world-to-camera rotation are saved per camera.

Twelve calibration marks span x={.5,6,11.5}, y={.5,6,12,17.5}. **160 different
held-out floor points** use x=1.25…10.25, y=1.25…16.25. These are not reused
calibration marks. Pixel GT comes independently from the simulator's 3D pinhole
equations, not from the fitted homography. This avoids testing the matrix against
its own generated outputs; it remains an ideal-camera self-consistency study,
not an independent real-image test.

The fit is `cv2.findHomography(metric_marks, pixel_marks, cv2.RANSAC, 3px)` with
max 2000 iterations, confidence .995 and fixed OpenCV seed. **World-to-image is
fitted first so the RANSAC tolerance is in pixels**, not accidentally metres.
The accepted 3×3 matrix is inverted for pixel-to-floor conversion. In homogeneous
coordinates, image ~ H × [x_m,y_m,1]; inverse H maps a ground-contact image point
back to the floor. `cv2.perspectiveTransform` applies the map after denominator
checks. Normalized DLT/SVD checks inspect geometry only; they do not replace
OpenCV's estimator or simulate lens undistortion.

## Fail-closed metric estimates

`FloorCalibration()` starts **uncalibrated**, with no fallback identity matrix.
Only `FloorCalibration.fit(...)` creates a usable map. Failures raise
`CalibrationError`; no zero-valued or stale metric result is substituted.

Calibration requires:

- At least four distinct paired finite Nx2 points, valid camera ID and integer
  (width,height), all pixel marks inside that image.
- Non-collinear, sufficiently conditioned normalized geometry; normalized design
  and homography condition limits are 100,000. Duplicate correspondences fail.
- At least four RANSAC inliers **and ≥75% inlier support**. Rejected marks are
  logged. Four exact marks alone cannot diagnose wrong correspondences reliably.
- Inlier pixel reprojection RMS **≤2px** and at least 0.1% image-area coverage
  by the inlier convex hull. These are explicit prototype guards, not certified
  universal calibration thresholds or guarantees of held-out accuracy.
- Finite invertible matrices with no projective horizon crossing either support
  polygon. Near-zero per-point homogeneous denominators are rejected too.

Every metric query additionally requires matching camera ID and image size,
an explicit `plane_confirmed=True` assertion, finite pixel coordinates inside
the image and inlier support hull, and an estimated position within metric
support. Only numerical hull-boundary tolerances of 1e-4px / 1e-6m are allowed.
No extrapolation to the entire image/floor is authorized by a small calibrated
patch. Lost calibration, camera movement, resize, cropping or changed optics
require recalibration; the caller must also change/invalidate the camera
context. Reusing an unchanged ID cannot automatically detect camera movement.

Returned immutable `FloorPosition` values include x_m, y_m, camera ID,
units=`m` and provenance=`synthetic_calibration`. `describe()` returns detached
JSON data; editing a report cannot mutate the live map. Matrix JSON is audit
evidence, **not** an automatically trusted calibration loader for other videos.

`box_bottom_center(box)` is an optional, validated anchor helper. A box does
**not** prove that its bottom center is a physical contact point: truncation,
occlusion, the footprint of a forklift, shadows and visible-box conventions can
make it wrong. The simulation uses actual known floor contacts instead. The
plane-confirmation flag is a caller assertion, not a sensor that discovers
non-planar objects. Unknown heights, units, misidentified marks or a falsely
asserted plane cannot all be verified by one image or residuals. This phase
does not attach synthetic calibration to existing CCTV footage or trackers.

## Experiment and measured results

Default run: **180 fits**, 3 elevations × 3 control-noise levels × 20 trials;
each accepted fit is tested with contact-noise sigma **0,1,3px**, giving 27
conditions and **86,400 planned metric requests**. Control noise also uses
sigma **0,1,3px**. Perturbations are zero-mean independent Gaussian x/y errors,
NumPy seed 42. Within each fit, contact-noise levels share standardized jitters
for paired comparison; contact noise is generated separately from mark noise.
The static preview uses one additional calibration, outside the 180-fit noise
experiment (`maximum_fits` in its plan refers to the noise experiment only).
Zero-noise fits repeat identical geometry. Points/fits and accepted observations
are correlated, not 86,400 independent real-world samples.

Position error is Euclidean distance to known metric GT, with mean, median,
RMSE, p95 and maximum saved. Held-out forward reprojection compares the fitted
floor-to-image map to independent true pixel locations, **not** training-mark
residuals. This forward error is separate from noisy contact observations.
Counts of rejected fits, unsupported points and unattempted requests due to
invalid calibration accompany errors. **All reported errors are conditional
on acceptance**; rejected requests never count as zero-error successes.

### Exact controls, noisy contact pixels

| Elevation | Contact sigma | Position RMSE | p95 error | Accepted requests |
|---|---:|---:|---:|---:|
| 20° | 1px | 0.1078 m | 0.2155 m | 3200/3200 |
| 40° | 1px | 0.0607 m | 0.1151 m | 3200/3200 |
| 60° | 1px | 0.0478 m | 0.0843 m | 3200/3200 |
| 20° | 3px | 0.3226 m | 0.6454 m | 3198/3200 |
| 40° | 3px | 0.1819 m | 0.3455 m | 3200/3200 |
| 60° | 3px | 0.1434 m | 0.2525 m | 3200/3200 |

With exact controls **and** contacts, all 9600 requests pass; metric RMSE is
below 1e-6m at every elevation (numerical round-off, **not physical precision**).
Held-out forward RMS is approximately 5e-6–1.1e-5px.

### Both calibration and contact sigma = 1px

| Elevation | Accepted fits | Accepted requests | Position RMSE | p95 error | Held-out forward RMS |
|---|---:|---:|---:|---:|---:|
| 20° | 20/20 | 3114/3200 | 0.1197 m | 0.2418 m | 0.7396px |
| 40° | 20/20 | 3144/3200 | **0.0711 m** | 0.1350 m | 0.8497px |
| 60° | 20/20 | 3139/3200 | 0.0542 m | 0.0966 m | 0.6641px |

Some queries are rejected even when the fit passes: RANSAC can exclude boundary
marks, shrinking the authorized support hull; jitter can also cross its edge.
At **3px calibration noise**, only **1/20, 4/20, 3/20 fits** pass at 20°/40°/60°.
For 1px contact noise, only 130/3200, 620/3200 and 414/3200 requested positions
are accepted. Thus their conditional errors must **not** be described as good
overall coverage. This intentionally demonstrates rejecting weak calibration
rather than providing plausible-looking metres everywhere.

The static 40° preview uses 0.5px mark noise and 1px contact noise. Its four
object-position errors are **1.89, 2.03, 3.08 and 7.21cm**. The BEV uses a
35px/metre display scale; green dots are true contacts, red crosses estimates,
and gray connectors show **static position error, not movement**. Its floor
axes are labelled in metres, independent of image perspective.

## API example

```python
from factoryshield.calibration import FloorCalibration
from factoryshield.virtual_camera import CONTROL_POINTS_M, VirtualCamera

camera = VirtualCamera(40)
context = {"camera_id": camera.camera_id, "image_size": camera.image_size}
calibration = FloorCalibration.fit(
    camera.project_floor(CONTROL_POINTS_M), CONTROL_POINTS_M, **context
)
contact_pixel = camera.project_floor([[4.0, 8.0]])[0]
position = calibration.project_ground_contact(
    contact_pixel, plane_confirmed=True, **context
)
print(position.x_m, position.y_m, position.provenance)
```

## Module/function guide and verification

All functions have purpose docstrings. `calibration.py` contains point
validation, normalization/conditioning checks, guarded perspective transforms,
the optional assumed box anchor and the fail-closed `FloorCalibration` API.
`virtual_camera.py` owns independent 3D projection and the two static renderers.
`calibration_experiment.py` owns error statistics, paired noise trials, the
four-object demo, Markdown reporting and the bounded CLI. The script is just
a small entry point. Existing detector/tracker objects are neither imported
nor refactored by this geometry implementation.

The **21 new tests** cover exact held-out recovery, multiple angles, four-point
minimum, missing calibration, wrong camera/resolution/plane, unsupported points,
nonfinite/duplicate/collinear controls, tiny support, RANSAC outliers/consensus,
singular and high-residual fits, horizon rejection, detached matrices, immutable
positions, independent simulator geometry, seeded noise/rejection accounting,
increasing contact error, image rendering and output-overwrite protection.
All **177 tests pass**; `pip check` and compilation pass. The experiment verifies
SHA-256 preservation of existing capture/detection/tracking/CLI/benchmark sources
and prior Phase 3/3.1 artifacts. Perspective and BEV PNGs were visually inspected.

Limitations: ideal pinhole projection and a perfect flat floor only. No physical
camera, lens distortion/undistortion, rolling shutter, uneven floors, systematic
mark bias, dropped video frames, contact-estimation model, hardware setup or
real calibration accuracy was tested. Camera angles and thresholds are a small
declared synthetic study, not recommended installation geometry or certified
metric operating limits. No claim of safer detection/tracking follows from
these calibration results, especially given Phase 3.1's zero forklift recall.
