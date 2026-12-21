# Phase 5: calibrated motion and constant-velocity prediction

**Synthetic-only validation. No collision risk, alerts, real speed measurements,
physical setup or downloads.** Capture, detection, tracking and Phase 4 calibration
implementations remain unchanged. Existing CCTV tracking stays in pixels until
an appropriate camera calibration and ground-contact observations exist.

## Run and artifacts

From `C:\Users\KIIT\FactoryShield`:

```powershell
# Use a NEW directory; existing evidence cannot be overwritten.
.\.venv\Scripts\python.exe scripts/estimate_synthetic_motion.py --output outputs/phase5_repeat --repeats 10 --seed 42
.\.venv\Scripts\python.exe -m unittest tests.test_motion -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Completed final evidence is under **`outputs/phase5_final/`**:

- `plan.json`: settings, horizons, seed, scope and prior implementation/artifact hashes.
- `report.json`: velocity/speed/direction and per-horizon error distributions,
  coverage, unavailable/tentative outputs, stationary mistakes, calibration and camera.
- `report.md`: paired-sample comparison for all scenarios and noise levels.
- `observations.jsonl`: measured contacts, timestamps, current GT, both estimates
  and separately labelled predictions for every query. No model/dataset is required.
- `constant_irregular.png`, `turn.png`: separate observed/predicted/GT-future paths.
- `tests.txt`: full regression-test output.

The initial smoke experiment in `outputs/phase5/` is retained, not overwritten.
It reused a seed stream for interval jitter and pixel noise. The final experiment
uses **separate sampling/noise streams** and is the source of all numbers below.
Both methods and the 0/1px conditions share the same query times and standardized
pixel perturbations for paired comparison. Nothing was tuned on these results.
The CLI default is `outputs/phase5`; use the explicit new directory above when
that directory already exists. Repeat budget is limited to 1–20.

## Architecture and coordinate contract

`motion.py` is a standalone per-object component. `project_observation` first
calls the Phase 4 floor-contact projector, requiring the correct camera/resolution
and explicit floor-plane confirmation. Its immutable `MotionObservation` carries:

- Capture/observation timestamp in **seconds**, not processing time or frame index.
- A finite Phase 4 `FloorPosition`, x/y in **metres**, synthetic provenance.
- A fingerprint of the calibration matrices, support and metadata. This is an
  identity check, **not proof of physical calibration accuracy**.

`MotionEstimator` binds one validated calibration and one method. Unknown/changed
calibration, wrong camera, nonmetric/nonfinite positions and positions outside
floor support are rejected. Use a separate instance for each stable upstream
`(session, class, track_id)`; call `reset()` for identity discontinuities. A new
calibration requires a new estimator. No multi-object association, ReID or track
identity repair is added. Synthetic experiments assume exact identities.

The adapter **never uses track box centers as floor contacts**. Bottom-center
of a detector box is not automatically a physical foot/wheel contact, especially
with occlusion or truncation. Only simulated known contacts are used here.
Callers supplying already-calibrated observations are responsible for their true
origin/units, correct identity and capture-clock semantics. Synthetic calibration
must not be assigned to existing downloaded CCTV or used as real-world scale.

## Velocity and direction methods

Both methods use only observations available at the current query time. Duplicate
or backward timestamps are rejected before mutation; querying before the latest
measurement is rejected. Irregular sampling uses the actual elapsed seconds.

1. **Finite difference:** last two measured positions divided by their time
   difference. Minimum baseline **.02s**; at least two observations. It reacts
   quickly but differentiates pixel/contact noise and can amplify small intervals.
2. **Sliding-window ordinary least squares:** independently fit x(t), y(t) with
   intercepts over the latest **1.0s**, at least **3 points** spanning **.3s**.
   Times are relative to the newest observation and centered before `np.linalg.lstsq`
   to avoid poorly conditioned epoch-time intercepts. Slopes give velocity. It
   suppresses random position noise but estimates window-average motion and can
   lag current acceleration, turns and stops. Unequal spacing is respected, but
   observations have equal weights; dense temporal clusters get more influence.

History is bounded by time and **120 samples**, independently of tracker history.
Speed is Euclidean velocity magnitude in m/s. Direction is atan2(vy,vx),
counterclockwise from world +x in **[0,360) degrees**, not image-camera heading.
Below **.08m/s**, velocity is set to zero and direction is **None**, not zero
degrees. Raw slopes remain available. This deadband can incorrectly suppress
genuinely slow motion; it is not a calibrated stationary classifier. A 1e-12m/s
numeric zero tolerance also prevents LS round-off producing a false direction.

All defaults are explicit `MotionConfig` prototype parameters, not safety limits.
Velocities above **8m/s**, singular fits or LS Euclidean fit-residual RMS above
**.2m** are unavailable. The FD two-point fit has no useful residual-based noise
diagnostic. A low residual alone cannot prove accurate current motion.

## Forecasting, gaps and reliability

The constant-velocity baseline uses **the same last measured position anchor**
for both methods; only slopes differ. It does not secretly smooth the LS anchor:

`predicted_position = last_measured_position + velocity * (observation_age + horizon)`

Horizons are exactly **0.5, 1, 2, 3 seconds relative to query time**, with absolute
target timestamps returned. Predictions are immutable hypotheses and are never
appended as measured history. They do not update the detector/tracker or become
new calibration observations.

- No/insufficient history, short time baseline, implausible speed or poor fit:
  velocity is **None**, predictions have **None** positions and reasons.
- Stationary estimate: valid zero velocity, absent direction, held-position
  forecasts (still subject to age/support checks).
- Short occlusion: queries up to **.5s** after the last measurement can coast,
  but velocity and every numeric forecast are explicitly `reliable=False`,
  reason `occluded_coasting`. The age is included, avoiding a one-gap timestamp bug.
- More than .5s stale: no numeric velocity/forecasts. No fictitious zero-speed
  declaration, measurements inserted into the gap or indefinite extrapolation.
- Reappearance more than **.75s** after the last measurement: clear history,
  increment segment ID and warm up again, even if a tracker reuses an ID.
  Shorter gaps can reuse history with the real elapsed times.
- A forecast outside the calibrated floor support is **None**, reason
  `outside_calibrated_region`; it is never clipped into a plausible-looking point.
- Boundary time comparisons use a 1e-9s numeric tolerance, not an assumed FPS.

`MotionEstimate` exposes reliable/reasons, age, support span/count, LS residual,
raw/used velocity, speed, direction, stationary state, calibration and segment ID.
Each `PredictedPosition` carries its horizon, target time, position and its own
reliability/reasons. “Reliable” means only that these heuristic gates pass; it
is **not** a probability, uncertainty interval or guarantee of future accuracy.
Unforeseen manoeuvres, occlusion motion changes and identity errors remain unknown.

## Synthetic evaluation protocol

The final run uses seed **42**, **10 repetitions**, seven trajectories and
0/1px Gaussian x/y contact noise: **140 streams, 10,746 query frames**, two
methods on identical measurements. Sampling is either 10 Hz or independently
seeded **60–180ms** intervals. Noise uses `sampling_seed + 100000`, a separate
seed stream. Camera is the Phase 4 fixed 40° virtual camera, calibrated once from
exact controls. Observation pixels are projected analytically in 3D, perturbed,
then converted back through OpenCV's estimated floor homography.

Scenarios cover straight regular and irregular motion, stationary objects,
constant acceleration, a sharp turn at 4s, stop/restart at 3/5s and short/long
occlusions. Observations end at 8s; analytic GT exists through 11s for the last
3s forecast. Future GT is used **only for scoring/labelled visual comparison**,
never fed to fitting or history. Discontinuous synthetic turn/stop derivatives
are right-continuous; interval/window velocity estimates naturally lag them.
The scenarios are geometric stress tests, not real pedestrian/forklift dynamics.

Velocity error is Euclidean vector error against **instantaneous** GT velocity,
in m/s; speed absolute error and shortest wrapped direction error are also saved.
Prediction error is Euclidean **endpoint displacement error per exact horizon**,
in metres, not a full future-path ADE metric. Statistics include mean, median,
RMSE, p95, maximum and sample count. Raw-slope errors are separate from deadband
velocity errors. Empty metrics are `null`, never zero.

Primary comparisons below use **common reliable origin/horizon samples from
both methods**. Per-method coverage, full reliable-sample errors, unavailable
outputs and numeric-but-unreliable coasting errors are retained separately.
Different horizons can have different counts because predictions may leave
support. Missing estimates never become perfect predictions. Repeated spatial
samples and noiseless repetitions are correlated; no confidence intervals or
generalization claims are made.

## Measured comparison

**1px noisy contacts, common reliable samples:**

| Scenario | Method | Velocity RMSE m/s | 0.5s position RMSE m | 1s | 2s | 3s |
|---|---|---:|---:|---:|---:|---:|
| Regular straight | FD | .6541 | .3611 | .6875 | 1.3412 | 1.9857 |
| Regular straight | LS | **.0516** | **.0615** | **.0827** | **.1302** | **.1791** |
| Irregular straight | FD | .6440 | .3560 | .6772 | 1.3108 | 1.9339 |
| Irregular straight | LS | **.0554** | **.0666** | **.0903** | **.1420** | **.1959** |
| Stationary | FD | .8504 | .4697 | .8940 | 1.7439 | 2.5941 |
| Stationary | LS | .0529 | .0722 | .0908 | .1361 | .1854 |
| Acceleration | FD | .6240 | .3447 | .6569 | 1.2843 | 1.9098 |
| Acceleration | LS | .0556 | .0631 | .0984 | .2149 | .3904 |
| Turn | FD | .6618 | .3695 | .7150 | 1.4406 | 2.1907 |
| Turn | LS | .2023 | .1284 | .2693 | .6329 | 1.0791 |
| Stop/start | FD | .5975 | .3334 | .6504 | 1.3276 | 2.0142 |
| Stop/start | LS | .2195 | .1347 | .2879 | .6585 | 1.0063 |
| Occlusion / irregular | FD | .6259 | .3472 | .6594 | 1.2849 | 1.8934 |
| Occlusion / irregular | LS | .0680 | .0710 | .1010 | .1657 | .2324 |

Common velocity supports are respectively **780,634,780,780,780,780,471** per
method. Exact per-horizon supports are in `report.md`; e.g. irregular straight
uses 634 at .5/1s, 633 at 2s and 632 at 3s. These comparisons do not hide that
FD can become available sooner: regular streams have 800/810 reliable FD
outputs versus 780/810 LS outputs; LS needs more warm-up history.

Regular straight mean direction error on each method's available moving samples
is **34.74° FD vs 2.35° LS**. A stationary object is incorrectly called moving
in **793/800 FD vs 145/780 LS** available outputs. LS is substantially less
noisy but **still misclassifies stationarity in 18.6%** of these samples; do not
describe its deadband as robust stationary detection. Stops within a moving
window produce additional lag.

In the noisy occlusion scenario, both methods produce **61 explicitly tentative
coast outputs** and refuse **64 stale queries**. FD has 512/657 reliable velocity
outputs; LS 471/657, with warm-up explaining the rest of availability differences.
Tentative 3s position RMSE is **1.7731m FD vs .1792m LS**, scored separately,
not promoted to reliable measurements. Long-gap reappearance resets each fit.

With exact contacts, straight/irregular/stationary trajectories recover velocity
and endpoints to numerical tolerance. **FD can outperform LS with clean changing
motion:** acceleration velocity RMSE is .0030 vs .0292m/s and 3s endpoint RMSE
.2790 vs .3570m. For a clean turn, 3s errors are .9342 vs 1.0638m. No constant-
velocity method can anticipate an unobserved turn or stop; the preview explicitly
shows that failure instead of treating future GT as an observation.

**Default recommendation:** retain the 1s least-squares baseline for these noisy
synthetic inputs, while exposing FD for comparison and faster-response studies.
This is not a universal winner or a calibrated operational setting. Stronger
smoothing reduces noise but adds lag; growing horizon error and stationary
mistakes remain limitations. No real-world speed or safety performance is claimed.

## API and function purposes

```python
from factoryshield.calibration import FloorCalibration
from factoryshield.motion import MotionEstimator, project_observation
from factoryshield.virtual_camera import CONTROL_POINTS_M, VirtualCamera

camera = VirtualCamera(40)
context = {"camera_id": camera.camera_id, "image_size": camera.image_size}
calibration = FloorCalibration.fit(
    camera.project_floor(CONTROL_POINTS_M), CONTROL_POINTS_M, **context
)
estimator = MotionEstimator(calibration, method="least_squares")
for timestamp in (0.0, 0.1, 0.2, 0.3, 0.4):
    contact = camera.project_floor([[3 + 0.4 * timestamp, 6]])[0]
    estimator.add(project_observation(
        calibration, timestamp, contact, plane_confirmed=True, **context
    ))
estimate = estimator.estimate(0.4)
predictions = estimator.predict(estimate)
print(estimate.velocity_m_s, estimate.direction_degrees)
print([(item.horizon_s, item.position_m, item.reliable) for item in predictions])
```

Every function has a purpose docstring. `calibration_key` binds coordinate
frames; `project_observation` bridges verified Phase 4 contacts; data-class
validators enforce input/config contracts. Estimator `add` ingests only newer
measurements, `observations` returns a detached history snapshot, `reset` breaks
identity continuity, `estimate` fits/gates velocity and `predict` emits four
separate hypotheses. `motion_scenarios.py` defines independent analytic states,
sampling and missing observations. Experiment helpers allocate/accumulate/finalize
metrics, run paired causal replay, render separate observed/future paths, produce
the Markdown table and enforce new-directory/preservation checks in `main`.

## Verification and limitations

The 24 new tests cover calibration-only ingestion, exact irregular-time velocity,
all horizons, undefined/stationary states and direction, short coasting/staleness,
long-gap reset, recovery, duplicate/backward timestamps, epoch-time stability,
changed coordinate frames, poor fit/speed gates, bounded history, outside-support
forecasts, independent objects, synthetic GT, paired coverage/determinism, plotting
and evidence-overwrite prevention. All **201 tests pass**, `pip check` and
compilation pass. Final PNGs are visually inspected. Prior capture/detection/
tracking/calibration sources and Phase 3–4 artifacts pass before/after SHA checks.

Assumptions/limits: fixed synthetic calibration, flat floor, exact object IDs,
correct monotonic capture clock, Gaussian independent contact noise, no calibration
drift, rolling shutter, systematic ground-contact bias or identity switches.
The same per-object estimator must never be reused for another object without
reset. Quality gates cannot identify every bad measurement or wrong identity.
No uncertainty covariance, probabilistic forecast, learned dynamics, acceleration
model, interactions, online detector integration, latency/FPS benchmark, physical
motion validation, collision risk or alerts are implemented. This does not repair
the previously measured zero forklift recall and is not a safety system.
