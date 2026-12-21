# Phase 6: experimental mathematical collision-risk engine

**Research mathematics on synthetic ground truth, not a safety system.** LOW
does not mean safe. There is no automatic braking, vehicle control, notification
service, model training, dataset download or real-world validation. Existing
capture, detection, tracking, calibration and motion modules are unchanged.
The engine is separate from the live CCTV CLI; it cannot repair missing forklift
detections or assign a synthetic calibration to real footage.

## Run and configure

From `C:\Users\KIIT\FactoryShield`:

```powershell
# Always use a NEW directory, preserving older results.
.\.venv\Scripts\python.exe scripts/evaluate_collision_risk.py --output outputs/phase6_repeat --config configs/phase6-risk.json --repeats 10 --seed 42
.\.venv\Scripts\python.exe -m unittest tests.test_collision_risk -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Final evidence is in **`outputs/phase6_final/`**: `plan.json`, `report.json`,
`report.md`, per-query `pairs.jsonl`, `crossing.png`, `close_near_miss.png` and
`tests.txt`. Initial exploratory results in `outputs/phase6/` are retained.
The final scoring additionally requires a warning **inside the true conflict
horizon** for event credit and reports the last precontact status; an unrelated
early warning blip cannot conceal a missed event. Thresholds were not retuned.

`configs/phase6-risk.json` matches the `RiskConfig` defaults. Copy/edit it and
pass `--config` for another experiment; the exact effective settings are saved:

| Parameter | Default | Meaning |
|---|---:|---|
| `horizon_s` | 3 | Finite constant-velocity lookahead |
| `high_ttc_s` | 1.5 | HIGH if possible footprint contact occurs this soon |
| `caution_clearance_m` | .5 | Additional near-miss advisory margin |
| `forklift_radius_m` | 1.0 | Illustrative forklift circular footprint |
| `pedestrian_radius_m` | .35 | Illustrative pedestrian circular footprint |
| `max_observation_age_s` | .25 | Maximum age of either measured anchor |
| `max_position_uncertainty_m` | .5 | Maximum accepted per-object position error bound |
| `max_velocity_uncertainty_m_s` | .75 | Maximum accepted per-object velocity error bound |
| `max_speed_m_s` | 8 | Reject implausible input motion |

These values are **experimental placeholders**, not measured forklift dimensions,
human protective distances or certified alarm thresholds. Circles avoid needing
an orientation estimate but do not model forks, loads, body articulation or
rotating rectangles. A conservative radius would have to cover the complete
physical footprint about the chosen ground reference. Underestimated radii or
the wrong reference point can miss contacts. Changing engine radii does **not**
change the independent simulation's true radii, making such mismatch observable.

## Input and UNKNOWN contract

`RiskObject` contains an explicit `forklift`/`pedestrian` class, unique session
ID, Phase 5 `MotionEstimate`, position error bound (m) and velocity error bound
(m/s). Both bounds default to **None**, not zero. Only explicitly ideal synthetic
inputs use zero uncertainty. Bounds are caller-supplied assumptions, not
automatically inferred from a detector confidence or LS residual.

`CollisionRiskEngine` binds a Phase 4 calibration fingerprint. Each evaluation
uses a common finite timestamp, checks both motion estimates' metadata and
aligns fresh asynchronous anchors forward to that time with their velocities.
Observation age contributes to uncertainty. It rejects:

- Missing objects/motion, `reliable=False`, or nonempty motion-quality reasons,
  including Phase 5 short-occlusion coasting. Reliable old snapshots are still
  checked against actual observation age, not just their last query time.
- Uncalibrated/wrong coordinate frames, invalid class/identity, nonfinite
  positions/velocities, future or inconsistent timestamps/ages, insufficient
  sample support or inconsistent/implausible speed metadata.
- Unknown, negative, nonfinite or excessive error bounds.
- Current/anchor or nominal horizon-end positions outside calibrated support.
  The support polygon is convex, so a straight center path between accepted
  endpoints remains inside it. This checks centers, not whole vehicle bodies
  or every uncertainty-envelope point.

These cases return **UNKNOWN with reasons and absent geometry**, never zero
TTC or a fallback safe separation. Invalid configuration/query-clock parameters
raise errors, not LOW results. No calibrated probabilities are claimed.

`evaluate_scene` enumerates supplied forklift/pedestrian pairs. Empty/no
cross-class pairs produce UNKNOWN. Any unknown pair prevents aggregate LOW;
a known HIGH takes precedence while retaining `unknown_pairs_present` and all
per-pair results. Otherwise UNKNOWN takes precedence over CAUTION. This is a
summary of **supplied objects only**, not proof of detection/scene completeness.
Undetected objects cannot be recovered by pair mathematics; upstream missing
known objects must remain represented with unavailable motion.

## Mathematics

Let aligned forklift and pedestrian center/reference positions be pF,pP in m,
velocities vF,vP in m/s, and prediction interval 0 ≤ t ≤ H seconds:

```
r = pP - pF
v = vP - vF
relative_position(t) = r + v*t
```

### TCA and minimum separation

Minimizing squared center separation yields:

```
t_star = -(r dot v) / (v dot v)
tca = clip(t_star, 0, H)
d_min = norm(r + v*tca)
nominal_clearance = d_min - (radiusF + radiusP)
```

An unconstrained negative TCA means the closest point was in the past; the
future minimum is at t=0. If relative speed is numerically zero (≤1e-9m/s),
unconstrained TCA is **None** (no unique time), bounded TCA is 0 and distance is
constant. Zero relative speed is not automatically LOW: current overlapping
footprints are HIGH. A negative clearance means overlapping modelled discs.
TCA is a time of center closest approach, **not** necessarily first contact.

### Experimental circular-footprint TTC

For combined radius R=radiusF+radiusP, contact means:

```
norm(r + v*t)^2 <= R^2
a = v dot v
b = 2*(r dot v)
c = r dot r - R^2
```

The earliest nonnegative root of a*t²+b*t+c=0 inside [0,H] is nominal TTC.
Existing overlap gives TTC=0. Divergence/no real admissible root gives **None:
no contact within this horizon**, not proof of no later collision. Tangency
counts as contact. The solver scales distance/time, handles linear/constant
degeneracies and uses a cancellation-resistant quadratic root formulation.
A 1e-12 dimensionless tolerance handles floating-point contact boundaries; it
is not a physical protective margin. `ttc_status` distinguishes unavailable
math from no contact and possible contact within the finite horizon.

### Prediction uncertainty

Assume each object's current position and constant velocity have isotropic
norm error bounds ep and ev. Let its observation age be ageF/ageP. Triangle
inequality gives a pairwise error envelope:

```
U0 = epF + epP + evF*ageF + evP*ageP
g = evF + evP
R_possible(t) = R + U0 + g*t
```

Possible TTC solves `norm(r+v*t) <= R_possible(t)` with:

```
a = v dot v - g^2
b = 2*((r dot v) - (R+U0)*g)
c = r dot r - (R+U0)^2
```

This includes growing stationary envelopes and the a=0 linear case. It is
**possible-contact time under assumed bounds**, not a probability or proof of
physical collision. Calibration bias, contact-point error and velocity clipping
would need to be included in valid bounds; future acceleration is not covered
by a fixed constant-velocity error assumption.

The engine also minimizes **uncertainty-adjusted clearance over the entire
horizon**, not merely subtracting uncertainty at nominal TCA. For speed s>g,
let q=norm(r+v*t_star) be perpendicular distance to the infinite relative path:

```
t_envelope = clip(t_star + g*q / (s*sqrt(s^2-g^2)), 0, H)
clearance_possible = norm(r+v*t_envelope) - (R+U0+g*t_envelope)
```

For g≥s the minimum is at H; stationary/equal-radius cases are handled
separately. Dense independent time-grid tests check this closed form. Applying
the same growing-radius contact solver with the additional caution margin
detects near misses anywhere in the interval.

### Classification and conflict location

1. Inadequate input evidence → **UNKNOWN**, before geometric classification.
2. Possible footprint contact at/within `high_ttc_s` → **HIGH**.
3. Later possible contact within H, or uncertainty-adjusted clearance reaching
   the caution margin → **CAUTION**.
4. Otherwise **LOW**: no modelled conflict for these supplied objects within H.

Nominal TTC, possible TTC, nominal TCA positions and minimum clearances are
reported separately. For HIGH/CAUTION, the visual marker is the **midpoint of
nominal centers** at possible contact, or at minimum envelope clearance for a
near miss. It is not an actual body impact point or asserted collision location.
Times are also returned as absolute evaluation time plus predicted offset.

## Independent synthetic validation

The final run evaluates **7,381 pair queries**: eleven scenarios, one ideal
kinematics run each plus ten 1px noisy calibrated-motion repeats, 61 capture
times over 0–6s, seed 42. Input trajectories and velocities are prescribed
independently of the engine. Scenarios cover crossing, parallel, approaching,
a stationary target, separated stationary objects, divergence, two near misses,
an unforeseen turn, occluded crossing and an already-overlapping stationary pair.

The **independent GT oracle** imports no risk mathematics: it directly samples
true trajectory distances every ≤2ms and bisects the first contact bracket.
Simulation radii stay fixed at 1/.35m. GT paths extend through each horizon.
This is independent implementation of synthetic contact validation, not an
independent real-world dataset. Sampling can miss an isolated tangency or very
brief contact; exact tangency is covered separately by hand-computed unit tests.

Two modes deliberately separate sources of error:

- `exact_kinematics`: ideal true current position/velocity, explicitly synthetic
  input, no warm-up, zero error bounds; the missing pedestrian remains absent
  in the occlusion case. Even perfect current velocity cannot predict a turn.
- `calibrated_noisy_motion`: analytic 3D contacts → 1px Gaussian noise → Phase 4
  homography → unchanged Phase 5 sliding LS. Error bounds .1m and .1m/s are
  **illustrative assumptions**, not guarantees. Both objects are independently
  estimated; warm-up, coasting, stale data and gap reset remain intact.

### Metric definitions

Physical GT conflict means true body-disc contact now or within H. HIGH/CAUTION
are counted as offline warning-positive labels, not emitted notifications.
Post-contact samples are **excluded** from primary metrics to avoid inflating
scores with easy after-contact detections. Non-contact scenarios retain all frames.

- Missed conflict frame: GT conflict but LOW **or UNKNOWN**. The two causes are
  separately counted; UNKNOWN is never scored as a true negative.
- False alarm frame: HIGH/CAUTION without physical contact inside H. The intended
  CAUTION near-miss policy can create such counts; HIGH-only false alarms are
  reported separately rather than relabelling every advisory as a true contact.
- Missed event: no warning-positive query **during the true conflict horizon
  and at/before actual contact**. An earlier unrelated blip or later warning
  cannot earn event credit.
- Warning lead time: actual first contact minus first such true-positive query;
  conditional on a warning being available, with coverage/count reported.
  Earliest-any-warning lead (possibly negative for late output) is retained as
  a diagnostic, not the primary statistic.
- Last precontact status is reported separately: an early warning does not
  establish uninterrupted coverage at contact. Initial overlaps have a separate
  count and prospective-only aggregate; warm-up cannot warn before t=0.

### Results with default thresholds

| Metric | Exact kinematics | Noisy calibrated motion |
|---|---:|---:|
| Contact events (includes initial overlaps) | 6 | 60 |
| Missed events | 0 | **10** |
| Preexisting contact events | 1 | 10 |
| Missed conflict frames | **15** | **175** |
| Of those, LOW / UNKNOWN | 10 / 5 | **115 / 60** |
| False alarm frames, HIGH+CAUTION | 79 | **1568** |
| HIGH-only false alarm frames | 0 | **320** |
| Frame precision vs physical contact | 63.26% | **45.99%** |
| Frame recall, UNKNOWN included as missed | 90.07% | **88.41%** |
| Mean true-positive lead time | 2.272s (6 events) | 2.809s (**50/60 events**) |
| No warning at last precontact query | 1 | **20** |

Prospective-only: **0/5** exact and **0/50** noisy events lack any timely
true-positive warning, with mean lead 2.727/2.809s. This does **not** mean zero
misses or continuous protection: the noisy run still has 165 missed conflict
frames (115 LOW, 50 UNKNOWN), and ten prospective contacts lack a warning at the
last precontact query because the pedestrian is occluded. The ten additional
missed events in the full noisy aggregate are already-overlapping pairs at
t=0 during LS warm-up; their later warning has diagnostic lead −.3s.

Exact-input LOW conflict frames are due to the unforeseen turn; five UNKNOWN
frames occur in occluded crossing. Noisy LOW conflict frames are 114 around
the turn and one crossing sample. All known missing/occluded pedestrian queries
remain UNKNOWN, not LOW. Near misses, the caution margin and growing error discs
cause many conservative warnings; 29 noisy no-contact sequences contain a false
warning. A wider uncertainty envelope trades fewer apparent LOW outcomes for
more false alarms, not proof of safer operation.

The assumed .1m/.1m/s current error bounds are violated in **1,566 of 12,610**
reliable input checks (**12.4%**), including manoeuvre lag and noise. This is
direct evidence that the illustrative bounds are **not calibrated coverage**.
Future nonlinear motion further violates the constant-velocity assumption.
Do not treat a 2.8s conditional warning lead as a guaranteed protective response
time, or the absence of a whole-event miss as deployment readiness.

## API example

```python
from factoryshield.collision_risk import CollisionRiskEngine, RiskObject

# calibration and both MotionEstimate values come from Phases 4/5 in one frame.
engine = CollisionRiskEngine(calibration)
forklift = RiskObject("forklift_1", "forklift", forklift_motion, 0.1, 0.1)
pedestrian = RiskObject("pedestrian_1", "pedestrian", pedestrian_motion, 0.1, 0.1)
result = engine.evaluate(forklift, pedestrian, timestamp_s=current_capture_time)
print(result.level, result.reasons, result.tca_s, result.ttc_s)
```

Supply justified error bounds; the example numbers are not measured guarantees.
For unavailable motion pass `None`; the result is UNKNOWN. Use the standalone
script for a complete executable synthetic example, not this contextual fragment.

## Modules, tests and limits

Every function has a purpose docstring. `collision_risk.py` owns validated
configuration, input/output records, vector checks, nominal TCA, experimental
growing-disc TTC, minimum clearance, pair checks and supplied-scene aggregation.
`collision_scenarios.py` owns independent analytic GT and dense sampling/bisection.
`collision_experiment.py` owns ideal-input fixtures, frame/event metrics, noisy
Phase 4/5 integration, conflict rendering, Markdown output and new-directory
preservation checks. Existing modules are imported through their APIs, not edited.

The **21 new tests** cover hand-derived TCA/TTC, divergence/parallel/stationary
cases, horizon clipping, tangency, growing/linear envelopes, dense clearance
validation, missing/stale/coasted data, calibration/class/ID/clock errors, unknown
uncertainty, configured footprints, aggregate UNKNOWN propagation, independent
GT event times, non-optimistic warning scoring, unavailable-lead reporting,
headless rendering and overwrite protection. All **222 tests pass**; `pip check`
and compilation pass. Final previews are visually inspected. Prior module and
Phase 3–5 artifact hashes remain unchanged.

Limitations: synthetic circles and known identities, no real risk labels,
unverified footprint/contact-center geometry, no physical setup, no probabilistic
uncertainty calibration, no acceleration/intent model, no future occlusion
reasoning, no articulated/rotating footprint or fork/load geometry, no latency/
FPS or human-factors validation. UNKNOWN requires unavailable-evidence handling
by any future consumer; it is never permission to continue operating. LOW is
not certified safe. No braking, physical control or automatic alert integration
exists. The earlier zero forklift recall remains a separate blocking limitation
for real CCTV use.
