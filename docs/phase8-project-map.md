# Phase 8 build map

The authoritative timeline is `src/factoryshield/twin_timeline.py`: metres,
seconds, 24 fps, independently selectable 18-second scenarios. Blender imports
this dependency-free module into its own Python; it does not import the laptop
virtual environment. Scripts are source; `.blend`, frames and videos are builds.

The scene generator lives in `scripts/blender/`. Its first gate is a bounded
low-resolution CCTV and inspection render, then a short animation benchmark.
Do not launch a long final render before inspecting those results and recording
actual time, memory and disk estimates. No remote add-ons execute in Blender.

Ground truth is exported from the evaluated Blender scene: camera transforms,
projected geometry and visibility accompany the timeline's exact poses. Existing
calibration, motion and collision modules consume these observations through a
new adapter. Rendered frame index, analytics index and replay index must agree.
Future timeline samples are ground truth for evaluation, never prediction input.

The new replay API is additive to Phase 7. Recorded-video/live-camera capture,
YOLO, ByteTrack and BoT-SORT retain their existing pipeline. Ground-truth IDs
are always marked SIM; camera detections retain tracker IDs and UNKNOWN metric
risk without verified calibration.

Quality neighbours: pose/contact changes can break foot grounding and root
speed; camera changes can break crop, boxes and homography; rack changes can
break visibility and floorplan; seeking can break causal history and event
cutoffs. Tests must exercise these neighbours and deliberately corrupted inputs.

Industrial safety performance remains unvalidated. Original procedural models
are not a physically validated vehicle, human or injury simulation. The scripted
hold in the conflict scenario is animation, not automatic vehicle control.
