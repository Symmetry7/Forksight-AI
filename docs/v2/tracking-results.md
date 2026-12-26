# Synthetic tracking comparison

## Industrial extension — 26 December 2026

Actual Ultralytics ByteTrack/BoT-SORT backends now allocate class-isolated trackers lazily for the expanded canonical taxonomy. Regression tests use both real adapter implementations for new-class ID stability. Ordinary confirmation, low-score association, loss/expiration and history remain; no additional ReID weights or cross-camera person identification are introduced. Suspected cuts reset trackers and motion, prefix new scene IDs and invalidate calibration. Visible counts exclude lost tracks; cumulative counts explicitly count confirmed IDs, not unique people.

Two complete real Warehouse_026 cameras were processed. Session cumulative IDs were 31 person/2 forklift and 10 person/4 forklift respectively, reflecting actual fragmentation and detector misses; these are **not ground-truth headcounts**. Source sequences are synchronized views and IDs are not reconciled across them. All frame-level risks remained UNKNOWN. Real ID switches/HOTA/IDF1 cannot be scored without exhaustive identity annotations. The existing synthetic TrackEval results below are retained, not repurposed as real accuracy. OC-SORT and Norfair source was reviewed but not added as unbenchmarked runtime dependencies.

Eight text-free synthetic scenarios were replayed under identical V1 detections
and oracle ground-truth boxes with ByteTrack and BoT-SORT. Related variants are
not counted as independent scenes. Official TrackEval 1.3.0 calculated HOTA,
CLEAR and Identity metrics for 32 sequence/input/tracker combinations, by class.

Oracle-box runs help separate detector/localization errors from association
errors. They do not establish that either tracker is reliable in real warehouses.
The real development videos have no verified exhaustive boxes or identity tracks,
so real HOTA, IDF1, MOTA and collision accuracy remain unavailable.

Reproduce the stored-cache comparison with `scripts/evaluate_v2_cached.py`, then
run `scripts/score_v2_trackeval.py` against its output after installing the pinned
research dependencies. Detailed local JSON remains under ignored
`outputs/v2/tracking/` when generated.
