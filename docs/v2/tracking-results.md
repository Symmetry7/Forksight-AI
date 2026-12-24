# Synthetic tracking comparison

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
