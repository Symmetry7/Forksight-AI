# Hardening verification — 26 December 2026

This is the latest software verification record. Earlier review packets and
test counts remain dated snapshots. None of these checks validates real-world
detector, tracking or industrial safety accuracy.

## Review scope and changes

Read all files in `reviews/`, including the visual finish/publication reviews,
dataset review JSON and scene observations, plus `docs/reference-review.md` and
the supplied `Forksight-AI-Fix-Prompt.md`. The visual reviews' scored corrections
were already closed. Dataset identity, extent/taxonomy and provenance questions
still require expert adjudication; source labels were not changed.

| Brief tasks | Result and implementation |
| --- | --- |
| 1.1–1.2 | Publication test accepts the centered logo before the first HTML or Markdown heading and checks both supplied vectors. CI adds the full backend suite with pinned runtime dependencies; real tracker adapters are exercised without private weights or footage. Playwright remains explicitly manual. |
| 2.1 | Legacy video sessions resolve V1 through `model_registry.resolve`; missing/tampered fixture weights are rejected before inference. Existing CCTV registry enforcement remains in place. |
| 2.2 | `configs/README.md` identifies the two archival research plans; status validation tests prevent them looking like active runtime configuration. |
| 2.3 | Package metadata includes README/custom license/extras. Default startup rejects missing checkout assets before opening the archive. `requirements.lock.txt` captures the tested Windows environment, including torch 2.16.0; it is not a cross-platform hash lock. Adapter version guards and their row/argument contract are tested and documented. |
| 2.4 | Unexpected job/upload errors are logged server-side and replaced with safe UI messages. Expected archive validation errors use an explicit exception type. Limits use configured byte values; deletion no longer vacuums/checkpoints synchronously. Failed frame/incident inserts clean up images; duplicate writes preserve committed evidence. Upload duration/frame limits explicitly mean whichever comes first. |
| 3.1 | Active work polls at 400 ms; terminal/idle state at 5 s. Equal evidence retains React state identity. No selected session means no incident request; selected incidents refresh only when evidence advances. Legacy commands wake polling immediately; its stale-evidence ticker runs only during active work. Existing fail-closed UNKNOWN presentation is retained. |
| 3.2–3.3 | Cleared/nonfinite/out-of-range settings and invalid threshold ordering are rejected before POST. ModelSelector, AnalysisSettings and AnalysisSummary are extracted and formatted; Investigation JSX is formatted with classes preserved. |
| 4.1 | Fresh isolated 173-frame archive: 14.756 s / 11.731 FPS, all UNKNOWN. See [performance evidence](v2/performance-results.md). No persistence redesign or accuracy claim. |
| 4.2 | Calibration displays unverified provenance, inlier count, inlier RMS and all-reference RMS. UNKNOWN pair reasons are human-readable with the original reason codes in the tooltip. |
| 4.3 | [License compatibility](../THIRD_PARTY_NOTICES.md#license-compatibility-note) explicitly remains unresolved; the original license is unchanged. README links to the note. |
| 5.1–5.2 | Legacy YOLO aliases are documented, archive path help is explicit, dated verification records link here through progress.md, and historical twelve/thirteen-check scopes remain distinct. |

## Exact verification commands

From the repository root, with the existing Python 3.13 environment and Node 22:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run build
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_publication.py -v
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
.\.venv\Scripts\python.exe -m pip check
git diff --check
git status --short
```

Backend: **286 passed, zero failures/skips**. Frontend: **21 passed**.
Publication subset: **5 passed**. Production build, editable package installation,
dependency consistency and whitespace checks passed. Prettier 3.7.4 parsed the
workflow YAML successfully; hosted GitHub Actions has not been run in this local
pass. No new runtime dependency was added.

Browser suites used a separate temporary source root/archive on loopback port
8019, an authorized checkpoint copy and the existing synthetic video fixtures.
The user's working archive and original footage were not used for mutations.
Screenshots/reports use fresh paths rather than replacing historical evidence.

```powershell
$env:FACTORYSHIELD_URL='http://127.0.0.1:8019'
$env:FACTORYSHIELD_CAPTURE_PATH='../../outputs/hardening-2026-12-26/cctv-isolated/'
npm.cmd --prefix dashboard run test:cctv
$env:FACTORYSHIELD_CAPTURE_PATH='../../outputs/hardening-2026-12-26/theme/'
npm.cmd --prefix dashboard run test:theme
$env:FACTORYSHIELD_CAPTURE_PATH='../../outputs/hardening-2026-12-26/legacy/'
npm.cmd --prefix dashboard run test:browser
$env:FORKSIGHT_SITE_URL='http://127.0.0.1:8089'
$env:FACTORYSHIELD_CAPTURE_PATH='../../outputs/hardening-2026-12-26/publication/'
npm.cmd --prefix dashboard run test:publication
```

Results: CCTV **13 checks**, legacy lab **12 checks**, theme/playback **6 groups** (156 frame samples,
12 distinct frames, zero inspector movement, zero API mutations), publication
**2 groups / 9 page-and-viewport captures**. All recorded zero page errors.
Two additional Playwright checks confirmed a cleared numeric setting produces
an inline error without POST and unchanged terminal sessions do not refetch
incidents across an idle poll. The calibration capture shows 4/4 inliers,
both RMS diagnostics and explicit unverified provenance on the controlled plane.

Local reports are under `outputs/hardening-2026-12-26/`; benchmark reports are
under `outputs/v2/benchmarks/hardening-isolated-2026-12-26/`. An initial browser
setup with a symlinked model directory was correctly rejected by the registry
containment check; the reported passing run used an isolated checkpoint copy.
Ignored weights, source footage and datasets were not deleted or committed.

## Remaining work

- Legal review of original-code/Ultralytics/weight terms before redistribution
  or commercial use; documentation does not settle compatibility.
- Human-reviewed data provenance, capture grouping, complete annotations and
  the open taxonomy/extent findings; independent real-world evaluation before
  any V2 training/promotion or safety-performance claim.
- Longer, repeated archival workloads before drawing sustained-throughput or
  controlled speedup conclusions. The current evidence is a short local clip.
- Hosted CI execution remains pending push. The user subsequently requested a
  commit of the hardening changes together with a three-image README gallery;
  that follow-up adds a sixth publication check. No deployment or history rewrite.
