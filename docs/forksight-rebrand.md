# ForkSight AI — branding and playback verification

Implemented locally on 22 December 2026. This is a functional rebrand of the
existing application, not a replacement detector or safety validation.

## Run

From the existing `C:\Users\KIIT\FactoryShield` workspace:

```powershell
npm.cmd --prefix dashboard run build
.\.venv\Scripts\python.exe -m factoryshield.dashboard_api --port 8000
```

Open **http://127.0.0.1:8000**. Settings remains inside the CCTV application.
Only the explicit Simulation lab link opens `?workspace=simulation#monitor`.
The project folder, Python package/command, model filenames, API contracts,
archive records and benchmark paths retain their existing technical names.

## Brand assets and design decisions

- Read the supplied `START-HERE.txt`, three-page design guide and `brand.css`.
  Integrated 44 original files (443,436 bytes) from the user-provided logo kit
  into `dashboard/public/assets/brand/`. Runtime assets never reference Downloads.
- Horizontal On-Light/On-Dark SVG masters switch with the theme. They retain
  their original paths, spacing, proportions and outlined wordmark. Desktop
  widths are 184px/164px; mobile uses the supplied 30px symbol. Padding preserves
  clear space. No image filter, reconstructed mark or substitute wordmark is used.
- Included original favicon SVG/ICO, Apple touch icon, app/maskable icons,
  manifest and link-preview assets. Relative social-image metadata is served
  locally; no public deployment domain or social-crawler validation is claimed.
- `asset-manifest.json` records archive/file SHA-256 values and source entries.
  Unit tests verify every supplied file remains byte-identical. Permission is
  the user's explicit instruction to integrate their supplied kit; this does
  not assert independently verified authorship or unrestricted redistribution.
- Central semantic tokens use exact orange `#FF491D`, ink `#101114`, paper
  `#F5F5F2` and white `#FFFFFF`. Orange is an action/identity accent; risk keeps
  distinct muted green, amber, red and neutral UNKNOWN semantics. Ink text on
  orange meets normal-text contrast; white text on that orange is not used.
- The approved logistics reference informs centered navigation, compact
  typography and clean surfaces, not application data. Actual CCTV occupies
  68% of the desktop camera/inspector workspace. No reference photograph,
  example measurements, fictional incidents or decorative charts were copied.
- Both root `DESIGN.md` and `dashboard/DESIGN.md` were overwritten with the
  user's approval and now share the same canonical dual-theme contract and
  matching `.impeccable/design.json` sidecars.

## Theme behavior

The blocking `theme-init.js` runs before the application styles and React,
applying a valid saved `forksight.theme` value or the OS preference. It sets
the root theme, background, color scheme and browser theme color before paint.
The sun/moon button near Settings updates the shared provider without reload,
player remount, job mutation or model restart. Explicit preferences persist;
cross-tab changes synchronize. Without an explicit preference, OS changes
remain automatic. Blocked storage is handled without crashing, but cannot
persist a preference across visits.

Shared tokens cover CCTV, source library, incident tables, evidence dialogs,
analytics, calibration forms and the separate simulation maps/controls. Actual
image pixels and readable dark image overlays are deliberately not recolored.
The original Python modules remain intact apart from presentation strings and
export/download branding. Historical evidence images are not rewritten.

## Reported bugs and corrections

1. **Settings opened the old interface:** the entry point previously accepted
   any `workspace` query as legacy. An explicit whitelist now admits only
   `workspace=simulation` (or the preserved legacy flag without an explicit
   workspace). `workspace=cctv#settings`, reload and header navigation stay CCTV.
2. **Assessment flickered on every video frame:** normal fetches previously
   emptied the inspector and removed predictions. The last matching committed
   image/results now remain visible during buffering. Missing/error evidence
   and disconnection still withhold assessment and return UNKNOWN.
3. **Transient image/assessment mismatch:** canvas drawing now commits in a
   layout effect with the React evidence update, before the browser paints.
   It no longer presents the next image against the preceding inspector frame.
4. **Jumping inspector and source leakage:** bounded object/coverage regions
   maintain panel position; a selected pair is not silently replaced by another
   pair when absent. Session changes clear the prior image/cache/evidence.
   Canvas dimensions change only when resolution changes. Missing-frame retry
   keeps assessment withheld until matching evidence succeeds.
5. **Immediate drop after Stop:** archive cancellation can briefly finish its
   metadata refresh after the worker reports cancelled. Dropping during a busy
   operation now explains when to retry instead of silently discarding the file.
   The browser harness waits for the same enabled upload state as a native picker.

These are integration/presentation fixes, not changes to YOLO, ByteTrack,
BoT-SORT, homography, velocity, prediction or collision mathematics.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run test:theme
npm.cmd --prefix dashboard run test:cctv
npm.cmd --prefix dashboard run test:browser
```

The browser suites require the running local API, installed Edge and existing
local fixtures/models. `test:cctv` explicitly uploads its own short fixture and
runs CPU inference; `test:browser` exercises the simulation API and local model.
`test:theme` is read-only against existing completed archives and makes no API
mutations. Do not run the mutating suites against a user's active analysis.

Results in `outputs/forksight-rebrand/`:

| Verification | Result / evidence |
| --- | --- |
| Backend regression | 254 passed; `backend-tests.txt`, `backend-test-result.json` |
| Frontend unit tests | 16 passed; real bootstrap, asset hashes, routing, semantic contrast and prior tests |
| Production build | Vite succeeds; 35 modules, no new dependencies |
| CCTV browser workflows | 13 checks passed on the final build, zero page errors; `cctv-browser-final/report.json` (earlier passing run retained in `cctv-browser/`) |
| Active processing + theme | Same real job advances from 2 to 3 frames while still processing; no restart/cancel |
| Simulation regression | 12 checks passed, zero page errors; `legacy-browser/report.json` |
| Theme + replay regression | `theme-playback-report.json`; same-frame RAF samples, 0px assessment movement, no per-frame UNKNOWN reset |
| Missing evidence | Injected missing image/disconnection return UNKNOWN; valid-frame recovery tested |
| Visual/overflow | Both themes at 1920×1080, 1366×768 and 390×844; native keyboard controls, no page overflow |
| Theme coverage | Library, history, evidence, analytics, calibration, Settings and separate simulation captures |
| Design detector | One run; `design-detector.json` is an empty findings array |

Text/action/risk semantic pairs are tested at ≥4.5:1. This is not a claim that
every pixel or third-party/source-video text has undergone a formal WCAG audit.
The final visual review and its exact scope are in
`reviews/forksight-finish-review.md`. A dark disabled calibration-action contrast
leak found during review was corrected and covered by a computed-color assertion.
Final review disposition: **ship — Verdict Pass limited to F1**, the corrected
calibration disabled-action region. The initial full review had no other material
finding; the scoped pass closes that sole correction, not a new whole-surface audit.
The API's OpenAPI title and an actual JSON download's
`Content-Disposition: attachment; filename="forksight-ai-….json"` were also checked.

### Finished screenshots

- [Light desktop, 1920](../outputs/forksight-rebrand/light-1920.png)
- [Dark desktop, 1920](../outputs/forksight-rebrand/dark-1920.png)
- [Light desktop, 1366](../outputs/forksight-rebrand/light-1366.png)
- [Dark desktop, 1366](../outputs/forksight-rebrand/dark-1366.png)
- [Light mobile](../outputs/forksight-rebrand/light-390-full.png)
- [Dark mobile](../outputs/forksight-rebrand/dark-390-full.png)

Additional matching `light-*`/`dark-*` captures cover Settings, library,
incidents, evidence, analytics, calibration and simulation. These are actual
application captures, not mockups. The displayed warehouse clip is generated
footage with actual stored custom-model outputs, not verified real CCTV truth.

## Modified files

Paths below describe this rebrand/bug-fix pass; earlier phase implementation
and benchmark artifacts are preserved. Generated frontend build files are
under the existing ignored `dashboard/dist/` directory.

### Frontend and assets

- `dashboard/index.html`
- `dashboard/package.json`, `dashboard/package-lock.json`
- `dashboard/src/main.jsx`, `dashboard/src/workspace.js`
- `dashboard/src/Brand.jsx`, `dashboard/src/theme.css`
- `dashboard/src/App.jsx`, `dashboard/src/components/Shared.jsx`
- `dashboard/src/cctv/CCTVApp.jsx`, `dashboard/src/cctv/Player.jsx`
- `dashboard/src/cctv/Investigation.jsx`, `dashboard/src/cctv/cctv.css`
- `dashboard/src/cctv/useCCTV.js`
- `dashboard/src/cctv/layout.css`
- `dashboard/public/assets/brand/`: 44 unchanged supplied assets plus
  `asset-manifest.json` and `theme-init.js` integration files

### Tests

- `dashboard/tests/theme.test.mjs`, `dashboard/tests/theme-playback.mjs`
- `dashboard/tests/workspace.test.mjs`
- `dashboard/tests/cctv-browser.mjs`, `dashboard/tests/browser-smoke.mjs`

### Presentation-only backend/config strings

- `src/factoryshield/dashboard_api.py`, `src/factoryshield/cctv_api.py`
- `src/factoryshield/cctv_store.py`, `src/factoryshield/cctv_analysis.py`
- `src/factoryshield/cli.py`, `src/factoryshield/dataset_audit.py`
- `src/factoryshield/cloud_training.py`, `src/factoryshield/baseline_dataset.py`
- `src/factoryshield/tracking_scenarios.py`, `configs/dataset_preparation.json`

### Documentation and design records

- `README.md`, `PRODUCT.md`, `DESIGN.md`, `.impeccable/design.json`
- `dashboard/DESIGN.md`, `dashboard/.impeccable/design.json`
- `.impeccable/surfaces/cctv.md`
- `docs/forksight-rebrand.md`, `docs/cctv-investigation.md`
- `docs/cctv-architecture.md`, `docs/cctv-validation.md`, `docs/frontend-redesign.md`
- `docs/dataset-audit-2026-12-20.md`, `docs/dataset-comparison.md`
- `docs/phase2e-colab-guide.md`, `docs/reference-review.md`
- `docs/custom-detection-preparation.md`, `reviews/forksight-finish-review.md`

## Remaining scientific limitations

The rebrand does not improve detector accuracy. Prior real-clip forklift misses
and shelving false positives remain documented in the supplied-footage report.
Uncalibrated or unreliable observations remain UNKNOWN with no invented metric
values. Independent real-world tracking/collision ground truth, provenance
verification and validated industrial safety performance remain unavailable.
No new model training, datasets, physical webcam tests or vehicle control were
introduced. Processing FPS in these UI tests is machine/load specific, not a
fresh standardized accuracy/FPS benchmark.
