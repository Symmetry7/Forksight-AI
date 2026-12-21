# GitHub publication and project website

Repository: [Symmetry7/Forksight-AI](https://github.com/Symmetry7/Forksight-AI).
Product branding is **ForkSight AI**; internal package names remain unchanged.

## Published scope

Application source, direct dependency pins/lockfile, tests, configuration,
preparation notebooks, research documentation and original supplied brand assets
are included. The README starts with the original supplied horizontal logo,
using GitHub's dark/light picture variants. Selected screenshots have explicit
[credits and provenance](assets/README.md).

Excluded: virtual environments, dependencies/builds, datasets, model weights,
raw videos, ZIPs, local analysis archives, database files, secrets, agent skill
installations and local design-tool state. Existing local files remain on disk.
No source footage or trained model is automatically uploaded to GitHub.

The custom two-class weights are not included: a new user must provide an
authorized compatible model before real inference. Do not promise a fully
functional detector from a source-only clone without those weights.

## GitHub Pages

The `site/` HTML/CSS pages extend the existing orange/ink/paper identity without
changing the application's design system. The Pages build is Python standard
library only:

```powershell
.\.venv\Scripts\python.exe scripts/build_project_site.py
.\.venv\Scripts\python.exe -m http.server 8088 --bind 127.0.0.1 --directory _site
```

Open `http://127.0.0.1:8088`. The build copies only named public assets; it never
walks private `outputs/`, `data/`, `models/` or the entire application bundle.
The site contains Overview, Get started and Research notes pages. It is a static
project/documentation guide, **not a hosted FastAPI analyzer**.

The `Publish project guide` workflow builds `_site`, uploads a Pages artifact and
deploys with `actions/deploy-pages`. The repository's **Settings → Pages → Build
and deployment → Source** must be **GitHub Actions**. The intended URL is
`https://symmetry7.github.io/Forksight-AI/`; consider it live only after the
Pages deployment actually succeeds. No custom domain is configured.

The `Source checks` workflow runs frontend unit/build checks, publication checks
and the static-site build without downloading models/datasets. The complete CV
backend and browser/model test suites remain separately documented local checks;
the workflow does not claim they ran when their private inputs are absent.

## Publication checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_publication.py -v
npm.cmd --prefix dashboard test
npm.cmd --prefix dashboard run build
npm.cmd --prefix dashboard run test:publication
git diff --cached --stat
```

Review staged filenames and sizes before pushing. Never force-push or replace
existing remote history. Public availability does not choose a software license;
see [third-party notices](../THIRD_PARTY_NOTICES.md).

The publication browser suite uses the running static server on port 8088, not
the live analysis API. It checks all three pages at 1920, 1366 and mobile widths,
local image/font loading, overflow, keyboard access and navigation. It never
uploads video or starts an analysis job. Local captures are saved under
`outputs/github-publication/`.

## Verified publication results — 22 December 2026

- Full local backend suite: **259 tests passed**, including five new publication
  checks. Frontend: **16 tests passed** and production build succeeded.
- Static-site browser checks: all three pages rendered at 1920×1080,
  1366×768 and 390×844 with loaded original logos/fonts/images, working
  keyboard/navigation and no horizontal page overflow or JavaScript errors.
- The remote initially supplied as `Factory-shield-` was reported by GitHub as
  renamed to **Forksight-AI**, with the same repository ID. All publication and
  clone links now use that canonical name; no remote history was force-replaced.
- Original supplied brand assets: **44 staged-file hashes match the manifest**.
  Git attributes preserve exact artwork bytes across platforms. Source/filename
  scans found no credential-pattern hits or notebook execution outputs among
  the approximately 3.2 MB of reviewed source/assets.
- [Source checks on GitHub](https://github.com/Symmetry7/Forksight-AI/actions/runs/50901447509)
  completed successfully. This checks frontend build/tests and publication
  integrity, not the absent private model/dataset integration runs.
- Pages was explicitly enabled in workflow mode. Initial pre-enablement runs
  failed; the [subsequent deployment](https://github.com/Symmetry7/Forksight-AI/actions/runs/50901545571)
  completed successfully. The live project URL is
  [symmetry7.github.io/Forksight-AI](https://symmetry7.github.io/Forksight-AI/).
- Visual review: **ship, scoped Verdict Pass for the installation-link fix**.
  The initial page review found no other material issue; the final pass does
  not replace deployment verification or establish safety validation.
