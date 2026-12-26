# Third-party notices and publication scope

## Project code

Original project code and project-authored documentation are offered under the
[ForkSight AI Research-Only Noncommercial License](LICENSE.md), only where the
copyright holders can grant those rights. It is a source-available, restricted
license, not an OSI-approved open-source license. Repository visibility does not
grant rights to third-party material. Review all applicable terms before use or
distribution.

## License compatibility note

The custom research-only noncommercial license covers original project code
and project-authored documentation only. Ultralytics is offered under AGPL-3.0
or separate enterprise terms. Distribution of a combined work may be governed
by AGPL obligations, including applicable network-source obligations; the
project's additional noncommercial restriction does not resolve compatibility.
Model weights retain their separate terms. Compatibility remains unresolved:
obtain legal review before redistribution or commercial use. This note records
an open issue and does not change any license or provide legal advice.

## Runtime dependencies

- **Ultralytics:** the YOLO library has AGPL-3.0 and enterprise licensing options.
  Review [the publisher's licensing information](https://www.ultralytics.com/license)
  and the license accompanying the installed version. No project-wide license
  here overrides those obligations. Weights can have additional terms.
- **OpenCV, NumPy, PyTorch, Pillow, LAP, psutil, FastAPI, Uvicorn, HTTPX, React,
  Vite, Playwright and Inter:** retain the terms in their respective distributions.
  Exact direct dependency versions are in the requirements files and dashboard
  lockfile. This list does not replace the full transitive dependency inventory.
- **GitHub Actions:** workflows reference the official GitHub checkout,
  setup-runtime and Pages actions; those actions retain their own licenses.

## Brand kit

The user supplied the ForkSight AI logo kit and explicitly requested integration
and repository publication. Original SVG/PNG/ICO/PDF/CSS files are unchanged.
The [asset manifest](dashboard/public/assets/brand/asset-manifest.json) records
source entries and SHA-256 hashes. Independent authorship or an unrestricted
third-party redistribution license has not been asserted. Do not treat the
product identity as a generally reusable asset pack.

## Published screenshots

See [image credits and provenance](docs/assets/README.md). The main image is the
user's expressly requested application screenshot, with underlying real-footage
publisher attribution. It shows a detector miss and UNKNOWN—not validated
collision performance. Settings captures contain no source-video imagery.

No synthetic-test-set screenshots with unresolved asset licensing are included.
No raw videos, datasets, model weights or private analysis archives are published.

## Research references

Reference implementations informed workflow/design decisions only. Their code
was not copied when reuse permission was unresolved. See
[detection reference review](docs/reference-review.md) and
[CCTV architecture/reuse review](docs/cctv-architecture.md). Dataset-specific
license notices are documented separately; do not conflate code licenses with
video or annotation rights.
