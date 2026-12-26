# ForkSight AI documentation

[Project overview](../README.md) · [Project website](https://symmetry7.github.io/Forksight-AI/)

## Start here

The 26 December industrial extension adds generalized class/count/risk infrastructure and actual real-camera videos, not a newly trained expanded detector. Start with [current progress](../progress.md), [acquired data](v2/dataset-research.md), [measured performance](v2/performance-results.md) and [the README demonstrations](../README.md#actual-demonstrations). Historical phase reports remain intact.

| Guide | What it covers |
| --- | --- |
| [Local installation](https://symmetry7.github.io/Forksight-AI/getting-started.html) | Source-only clone, authorized weights and server startup |
| [CCTV investigation walkthrough](cctv-investigation.md) | Upload, processing, replay, calibration and evidence export |
| [Architecture](cctv-architecture.md) | Session isolation, immutable results, storage and reference-reuse decisions |
| [Validation](cctv-validation.md) | Automated implementation checks and their limits |
| [Branding and playback verification](forksight-rebrand.md) | Theme behavior, routing/flicker corrections and changed files |
| [Publication guide](github-publication.md) | GitHub Pages, excluded assets and reproducible publication checks |

## Models, data and benchmarks

- [Detection reference architecture and licenses](reference-review.md)
- [Dataset comparison](dataset-comparison.md) and [complete audit](dataset-audit-2026-12-20.md)
- [Dataset quality review](dataset-quality-improvement.md) and [supplementary data research](supplementary-data-research.md)
- [Custom detection preparation](custom-detection-preparation.md) and [Colab baseline instructions](phase2e-colab-guide.md)
- [Imported training results and CPU measurements](phase2f-results.md)
- [Benchmark methodology](benchmarking.md) and [historical measurements](benchmark-results.md)
- [Supplied real/synthetic CCTV results](supplied-cctv-results.md)
- [Tracking dataset provenance and licenses](tracking-datasets.md)

## Spatial and temporal research

- [Class-aware tracking and synthetic ground truth](phase3-tracking.md)
- [Bounded confidence/size diagnostics](phase3_1-diagnostics.md)
- [Virtual camera calibration and homography](phase4-calibration.md)
- [Velocity estimation and constant-velocity forecasts](phase5-motion.md)
- [Mathematical collision-risk engine](phase6-collision-risk.md)
- [Separate simulation lab](phase7-dashboard.md)
- [Digital-twin project map and scope](phase8-project-map.md)

## Design and project history

[Canonical design system](../DESIGN.md) · [Earlier frontend design](frontend-redesign.md) · [Full implementation history](implementation-history.md) · [Image credits](assets/README.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)

Some reports reference ignored local artifacts under `outputs/`, `models/` or `data/`. Those files are intentionally not included. Historical commands using an absolute Windows path must be run from your own checkout instead. No report converts missing independent ground truth into a measured real-world accuracy claim.
