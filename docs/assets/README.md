# Published image credits

The interface captures below are used in the README and project website.
The separately listed warehouse references appear only in the README gallery.

| File | Source and meaning |
| --- | --- |
| `screenshots/cctv-analysis.png` | The exact screenshot supplied by the user for this GitHub publication request. Shows actual stored model outputs on the selected `Factory-Aisle-CCTV.mp4` source; a visible forklift is not detected and the UI reports UNKNOWN. The original screenshot bytes are preserved. |
| `screenshots/settings-light.png` | Locally captured ForkSight AI light-theme settings; original capture bytes, no footage visible. |
| `screenshots/settings-dark.png` | Locally captured ForkSight AI dark-theme settings; original capture bytes, no footage visible. |
| `screenshots/industrial-investigation.png` | Actual 26 December 2026 dashboard capture on NVIDIA PhysicalAI SmartSpaces, real Warehouse_026 Camera_0001. The model predicts a forklift but misses a visible person; UNKNOWN and motion-unknown counts are actual archived outputs, not ground truth. |

The industrial capture uses [NVIDIA PhysicalAI SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces), publisher-declared [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), real-world test scene Warehouse_026. Modifications: model/tracking overlays and surrounding application UI. No publisher endorsement is implied. Unlike most scenes in this collection, this scene is real according to its pinned source card. The user's README-image request does not establish independent privacy clearance. Demonstration MP4s remain local and were not published.

Underlying factory-footage publisher attribution: **Oğuzhan Önal and Emre Dandıl
(2024), Video Dataset for Safe and Unsafe Behaviours, version 1**,
[DOI 10.17632/xjmtb22pff.1](https://data.mendeley.com/datasets/xjmtb22pff/1),
publisher-declared [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The footage is displayed within an application screenshot with model-generated
boxes/text and surrounding UI; no raw clip is redistributed. The user explicitly
requested publication of this screenshot. Publisher attribution and that request
do not establish independent provenance, resolve all privacy rights, or imply
publisher endorsement. See [the supplied-footage report](../supplied-cctv-results.md).

## User-supplied warehouse references

The user supplied these three JPEGs and explicitly requested their inclusion in
the GitHub README on 26 December 2026. Original bytes and existing annotations
are preserved; these are reference illustrations, not ForkSight AI screenshots,
detector outputs, calibration evidence or measured safety results.

| File | Source and meaning |
| --- | --- |
| `references/warehouse-annotated.jpg` | Supplied image #1: warehouse aisle with existing red/green bounding-box annotations. Original publisher and reuse license were not supplied. |
| `references/warehouse-overview.jpg` | Supplied image #2: elevated warehouse scene with a forklift, a pallet load and people. Original publisher and reuse license were not supplied. |
| `references/warehouse-zones-intenseye.jpg` | Supplied image #3: existing pose/zone illustration carrying an **Intenseye** watermark, retained unchanged. No affiliation or endorsement is implied; no additional reuse license was supplied. |

The user's publication request does not establish a broader third-party reuse
license. These files are outside the project's original-code license. The
earlier Mendeley footage attribution applies to the application screenshot,
not to these three reference images.

ForkSight AI logos are the user's supplied original vector artwork. Exact source
paths, hashes and permission scope are in the
[brand manifest](../../dashboard/public/assets/brand/asset-manifest.json).

Captures using the supplied synthetic test set remain local because its asset
authorship/redistribution license is unresolved. Do not copy arbitrary files from
`outputs/` into public documentation. Screenshots may illustrate the UI, but
cannot establish model accuracy or safety performance.
