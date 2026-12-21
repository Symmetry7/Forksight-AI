# Tracking evaluation data: provenance, licenses and downloads

Checked **21 December 2026**. The user explicitly authorized downloads after
initially requesting research only. We downloaded bounded samples, not complete
multi-terabyte corpora. No source data is uploaded or used for training.
Firecrawl CLI was unavailable; primary publisher pages and file catalogs were
inspected with the available web tool and standard HTTPS downloads.

## Downloaded: NVIDIA synthetic warehouse sample

[NVIDIA PhysicalAI-SmartSpaces publisher card](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/blob/main/README.md)
declares **CC BY 4.0**, generated imagery and simulator annotations. Its 2026
warehouse release includes explicit object identities and visible 2D boxes for
people, forklifts and other classes. This is a better domain match than a street
pedestrian dataset, but **not real warehouse CCTV**.

Pinned revision: `d38193be60906679124732a4be9a6516821e2bed`.
Subset: `MTMC_Tracking_2026/val/Warehouse_020`.

| Retained original file | Bytes | SHA-256 |
| --- | ---: | --- |
| `ground_truth.json` | 256,149,458 | `fa584c3ab42bb52eabad046a94609fa57ce9c4b7707c60d6f9f17ac5e15a10a7` |
| `Camera_0000.mp4` | 150,633,729 | `6111d00332c31e7bae9cd4f7cb3d0c109b07b1e09b9aae6d24ea4997f23125df` |
| `Camera_0001.mp4` | 125,296,491 | `c6fa6a3cd621740b03dddb254eb85d9136ece0f89c28a0554d512cb18f6b36ac` |

Local root: `data/public_tracking/nvidia_warehouse020/`. Publisher README,
attribution, revision, URLs and download manifests accompany the files. Content
digests agree with the publisher's LFS hashes. Each video reports 1920×1080,
30 FPS and 9,000 frames. Calibration, depth, maps and homographies were **not**
downloaded or processed.

Camera 0001 was initially selected for its smaller file size, but its first 300
frames contain only people. A GT-only coverage check led to adding camera 0000,
whose first 300 frames contain both target classes. This choice preceded tracker
scoring; it is a deliberately chosen diagnostic window, not a random or certified
independent test set. All related cameras/re-renderings must remain grouped in
any future split. Unknown provenance of the Construction-PPE training set means
cross-source independence cannot be certified.

Current derived cache: `outputs/phase3/public_sample/sequence.json`. It uses the
first 300 consecutive frames (10 seconds), **1,065 person / 600 forklift visible
boxes**, with 7 person and 2 forklift identities. GT frame 0 maps to local frame
1; object IDs are shifted by +1 for the positive-ID interface. Only native
Person/Forklift labels are mapped. Pallet trucks, cars and robots are **not**
renamed forklifts. Visible boxes are clipped to the image; four nonpositive-area
target annotations are excluded with an explicit counter. Original GT remains
unchanged, and source frame IDs/hashes permit reconstruction. The publisher's
actual JSON keys use spaces; the converter supports these and the documented
underscore spellings.

Two label/detector previews were inspected for alignment. This is not a complete
expert annotation audit: very small/partially occluded boxes remain evaluable,
including a 1×8-pixel forklift box in the first frame. Low system recall on these
targets must not be hidden by discarding difficult labels after scoring.

## Downloaded for future use: MOT17 annotation packet

The [official MOT17 archive page](https://motchallenge.net/data/MOT17/) supplies
`MOT17Labels.zip`. The publisher's [retained offline homepage](https://motchallenge.net/)
states **CC BY-NC-SA 3.0**. It returns HTTP 410 but still includes its license
notice; the separate published annotation ZIP remains accessible. The downloader
accepts that status only for the notice, never as a valid dataset ZIP.

- Downloaded ZIP: **10,107,022 bytes**; SHA-256
  `0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9`.
- Local folder: `data/public_tracking/nvidia_warehouse020/mot17_labels/`.
  **Its noncommercial license is separate from NVIDIA's CC BY license**. The
  retained homepage and its manifest document the applicable terms.
- CRC verified; 105 archive entries include 21 GT files and 42 detection files.
  The 21 training sequence names cover seven underlying videos with different
  detector variants: never split DPM/FRCNN/SDP versions as independent scenes.
- Only the raw annotation/detection packet was downloaded, **not imagery**.
  It is real pedestrian street footage, not an annotated forklift benchmark.
- **No MOT17 scores are generated in this phase. Real-world tracking metrics
  remain unavailable.** A future evaluator must handle benchmark-specific
  ignored regions/classes/visibility rules; our synthetic scorer is not an
  official MOTChallenge submission implementation.

Dataset terms include noncommercial/share-alike restrictions; this packet is
not cleared for commercial deployment. Public availability is not unrestricted
reuse permission. No complete 5.5 GB MOT17 image archive was downloaded: roughly
5.9 GiB was free before acquisition, insufficient for that ZIP plus extraction
and normal working headroom.

## Other researched candidates and next steps

| Candidate | Primary evidence / terms | Fit and remaining work |
| --- | --- | --- |
| [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) | Original tracking page supplies identity annotations, occlusion/truncation information, 21 training and 29 test sequences. [Publisher copyright](https://www.cvlibs.net/datasets/kitti/index.php) is CC BY-NC-SA 3.0. | Real moving-camera road scenes, official pedestrian/car task, no forklift claim. Useful future person identity stress test, not fixed warehouse validation. Its 15 GB left-image download exceeds available disk headroom; not acquired. |
| [DanceTrack](https://github.com/DanceTrack/DanceTrack) | Original repository describes public train/val boxes and identities for similar-looking people with varied motion. Its code license is MIT; do not assume that alone clears every video asset. | Useful crossing/appearance ambiguity stress test, not forklifts or industrial CCTV. Confirm dataset-specific video rights and a bounded download before adoption. Not acquired. |
| NVIDIA `Warehouse_026` / `Warehouse_027` | Same publisher card identifies these as real captures, but releases videos/calibration only and withholds GT. | Real industrial footage candidates that do not require staging a physical setup. They still lack the supplied per-frame identity boxes needed here. Not used to manufacture real tracking scores. |

For future licensed data, keep each full scene/session/video and its variants
together; reserve complete sequences before tuning thresholds. Never train on
an evaluated sequence or split adjacent frames into train/test. Dataset-specific
preprocessing, annotation completeness, provenance, overlap with prior training
and independent source coverage need their own audit. The present downloads do
not certify generalization, industrial safety or annotation infallibility.

## Reproducible acquisition

The sample is already downloaded. For a **fresh destination**, run:

```powershell
.\.venv\Scripts\python.exe scripts/download_tracking_sample.py --output data/public_tracking/nvidia_repeat
.\.venv\Scripts\python.exe scripts/download_tracking_sample.py --output data/public_tracking/nvidia_repeat --extra-camera
.\.venv\Scripts\python.exe scripts/download_tracking_sample.py --output data/public_tracking/nvidia_repeat --mot-labels
```

The script streams with byte/disk limits, pins the publisher revision and checks
content hashes where supplied. Existing unverified destinations are not
overwritten; failed downloads retain `.part` evidence. No cloud credentials or
automatic dataset uploads are involved. New NVIDIA sample files are checked
against the reviewed catalog, not silently accepted from a changed release.
