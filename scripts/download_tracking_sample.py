"""Download a bounded, publisher-licensed synthetic warehouse tracking sample, never the full corpus."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import urllib.error
import urllib.request

from factoryshield.artifacts import file_sha256
from factoryshield.baseline_dataset import write_json


REPOSITORY = "nvidia/PhysicalAI-SmartSpaces"
SAMPLE_FILES = {
    "MTMC_Tracking_2026/val/Warehouse_020/ground_truth.json":
        (256149458, "fa584c3ab42bb52eabad046a94609fa57ce9c4b7707c60d6f9f17ac5e15a10a7"),
    "MTMC_Tracking_2026/val/Warehouse_020/videos/Camera_0001.mp4":
        (125296491, "c6fa6a3cd621740b03dddb254eb85d9136ece0f89c28a0554d512cb18f6b36ac"),
}


def bounded_download(url: str, target: Path, maximum_bytes: int, expected_sha256: str | None = None,
                     allow_gone_notice: bool = False) -> dict:
    """Stream a public file to a new local path with byte/disk limits and optional publisher content-hash verification."""
    if target.exists():
        if expected_sha256 and file_sha256(target) == expected_sha256:
            return {"url": url, "bytes": target.stat().st_size, "sha256": expected_sha256, "reused": True}
        raise FileExistsError(f"Existing unverified destination: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < maximum_bytes + 512 * 1024 ** 2:
        raise OSError("Insufficient disk headroom for this bounded sample.")
    partial = target.with_suffix(target.suffix + ".part")
    total = 0
    try:
        response = urllib.request.urlopen(url, timeout=90)
    except urllib.error.HTTPError as error:
        if not allow_gone_notice or error.code != 410:
            raise
        response = error
    with response, partial.open("xb") as output:
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > maximum_bytes:
                raise ValueError("Download exceeds its approved metadata/size bound.")
            output.write(chunk)
    digest = file_sha256(partial)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("Downloaded payload does not match the publisher's LFS SHA-256.")
    partial.rename(target)
    return {"url": url, "bytes": total, "sha256": digest, "reused": False}


def main() -> int:
    """Pin the publisher revision/card, retain attribution and download one RGB camera plus annotations only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/public_tracking/nvidia_warehouse020"))
    parser.add_argument("--extra-camera", action="store_true", help="add camera 0000, which has both target classes in the first 300 frames")
    parser.add_argument("--mot-labels", action="store_true", help="download MOT17 labels only for future real pedestrian evaluation")
    parser.add_argument('--real-scene', choices=('026', '027'), help='Download one publisher-identified real CCTV test camera, never synthetic scenes.')
    parser.add_argument('--camera', choices=('0000', '0001', '0002', '0003'), default='0000')
    args = parser.parse_args()
    if args.real_scene:
        with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPOSITORY}', timeout=30) as response:
            revision = json.load(response)['sha']
        directory = f'MTMC_Tracking_2026/test/Warehouse_{args.real_scene}'
        with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPOSITORY}/tree/{revision}/{directory}?recursive=true&limit=100', timeout=30) as response:
            listing = json.load(response)
        relative = f'{directory}/videos/Camera_{args.camera}.mp4'
        entry = next(item for item in listing if item['path'] == relative)
        if entry['size'] > 100 * 1024 ** 2:
            raise ValueError('Real-camera sample exceeds the 100 MiB budget.')
        card = bounded_download(f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/README.md',
                                args.output / 'publisher-card.txt', 64 * 1024)
        text = (args.output / 'publisher-card.txt').read_text(encoding='utf8')
        if 'cc-by-4.0' not in text.lower() or 'real-world' not in text or 'Warehouse_026' not in text:
            raise ValueError('Cannot verify the real-camera provenance and license in the publisher card.')
        video = bounded_download(f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/{relative}',
                                 args.output / f'Warehouse_{args.real_scene}_Camera_{args.camera}.mp4',
                                 entry['size'], entry['lfs']['oid'])
        (args.output / 'ATTRIBUTION.txt').write_text(
            'NVIDIA Physical AI Smart Spaces, Yuxing Wang et al. (2026), CC BY 4.0.\n'
            'https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces\n'
            'Real-world test camera according to publisher; no ground-truth boxes supplied.\n', encoding='utf8')
        write_json(args.output / 'download_manifest.json', {'repository': REPOSITORY, 'revision': revision,
            'license': 'CC-BY-4.0', 'provenance': 'real-world test camera according to publisher',
            'purpose': 'Independent-source inference demonstration; not training or ground-truth accuracy scoring',
            'card': card, 'files': [video], 'relative_path': relative, 'user_authorized_download': True,
            'real_world_tracking_metrics': None})
        print(json.dumps(video))
        return 0
    if args.mot_labels:
        target = args.output / "mot17_labels"
        homepage = bounded_download("https://motchallenge.net/", target / "publisher.html", 1024 * 1024,
                                    allow_gone_notice=True)
        license_text = (target / "publisher.html").read_text(encoding="utf-8")
        if "Attribution-NonCommercial-ShareAlike" not in license_text:
            raise ValueError("Cannot confirm the publisher's noncommercial dataset terms; no label archive downloaded.")
        labels = bounded_download("https://motchallenge.net/data/MOT17Labels.zip", target / "MOT17Labels.zip", 20 * 1024 ** 2)
        from zipfile import ZipFile

        with ZipFile(target / "MOT17Labels.zip") as archive:
            if archive.testzip() is not None:
                raise ValueError("Corrupted MOT label archive.")
            contents = archive.namelist()
        write_json(target / "download_manifest.json", {"publisher": homepage, "labels": labels,
                   "license": "CC-BY-NC-SA-3.0", "members": contents,
                   "purpose": "Future pedestrian-only evaluation; raw ZIP retained, no images or inference evaluated",
                   "real_world_tracking_metrics": None})
        print(f"Downloaded MOT17 labels only: {labels['bytes']:,} bytes; no real-world metrics generated.")
        return 0
    if args.extra_camera:
        manifest = json.loads((args.output / "download_manifest.json").read_text(encoding="utf-8"))
        relative = "MTMC_Tracking_2026/val/Warehouse_020/videos/Camera_0000.mp4"
        url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{manifest['revision']}/{relative}"
        record = bounded_download(url, args.output / "Camera_0000.mp4", 150633729,
                                  "6111d00332c31e7bae9cd4f7cb3d0c109b07b1e09b9aae6d24ea4997f23125df")
        write_json(args.output / "camera0000_manifest.json", {"repository": REPOSITORY, "revision": manifest["revision"],
                   "file": record, "license": "CC-BY-4.0", "provenance": "synthetic according to publisher",
                   "selection": "First 300 frames have both person/forklift GT; camera 0001 has person-only in that window.",
                   "real_world_tracking_metrics": None})
        print(f"Verified additional camera 0000: {record['bytes']:,} bytes.")
        return 0
    if (args.output / "download_manifest.json").exists():
        parser.error("Sample manifest already exists; use the retained files or choose a fresh output path.")
    url = f"https://huggingface.co/api/datasets/{REPOSITORY}?expand[]=sha"
    with urllib.request.urlopen(url, timeout=30) as response:
        revision = json.loads(response.read(16 * 1024 * 1024))["sha"]
    base = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/"
    card = bounded_download(base + "README.md", args.output / "README.md", 1024 * 1024)
    text = (args.output / "README.md").read_text(encoding="utf-8")
    if "license: cc-by-4.0" not in text or "Data Collection Method: Synthetic" not in text:
        raise ValueError("Publisher license/provenance changed; review before downloading video or annotations.")
    files = {"README.md": card}
    for relative, (size, digest) in SAMPLE_FILES.items():
        target = args.output / Path(relative).name
        files[relative] = bounded_download(base + relative, target, size, digest)
        if files[relative]["bytes"] != size:
            raise ValueError("File size differs from the inspected publisher catalog.")
        print(f"Verified {target.name}: {size:,} bytes", flush=True)
    (args.output / "ATTRIBUTION.txt").write_text(
        "NVIDIA Physical AI Smart Spaces Dataset, MTMC_Tracking_2026 val/Warehouse_020.\n"
        f"https://huggingface.co/datasets/{REPOSITORY}/tree/{revision}\n"
        "Publisher license: Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/\n"
        "Synthetic Omniverse/IsaacSim scene; camera 0001 RGB and supplied annotations only.\n"
        "Original files retained unchanged. No depth/calibration/homography files downloaded or used.\n"
        "Cite Wang et al., Physical AI Smart Spaces (2026), as specified in the retained publisher card.\n",
        encoding="utf-8")
    write_json(args.output / "download_manifest.json", {"repository": REPOSITORY, "revision": revision,
               "created_utc": datetime.now(timezone.utc).isoformat(), "license": "CC-BY-4.0",
               "provenance": "synthetic according to publisher; not real CCTV", "files": files,
               "user_authorized_download": True, "purpose": "held-out synthetic tracking evaluation; no training",
               "real_world_tracking_metrics": None})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
