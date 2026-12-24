"""Package only reviewed corpus artifacts for a manual Colab transfer; never upload."""

import argparse
from pathlib import Path
import zipfile

from factoryshield.artifacts import file_sha256
from factoryshield.research_dataset import verify


def bundle(dataset, output):
    """Verify hashes and archive an explicit allowlist, refusing overwrite or unrelated private files."""
    dataset, output = Path(dataset), Path(output)
    manifest = verify(dataset)
    files = [item['path'] for item in manifest['files']]
    files += ['dataset.yaml', 'dataset_manifest.json', 'source_license_manifest.json',
              'annotation_report.json', 'duplicate_report.json', 'class_distribution.csv', 'split_integrity_report.md']
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as archive:
        for relative in files:
            archive.write(dataset / relative, 'dataset/' + relative)
    return {'zip_sha256': file_sha256(output), 'manifest_sha256': file_sha256(dataset / 'dataset_manifest.json'),
            'bytes': output.stat().st_size, 'uploaded': False}


def main():
    """Build a portable dataset ZIP only when the review gate has passed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(bundle(args.dataset, args.output))


if __name__ == '__main__':
    main()
