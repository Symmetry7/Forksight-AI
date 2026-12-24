"""Download an approved, bounded HTTPS ZIP; no credentials, uploads or automatic training."""

import argparse
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
from urllib.parse import urlparse
import zipfile

from factoryshield.artifacts import file_sha256
from factoryshield.research_dataset import write_json


def download(url, output, source_url, license_name):
    """Stream at most 300 MiB, check ZIP paths/CRC and extract at most 600 MiB into a fresh directory."""
    if urlparse(url).scheme != 'https':
        raise ValueError('HTTPS export URL required.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    compressed_limit, expanded_limit = 300 * 1024 ** 2, 600 * 1024 ** 2
    if shutil.disk_usage(output).free < compressed_limit + expanded_limit + 2 * 1024 ** 3:
        raise ValueError('Not enough disk headroom for approved budget.')
    archive_path = output / 'source.zip'
    with urllib.request.urlopen(url, timeout=30) as response, archive_path.open('xb') as stream:
        if response.headers.get('Content-Length') and int(response.headers['Content-Length']) > compressed_limit:
            raise ValueError('Export exceeds approved compressed budget.')
        received = 0
        while chunk := response.read(1024 ** 2):
            received += len(chunk)
            if received > compressed_limit:
                raise ValueError('Export exceeded approved compressed budget; partial file retained, never extracted.')
            stream.write(chunk)
    with zipfile.ZipFile(archive_path) as archive:
        if len(archive.infolist()) > 5000 or sum(item.file_size for item in archive.infolist()) > expanded_limit:
            raise ValueError('Export exceeds approved extraction budget.')
        paths = set()
        for item in archive.infolist():
            path = PurePosixPath(item.filename.replace('\\', '/'))
            if path.is_absolute() or '..' in path.parts or ':' in item.filename or item.flag_bits & 1 or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unsafe archive member.')
            key = str(path).casefold()
            if key in paths:
                raise ValueError('Duplicate/case-colliding archive member.')
            paths.add(key)
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity failure.')
        archive.extractall(output / 'raw')
    write_json(output / 'acquisition.json', {'source_url': source_url, 'license': license_name,
        'archive_sha256': file_sha256(archive_path), 'bytes': received, 'status': 'quarantined_pending_review',
        'approval': 'User-approved Warehouse Safety bounded sample; no credentials used'})


def main():
    """Require a manually obtained public export link and attribution, without embedding API secrets."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('url', 'output', 'source-url', 'license'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    download(args.url, args.output, args.source_url, args.license)


if __name__ == '__main__':
    main()
