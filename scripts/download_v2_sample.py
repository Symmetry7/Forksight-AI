"""Download an approved, bounded HTTPS ZIP; no credentials, uploads or automatic training."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
from urllib.parse import urlparse
import zipfile

from factoryshield.artifacts import file_sha256
from factoryshield.research_dataset import write_json


def download(url, output, source_url, license_name, compressed_limit=300 * 1024 ** 2,
             expanded_limit=600 * 1024 ** 2, max_files=5000, resume=False):
    """Enforce explicit byte/entry budgets and verify source-bound resumptions, paths and ZIP integrity."""
    if urlparse(url).scheme != 'https':
        raise ValueError('HTTPS export URL required.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    if not 0 < compressed_limit <= 2 * 1024 ** 3 or not 0 < expanded_limit <= 4 * 1024 ** 3 or not 0 < max_files <= 50000:
        raise ValueError('Use bounded download/extraction budgets and at most 50,000 entries.')
    if shutil.disk_usage(output).free < compressed_limit + expanded_limit + 2 * 1024 ** 3:
        raise ValueError('Not enough disk headroom for approved budget.')
    archive_path = output / 'source.zip'
    offset = archive_path.stat().st_size if resume and archive_path.is_file() else 0
    transfer_path = output / 'transfer.json'
    identity = {'url': url, 'source_url': source_url, 'license': license_name}
    if offset and (not transfer_path.is_file() or json.loads(transfer_path.read_text(encoding='utf8')) != identity):
        raise ValueError('Resume requires the original transfer record and identical source URL/license.')
    if not offset:
        write_json(transfer_path, identity)
    request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
    with urllib.request.urlopen(request, timeout=90) as response:
        if offset and (response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')):
            raise ValueError('Server did not honor the resume range; existing bytes were preserved.')
        if response.headers.get('Content-Length') and offset + int(response.headers['Content-Length']) > compressed_limit:
            raise ValueError('Export exceeds approved compressed budget.')
        received = offset
        with archive_path.open('ab' if offset else 'xb') as stream:
            while chunk := response.read(1024 ** 2):
                received += len(chunk)
                if received > compressed_limit:
                    raise ValueError('Export exceeded approved compressed budget; partial file retained, never extracted.')
                stream.write(chunk)
    with zipfile.ZipFile(archive_path) as archive:
        if len(archive.infolist()) > max_files or sum(item.file_size for item in archive.infolist()) > expanded_limit:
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
        'approval': 'User-authorized bounded research acquisition; no credentials used',
        'compressed_limit': compressed_limit, 'expanded_limit': expanded_limit, 'max_files': max_files})


def main():
    """Require a manually obtained public export link and attribution, without embedding API secrets."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('url', 'output', 'source-url', 'license'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--max-download-mib', type=int, default=300)
    parser.add_argument('--max-extracted-mib', type=int, default=600)
    parser.add_argument('--max-files', type=int, default=5000)
    parser.add_argument('--resume', action='store_true', help='Resume an interrupted same-source ZIP only when HTTP ranges are honored; CRC is rechecked.')
    args = parser.parse_args()
    download(args.url, args.output, args.source_url, args.license,
             args.max_download_mib * 1024 ** 2, args.max_extracted_mib * 1024 ** 2, args.max_files, args.resume)


if __name__ == '__main__':
    main()
