"""Bounded acquisition and source-bound resume regression tests without network access."""

from io import BytesIO
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile


SPEC = importlib.util.spec_from_file_location('industrial_download', Path(__file__).resolve().parents[1] / 'scripts/download_v2_sample.py')
DOWNLOAD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DOWNLOAD)


class DownloadTests(unittest.TestCase):
    def test_resume_requires_matching_source_before_network_or_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            (destination / 'source.zip').write_bytes(b'partial')
            with patch.object(DOWNLOAD.urllib.request, 'urlopen') as network:
                with self.assertRaisesRegex(ValueError, 'original transfer record'):
                    DOWNLOAD.download('https://example.org/a.zip', destination, 'https://example.org', 'CC0', 1024, 2048, 10, True)
                network.assert_not_called()
            self.assertEqual((destination / 'source.zip').read_bytes(), b'partial')

    def test_resume_checks_range_and_retains_archive_integrity(self):
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            archive.writestr('labels/example.txt', 'human review required')
        payload = buffer.getvalue()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            (destination / 'source.zip').write_bytes(payload[:20])
            (destination / 'transfer.json').write_text(json.dumps({'url': 'https://example.org/a.zip', 'source_url': 'https://example.org', 'license': 'CC0'}))
            response = BytesIO(payload[20:])
            response.status = 206
            response.headers = {'Content-Range': f'bytes 20-{len(payload)-1}/{len(payload)}', 'Content-Length': str(len(payload) - 20)}
            with patch.object(DOWNLOAD.urllib.request, 'urlopen', return_value=response):
                DOWNLOAD.download('https://example.org/a.zip', destination, 'https://example.org', 'CC0', 1024, 2048, 10, True)
            self.assertEqual((destination / 'raw/labels/example.txt').read_text(), 'human review required')
            self.assertEqual(json.loads((destination / 'acquisition.json').read_text())['status'], 'quarantined_pending_review')
