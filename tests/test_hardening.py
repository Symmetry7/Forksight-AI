"""Regression coverage for research-plan roles, startup packaging and storage failure boundaries."""

from contextlib import contextmanager
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import numpy as np

from factoryshield.cctv_store import CCTVStore
from factoryshield.tracking import backend_factory, TrackerConfig


ROOT = Path(__file__).resolve().parents[1]


class HardeningTests(unittest.TestCase):
    def test_archival_plans_have_explicit_nonruntime_status(self):
        expected = {'evaluation_cohorts.json': 'diagnostic_plan_only_not_a_certified_test_set',
                    'quality_strategy.json': 'proposal_only_not_applied_not_authorization_to_train'}
        for name, status in expected.items():
            record = json.loads((ROOT / 'configs' / name).read_text(encoding='utf8'))
            self.assertEqual(record['status'], status)
            self.assertIn(name, (ROOT / 'configs/README.md').read_text(encoding='utf8'))

    def test_metadata_and_lock_record_custom_license_and_adapter_versions(self):
        project = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf8'))['project']
        self.assertEqual(project['license'], 'LicenseRef-ForkSight-Research-Only-Noncommercial')
        self.assertEqual(project['readme'], 'README.md')
        lock = (ROOT / 'requirements.lock.txt').read_text(encoding='utf8')
        for name, pinned in [('ultralytics', '8.4.250'), ('lap', '0.5.12')]:
            self.assertEqual(version(name), pinned)
            self.assertIn(f'{name}=={pinned}', lock)
        self.assertRegex(lock, r'(?m)^torch==\d+\.\d+\.\d+')
        with patch('factoryshield.tracking.version', return_value='incompatible'):
            with self.assertRaisesRegex(RuntimeError, 'pinned'):
                backend_factory('bytetrack', TrackerConfig())

    def test_cli_startup_explains_source_checkout_requirements(self):
        from factoryshield.dashboard_api import create_app, main

        with tempfile.TemporaryDirectory() as directory, patch('factoryshield.dashboard_api.ROOT', Path(directory)), \
                patch('sys.argv', ['dashboard']), patch('sys.stderr') as stderr:
            with self.assertRaises(SystemExit) as failure:
                main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn('source checkout', ''.join(call.args[0] for call in stderr.write.call_args_list))
            with self.assertRaisesRegex(FileNotFoundError, 'source checkout'):
                create_app(root=Path(directory))

    def test_failed_frame_and_incident_inserts_remove_images(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CCTVStore(directory, min_free_bytes=0)
            store.managed('sessions/test/frames').mkdir(parents=True)
            store.managed('sessions/test/evidence').mkdir()
            image = np.zeros((12, 12, 3), dtype=np.uint8)

            @contextmanager
            def failed_connection():
                raise sqlite3.OperationalError('injected private database path')
                yield

            with patch.object(store, 'connect', failed_connection):
                with self.assertRaises(sqlite3.OperationalError):
                    store.save_frame('test', 1, image, {'frame_number': 1})
                with self.assertRaises(sqlite3.OperationalError):
                    store.save_incident({'id': 'incident', 'session_id': 'test', 'frame_number': 1}, image)
            self.assertEqual(list(store.managed('sessions/test').rglob('*.jpg')), [])

    def test_configured_disk_and_storage_limits_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CCTVStore(directory, min_free_bytes=1234567)
            with patch('factoryshield.cctv_store.shutil.disk_usage') as disk:
                disk.return_value.free = 0
                with self.assertRaisesRegex(ValueError, '1,234,567'):
                    store.check_space()
            store.min_free_bytes = 0
            store.max_storage_bytes = 123
            with self.assertRaisesRegex(ValueError, '123 bytes'):
                store.check_space()

    def test_committed_images_cannot_be_replaced_by_duplicate_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CCTVStore(directory, min_free_bytes=0)
            store.managed('sessions/test/frames').mkdir(parents=True)
            store.managed('sessions/test/evidence').mkdir()
            original = np.zeros((12, 12, 3), dtype=np.uint8)
            replacement = np.full((12, 12, 3), 255, dtype=np.uint8)
            event = {'id': 'incident', 'session_id': 'test', 'frame_number': 1}
            store.save_frame('test', 1, original, {'frame_number': 1})
            store.save_incident(event, original)
            paths = [store.managed('sessions/test/frames/000001.jpg'), store.managed('sessions/test/evidence/incident.jpg')]
            before = [path.read_bytes() for path in paths]
            with self.assertRaises(FileExistsError):
                store.save_frame('test', 1, replacement, {'frame_number': 1})
            with self.assertRaises(FileExistsError):
                store.save_incident(event, replacement)
            self.assertEqual([path.read_bytes() for path in paths], before)
            self.assertEqual(store.frame('test', 1), {'frame_number': 1})

    def test_image_cleanup_failure_preserves_database_error_and_logs_detail(self):
        from factoryshield.cctv_store import remove_uncommitted_image

        with patch.object(Path, 'unlink', side_effect=OSError('private path')), \
                self.assertLogs('factoryshield.cctv_store', level='ERROR') as logs:
            remove_uncommitted_image(Path('fixture.jpg'))
        self.assertIn('private path', logs.output[0])

    def test_delete_does_not_vacuum_or_checkpoint_on_request_thread(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CCTVStore(directory, min_free_bytes=0)
            store.managed('videos').mkdir()
            store.managed('videos/source.avi').write_bytes(b'fixture')
            with store.connect() as connection:
                connection.execute('INSERT INTO videos VALUES(?,?,?,?,?)',
                                   ('source', 'fixture.avi', '{"extension":".avi"}', None, 'fixture'))
            original_connect = store.connect
            statements = []

            @contextmanager
            def traced_connection():
                with original_connect() as connection:
                    connection.set_trace_callback(statements.append)
                    yield connection

            with patch.object(store, 'connect', traced_connection):
                store.delete_video('source')
            self.assertFalse(any('VACUUM' in statement.upper() or 'WAL_CHECKPOINT' in statement.upper()
                                 for statement in statements))
            self.assertEqual(store.videos(), [])
