"""Regressions for model selection, integrity and safe conversion resumes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import common
import convert_dafeiyu


class WorkflowTests(unittest.TestCase):
    def test_library_is_curated_and_only_holds_installed_files(self):
        # 歌库 is a real folder filled by `run.sh install`, not a symlink to a 成品 batch
        self.assertFalse(common.LIBRARY.is_symlink())
        rows = json.loads((common.LIBRARY / 'results.json').read_text())
        for row in rows:
            self.assertTrue((common.LIBRARY / row['mp3']).is_file())
            self.assertEqual(row['target_lufs'], -18.0)
        spec = common.load_active_model()
        info = json.loads((common.RESULTS / spec['release'] / 'run-info.json').read_text())
        self.assertEqual(info['signature']['model_sha256'], spec['model']['sha256'])

    def test_local_title_uses_single_song_folder(self):
        vocal = common.SINGLES.resolve() / '晴天' / '人声.wav'
        self.assertEqual(convert_dafeiyu.local_title(vocal), '晴天')
        self.assertEqual(convert_dafeiyu.local_title(Path('/tmp/a:b.wav')), 'a_b')
        self.assertEqual(convert_dafeiyu.local_title(vocal, '稻香'), '稻香')

    def test_published_index_corruption_stops_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'models/release').mkdir(parents=True)
            manifest = {}
            for kind in ('model', 'index'):
                path = root / 'models/release' / kind
                path.write_bytes(kind.encode())
                manifest[kind] = {'path': str(path.relative_to(root)), 'sha256': common.sha256(path)}
            active = root / 'active.json'
            common.save_json(active, manifest)
            with patch.object(common, 'LAB', root), patch.object(common, 'MODELS', root / 'models'), \
                    patch.object(common, 'ACTIVE_MODEL', active):
                self.assertEqual(common.load_active_model(), manifest)
                (root / manifest['index']['path']).write_bytes(b'corrupted')
                with self.assertRaisesRegex(ValueError, 'index'):
                    common.load_active_model()

    def test_resume_requires_same_model_parameters_source_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            signature = {'model_sha256': 'new', 'parameters': {'pitch': 0}}
            item = {'format': {'sha256': 'input'}}
            row = {'source_sha256': 'input', 'signature': signature}
            for kind in ('wav', 'mp3'):
                path = out / kind
                path.write_bytes(kind.encode())
                row[kind] = kind
                row[f'{kind}_sha256'] = common.sha256(path)
            self.assertTrue(common.reusable_result(row, item, out, signature))
            self.assertFalse(common.reusable_result(row, item, out, {'model_sha256': 'old'}))
            self.assertFalse(common.reusable_result(row, {'format': {'sha256': 'changed'}}, out, signature))
            (out / 'wav').write_bytes(b'broken')
            self.assertFalse(common.reusable_result(row, item, out, signature))

    def test_missing_song_number_fails_instead_of_silently_skipping(self):
        args = argparse.Namespace(input=None, numbers='999')
        with self.assertRaisesRegex(ValueError, 'absent'):
            convert_dafeiyu.select_items(args)


if __name__ == '__main__':
    unittest.main()
