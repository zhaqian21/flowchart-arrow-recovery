"""Guard the one-shot submission boundary with the frozen manifest and cached jobs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from run_primary_batch import cached, inputs
from archive_generation import file_hash, text_hash


class DispatchTests(unittest.TestCase):
    def test_incomplete_or_reserve_annotation_cannot_open_primary_batch(self):
        folder = ROOT/'experiments/independent-validation'
        manifest = folder/'test-manifest.json'
        rows = json.loads(manifest.read_text(encoding='utf8'))['samples']
        primary = [r for r in rows if r['batch'] == 'primary']
        reserve = next(r for r in rows if r['batch'] == 'reserve')
        preflight = ROOT/'experiments/independent-execution/archive-preflight.json'
        with TemporaryDirectory() as temp:
            receipt = Path(temp)/'receipt.json'
            doc = dict(batch='primary', manifest_sha256_lf=text_hash(manifest),
                       samples=[dict(id=r['id'], image_sha256=r['image_sha256'], status='pending') for r in primary])
            receipt.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'pending'):
                inputs(folder, receipt, preflight)
            doc['samples'][0]['id'] = reserve['id']
            receipt.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'outside batch'):
                inputs(folder, receipt, preflight)

    def test_resumed_invalid_svg_is_terminal_and_edited_archives_stop(self):
        row = dict(id='old-input', image_sha256='old-image')
        files = {'raw-output.txt':b'<svg>', 'raw-decoded.txt':b'<svg>', 'tokens.jsonl':b'5\n'}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name, data in files.items():
                (folder/name).write_bytes(data)
            record = dict(sample_id=row['id'], input_sha256=row['image_sha256'], runtime={},
                          state='invalid_svg', sha256={p:file_hash(folder/p) for p in files})
            (folder/'status.json').write_text(json.dumps(record))
            self.assertEqual(cached(folder, row, {}, None), record)
            (folder/'raw-output.txt').write_bytes(b'<svg/>')
            with self.assertRaisesRegex(ValueError, 'Archived file changed'):
                cached(folder, row, {}, None)


if __name__ == '__main__':
    unittest.main()
