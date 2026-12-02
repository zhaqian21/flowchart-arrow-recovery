"""Frozen input identity and isolation must survive renamed/reordered sources."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import freeze_independent_validation as freeze


def png(seed):
    image = Image.fromarray(np.random.default_rng(seed).integers(0, 256, (80, 96, 3), dtype='uint8'))
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def row(uid, content, *, family=None, document=None):
    return dict(id=uid, group='flowvqa', parse_status='ok', image_path=uid+'.png',
        image_url='https://example.invalid/'+uid+'.png', image_sha256=freeze.digest(content),
        source_sha256=uid, document_key=document or uid, family=family or uid, dashed_edge_count=1)


def empty_exposure():
    return dict(excluded_families=[], dataset_sources=[], opaque_exposed_images=[])


class IndependentFreezeTests(unittest.TestCase):
    def test_relabeling_does_not_evade_family_or_document_exclusion(self):
        candidate = row('renamed', b'identity-only', family='old-family', document='old-document')
        reasons = freeze.source_rejections(candidate, {'old-family'}, {'old-document'}, set())
        self.assertIn('excluded_topology_family', reasons)
        self.assertIn('excluded_source_document_group', reasons)

    def test_rotation_and_small_pixel_change_are_near_duplicates(self):
        content = png(1)
        image = Image.open(BytesIO(content)).convert('RGB')
        image.putpixel((0, 0), (0, 0, 0))
        rotated = image.rotate(90, expand=True)
        buffer = BytesIO()
        rotated.save(buffer, format='PNG')
        near = freeze.closest_image(freeze.fingerprints(buffer.getvalue())['phash256_rotations'],
            [('old', freeze.fingerprints(content)['phash256_rotations'])])
        self.assertLessEqual(near['hamming_distance'], 16)
        self.assertNotEqual(freeze.digest(content), freeze.digest(buffer.getvalue()))

    def test_selection_is_order_independent_and_batches_share_exclusions(self):
        contents = {str(i): png(i) for i in range(6)}
        candidates = [row(str(i), contents[str(i)], document='same' if i < 2 else str(i)) for i in range(6)]
        plan = dict(seed='fixed/', method_commit='frozen', groups={'flowvqa': {'primary': 2, 'reserve': 2}},
            priority=['crossing', 'dashed', 'control'], perceptual_hash={'maximum_hamming_distance': 16})
        def fetch(candidate, *_):
            return contents[candidate['id']], candidate['id']+'.png'
        with patch.object(freeze, 'image_content', side_effect=fetch), redirect_stdout(StringIO()):
            first, audit = freeze.select(plan, empty_exposure(), candidates, Path('unused'))
            second, _ = freeze.select(plan, empty_exposure(), candidates[::-1], Path('unused'))
        self.assertEqual(first, second)
        selected = first['samples']
        self.assertEqual(len(selected), 4)
        self.assertEqual(len({r['document_key'] for r in selected}), 4)
        self.assertEqual(len({r['family'] for r in selected}), 4)
        self.assertEqual({r['batch'] for r in selected}, {'primary', 'reserve'})

    def test_cached_image_identity_mismatch_aborts(self):
        candidate = row('image', png(1))
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            target = cache/'images'/(freeze.digest(b'image')+'.png')
            target.parent.mkdir()
            target.write_bytes(png(2))
            with self.assertRaisesRegex(ValueError, 'pinned LFS identity'):
                freeze.image_content(candidate, cache, True)

    def test_synthetic_input_hashes_are_excluded(self):
        exposure = empty_exposure()
        exposure['synthetic_exposures'] = [{'hashes': {'input_sha256': ['exposed-image']}}]
        self.assertIn('exposed-image', freeze.initial_exclusions(exposure)[3])

    def test_existing_freeze_cannot_be_changed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'freeze.json'
            freeze.write(path, {'samples': ['first']})
            freeze.write(path, {'samples': ['first']})
            with self.assertRaisesRegex(ValueError, 'Refusing to replace'):
                freeze.write(path, {'samples': ['second']})
            self.assertEqual(freeze.read(path), {'samples': ['first']})


if __name__ == '__main__':
    unittest.main()
