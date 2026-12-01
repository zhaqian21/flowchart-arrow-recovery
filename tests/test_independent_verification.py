"""Frozen identities must detect leakage and metadata edits without inference."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from validation_graphs import graph_record
from verify_independent_validation import METHOD, sha, validate_records, replay_inputs


class IndependentVerificationTests(unittest.TestCase):
    def fixture(self):
        plan = dict(method_commit=METHOD, seed='fixed/', groups={'graphviz': {'primary': 1, 'reserve': 1}},
                    perceptual_hash={'maximum_hamming_distance': 16})
        exposure = dict(excluded_families=[], dataset_sources=[], synthetic_excluded_families=[])
        samples, inventory, decisions = [], [], []
        for index, batch in enumerate(('primary', 'reserve')):
            nodes = ['a', 'b'] if index == 0 else ['a', 'b', 'c']
            edges = [dict(source=a, target=b, dashed=True) for a, b in zip(nodes, nodes[1:])]
            graph = graph_record(nodes, edges)
            original = dict(id='input'+str(index), group='graphviz', document_key='document'+str(index),
                            source_sha256=str(index+1)*64, image_sha256=str(index+3)*64,
                            parse_status='ok', graph=graph, family=graph['family'])
            current = deepcopy(original)
            current.update(batch=batch, group_index=1, selection_hash=sha((plan['seed']+original['id']).encode()),
                           role='dashed_source_candidate', image_fingerprints=dict(size_px=[100, 100],
                                phash256_rotations=[('0' if index == 0 else 'f')*64]*4))
            nearest = None if index == 0 else dict(id='input0', hamming_distance=256)
            decisions.append(dict(id=current['id'], group='graphviz', batch=batch,
                                  selection_hash=current['selection_hash'], accepted=True, reasons=[], nearest_image=nearest))
            inventory.append(original)
            samples.append(current)
        manifest = dict(method_commit=METHOD, seed=plan['seed'], samples=samples, input_artifact_sha256_lf={},
                        summary={batch: {'graphviz': dict(planned=1, selected=1, roles={'dashed_source_candidate': 1})}
                                 for batch in ('primary', 'reserve')})
        audit = dict(input_artifact_sha256_lf={}, decisions=decisions)
        return plan, exposure, [dict(samples=inventory)], manifest, audit

    def test_distinct_primary_and_reserve_are_verified(self):
        result = validate_records(*self.fixture())
        self.assertEqual(result['selected_counts'], {'primary': 1, 'reserve': 1})
        self.assertFalse(result['native_image_bytes_checked'])

    def test_synthetic_original_image_hash_is_excluded(self):
        args = self.fixture()
        args[1]['synthetic_exposures'] = [{'hashes': {'input_sha256': ['3'*64]}}]
        with self.assertRaisesRegex(ValueError, 'image duplicate'):
            validate_records(*args)

    def test_shared_document_across_batches_is_rejected(self):
        args = self.fixture()
        args[2][0]['samples'][1]['document_key'] = 'document0'
        args[3]['samples'][1]['document_key'] = 'document0'
        with self.assertRaisesRegex(ValueError, 'cross-batch graph/document/source overlap'):
            validate_records(*args)

    def test_selected_source_cannot_change_after_inventory(self):
        args = self.fixture()
        args[3]['samples'][0]['source_sha256'] = '9'*64
        with self.assertRaisesRegex(ValueError, 'source metadata differs'):
            validate_records(*args)

    def test_replay_rejects_a_fabricated_rejection_even_with_valid_selected_records(self):
        args = self.fixture()
        replayed = {key: value for key, value in args[3].items() if key != 'input_artifact_sha256_lf'}
        genuine = deepcopy(args[4]['decisions'])
        args[4]['decisions'].append(dict(id='skipped-input', accepted=False,
                                         reasons=['perceptually_near_duplicate']))
        with patch('verify_independent_validation.replay_selection', return_value=(replayed, genuine)) as call:
            with self.assertRaisesRegex(ValueError, 'rejection audit'):
                replay_inputs(*args, cache=Path('offline-cache'))
        self.assertTrue(call.call_args.kwargs['offline'])


if __name__ == '__main__':
    unittest.main()
