"""Recovery accounting must be tied to emitted paths and reference identities."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_endpoint_search import adjudicated_additions, digest, paired_synthetic


class EndpointSearchScoringTests(unittest.TestCase):
    def fixture(self):
        mapped = {'a': 'source', 'b': 'middle', 'c': 'target'}
        before = dict(added=[], wrong=0, decisions=[dict(before=dict(source_id='b', target_id='c'),
            target_evidence=dict(status='supported'), final_outcome='deferred_endpoint')])
        decision = dict(before=dict(source_id='b', target_id='c'), after=dict(source_id='a', target_id='c'),
            action='reattach', final_outcome='added', replacement_points_svg=[[1, 2], [3, 4]],
            alternatives=[dict(source_id='a', target_id='c', accepted=True)])
        after = dict(added=[['source', 'target']], wrong=0, decisions=[decision],
            output_paths=[dict(source_id='a', target_id='c', path_sha256=digest(b'M1.000,2.000 L3.000,4.000'))])
        return before, after, mapped

    def test_selected_but_not_emitted_is_not_recovery(self):
        before, after, mapped = self.fixture()
        result = paired_synthetic(before, after, [('source', 'target')], mapped)
        self.assertEqual(result['new_correct_reattach'], 1)
        self.assertEqual(result['recovered_from_prior_pending'], 1)
        after['decisions'][0]['final_outcome'] = 'duplicate'
        result = paired_synthetic(before, after, [('source', 'target')], mapped)
        self.assertEqual(result['new_correct_reattach'], 0)
        self.assertEqual(result['recovered_from_prior_pending'], 0)
        self.assertEqual(result['correct_endpoint_candidates'], 1)

    def test_same_endpoints_on_another_path_do_not_prove_emission(self):
        before, after, mapped = self.fixture()
        after['output_paths'][0]['path_sha256'] = digest(b'M9.000,9.000 L3.000,4.000')
        result = paired_synthetic(before, after, [('source', 'target')], mapped)
        self.assertEqual(result['new_correct_reattach'], 0)

    def test_duplicate_decision_and_path_do_not_inflate_reattachments(self):
        before, after, mapped = self.fixture()
        after['added'] *= 2
        after['decisions'].append(deepcopy(after['decisions'][0]))
        after['output_paths'] *= 2
        result = paired_synthetic(before, after, [('source', 'target')], mapped)
        self.assertEqual(result['new_correct_reattach'], 1)
        self.assertEqual(result['recovered_from_prior_pending'], 1)

    def test_two_real_paths_for_one_reference_edge_count_once(self):
        arrows = [dict(source_id='a', target_id='b', d=path) for path in ('M1 2 L3 4', 'M1 2 L2 3 L3 4')]
        judgments = {digest(a['d'].encode()): dict(status='correct_new', reference_edge='edge5') for a in arrows}
        rows = adjudicated_additions(arrows, {}, judgments)
        self.assertEqual([r['status'] for r in rows], ['correct_new', 'duplicate'])


if __name__ == '__main__':
    unittest.main()
