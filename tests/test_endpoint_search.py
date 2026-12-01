"""Unknown endpoints may be searched, but only supported replacements are written."""
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from recover_arrows import recover
from recovery_endpoints import DirectedRoute
from recovery_inputs import Node
from recovery_recheck import EndpointRecheck
from recovery_trace import Dash, Route


def rectangle(uid, box):
    x0, y0, x1, y1 = box
    contour = np.array([[x0,y0], [x1,y0], [x1,y1], [x0,y1]], dtype='float32')
    return Node('Repeated label', box, contour, uid)


class EndpointSearchTests(unittest.TestCase):
    def context(self):
        nodes = [rectangle('source', (10,40,30,60)),
                 rectangle('uncertain', (50,40,90,60)),
                 rectangle('target', (200,40,230,60)),
                 rectangle('competitor', (10,10,30,30))]
        empty = np.zeros((240,260), bool)
        inputs = SimpleNamespace(nodes=nodes, scale=1., to_svg=lambda p: tuple(map(float,p)),
            ink=empty, predicted_ink=empty, node_mask=empty, predicted_shafts=[],
            original_rgb=np.full((240,260,3),255,dtype='uint8'))
        review = EndpointRecheck.__new__(EndpointRecheck)
        review.inputs, review.nodes = inputs, {n.uid:n for n in nodes}
        review.search_unknown = True
        review.boundary = SimpleNamespace(check=lambda n: dict(
            status='unknown' if n.uid=='uncertain' else 'supported',
            arcs=[dict(supported=0 if n.uid=='uncertain' else 8) for _ in range(8)]))
        route = Route(np.array([[91.,50.],[130.,50.],[195.,50.]]), 20, 6., 1., 1.,
                      pitch=10., dash_ids=(0,1))
        arrow = DirectedRoute('Repeated label','Repeated label',
            [[90.,50.],[130.,50.],[200.,50.]], .9, {}, 'uncertain','target')
        replacement = DirectedRoute('Repeated label','Repeated label',
            [[30.,50.],[60.,50.],[75.,50.],[130.,50.],[200.,50.]], .9,
            {'source_extension_px':3.}, 'source','target')
        pool = [Dash(np.array([x,50.]),np.array([1.,0.]),4.,1.,None) for x in (60.,75.)]
        candidate = replace(route, points=np.asarray(replacement.points[1:-1]))
        return review, inputs, arrow, route, replacement, pool, candidate

    def test_unknown_search_requires_positive_comparative_evidence(self):
        for status in ('unknown', 'terminal'):
            with self.subTest(status=status):
                review,inputs,arrow,route,new,pool,candidate = self.context()
                with patch.object(review,'released_trial',return_value=(inputs,pool,[candidate],{})) as search, \
                     patch('recovery_recheck.orient_route',return_value=new), \
                     patch('recovery_recheck.terminal_evidence',return_value={'status':status}):
                    result,_,active,ownership,decision = review.review(arrow,route)
                search.assert_called_once_with('uncertain',route)
                self.assertIs(result,arrow)
                self.assertIs(active,inputs)
                self.assertIsNone(ownership)
                self.assertTrue(decision['search_attempted'])
                self.assertEqual(decision['action'],'deferred')
                self.assertEqual(decision['alternatives'][0]['rejection_reasons'],
                                 ['pass_through_over_terminal'])

    def test_supported_pass_through_changes_identity_and_preserves_tip(self):
        review,inputs,arrow,route,new,pool,candidate = self.context()
        with patch.object(review,'released_trial',return_value=(inputs,pool,[candidate],{})), \
             patch('recovery_recheck.orient_route',return_value=new), \
             patch('recovery_recheck.terminal_evidence',return_value={'status':'pass_through'}):
            result,new_route,active,ownership,decision = review.review(arrow,route)
        self.assertIs(result,new)
        self.assertIs(new_route,candidate)
        self.assertIs(active,inputs)
        self.assertIsNotNone(ownership)
        self.assertEqual(decision['action'],'reattach')
        self.assertEqual(decision['before']['source_id'],'uncertain')
        self.assertEqual(decision['after']['source_id'],'source')
        self.assertEqual(result.points[-1],arrow.points[-1])
        self.assertNotIn('final_outcome',decision)

    def test_competing_supported_sources_remain_pending(self):
        review,inputs,arrow,route,new,pool,candidate = self.context()
        competitor = replace(new,source_id='competitor',
                             points=[[30.,30.]]+new.points[1:])
        with patch.object(review,'released_trial',return_value=(inputs,pool,[candidate,candidate],{})), \
             patch('recovery_recheck.orient_route',side_effect=[new,competitor]), \
             patch('recovery_recheck.terminal_evidence',return_value={'status':'pass_through'}):
            result,_,_,_,decision = review.review(arrow,route)
        self.assertIs(result,arrow)
        self.assertEqual(decision['action'],'deferred')
        self.assertEqual(len(decision['alternatives']),2)
        self.assertTrue(all(a['accepted'] for a in decision['alternatives']))
        self.assertNotIn('after',decision)

    def test_disabled_search_preserves_pending_unknown_endpoint(self):
        review,_,arrow,route,_,_,_ = self.context()
        review.search_unknown = False
        with patch.object(review,'released_trial') as search, \
             patch('recovery_recheck.terminal_evidence') as compare:
            result,_,_,_,decision = review.review(arrow,route)
        search.assert_not_called()
        compare.assert_not_called()
        self.assertIs(result,arrow)
        self.assertEqual(decision['action'],'deferred')

    def test_search_without_candidate_does_not_invent_a_connection(self):
        review,inputs,arrow,route,_,pool,_ = self.context()
        with patch.object(review,'released_trial',return_value=(inputs,pool,[],{})), \
             patch('recovery_recheck.terminal_evidence') as compare:
            result,_,_,_,decision = review.review(arrow,route)
        compare.assert_not_called()
        self.assertIs(result,arrow)
        self.assertEqual(decision['action'],'deferred')
        self.assertTrue(decision['search_attempted'])
        self.assertEqual(decision['searched_routes'],0)
        self.assertEqual(decision['alternatives'],[])

    def test_recover_records_replacement_only_after_it_is_written(self):
        review,inputs,arrow,route,new,pool,candidate = self.context()
        with tempfile.TemporaryDirectory() as temp:
            png,svg = Path(temp)/'input.png', Path(temp)/'prediction.svg'
            png.write_bytes(b'input-hash-only')
            svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>',encoding='utf8')
            with patch('recover_arrows.load_inputs',return_value=inputs), \
                 patch('recover_arrows.extract_native',return_value=pool), \
                 patch('recover_arrows.propose_routes',return_value=[route]), \
                 patch('recover_arrows.orient_route',return_value=arrow), \
                 patch('recover_arrows.already_drawn',return_value=False), \
                 patch('recover_arrows.EndpointRecheck',return_value=review) as factory, \
                 patch.object(review,'released_trial',return_value=(inputs,pool,[candidate],{})), \
                 patch('recovery_recheck.orient_route',return_value=new), \
                 patch('recovery_recheck.terminal_evidence',return_value={'status':'pass_through'}):
                svg_bytes,report = recover(png,svg,extraction='native',stroke_dedup=True,
                                           endpoint_recheck=True,endpoint_search=True)
        self.assertTrue(factory.call_args.kwargs['search_unknown'])
        self.assertEqual(len(report['added']),1)
        self.assertEqual(report['added'][0]['source_id'],'source')
        self.assertEqual(report['added'][0]['target_id'],'target')
        self.assertEqual(report['endpoint_decisions'][0]['action'],'reattach')
        self.assertEqual(report['endpoint_decisions'][0]['final_outcome'],'added')
        self.assertEqual(report['stages']['deferred_endpoints'],0)
        self.assertIn(b'data-recovery-source',svg_bytes)

    def test_search_flag_requires_endpoint_recheck(self):
        with self.assertRaisesRegex(ValueError,'endpoint_search requires endpoint_recheck'):
            recover(Path('unused.png'),Path('unused.svg'),endpoint_search=True)


if __name__ == '__main__':
    unittest.main()
