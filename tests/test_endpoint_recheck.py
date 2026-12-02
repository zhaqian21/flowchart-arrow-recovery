"""Local hypothesis changes must preserve input state and observed arrow evidence."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import resvg_py

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from recovery_inputs import Node, load_inputs
from recovery_endpoints import DirectedRoute
from recovery_recheck import EndpointRecheck
from recovery_trace import Dash
from recover_arrows import recover


def node(uid, box, label='Stage'):
    x0, y0, x1, y1 = box
    return Node(label, box, np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]], dtype='float32'), uid)


def evidence(status):
    return dict(status=status, arcs=[dict(supported=8 if status=='supported' else 0) for _ in range(8)])


class EndpointRecheckTests(unittest.TestCase):
    def context(self, states):
        nodes = [node('source', (10,40,30,60)), node('annotation', (50,40,90,60)),
                 node('target', (200,40,230,60))]
        inputs = SimpleNamespace(nodes=nodes, scale=1., to_svg=lambda p: tuple(map(float,p)))
        review = EndpointRecheck.__new__(EndpointRecheck)
        review.inputs, review.nodes = inputs, {n.uid:n for n in nodes}
        review.boundary = SimpleNamespace(check=lambda n: evidence(states[n.uid]))
        route = SimpleNamespace(points=np.array([[91.,50.],[130.,50.],[195.,50.]]),
                                stroke_width=1., dash_length=6., pitch=10., dash_ids=(0,1),
                                dash_count=20, novel_fraction=1., color=None)
        arrow = DirectedRoute('Stage', 'Stage', [[90.,50.],[130.,50.],[200.,50.]], .9, {},
                              'annotation', 'target')
        return review, inputs, arrow, route

    def test_supported_endpoints_are_kept_even_with_repeated_text(self):
        review, inputs, arrow, route = self.context(dict(source='supported',annotation='supported',target='supported'))
        with patch.object(review, 'released_trial') as release:
            new, new_route, active, _, decision = review.review(arrow, route)
        release.assert_not_called()
        self.assertIs(new, arrow)
        self.assertIs(new_route, route)
        self.assertIs(active, inputs)
        self.assertEqual(decision['action'], 'keep')
        self.assertNotEqual(new.source_id, new.target_id)

    def test_unknown_boundary_is_not_a_license_to_release_a_frame(self):
        review, _, arrow, route = self.context(dict(source='supported',annotation='unknown',target='supported'))
        with patch.object(review, 'released_trial') as release:
            new, _, _, _, decision = review.review(arrow, route)
        release.assert_not_called()
        self.assertIs(new, arrow)
        self.assertEqual(decision['action'], 'deferred')
        self.assertEqual(decision['candidate_points_svg'], [tuple(p) for p in arrow.points])

    def test_source_retrace_cannot_change_the_observed_arrow_tip(self):
        review, inputs, arrow, route = self.context(dict(source='supported',annotation='contradicted',target='supported'))
        pool = [Dash(np.array([x,50.]),np.array([1.,0.]),4.,1.,None) for x in (60.,75.)]
        replacement = DirectedRoute('Stage','Stage',[[30.,50.],[91.,50.],[130.,50.],[210.,50.]],
                                    .9,{'source_extension_px':3.},'source','target')
        trial = (inputs,pool,[route],dict(released_node='annotation'))
        with patch.object(review,'released_trial',return_value=trial), \
                patch('recovery_recheck.orient_route',return_value=replacement):
            new, _, _, _, decision = review.review(arrow,route)
        self.assertIs(new,arrow)
        self.assertEqual(decision['action'],'deferred')
        self.assertGreater(decision['alternatives'][0]['tip_distance_px'],3)
        self.assertFalse(decision['alternatives'][0]['accepted'])

    def test_source_cannot_jump_across_a_long_unobserved_gap(self):
        review,inputs,arrow,route=self.context(dict(source='supported',annotation='contradicted',target='supported'))
        pool=[Dash(np.array([x,50.]),np.array([1.,0.]),4.,1.,None) for x in (80.,85.)]
        candidate=SimpleNamespace(points=np.array([[80.,50.],[91.,50.],[130.,50.],[195.,50.]]),
                                  dash_ids=(0,1),pitch=10.,stroke_width=1.,dash_length=6.)
        replacement=DirectedRoute('Stage','Stage',[[30.,50.],[80.,50.],[91.,50.],[130.,50.],[200.,50.]],
                                  .9,{'source_extension_px':50.},'source','target')
        with patch.object(review,'released_trial',return_value=(inputs,pool,[candidate],{})), \
                patch('recovery_recheck.orient_route',return_value=replacement):
            new,_,_,_,decision=review.review(arrow,route)
        alternative=decision['alternatives'][0]
        self.assertEqual(alternative['tip_distance_px'],0.)
        self.assertGreaterEqual(alternative['original_route_coverage'],.8)
        self.assertEqual(alternative['observed_pass_through_dashes'],2)
        self.assertFalse(alternative['source_port_supported'])
        self.assertFalse(alternative['accepted'])
        self.assertIs(new,arrow)
        self.assertEqual(decision['action'],'deferred')

    def test_target_cannot_jump_over_empty_space_after_the_arrowhead(self):
        source=node('source',(10,40,30,60))
        false=node('false',(100,40,114,60))
        distant=node('distant',(118,40,148,60))
        review=EndpointRecheck.__new__(EndpointRecheck)
        review.inputs=SimpleNamespace(scale=1.,to_svg=lambda p:tuple(map(float,p)))
        review.nodes={n.uid:n for n in (source,false,distant)}
        review.boundary=SimpleNamespace(check=lambda n:evidence('contradicted' if n.uid=='false' else 'supported'))
        arrow=DirectedRoute('Stage','Stage',[[30.,50.],[80.,50.],[110.,50.]],.9,{},'source','false')
        route=SimpleNamespace(stroke_width=1.,dash_length=6.)
        new,_,_,_,decision=review.review(arrow,route)
        self.assertIs(new,arrow)
        self.assertEqual(decision['action'],'deferred')
        self.assertEqual(new.target_id,'false')

    def test_released_mask_is_local_and_cache_respects_route_extent(self):
        markup=('<svg xmlns="http://www.w3.org/2000/svg" width="360" height="180">'
                '<rect x="20" y="60" width="55" height="40" fill="white" stroke="black"/>'
                '<text x="25" y="85" font-size="12">Origin</text>'
                '<rect x="140" y="65" width="50" height="30" fill="white" stroke="black"/>'
                '<text x="145" y="85" font-size="12">relay</text>'
                '<rect x="280" y="60" width="60" height="40" fill="white" stroke="black"/>'
                '<text x="285" y="85" font-size="12">Target</text></svg>')
        with tempfile.TemporaryDirectory() as temp:
            png,svg=Path(temp)/'input.png',Path(temp)/'prediction.svg'
            png.write_bytes(resvg_py.svg_to_bytes(svg_string=markup,zoom=2,background='#ffffff'))
            svg.write_text(markup,encoding='utf8')
            inputs=load_inputs(png,svg)
            original_mask=inputs.node_mask.copy()
            original_nodes=list(inputs.nodes)
            uid=next(n.uid for n in inputs.nodes if n.label=='relay')
            review=EndpointRecheck(png,inputs,[])
            first=review.released_trial(uid,SimpleNamespace(pitch=1.))
            second=review.released_trial(uid,SimpleNamespace(pitch=40.))
            trial,_,_,region=first
            lower,upper=np.asarray(region['region_analysis'])
            selected=np.zeros(original_mask.shape,bool)
            selected[lower[1]:upper[1],lower[0]:upper[0]]=True
            self.assertTrue(np.array_equal(inputs.node_mask,original_mask))
            self.assertEqual([id(n) for n in inputs.nodes],[id(n) for n in original_nodes])
            self.assertTrue(np.array_equal(trial.node_mask[~selected],original_mask[~selected]))
            self.assertTrue(trial.node_mask[inputs.text_mask].all())
            self.assertTrue(np.any(original_mask & ~trial.node_mask))
            self.assertNotIn(uid,[n.uid for n in trial.nodes])
            first_extent=np.prod(upper-lower)
            lo,hi=np.asarray(second[3]['region_analysis'])
            self.assertGreater(np.prod(hi-lo),first_extent)
            self.assertIs(review.released_trial(uid,SimpleNamespace(pitch=1.)),first)

    def test_selected_replacement_is_not_reported_as_an_added_edge_when_deduplicated(self):
        _,inputs,arrow,route=self.context(dict(source='supported',annotation='contradicted',target='supported'))
        inputs.predicted_shafts=[]
        inputs.ink=inputs.predicted_ink=inputs.node_mask=np.zeros((240,260),bool)
        inputs.original_rgb=np.full((240,260,3),255,dtype='uint8')
        decision=dict(action='reattach',before=dict(source_id='annotation',target_id='target'),
                      after=dict(source_id='source',target_id='target'))
        replacement=DirectedRoute('Stage','Stage',[[30.,50.],[130.,50.],[200.,50.]],.9,{},'source','target')
        with tempfile.TemporaryDirectory() as temp:
            png,svg=Path(temp)/'input.png',Path(temp)/'prediction.svg'
            png.write_bytes(b'input-hash-only')
            svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>',encoding='utf8')
            with patch('recover_arrows.load_inputs',return_value=inputs), \
                    patch('recover_arrows.extract_native',return_value=[]), \
                    patch('recover_arrows.propose_routes',return_value=[route]), \
                    patch('recover_arrows.orient_route',return_value=arrow), \
                    patch('recover_arrows.already_drawn',return_value=False), \
                    patch('recover_arrows.StrokeOwnership') as ownership, \
                    patch('recover_arrows.EndpointRecheck') as recheck:
                ownership.return_value.decide.side_effect=[dict(status='unrelated'),dict(status='duplicate')]
                recheck.return_value.review.return_value=(replacement,route,inputs,None,decision)
                _,report=recover(png,svg,extraction='native',stroke_dedup=True,endpoint_recheck=True)
        self.assertEqual(report['added'],[])
        self.assertEqual(report['endpoint_decisions'][0]['action'],'reattach')
        self.assertEqual(report['endpoint_decisions'][0]['final_outcome'],'duplicate')
        self.assertEqual(report['stages']['rejected_duplicate'],1)


if __name__=='__main__':
    unittest.main()
