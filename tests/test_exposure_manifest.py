"""Exposure exclusions must retain failed sources and collapse relabeled graphs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from build_exposure_manifest import collect_exposures, topology_record, synthetic_topology


class ExposureManifestTests(unittest.TestCase):
    def test_failed_generation_is_exposed_and_label_is_not_a_source_filename(self):
        rows = collect_exposures({'samples': [
            {'source': 'graphviz_99.dot', 'state': 'error', 'error': 'invalid XML'},
            {'image': 'graphviz_28.png', 'variants': {'new': {'prediction_sha256': 'a'*64}}},
            {'source': 'Wallet Management', 'target': 'Consensus'}]})
        self.assertEqual({r['source'] for r in rows}, {'graphviz_99.dot', 'graphviz_28.dot'})
        self.assertEqual(next(r['generation']['state'] for r in rows if 'generation' in r), 'error')
        self.assertEqual(next(r['hashes']['prediction_sha256'] for r in rows
                              if 'prediction_sha256' in r['hashes']), 'a'*64)
        self.assertIn('/samples/1/variants/new', [r['pointer'] for r in rows])

    def test_node_names_and_text_do_not_define_topology_identity(self):
        def svg(a, b, label, reverse=False):
            return (f'<svg xmlns="http://www.w3.org/2000/svg"><g class="node"><title>{a}</title>'
                    f'<text>{label}</text></g><g class="node"><title>{b}</title><text>Other</text></g>'
                    f'<g class="edge"><title>{b if reverse else a}-&gt;{a if reverse else b}</title></g></svg>')
        first, second = topology_record(svg('A', 'B', 'Origin')), topology_record(svg('X', 'Y', 'Changed'))
        self.assertEqual(first['family'], second['family'])
        self.assertNotEqual(first['semantic_edges_sha256'], second['semantic_edges_sha256'])
        self.assertEqual(first['nodes'], ['A', 'B'])
        self.assertEqual(first['edges'], [['A', 'B']])

    def test_fake_annotation_is_not_a_node_and_isolated_nodes_are_preserved(self):
        generator = 'tools/benchmark_endpoints.py'
        annotation = synthetic_topology(generator, {'kind': 'annotation'})
        actual = synthetic_topology(generator, {'kind': 'real_collinear'})
        dangling = synthetic_topology(generator, {'kind': 'no_continuation'})
        self.assertEqual(annotation['nodes'], ['source', 'target'])
        self.assertEqual(actual['nodes'], ['middle', 'source', 'target'])
        self.assertEqual(dangling['nodes'], ['source', 'target'])
        self.assertEqual(dangling['edges'], [])
        self.assertEqual(len({x['family'] for x in (annotation, actual, dangling)}), 3)


if __name__ == '__main__':
    unittest.main()
