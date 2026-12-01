"""Source syntax must not silently change the graph used for leakage checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from inventory_flowgen import parse_dot, parse_plantuml


class FlowGenInventoryTests(unittest.TestCase):
    def test_dot_invisible_layout_anchors_do_not_change_visible_topology(self):
        graph = parse_dot('''digraph {
            A [label="Source" shape=box]
            B [label="Target" shape=box]
            anchor [label="" style=invis]
            A -> B [style=dashed dir=forward]
            A -> anchor [style=invis]
        }''')
        self.assertEqual(graph['nodes'], ['A', 'B'])
        self.assertEqual(graph['edges'], [dict(source='A', target='B', dashed=True)])
        renamed = parse_dot('''digraph {
            X [label="Changed" shape=box]
            Y [label="Words" shape=box]
            X -> Y [style=solid dir=forward]
        }''')
        self.assertEqual(graph['family'], renamed['family'])

    def test_dot_unknown_endpoints_and_direction_do_not_produce_partial_graphs(self):
        for edge in ('A -> B [style=solid]', 'A -> A [dir=back]', 'A -> A [dir="back"]'):
            with self.subTest(edge=edge), self.assertRaises(ValueError):
                parse_dot('digraph {\nA [label="A"]\n'+edge+'\n}')

    def test_dot_label_text_is_not_an_attribute_and_composite_style_is_dashed(self):
        graph = parse_dot('''digraph {
            A [label="dir=back style=invis"]
            B [label="B"]
            A -> B [label="dir=back" dir="forward" style="bold,dashed"]
        }''')
        self.assertEqual(graph['nodes'], ['A', 'B'])
        self.assertTrue(graph['edges'][0]['dashed'])

    def test_plantuml_groups_are_not_extra_nodes(self):
        graph = parse_plantuml('''@startuml
        rectangle "Container" as Group0 #FFFFFF {
        node "Node A" as A #FFFFFF
        }
        usecase "Node B" as B #FFFFFF
        A ..[#000000]..> B : label
        @enduml''')
        self.assertEqual(graph['nodes'], ['A', 'B'])
        self.assertTrue(graph['edges'][0]['dashed'])

    def test_unknown_plantuml_arrow_syntax_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_plantuml('@startuml\nnode "A" as A\nnode "B" as B\nA <- B\n@enduml')


if __name__ == '__main__':
    unittest.main()
