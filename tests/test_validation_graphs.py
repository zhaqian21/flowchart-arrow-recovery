"""Split isolation requires full directed topology, not an arrow-token count."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from validation_graphs import parse_mermaid_graph
from inventory_flowvqa import document_key


class ValidationGraphTests(unittest.TestCase):
    def test_shapes_quotes_edge_labels_and_chains_preserve_ids(self):
        graph = parse_mermaid_graph('''flowchart TD
 A(["Start"]) --> B[/"text contains ] and A --> C"/]
 B -->|"Yes"| C{"test"} -.-> D[["End"]]
''')
        self.assertEqual(graph['nodes'], ['A', 'B', 'C', 'D'])
        self.assertEqual([(e['source'], e['target']) for e in graph['edges']],
                         [('A','B'), ('B','C'), ('C','D')])
        self.assertEqual(graph['dashed_edge_count'], 1)

    def test_renaming_and_styling_do_not_evade_topology_grouping(self):
        a = parse_mermaid_graph('graph LR; A[Alpha] --> B[Beta]; B --> C[Gamma]')
        b = parse_mermaid_graph('graph RL; N8[Unrelated] -.-> N3[Words]; N3 --> N9[Other]')
        self.assertEqual(a['family'], b['family'])
        reversed_edge = parse_mermaid_graph('graph LR; A[Alpha] --> B[Beta]; C[Gamma] --> B')
        self.assertNotEqual(a['family'], reversed_edge['family'])

    def test_subgraph_and_parallel_group_edges(self):
        graph = parse_mermaid_graph('''graph RL
 subgraph Container
 A[(Data)]
 B(( ))
 end
 A & B --> C[Target]
 style A fill:#ffffff,stroke-dasharray:5,2
 linkStyle 1 stroke:#000,stroke-dasharray:0.5 2
''')
        self.assertEqual(graph['nodes'], ['A','B','C'])
        self.assertEqual(graph['dashed_edge_count'], 1)
        self.assertEqual(graph['edges'][1]['source'], 'B')

    def test_unsupported_edge_syntax_rejects_whole_graph(self):
        for source in ('graph LR; A --> B; B <--> C',
                       'graph LR; A --> B; B --- C',
                       'graph LR; A --> B; nonsense ! C',
                       'graph LR; A --> B; linkStyle 2 stroke-dasharray:5,2'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                parse_mermaid_graph(source)

    def test_embedded_arrow_text_is_not_a_connection(self):
        graph = parse_mermaid_graph('graph TD; A["B --> C; not an edge"] --> Z[Done]; %% X --> Y')
        self.assertEqual(graph['nodes'], ['A','Z'])
        self.assertEqual(graph['edge_count'], 1)

    def test_article_methods_are_one_document_group(self):
        first = dict(key='wiki00670', title='How to Bowl a Yorker3')
        second = dict(key='wiki00358', title='How to Bowl a Yorker2')
        self.assertEqual(document_key(first), document_key(second))
        self.assertNotEqual(document_key(first), document_key(dict(key='wiki9', title='How to Bowl a Spinner2')))


if __name__ == '__main__':
    unittest.main()
