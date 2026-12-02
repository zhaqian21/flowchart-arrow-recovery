"""Source-only graph parsing for split isolation; never consumes model output.

This is a deliberately bounded Mermaid flowchart grammar. Unsupported syntax
raises instead of producing a partial graph that could evade topology exclusion.
"""
import html
import re

import networkx as nx


IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_-]*')
OPEN = {'[': ']', '(': ')', '{': '}'}


def graph_fingerprint(nodes, edges):
    """Match the historical benchmark's label-independent directed WL hash."""
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    for edge in edges:
        graph.add_edge(edge['source'], edge['target'])
    return nx.weisfeiler_lehman_graph_hash(graph, iterations=5)


def graph_record(nodes, edges, labels=None):
    ordered = sorted(nodes)
    return dict(nodes=ordered, edges=edges, labels=labels or {},
                family=graph_fingerprint(ordered, edges),
                node_count=len(ordered), edge_count=len(edges),
                dashed_edge_count=sum(bool(e['dashed']) for e in edges))


def _statements(code):
    code = re.sub(r'^\s*```(?:mermaid)?\s*\n|\n\s*```\s*$', '', code.strip(), flags=re.I)
    # Mermaid initialization directives change renderer settings, not topology.
    code = re.sub(r'%%\{.*?\}%%', '', code, flags=re.S)
    stack, quote, current, result = [], None, [], []
    index = 0
    while index < len(code):
        char = code[index]
        if quote:
            current.append(char)
            if char == '\\' and index+1 < len(code):
                index += 1
                current.append(code[index])
            elif char == quote:
                quote = None
        elif char == '"':
            quote = char
            current.append(char)
        elif code[index:index+2] == '%%' and not stack:
            index = code.find('\n', index)
            if index < 0:
                break
            continue
        elif char in OPEN:
            stack.append(OPEN[char])
            current.append(char)
        elif char in '])}':
            if not stack or stack.pop() != char:
                raise ValueError('unbalanced node delimiter')
            current.append(char)
        elif char in '\n;' and not stack:
            if ''.join(current).strip():
                result.append(''.join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    if stack or quote:
        raise ValueError('unclosed node label')
    if ''.join(current).strip():
        result.append(''.join(current).strip())
    return result


def _node(text, index, nodes, labels):
    while index < len(text) and text[index].isspace():
        index += 1
    match = IDENTIFIER.match(text, index)
    if not match:
        raise ValueError('expected node identifier: ' + text[index:index+60])
    uid, index = match.group(), match.end()
    nodes.add(uid)
    labels.setdefault(uid, uid)
    if index < len(text) and text[index] in OPEN:
        start, stack, quote = index, [], False
        while index < len(text):
            char = text[index]
            if quote:
                if char == '\\' and index+1 < len(text):
                    index += 1
                elif char == '"':
                    quote = False
            elif char == '"':
                quote = True
            elif char in OPEN:
                stack.append(OPEN[char])
            elif char in '])}':
                if not stack or stack.pop() != char:
                    raise ValueError('unbalanced shape')
                if not stack:
                    index += 1
                    break
            index += 1
        if stack or quote:
            raise ValueError('unclosed node shape')
        label = text[start:index]
        quoted = re.findall(r'"((?:\\.|[^"\\])*)"', label)
        labels[uid] = html.unescape(' '.join(quoted) if quoted else label.strip('[](){} /\\'))
    class_match = re.match(r':::[A-Za-z_][A-Za-z0-9_-]*', text[index:])
    if class_match:
        index += class_match.end()
    return uid, index


def _node_group(text, index, nodes, labels):
    group = []
    while True:
        uid, index = _node(text, index, nodes, labels)
        group.append(uid)
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text) or text[index] != '&':
            return group, index
        index += 1


def _edge(text, index):
    tail = text[index:]
    # Arrow length extensions only change routing. Reverse/undirected/circle
    # markers are deliberately unsupported rather than guessed as directed.
    match = re.match(r'(-\.+-+>|-{2,}>|={2,}>)', tail)
    if match:
        operator, index = match.group(), index+match.end()
        dashed = '.' in operator
    else:
        match = re.match(r'(--|\-\.|==)\s+(.+?)\s+(-->|\.->|==>)', tail)
        if not match:
            raise ValueError('unsupported edge syntax: ' + tail[:90])
        dashed, index = '.' in match.group(1)+match.group(3), index+match.end()
    while index < len(text) and text[index].isspace():
        index += 1
    if index < len(text) and text[index] == '|':
        index += 1
        quoted = False
        while index < len(text):
            char = text[index]
            if char == '"':
                quoted = not quoted
            elif char == '|' and not quoted:
                index += 1
                break
            index += 1
        else:
            raise ValueError('unclosed edge label')
    return dashed, index


def parse_mermaid_graph(code):
    """Parse supported Mermaid source into IDs, directed edges and line styles."""
    nodes, labels, edges, subgraphs, depth, styles = set(), {}, [], set(), 0, []
    statements = _statements(code)
    if not statements or not re.fullmatch(r'(?:graph|flowchart)\s+(?:TD|TB|BT|RL|LR)', statements[0]):
        raise ValueError('expected Mermaid flowchart direction header')
    for statement in statements[1:]:
        if statement.startswith('subgraph '):
            match = IDENTIFIER.match(statement, len('subgraph '))
            if match:
                subgraphs.add(match.group())
            depth += 1
            continue
        if statement == 'end':
            depth -= 1
            if depth < 0:
                raise ValueError('unmatched subgraph end')
            continue
        if re.match(r'^(?:style|classDef|class|click|direction)\s+', statement):
            continue
        if statement.startswith('linkStyle '):
            match = re.fullmatch(r'linkStyle\s+(default|\d+(?:,\d+)*)\s+(.+)', statement)
            if not match:
                raise ValueError('unsupported linkStyle syntax')
            styles.append(match.groups())
            continue
        sources, index = _node_group(statement, 0, nodes, labels)
        while index < len(statement):
            dashed, index = _edge(statement, index)
            targets, index = _node_group(statement, index, nodes, labels)
            edges.extend(dict(source=a, target=b, dashed=dashed) for a in sources for b in targets)
            sources = targets
    if depth:
        raise ValueError('unclosed subgraph')
    if nodes & subgraphs:
        raise ValueError('edges attached to subgraphs are not supported')
    for indices, style in styles:
        if 'stroke-dasharray' not in style:
            continue
        value = re.search(r'stroke-dasharray\s*:\s*([^;]+)', style)
        if not value:
            raise ValueError('invalid dash style')
        # A numeric positive dash pattern is enough to identify a dashed edge;
        # other style attributes following it do not change this classification.
        first = re.match(r'(?:none|\d+(?:\.\d*)?|\.\d+)', value.group(1))
        if first is None:
            raise ValueError('unsupported dash style value')
        dashed = first.group() != 'none' and float(first.group()) > 0
        selected = range(len(edges)) if indices == 'default' else map(int, indices.split(','))
        for edge in selected:
            if edge >= len(edges):
                raise ValueError('linkStyle index outside graph')
            edges[edge]['dashed'] = dashed
    if not nodes or not edges:
        raise ValueError('empty graph')
    return graph_record(nodes, edges, labels)


# Short compatibility alias for inventory callers.
parse_mermaid = parse_mermaid_graph
