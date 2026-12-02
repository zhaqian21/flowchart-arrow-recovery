"""Inventory pinned FlowGen source graphs without model inference or image inspection.

Only the declared test pools are included. Original PNG identities come from
Hugging Face LFS metadata; source bytes are downloaded and checked against their
Git blob IDs. Unknown syntax is rejected, never treated as a partial graph.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote
from urllib.request import Request, urlopen

import networkx as nx


DATASET = 'Anonymous112233/FlowGen'
REVISION = '61803d14034df2dc26e6c70b1f89606f33cc0e9c'
POOLS = [('graphviz', level) for level in ('easy', 'medium')] + [
    (renderer, level) for renderer in ('mermaid', 'plantuml')
    for level in ('easy', 'medium', 'hard')]
EXTENSIONS = dict(graphviz='.dot', mermaid='.mmd', plantuml='.puml')
SOURCES = ('inventory_flowgen', 'validation_graphs', 'screen_crossings',
           'crossing_geometry', 'benchmark_recovery')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def get(url):
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers={'User-Agent': 'flowchart-arrow-recovery-inventory/1'}), timeout=45) as response:
                return response.read(), response.headers.get('Link', '')
        except Exception:
            if attempt == 4:
                raise
            time.sleep(min(2**attempt, 8))


def graph_record(nodes, edges, labels):
    if not nodes or not edges:
        raise ValueError('Empty source graph')
    if any(e['source'] not in nodes or e['target'] not in nodes for e in edges):
        raise ValueError('Edge references an undeclared or unsupported node')
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from((e['source'], e['target']) for e in edges)
    return dict(nodes=sorted(nodes), edges=edges, labels=labels,
                family=nx.weisfeiler_lehman_graph_hash(graph, iterations=5))


def dot_attributes(text):
    """Read quoted/unquoted values without treating label contents as syntax."""
    attributes, position = {}, 0
    token = re.compile(r'\s*([A-Za-z_]\w*)\s*=\s*("(?:\\.|[^"\\])*"|[^\s,\]]+)\s*[,]?')
    while position < len(text):
        match = token.match(text, position)
        if match is None:
            if text[position:].strip():
                raise ValueError('Unsupported DOT attribute syntax')
            break
        name, value = match.groups()
        if name in attributes:
            raise ValueError('Duplicate DOT attribute')
        attributes[name] = value[1:-1] if value.startswith('"') else value
        position = match.end()
    return attributes


def parse_dot(code):
    """Parse the explicit one-statement-per-line FlowGen DOT dialect."""
    nodes, labels, edges, invisible = set(), {}, [], set()
    for raw in code.splitlines():
        line = raw.strip().rstrip(';').strip()
        if not line or line == '}' or re.fullmatch(r'(?:digraph(?:\s+\w+)?|subgraph\s+\w+)\s*\{', line):
            continue
        edge = re.fullmatch(r'(\w+)\s*->\s*(\w+)\s*\[(.*)\]', line)
        if edge:
            a, b, text = edge.groups()
            attrs = dot_attributes(text)
            if attrs.get('dir', 'forward') != 'forward':
                raise ValueError('Unsupported DOT edge direction')
            styles = {s.strip() for s in attrs.get('style', '').split(',')}
            if 'invis' in styles:
                continue
            edges.append(dict(source=a, target=b,
                              dashed=bool(styles & {'dashed', 'dotted'})))
            continue
        node = re.fullmatch(r'(\w+)\s*\[(.*)\]', line)
        if node:
            uid, text = node.groups()
            attrs = dot_attributes(text)
            if uid in {'graph', 'node', 'edge'}:
                raise ValueError('Implicit DOT defaults require an explicit parser')
            if uid in nodes or uid in invisible:
                raise ValueError('Duplicate DOT node declaration')
            if 'invis' in {s.strip() for s in attrs.get('style', '').split(',')}:
                invisible.add(uid)
                continue
            nodes.add(uid)
            labels[uid] = attrs.get('label', uid)
            continue
        # Generated graph/cluster property assignments never add nodes/edges.
        if re.match(r'\w+\s*=', line) and '->' not in line and '[' not in line:
            continue
        raise ValueError('Unsupported DOT statement: ' + line[:160])
    edges = [e for e in edges if e['source'] not in invisible and e['target'] not in invisible]
    return graph_record(nodes, edges, labels)


def parse_plantuml(code):
    """Parse FlowGen's explicit node/alias and colored directed-arrow dialect."""
    nodes, labels, edges = set(), {}, []
    groups, depth = set(), 0
    for raw in code.splitlines():
        line = raw.strip()
        if not line or line.startswith("'") or line in ('@startuml', '@enduml'):
            continue
        if line == '}':
            depth -= 1
            if depth < 0:
                raise ValueError('Unbalanced PlantUML group')
            continue
        if line.startswith('skinparam ') or line in ('top to bottom direction', 'left to right direction'):
            continue
        node = re.fullmatch(r'(?:rectangle|node|usecase|database|folder|artifact|frame|cloud|circle|component|actor|storage|queue|card|hexagon)\s+"((?:\\.|[^"\\])*)"\s+as\s+(\w+)(?:\s+#[\w]+)?\s*(\{)?', line)
        if node:
            label, uid, group = node.groups()
            if uid in nodes or uid in groups:
                raise ValueError('Duplicate PlantUML alias')
            if group:
                groups.add(uid)
                depth += 1
            else:
                nodes.add(uid)
                labels[uid] = label
            continue
        edge = re.fullmatch(r'(\w+)\s+(-\[#[\w]+\]->|\.\.\[#[\w]+\]\.\.>)\s+(\w+)(?:\s*:\s*(.*))?', line)
        if edge:
            a, arrow, b, label = edge.groups()
            edges.append(dict(source=a, target=b, dashed=arrow.startswith('..')))
            continue
        raise ValueError('Unsupported PlantUML statement: ' + line[:160])
    if depth:
        raise ValueError('Unclosed PlantUML group')
    return graph_record(nodes, edges, labels)


def list_pool(renderer, level, cache, offline=False):
    name = f'test/{renderer}/graph_{level}'
    target = cache/'metadata'/f'{renderer}-{level}.json'
    if target.exists():
        record = json.loads(target.read_text(encoding='utf8'))
        if record.get('revision') != REVISION or record.get('dataset') != DATASET:
            raise ValueError('Cache belongs to a different dataset revision')
        return record['files']
    if offline:
        raise ValueError('Missing metadata cache: ' + str(target))
    url = f'https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/{name}?limit=1000'
    files = []
    while url:
        content, links = get(url)
        files.extend(json.loads(content))
        match = re.search(r'<([^>]+)>;\s*rel="next"', links)
        url = match.group(1) if match else ''
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(dataset=DATASET, revision=REVISION, files=files), indent=2)+'\n', encoding='utf8')
    return files


def inventory_file(source, image, renderer, level, cache, offline=False, dot=None):
    path = source['path']
    uid = Path(path).stem.rsplit('_', 1)[-1]
    row = dict(id='flowgen/'+path, dataset=DATASET, revision=REVISION,
               group=renderer, split='test', difficulty=level, source_path=path,
               source_git_blob=source['oid'], image_path=image['path'] if image else None,
               image_sha256=image.get('lfs', {}).get('oid') if image else None,
               image_bytes=image['size'] if image else None,
               document_key=f'flowgen/test/index/{uid}',
               lineage_basis='Conservative same numeric index across test renderers and difficulty levels; provenance is not asserted.',
               parse_status='error', crossings_status='not_verified_in_original_png')
    destination = cache/path
    try:
        if destination.exists():
            content = destination.read_bytes()
        elif offline:
            raise ValueError('Missing cached source')
        else:
            content, _ = get(f'https://huggingface.co/datasets/{DATASET}/raw/{REVISION}/{quote(path, safe="/")}')
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
        blob = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        if blob != source['oid']:
            raise ValueError('Source Git blob does not match pinned metadata')
        row['source_sha256'] = digest(content)
        code = content.decode('utf8')
        if renderer == 'mermaid':
            from validation_graphs import parse_mermaid
            graph = parse_mermaid(code)
            graph = graph_record(graph['nodes'], graph['edges'], graph.get('labels', {}))
        else:
            graph = (parse_dot if renderer == 'graphviz' else parse_plantuml)(code)
        row.update(graph=graph, family=graph['family'], node_count=len(graph['nodes']),
                   edge_count=len(graph['edges']), dashed_edge_count=sum(e['dashed'] for e in graph['edges']),
                   parse_status='ok', eligibility='source_structural_candidate')
        if renderer == 'graphviz' and dot:
            from screen_crossings import find_hits, tag
            from benchmark_recovery import topology
            output = subprocess.run([dot, '-Tsvg', str(destination)], capture_output=True, check=True, timeout=30)
            drawing = ET.fromstring(output.stdout)
            rendered_family = topology(drawing)
            if rendered_family != graph['family']:
                raise ValueError('DOT source parser topology differs from source-rendered SVG')
            group = drawing.find('.//' + tag('g') + "[@class='graph']")
            hits = find_hits(group, min_angle=8, endpoint_margin=4)
            row.update(source_rendered_crossings=len(hits),
                source_rendered_dashed_crossings=sum(any(e['dash'] for e in hit['edges']) for hit in hits),
                source_rendered_svg_sha256=digest(output.stdout))
        if not image or not row['image_sha256']:
            row['eligibility'] = 'reject_missing_original_png_identity'
    except Exception as exc:
        row.update(parse_status='error', eligibility='reject_parse_or_download', error=f'{type(exc).__name__}: {exc}')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--dot', help='Optional Graphviz executable for source-rendered crossing inventory')
    args = parser.parse_args()
    source_hashes = {name: digest(Path(__file__).with_name(name+'.py').read_bytes()) for name in SOURCES}
    jobs = []
    for renderer, level in POOLS:
        files = list_pool(renderer, level, args.cache, args.offline)
        lookup = {f['path']: f for f in files if f['type'] == 'file'}
        sources = [f for f in lookup.values() if f['path'].endswith(EXTENSIONS[renderer])]
        for source in sources:
            image = lookup.get(str(Path(source['path']).with_suffix('.png')).replace('\\', '/'))
            jobs.append((source, image, renderer, level, args.cache, args.offline, args.dot))
        print(f'{renderer}/{level}: {len(sources)} source files', flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(inventory_file, *job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows) % 100 == 0:
                print(f'{len(rows)}/{len(jobs)} inventoried', flush=True)
    rows.sort(key=lambda r: r['id'])
    summary = {}
    for renderer, level in POOLS:
        subset = [r for r in rows if r['group'] == renderer and r['difficulty'] == level]
        rendered = [r for r in subset if 'source_rendered_crossings' in r]
        summary[f'{renderer}/{level}'] = dict(sources=len(subset),
            parsed=sum(r['parse_status']=='ok' for r in subset),
            with_dashed_edges=sum(r.get('dashed_edge_count', 0)>0 for r in subset),
            unique_families=len({r['family'] for r in subset if 'family' in r}),
            source_rendered_diagrams=len(rendered),
            source_rendered_crossing_diagrams=sum(r['source_rendered_crossings']>0 for r in rendered) if rendered else None,
            source_rendered_dashed_crossing_diagrams=sum(r['source_rendered_dashed_crossings']>0 for r in rendered) if rendered else None,
            eligibility=dict(Counter(r['eligibility'] for r in subset)))
    result = dict(dataset=DATASET, revision=REVISION,
        scope='Pinned test source pools only; original PNGs are identified but not inspected. No model output or recovery result used.',
        excluded_pools=['test/graphviz/graph_hard (previously screened pool)', 'all scanned variants', 'all train partitions', 'diagrams renderer'],
        topology='NetworkX DiGraph Weisfeiler-Lehman hash, iterations=5, no node labels or edge attributes. Conservative exclusion invariant, not a proof of distinct graph origins.',
        scanner_sha256=digest(Path(__file__).read_bytes()),
        parser_sha256=digest(Path(__file__).with_name('validation_graphs.py').read_bytes()),
        source_files_sha256=source_hashes,
        metadata_sha256={f'{renderer}-{level}.json': digest((args.cache/'metadata'/f'{renderer}-{level}.json').read_bytes())
                         for renderer, level in POOLS},
        graphviz_version=(subprocess.run([args.dot, '-V'], capture_output=True, check=True).stderr.decode().strip() if args.dot else None),
        crossing_rule=dict(min_angle_degrees=8, endpoint_margin_graphviz_points=4,
                           scope='Only a source re-rendering diagnostic, not original-PNG crossing ground truth'),
        networkx_version=nx.__version__, summary=summary, samples=rows)
    if source_hashes != {name: digest(Path(__file__).with_name(name+'.py').read_bytes()) for name in SOURCES}:
        raise RuntimeError('Inventory parser changed during the run')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # One complete record per line keeps the full audit manifest reviewable.
    samples = result.pop('samples')
    prefix = json.dumps(result, ensure_ascii=False, indent=2)[:-2]
    args.out.write_text(prefix+',\n  "samples": [\n'+',\n'.join(
        '    '+json.dumps(row, ensure_ascii=False, separators=(',', ':')) for row in samples)
        +'\n  ]\n}\n', encoding='utf8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
