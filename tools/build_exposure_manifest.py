"""Build a reproducible exclusion ledger from an already exposed Git snapshot.

No recovery, model inference or new test-image inspection is performed. Every
previously selected source remains excluded, including failed generations.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import networkx as nx
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


DATASET = 'Anonymous112233/FlowGen'
REVISION = '61803d14034df2dc26e6c70b1f89606f33cc0e9c'
PARTITION = 'test/graphviz/graph_hard'
HISTORY = 'ae4fc043b45490da6c31eb57c9e9f2f4454a87a2'
SOURCE = re.compile(r'graphviz_\d+(?:\.(?:dot|png|svg))?\Z')
SHA = re.compile(r'[0-9a-f]{64}\Z')
HASH_FIELDS = ('input_sha256', 'prediction_sha256', 'layout_sha256', 'source_sha256')
NS = '{http://www.w3.org/2000/svg}'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def source_name(value):
    if not isinstance(value, str) or not SOURCE.fullmatch(value):
        return None
    return value.split('.')[0] + '.dot'


def collect_exposures(data):
    """Preserve record locations and inherited source identity for nested hashes.

    A display label named 'source' is not a dataset identity. Only the precise
    historical filename grammar is accepted; image/dot fields cover the pilot.
    """
    rows = []

    def visit(value, pointer='', inherited=None):
        if isinstance(value, dict):
            direct = next((source_name(value.get(k)) for k in ('source', 'image', 'dot')
                           if source_name(value.get(k))), None)
            source = direct or inherited
            hashes = {k: value[k] for k in HASH_FIELDS
                      if isinstance(value.get(k), str) and SHA.fullmatch(value[k])}
            family = value.get('family')
            state = value.get('state')
            if source and (direct or hashes or family or state):
                row = dict(source=source, pointer=pointer or '/', hashes=hashes)
                if family:
                    row['family'] = family
                if state in {'done', 'error', 'cancelled', 'running', 'submitting'}:
                    row['generation'] = {k: value[k] for k in
                        ('state', 'error', 'output_tokens', 'elapsed_seconds') if k in value}
                rows.append(row)
            for key, child in sorted(value.items()):
                escaped = key.replace('~', '~0').replace('/', '~1')
                visit(child, pointer + '/' + escaped, source)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, pointer + '/' + str(index), inherited)

    visit(data)
    return rows


def topology_record(svg):
    root = ET.fromstring(svg)
    graph, labels = nx.DiGraph(), {}
    for group in root.iter(NS + 'g'):
        name = group.findtext(NS + 'title', default='')
        if group.get('class') == 'node':
            graph.add_node(name)
            labels[name] = ' '.join(' '.join(t.itertext()) for t in group.iter(NS+'text')).strip()
        elif group.get('class') == 'edge' and '->' in name:
            graph.add_edge(*name.split('->', 1))
    if not graph:
        raise ValueError('Exposed source has no Graphviz node graph')
    semantic = sorted([labels.get(a, a), labels.get(b, b)] for a, b in graph.edges)
    return dict(family=nx.weisfeiler_lehman_graph_hash(graph, iterations=5),
                nodes=sorted(graph.nodes), edges=sorted(map(list, graph.edges)),
                semantic_edges_sha256=digest(canonical(semantic)))


def synthetic_topology(generator, definition):
    """Encode source-graph truth of the three frozen, hand-built generators.

    This is an exclusion class, not a recovered prediction. In particular an
    annotation frame is never inserted as a graph node. Dangling strokes are
    not source-to-target edges; both visible isolated nodes are retained.
    """
    nodes, edges = ['source', 'target'], [('source', 'target')]
    kind = definition.get('kind', definition.get('condition'))
    if generator.endswith('benchmark_endpoints.py'):
        if kind in {'real_collinear', 'pale_frame', 'broken_frame'}:
            nodes.append('middle')
            edges = [('source', 'middle'), ('middle', 'target')]
        elif kind == 'crossing':
            nodes.extend(['north', 'south'])
            edges.append(('north', 'south'))
        elif kind == 'no_continuation':
            edges = []
        elif kind not in {'annotation', 'parallel_distractor', 'duplicate_labels'}:
            raise ValueError('Unknown frozen endpoint control: ' + str(kind))
    elif generator.endswith('benchmark_ownership_controls.py'):
        if kind == 'reversed':
            edges.append(('target', 'source'))
        elif kind not in {'duplicate', 'parallel', 'missing', 'noise', 'intact'}:
            raise ValueError('Unknown frozen ownership control: ' + str(kind))
    elif generator.endswith('benchmark_guard_controls.py'):
        if kind not in {'annotation', 'port_gap', 'parallel', 'intact'}:
            raise ValueError('Unknown frozen guard control: ' + str(kind))
    else:
        raise ValueError('Unrecognized exposed generator')
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    return dict(family=nx.weisfeiler_lehman_graph_hash(graph, iterations=5),
                nodes=sorted(graph.nodes), edges=sorted(map(list, graph.edges)),
                semantics='Directed connectivity of true source nodes; dangling strokes omitted, parallel edges collapsed.')


def image_fingerprints(path):
    """Opaque-image near-copy evidence; topology remains the primary exclusion."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGBA')
        canvas = Image.new('RGB', image.size, 'white')
        canvas.paste(image, mask=image.getchannel('A'))
    hashes = []
    for turns in range(4):
        rotated = canvas.rotate(90*turns, expand=True)
        grey = np.asarray(rotated.convert('L').resize((64, 64), Image.Resampling.LANCZOS), dtype=float)
        low = dctn(grey, norm='ortho')[:16, :16]
        bits = low > np.median(low.reshape(-1)[1:])
        bits[0, 0] = False
        hashes.append(f'{int("".join(map(str, bits.astype(int).ravel())), 2):064x}')
    return dict(size_px=list(canvas.size), phash256_rotations=hashes)


def git_bytes(repo, ref, path):
    return subprocess.check_output(['git', 'show', f'{ref}:{path}'], cwd=repo)


def build(repo, data_root, history_ref=HISTORY, extra_images=()):
    history = subprocess.check_output(['git', 'rev-parse', history_ref], cwd=repo, text=True).strip()
    names = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', history],
                                    cwd=repo, text=True).splitlines()
    files = sorted(p for p in names if p.startswith('experiments/') and p.endswith('.json')
                   and not p.startswith('experiments/independent-validation/'))
    provenance, evidence, synthetic = {}, defaultdict(list), []
    synthetic_hashes = defaultdict(lambda: defaultdict(set))
    for name in files:
        raw = git_bytes(repo, history, name)
        data = json.loads(raw)
        provenance[name] = dict(sha256=digest(raw), storage='git_blob', revision=history)
        for record in collect_exposures(data):
            evidence[record.pop('source')].append(dict(provenance=name, **record))
        samples = data.get('samples', []) if isinstance(data, dict) else []
        for sample in samples:
            if isinstance(sample, dict) and isinstance(sample.get('id'), str):
                for field in HASH_FIELDS:
                    if SHA.fullmatch(str(sample.get(field, ''))):
                        synthetic_hashes[sample['id']][field].add(sample[field])
        if name in ('experiments/local-endpoints/development.json', 'experiments/local-endpoints/holdout.json'):
            for case in data['cases']:
                synthetic.append(dict(id=case['id'], generator='tools/benchmark_endpoints.py',
                                      definition=case, provenance=name,
                                      exclusion='Entire local-counterexample family remains development/regression.'))
        elif name in ('experiments/node-port-recovery/control-results.json',
                      'experiments/stroke-ownership/control-results.json'):
            generator = ('tools/benchmark_guard_controls.py' if 'node-port' in name
                         else 'tools/benchmark_ownership_controls.py')
            for index, case in enumerate(data['samples']):
                definition = {k: v for k, v in case.items() if k in
                              ('id', 'condition', 'kind', 'font', 'source_gap', 'stroke_width',
                               'width', 'gap', 'offset', 'color')}
                synthetic.append(dict(id=case.get('id', f'guard-control-{index}'), generator=generator,
                                      definition=definition, provenance=name,
                                      exclusion='All variants of this hand-built control generator are exposed.'))

    for generator in sorted({s['generator'] for s in synthetic}):
        raw = git_bytes(repo, history, generator)
        provenance[generator] = dict(sha256=digest(raw), storage='git_blob', revision=history)
    for case in synthetic:
        case['topology'] = synthetic_topology(case['generator'], case['definition'])
        case['hashes'] = {k: sorted(v) for k, v in sorted(synthetic_hashes[case['id']].items())}
    fixture_sources = []
    for name in sorted(p for p in names if p.startswith('tests/test_') and p.endswith('.py')):
        raw = git_bytes(repo, history, name)
        provenance[name] = dict(sha256=digest(raw), storage='git_blob', revision=history)
        fixture_sources.append(dict(path=name, sha256=digest(raw),
            exclusion='Hand-built unit fixtures and their derivatives remain development data, never independent test examples.'))
    records = []
    for source in sorted(evidence):
        stem = Path(source).stem
        code = data_root/'dot'/source
        layout = data_root/'screening/layout'/(stem+'.svg')
        if not code.is_file() or not layout.is_file():
            raise ValueError('Missing exposed source or layout: ' + source)
        graph = topology_record(layout.read_bytes())
        claimed = {r['family'] for r in evidence[source] if r.get('family')}
        if claimed and claimed != {graph['family']}:
            raise ValueError('Historical topology differs from source layout: ' + source)
        hashes = {key: sorted({r['hashes'][key] for r in evidence[source] if key in r['hashes']})
                  for key in HASH_FIELDS}
        layout_hash = digest(layout.read_bytes())
        if hashes['layout_sha256'] and layout_hash not in hashes['layout_sha256']:
            raise ValueError('Local exposed layout does not match historical bytes: ' + source)
        hashes['source_sha256'] = sorted(set(hashes['source_sha256']) | {digest(code.read_bytes())})
        hashes['layout_sha256'] = sorted(set(hashes['layout_sha256']) | {layout_hash})
        images = []
        for relative in (f'pilot-3/{stem}.png', f'real-output-audit-v1/images/{stem}.png'):
            path = data_root/relative
            if path.is_file():
                image_hash = digest(path.read_bytes())
                if hashes['input_sha256'] and image_hash not in hashes['input_sha256']:
                    raise ValueError('Cached exposed image differs from historical records: ' + relative)
                hashes['input_sha256'] = sorted(set(hashes['input_sha256']) | {image_hash})
                images.append(dict(artifact=relative, sha256=image_hash, **image_fingerprints(path)))
        records.append(dict(source=source, dataset=DATASET, dataset_revision=REVISION,
            dataset_path=f'{PARTITION}/{source}',
            document_key=f'flowgen/test/index/{int(stem.split("_")[-1])}',
            document_key_policy='Conservatively group equal test indices across renderers/difficulties; shared original documents are not asserted.',
            source_url=f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{PARTITION}/{source}',
            family=graph.pop('family'), topology=graph, hashes=hashes, cached_input_images=images,
            exposure_evidence=evidence[source], exclusion='Exclude the source and its entire unlabeled directed topology family.'))

    opaque = []
    for path in sorted(map(Path, extra_images)):
        if not path.is_file():
            raise ValueError('Missing explicitly declared exposed image: ' + str(path))
        opaque.append(dict(id=path.name, sha256=digest(path.read_bytes()), **image_fingerprints(path),
            provenance='Previously supplied/generated manual diagram in this project conversation.',
            exclusion='Exclude exact/near copies and derivatives; no authoritative topology source is available.'))
    states = Counter()
    for row in records:
        outcomes = {e['generation']['state'] for e in row['exposure_evidence'] if 'generation' in e}
        states.update(outcomes)
    families = sorted({r['family'] for r in records})
    return dict(schema_version=1, history_commit=history,
        policy='All historical selections remain exposed regardless of generation or evaluation success. Metadata-only screening is tracked separately from performance exposure.',
        topology_algorithm=dict(graph_type='networkx.DiGraph', node_labels=False, edge_labels=False,
            parallel_edges='collapsed as in historical grouping', hash='weisfeiler_lehman_graph_hash',
            iterations=5, networkx_version=nx.__version__,
            interpretation='Equal hashes are conservatively excluded; serialized nodes/edges permit exact isomorphism checks. Different hashes do not prove different document provenance.'),
        summary=dict(dataset_sources=len(records), excluded_topology_families=len(families),
            synthetic_conditions=len(synthetic), endpoint_synthetic_conditions=sum(s['generator'].endswith('benchmark_endpoints.py') for s in synthetic),
            synthetic_topology_families=len({s['topology']['family'] for s in synthetic}),
            cached_original_images=sum(len(r['cached_input_images']) for r in records),
            generation_state_sources=dict(sorted(states.items())), opaque_exposed_images=len(opaque)),
        excluded_families=families, dataset_sources=records, synthetic_exposures=synthetic,
        synthetic_excluded_families=sorted({s['topology']['family'] for s in synthetic}),
        exposed_fixture_sources=fixture_sources,
        opaque_exposed_images=opaque, provenance=provenance,
        image_fingerprint_algorithm=dict(grayscale_size=[64, 64], dct='scipy.fft.dctn, norm=ortho',
            coefficients=[16, 16], threshold='median excluding DC; greater-than bit; DC bit zero',
            rotations_degrees=[0, 90, 180, 270], resize='Pillow LANCZOS', alpha='white composite',
            hamming_threshold=16, purpose='Conservative duplicate exclusion, not an image quality score.'),
        limitations=['Manual diagrams without editable source require image/provenance duplicate checks; their topology cannot be certified from filenames.',
                     'The user-mentioned result (4).svg is not present in the available local workspace; its original manual input is represented when supplied via --extra-image.',
                     'Procedural controls and test fixtures are exposed mechanisms, not an independent source pool.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--history-ref', default=HISTORY)
    parser.add_argument('--extra-image', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.repo, args.data_root, args.history_ref, args.extra_image)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
