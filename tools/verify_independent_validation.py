"""Verify the independent-input freeze offline; never run models or recovery."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import importlib.metadata
from io import StringIO
import json
from pathlib import Path
import platform
import subprocess

from freeze_independent_validation import fingerprints, closest_image, select as replay_selection
from validation_graphs import graph_fingerprint


METHOD = '9d1d0736ce85484bbad4402220d65061319f2cba'
DIRECTORY = Path('experiments/independent-validation')
PREPARATION = ('build_exposure_manifest', 'inventory_flowgen', 'inventory_flowvqa',
               'validation_graphs', 'freeze_independent_validation',
               'verify_independent_validation', 'screen_crossings', 'crossing_geometry',
               'benchmark_recovery')


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text_hash(path):
    return sha(path.read_bytes().replace(b'\r\n', b'\n'))


def recorded_source_matches(path, expected):
    raw = path.read_bytes()
    lf = raw.replace(b'\r\n', b'\n')
    return expected in {sha(raw), sha(lf), sha(lf.replace(b'\n', b'\r\n'))}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def document(row):
    return row.get('document_key') or row.get('orig_document_key')


def code_hash(row):
    return row.get('source_sha256') or row.get('script_sha256')


def method_hashes(root):
    names = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', METHOD],
                                    cwd=root, text=True).splitlines()
    method_paths = {p for p in names if p.startswith('tools/recovery_') and p.endswith('.py')}
    method_paths.add('tools/recover_arrows.py')
    current = {p.relative_to(root).as_posix() for p in (root/'tools').glob('recovery_*.py')}
    current.add('tools/recover_arrows.py')
    check(current == method_paths, 'Recovery module list differs from the frozen method')
    result = {}
    for name in sorted(method_paths):
        frozen = subprocess.check_output(['git', 'show', f'{METHOD}:{name}'], cwd=root)
        result[name] = sha(frozen.replace(b'\r\n', b'\n'))
        check(text_hash(root/name) == result[name], 'Frozen method changed: ' + name)
    return result


def validate_records(plan, exposure, inventories, manifest, audit, cache=None):
    """Independently check recorded identities, quotas and duplicate isolation."""
    check(plan['method_commit'] == manifest['method_commit'] == METHOD, 'Unexpected method commit')
    check(plan['seed'] == manifest['seed'], 'Selection seed changed')
    source_rows = [r for data in inventories for r in data['samples']]
    original = {r['id']: r for r in source_rows}
    check(len(original) == len(source_rows), 'Duplicate inventory sample ID')
    check(audit['input_artifact_sha256_lf'] == manifest['input_artifact_sha256_lf'],
          'Manifest and audit provenance differ')
    families = set(exposure['excluded_families']) | set(exposure.get('synthetic_excluded_families', []))
    docs = {r['document_key'] for r in exposure['dataset_sources']}
    sources, images, known = set(), set(), []
    for row in exposure['dataset_sources']:
        sources.update(row['hashes'].get('source_sha256', []))
        images.update(row['hashes'].get('input_sha256', []))
        known.extend((row['source'], p['phash256_rotations']) for p in row.get('cached_input_images', []))
    for row in exposure.get('synthetic_exposures', []):
        images.update(row.get('hashes', {}).get('input_sha256', []))
    for row in exposure.get('opaque_exposed_images', []):
        images.add(row['sha256'])
        known.append((row['id'], row['phash256_rotations']))
    historical_family_count = len(families)
    rows = manifest['samples']
    check(len({r['id'] for r in rows}) == len(rows), 'Duplicate selected sample ID')
    accepted = [r for r in audit['decisions'] if r.get('accepted')]
    check([r['id'] for r in accepted] == [r['id'] for r in rows], 'Accepted audit order differs from manifest')
    check(len({r['id'] for r in audit['decisions']}) == len(audit['decisions']), 'Repeated audit sample')
    for row, decision in zip(rows, accepted):
        sid = row['id']
        check(sid in original, 'Selected input missing from inventories: ' + sid)
        source = original[sid]
        check(all(row.get(k) == v for k, v in source.items()), 'Selected source metadata differs: ' + sid)
        check(row['group'] in plan['groups'] and row['batch'] in ('primary', 'reserve'), 'Unknown group or batch')
        check(source.get('parse_status') == 'ok' and not source.get('exclusion_reasons')
              and not source.get('eligibility', '').startswith('reject'), 'Selected rejected source: ' + sid)
        check(not decision.get('reasons'), 'Accepted audit entry has rejection reasons: ' + sid)
        for key in ('batch', 'group', 'selection_hash'):
            check(row[key] == decision[key], 'Audit field mismatch: ' + key)
        check(row['selection_hash'] == sha((plan['seed']+sid).encode()), 'Incorrect ordering hash: ' + sid)
        graph = row['graph']
        family = graph_fingerprint(graph['nodes'], graph['edges'])
        check(family == row['family'] == graph['family'], 'Topology hash differs from serialized graph: ' + sid)
        check(len(graph['nodes']) == len(set(graph['nodes'])), 'Repeated source node: ' + sid)
        nodes = set(graph['nodes'])
        check(all(e['source'] in nodes and e['target'] in nodes for e in graph['edges']), 'Edge has undeclared node: ' + sid)
        expected = dict(node_count=len(nodes), edge_count=len(graph['edges']),
                        dashed_edge_count=sum(bool(e['dashed']) for e in graph['edges']))
        for key, value in expected.items():
            for metadata in (row, graph, row.get('source_features', {})):
                if key in metadata:
                    check(metadata[key] == value, 'Graph count mismatch: ' + sid + '/' + key)
        check(row['role'] == ('dashed_source_candidate' if expected['dashed_edge_count'] else 'solid_control'),
              'Misclassified selected role: ' + sid)
        check(family not in families and document(row) not in docs and code_hash(row) not in sources,
              'Historical or cross-batch graph/document/source overlap: ' + sid)
        check(row['image_sha256'] not in images, 'Exact historical or cross-batch image duplicate: ' + sid)
        visual = row['image_fingerprints']
        check(len(visual['phash256_rotations']) == 4 and all(len(h) == 64 for h in visual['phash256_rotations']),
              'Invalid perceptual-hash representation: ' + sid)
        nearest = closest_image(visual['phash256_rotations'], known)
        check(nearest == decision.get('nearest_image'), 'Recorded perceptual-neighbor audit differs: ' + sid)
        check(nearest is None or nearest['hamming_distance'] > plan['perceptual_hash']['maximum_hamming_distance'],
              'Historical or cross-batch near-duplicate image: ' + sid)
        if cache is not None:
            path = (cache/row['image_cache_path']).resolve()
            check(path.is_relative_to(cache.resolve()), 'Image path escapes cache')
            content = path.read_bytes()
            check(sha(content) == row['image_sha256'], 'Cached image hash mismatch: ' + sid)
            if row.get('image_bytes') is not None:
                check(len(content) == row['image_bytes'], 'Cached image byte count mismatch: ' + sid)
            if row.get('image_git_blob_sha1'):
                blob = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
                check(blob == row['image_git_blob_sha1'], 'Cached image differs from pinned Git blob: ' + sid)
            check(fingerprints(content) == visual, 'Cached image fingerprint mismatch: ' + sid)
        families.add(family)
        docs.add(document(row))
        sources.add(code_hash(row))
        images.add(row['image_sha256'])
        known.append((sid, visual['phash256_rotations']))
    shortfalls, counts = [], {}
    for batch in ('primary', 'reserve'):
        counts[batch] = 0
        for group, quotas in plan['groups'].items():
            selected = [r for r in rows if r['batch'] == batch and r['group'] == group]
            check([r['group_index'] for r in selected] == list(range(1, len(selected)+1)), 'Group indices are not contiguous')
            summary = dict(planned=quotas[batch], selected=len(selected), roles=dict(Counter(r['role'] for r in selected)))
            check(manifest['summary'][batch][group] == summary, 'Quota summary differs from actual records')
            check(len(selected) <= quotas[batch], 'Quota exceeded')
            if len(selected) < quotas[batch]:
                inspected = sum(d['group'] == group for d in audit['decisions'])
                check(inspected == sum(r['group'] == group for r in source_rows), 'Unexplained quota shortfall')
                shortfalls.append(dict(batch=batch, group=group, missing=quotas[batch]-len(selected)))
            counts[batch] += len(selected)
    return dict(selected_counts=counts, quota_shortfalls=shortfalls,
                historical_excluded_families=historical_family_count, unique_selected_families=len(rows),
                source_provenance_verified=True, cache_images_verified=len(rows) if cache else 0,
                native_image_bytes_checked=cache is not None)


def replay_inputs(plan, exposure, inventories, manifest, audit, cache):
    """Detect skipped eligible candidates and fabricated rejection decisions."""
    candidates = [row for inventory in inventories for row in inventory['samples']]
    # offline=True raises on a missing visited-image cache, before any request.
    with redirect_stdout(StringIO()):
        replayed, decisions = replay_selection(plan, exposure, candidates, cache, offline=True)
    original = {key: value for key, value in manifest.items() if key != 'input_artifact_sha256_lf'}
    check(replayed == original, 'Offline selection replay differs from frozen manifest')
    check(decisions == audit['decisions'], 'Offline selection replay differs from rejection audit')


def verify(root, lock_path, cache=None, create_lock=False):
    folder = root/DIRECTORY
    artifacts = sorted(p for p in folder.glob('*.json') if p.name not in {lock_path.name, 'verification-report.json'})
    artifacts += [folder/'evaluation-protocol.md', folder/'README.md', root/'requirements-recovery.txt']
    artifacts += [root/'tools'/(name+'.py') for name in PREPARATION]
    hashes = {p.relative_to(root).as_posix(): text_hash(p) for p in artifacts}
    plan, exposure = read(folder/'sampling-plan.json'), read(folder/'exposure-manifest.json')
    manifest, audit = read(folder/'test-manifest.json'), read(folder/'selection-audit.json')
    inventories = [read(folder/'flowgen-inventory.json'), read(folder/'flowvqa-inventory.json')]
    by_name = {Path(name).name: value for name, value in hashes.items()}
    for name, value in manifest['input_artifact_sha256_lf'].items():
        check(by_name.get(name) == value, 'Frozen selection input changed: ' + name)
    for name, value in inventories[0]['source_files_sha256'].items():
        check(recorded_source_matches(root/'tools'/(name+'.py'), value), 'FlowGen inventory script provenance mismatch: ' + name)
    for name, field in (('validation_graphs', 'parser_source_sha256'), ('inventory_flowvqa', 'inventory_source_sha256')):
        check(recorded_source_matches(root/'tools'/(name+'.py'), inventories[1][field]), 'FlowVQA inventory script provenance mismatch: ' + name)
    generation = read(folder/'generation-config.json')
    check(generation['cpu_recovery_requirements_sha256_lf'] == text_hash(root/'requirements-recovery.txt'),
          'Generation configuration references different CPU dependencies')
    check(text_hash(root/generation['provenance']['record']) == generation['provenance']['record_sha256_lf'],
          'Generation configuration historical record changed')
    methods = method_hashes(root)
    checked = validate_records(plan, exposure, inventories, manifest, audit, cache)
    if cache is not None:
        replay_inputs(plan, exposure, inventories, manifest, audit, cache)
    checked['selection_replayed'] = cache is not None
    check(hashes == {p.relative_to(root).as_posix(): text_hash(p) for p in artifacts}, 'Artifacts changed during verification')
    locked = dict(schema_version=1, method_commit=METHOD, artifacts_sha256_lf=hashes,
                  method_source_sha256_lf=methods, hash_policy='LF-normalized repository text; exact native PNG bytes in test manifest. Lock/report excluded from self-hashing.')
    if lock_path.exists():
        check(read(lock_path) == locked, 'Existing freeze lock differs; do not overwrite or re-freeze exposed inputs')
    else:
        check(create_lock, 'Freeze lock does not exist; use --create-lock once after all preparation artifacts are final')
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open('x', encoding='utf8', newline='\n') as stream:
            stream.write(json.dumps(locked, indent=2)+'\n')
    report = dict(status='verified', **checked, lock_sha256_lf=text_hash(lock_path), method_commit=METHOD,
                  artifacts_sha256_lf=hashes, method_source_sha256_lf=methods,
                  runtime=dict(python=platform.python_version(), packages={name: importlib.metadata.version(name)
                      for name in ('numpy', 'scipy', 'Pillow', 'networkx')}),
                  model_inference_performed=False, recovery_evaluation_performed=False)
    (folder/'verification-report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--lock', type=Path, default=DIRECTORY/'freeze-lock.json')
    parser.add_argument('--create-lock', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    lock = args.lock if args.lock.is_absolute() else root/args.lock
    report = verify(root, lock, args.cache, args.create_lock)
    print(json.dumps({key: report[key] for key in ('status', 'selected_counts', 'quota_shortfalls', 'cache_images_verified')}))


if __name__ == '__main__':
    main()
