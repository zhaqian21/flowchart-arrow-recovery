"""Freeze source-only independent inputs; never import or execute recovery.

Selection is deterministic given the pinned inventories, exposure ledger and
sampling plan. Native image bytes are downloaded only for ordered candidates
that survive source/document/topology checks, then checked for duplication.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_hash(path):
    return digest(path.read_bytes().replace(b'\r\n', b'\n'))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode()
    if path.exists():
        if path.read_bytes().replace(b'\r\n', b'\n') != content:
            raise ValueError('Refusing to replace an existing input freeze: ' + str(path))
        return
    path.write_bytes(content)


def fingerprints(content):
    with Image.open(BytesIO(content)) as opened:
        if opened.format != 'PNG':
            raise ValueError('Expected a native PNG')
        rgba = ImageOps.exif_transpose(opened).convert('RGBA')
    white = Image.new('RGB', rgba.size, 'white')
    white.paste(rgba, mask=rgba.getchannel('A'))
    hashes = []
    for angle in (0, 90, 180, 270):
        gray = white.rotate(angle, expand=True).convert('L').resize((64, 64), Image.Resampling.LANCZOS)
        coefficients = dctn(np.asarray(gray, dtype=float), type=2, norm='ortho')[:16, :16].ravel()
        bits = coefficients > np.median(coefficients[1:])
        bits[0] = False
        hashes.append(np.packbits(bits).tobytes().hex())
    return dict(size_px=list(white.size), phash256_rotations=hashes)


def closest_image(hashes, known):
    best = None
    values = [int(h, 16) for h in hashes]
    for name, candidates in known:
        distance = min((a ^ int(b, 16)).bit_count() for a in values for b in candidates)
        if best is None or distance < best['hamming_distance']:
            best = dict(id=name, hamming_distance=distance)
    return best


def priority(row):
    if (row.get('source_rendered_dashed_crossings') or 0) > 0:
        return 0
    return 1 if (row.get('dashed_edge_count') or 0) > 0 else 2


def document(row):
    return row.get('document_key') or row.get('orig_document_key')


def source_hash(row):
    return row.get('source_sha256') or row.get('script_sha256')


def native_url(row):
    if row.get('image_url'):
        return row['image_url']
    return ('https://huggingface.co/datasets/' + row['dataset'] + '/resolve/'
            + row['revision'] + '/' + quote(row['image_path'], safe='/'))


def image_content(row, cache, offline):
    # Hash-derived flat paths cannot escape the requested cache directory.
    target = cache/'images'/(digest(row['id'].encode())+'.png')
    if not target.exists():
        if offline:
            raise ValueError('Missing frozen candidate image: ' + row['id'])
        for attempt in range(3):
            try:
                request = Request(native_url(row), headers={'User-Agent': 'flowchart-independent-input-freeze/1'})
                with urlopen(request, timeout=45) as response:
                    content = response.read()
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    content = target.read_bytes()
    if row.get('image_sha256') and digest(content) != row['image_sha256']:
        raise ValueError('Native PNG differs from pinned LFS identity: ' + row['id'])
    blob = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
    if row.get('image_git_blob_sha1') and blob != row['image_git_blob_sha1']:
        raise ValueError('Native PNG differs from pinned Git blob: ' + row['id'])
    return content, target.relative_to(cache).as_posix()


def initial_exclusions(exposure):
    families = set(exposure['excluded_families'])
    families.update(exposure.get('synthetic_excluded_families', []))
    docs, sources, images, known = set(), set(), set(), []
    for row in exposure['dataset_sources']:
        uid = Path(row['source']).stem.rsplit('_', 1)[-1]
        docs.add('flowgen/test/index/' + uid)
        for key in ('source_sha256', 'dot_sha256'):
            value = row.get('hashes', {}).get(key, [])
            sources.update([value] if isinstance(value, str) else value)
        images.update(row.get('hashes', {}).get('input_sha256', []))
        for record in row.get('cached_input_images', []):
            known.append((row['source'], record['phash256_rotations']))
    for row in exposure.get('opaque_exposed_images', []):
        images.add(row['sha256'])
        known.append((row['id'], row['phash256_rotations']))
    for row in exposure.get('synthetic_exposures', []):
        values = row.get('hashes', {}).get('input_sha256', [])
        images.update([values] if isinstance(values, str) else values)
    return families, docs, sources, images, known


def source_rejections(row, families, docs, sources):
    reasons = []
    if row.get('parse_status') != 'ok' or row.get('eligibility', '').startswith('reject') or row.get('exclusion_reasons'):
        reasons.append('unsupported_or_inconsistent_source')
    if not row.get('image_path') or not (row.get('image_sha256') or row.get('image_git_blob_sha1')):
        reasons.append('missing_pinned_native_png')
    if not row.get('family') or not document(row) or not source_hash(row):
        reasons.append('missing_graph_or_lineage_identity')
    if row.get('family') in families:
        reasons.append('excluded_topology_family')
    if document(row) in docs:
        reasons.append('excluded_source_document_group')
    if source_hash(row) in sources:
        reasons.append('duplicate_source_content')
    return reasons


def select(plan, exposure, candidates, cache, *, offline=False):
    if len({r['id'] for r in candidates}) != len(candidates):
        raise ValueError('Inventory repeats a fully qualified sample ID')
    families, docs, sources, images, known = initial_exclusions(exposure)
    old_families, old_docs, old_sources = set(families), set(docs), set(sources)
    rank = lambda row: (priority(row), digest((plan['seed']+row['id']).encode()))
    pools = {group: sorted([r for r in candidates if r['group'] == group], key=rank) for group in plan['groups']}
    pointers = Counter()
    selected, audit, inventory_counts = [], [], {}
    for group, pool in pools.items():
        eligible = [r for r in pool if not source_rejections(r, old_families, old_docs, old_sources)]
        inventory_counts[group] = dict(total=len(pool), after_historical_source_exclusions=len(eligible),
            priorities=dict(Counter(plan['priority'][priority(r)] for r in eligible)))
    for batch in ('primary', 'reserve'):
        for group, quotas in plan['groups'].items():
            accepted = 0
            while accepted < quotas[batch] and pointers[group] < len(pools[group]):
                row = pools[group][pointers[group]]
                pointers[group] += 1
                reasons = source_rejections(row, families, docs, sources)
                result = dict(id=row['id'], batch=batch, group=group, priority=plan['priority'][priority(row)],
                              selection_hash=rank(row)[1], reasons=reasons)
                if reasons:
                    audit.append(result)
                    continue
                # Transport/identity errors abort the freeze. A transient network
                # problem must not choose a different test set on another run.
                content, relative = image_content(row, cache, offline)
                sha = digest(content)
                if sha in images:
                    result['reasons'].append('exact_native_image_duplicate')
                    audit.append(result)
                    continue
                try:
                    visual = fingerprints(content)
                except (OSError, ValueError) as exc:
                    result['reasons'].append('invalid_native_png')
                    result['error'] = str(exc)
                    audit.append(result)
                    continue
                nearest = closest_image(visual['phash256_rotations'], known)
                result['nearest_image'] = nearest
                if nearest and nearest['hamming_distance'] <= plan['perceptual_hash']['maximum_hamming_distance']:
                    result['reasons'].append('perceptually_near_duplicate')
                    audit.append(result)
                    continue
                record = deepcopy(row)
                record.update(batch=batch, group_index=accepted+1, selection_priority=result['priority'],
                    selection_hash=result['selection_hash'], image_url=native_url(row),
                    image_sha256=sha, image_cache_path=relative, image_fingerprints=visual,
                    role=('dashed_source_candidate' if row.get('dashed_edge_count', 0) else 'solid_control'),
                    original_png_crossings='pending_reference_annotation_before_method_unblinding')
                selected.append(record)
                families.add(row['family'])
                docs.add(document(row))
                sources.add(source_hash(row))
                images.add(sha)
                known.append((row['id'], visual['phash256_rotations']))
                result['accepted'] = True
                audit.append(result)
                accepted += 1
                print(f"{batch}/{group} {accepted}/{quotas[batch]} {row['id']}", flush=True)
    counts = {batch: {group: dict(planned=quota[batch], selected=sum(r['batch']==batch and r['group']==group for r in selected),
        roles=dict(Counter(r['role'] for r in selected if r['batch']==batch and r['group']==group)))
        for group, quota in plan['groups'].items()} for batch in ('primary', 'reserve')}
    return dict(schema_version=1, status='inputs_frozen_without_model_outputs',
        method_commit=plan['method_commit'], seed=plan['seed'], summary=counts,
        inventory_after_exposure=inventory_counts, samples=selected), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--exposure', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, nargs='+', required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    paths = [args.plan, args.exposure, *args.inventory, Path(__file__)]
    if len({p.name for p in paths}) != len(paths):
        raise ValueError('Selection inputs must have distinct filenames for hash provenance')
    hashes = {p.name: text_hash(p) for p in paths}
    rows = [r for p in args.inventory for r in read(p)['samples']]
    manifest, audit = select(read(args.plan), read(args.exposure), rows, args.cache, offline=args.offline)
    if hashes != {p.name: text_hash(p) for p in paths}:
        raise RuntimeError('Selection inputs or source changed during freeze')
    manifest['input_artifact_sha256_lf'] = hashes
    write(args.out/'test-manifest.json', manifest)
    write(args.out/'selection-audit.json', dict(input_artifact_sha256_lf=hashes, decisions=audit))
    print(json.dumps(manifest['summary']), flush=True)


if __name__ == '__main__':
    main()
