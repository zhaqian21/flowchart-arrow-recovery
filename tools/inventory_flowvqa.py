"""Inventory original FlowVQA test diagrams without reading model predictions.

Downloads one pinned metadata JSON and Git tree, not the PNG collection. PNG
bytes are bound by their Git blob IDs until the selected-input freeze downloads
and records SHA-256 hashes. No new rendering or model inference is performed.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from validation_graphs import parse_mermaid_graph


REVISION = '528cb599fd76736ee065da5b7104d70de8726865'
REPOSITORY = 'flowvqa/flowvqa'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def document_key(row):
    """Group original documents, not QA items or alternate diagram directions."""
    if row.get('url'):
        url = urlsplit(row['url'])
        normalized = urlunsplit((url.scheme.lower(), url.netloc.lower(), url.path.rstrip('/'), '', ''))
        return 'url:' + normalized
    if row.get('title'):
        title = ' '.join(row['title'].casefold().split())
        # WikiHow methods can share an article with numbered title suffixes
        # (e.g. the same title ending in 2 and 3). Conservatively group them.
        if row.get('key', '').startswith('wiki'):
            title = re.sub(r'\d+$', '', title).rstrip()
        return 'flowvqa-title:' + digest(title.encode())
    content = row.get('code') or row.get('text')
    if content:
        return 'flowvqa-content:' + digest(' '.join(content.split()).encode())
    raise ValueError('No underlying document identity')


def fetch(url, destination):
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        request = Request(url, headers={'User-Agent': 'flowchart-arrow-recovery-inventory'})
        destination.write_bytes(urlopen(request, timeout=60).read())
    return destination.read_bytes()


def inventory(cache, revision):
    if not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('Use an immutable 40-character Git commit')
    # A different revision never inherits a previous tree/image membership.
    cache = cache/revision
    cache.mkdir(parents=True, exist_ok=True)
    metadata_url = f'https://raw.githubusercontent.com/{REPOSITORY}/{revision}/Data/test_full.json'
    metadata_path, tree_path = cache/'test_full.json', cache/'tree.json'
    raw = fetch(metadata_url, metadata_path)
    if not tree_path.exists():
        endpoint = f'repos/{REPOSITORY}/git/trees/{revision}?recursive=1'
        # gh uses the existing connection locally, without putting credentials
        # in generated files. The unauthenticated Git API may be rate limited.
        try:
            tree_path.write_bytes(subprocess.check_output(['gh', 'api', endpoint]))
        except (FileNotFoundError, subprocess.CalledProcessError):
            fetch('https://api.github.com/'+endpoint, tree_path)
    tree_raw = tree_path.read_bytes()
    tree = json.loads(tree_raw.decode('utf-8-sig'))
    if tree.get('truncated'):
        raise ValueError('Git tree is truncated; cannot prove image membership')
    objects = {entry['path']: entry for entry in tree['tree'] if entry['type'] == 'blob'}
    metadata_object = objects.get('Data/test_full.json')
    git_blob = hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if not metadata_object or metadata_object['sha'] != git_blob:
        raise ValueError('Cached metadata does not match pinned Git tree')
    diagrams = json.loads(raw)
    rows = []
    for key, original in sorted(diagrams.items()):
        if key != original['key']:
            raise ValueError('Diagram key differs from metadata identity')
        script = original['mermaid']
        image_path = f'Data/A. Main Set Flowchart Images/{key}.png'
        image = objects.get(image_path)
        row = dict(id='flowvqa:test:'+key, dataset='flowvqa/flowvqa', revision=revision,
                   split='test', group='flowvqa', source_key='Data/test_full.json#'+key,
                   diagram_key=key, script_sha256=digest(script.encode('utf-8')),
                   metadata_sha256=digest(raw), metadata_url=metadata_url,
                   image_path=image_path, image_url=f'https://raw.githubusercontent.com/{REPOSITORY}/{revision}/'+quote(image_path),
                   image_git_blob_sha1=image['sha'] if image else None,
                   image_bytes=image['size'] if image else None,
                   orig_document_key=document_key(original),
                   content_sha256=digest((original.get('code') or original.get('text') or '').encode()),
                   source_kind=re.sub(r'\d+$', '', key), qa_count=len(original.get('qa', {})),
                   image_variant='original_top_down', parse_status='ok', exclusion_reasons=[])
        try:
            row['graph'] = parse_mermaid_graph(script)
            row['family'] = row['graph']['family']
            row['dashed_edge_count'] = row['graph']['dashed_edge_count']
            row['source_features'] = dict(node_count=row['graph']['node_count'],
                edge_count=row['graph']['edge_count'], dashed_edge_count=row['dashed_edge_count'],
                crossing_status='not_annotated_in_source_metadata')
            row['suggested_role'] = 'dashed_source_candidate' if row['dashed_edge_count'] else 'solid_external_control'
        except ValueError as exc:
            row.update(parse_status='unsupported', parse_error=str(exc), family=None, dashed_edge_count=None)
            row['exclusion_reasons'].append('unsupported_source_syntax')
        if image is None:
            row['exclusion_reasons'].append('original_image_missing')
        rows.append(row)
    valid = [r for r in rows if not r['exclusion_reasons']]
    return dict(schema_version=1, repository=REPOSITORY, revision=revision,
        inventory_scope='All original test diagrams; QA items and bottom-top variants are not independent samples.',
        source_files=dict(metadata=dict(url=metadata_url, sha256=digest(raw), git_blob_sha1=git_blob),
                          tree=dict(url=f'https://api.github.com/repos/{REPOSITORY}/git/trees/{revision}?recursive=1', sha256=digest(tree_raw))),
        parser_source_sha256=digest(Path(__file__).with_name('validation_graphs.py').read_bytes()),
        inventory_source_sha256=digest(Path(__file__).read_bytes()),
        summary=dict(diagrams=len(rows), qa_items=sum(r['qa_count'] for r in rows),
            original_image_present=sum(r['image_git_blob_sha1'] is not None for r in rows),
            parsed=sum(r['parse_status']=='ok' for r in rows), eligible_before_exposure_and_similarity=len(valid),
            topology_families=len({r['family'] for r in valid}), document_groups=len({r['orig_document_key'] for r in valid}),
            diagrams_with_dashed_edges=sum(r['dashed_edge_count']>0 for r in valid),
            dashed_edges=sum(r['dashed_edge_count'] for r in valid),
            source_kinds=dict(Counter(r['source_kind'] for r in rows))),
        limitations=['Only source syntax is inventoried; original PNG crossings and visibility require separate annotation.',
                    'Image SHA-256 and perceptual similarity are not inferred from Git blob IDs; selected PNGs must be downloaded before input freeze.',
                    'A source-dashed count below the external quota must be reported as a shortfall; solid diagrams are external controls, not dashed recovery opportunities.',
                    'No model output, recovery result, QA answer, or success score is used for inventory or selection.'],
        samples=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.cache, args.revision)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Keep complete graph evidence while making one sample one reviewable row.
    rows = result.pop('samples')
    header = json.dumps(result, ensure_ascii=False, indent=2)[:-2]
    args.out.write_text(header+',\n  "samples": [\n'+',\n'.join(
        '    '+json.dumps(row, ensure_ascii=False, separators=(',', ':')) for row in rows)
        +'\n  ]\n}\n', encoding='utf-8')
    print(json.dumps(result['summary']))


if __name__ == '__main__':
    main()
