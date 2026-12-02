"""Stage the annotated primary or activated reserve inputs, then run their write-once GPU jobs in sequence."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from archive_generation import file_hash, job_lock, prepare, run_one, seal_interrupted, text_hash


LOCK = '894c9b8fb9cf8b2d102656932a28549898441120221168521f331ed3e4e55998'
QUOTAS = {'graphviz': 20, 'mermaid': 10, 'plantuml': 10, 'flowvqa': 20}
STATES = {'success', 'cancelled', 'truncated', 'incomplete_svg', 'invalid_svg', 'error', 'interrupted'}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def require(value, reason):
    if not value:
        raise ValueError(reason)


def inside(directory, name):
    path = (directory/name).resolve()
    if directory.resolve() not in path.parents:
        raise ValueError('Referenced file outside directory: '+str(name))
    return path


def inputs(folder, receipt_path, preflight_path, batch='primary'):
    require(batch in ('primary', 'reserve'), 'Unknown batch')
    require(text_hash(folder/'freeze-lock.json') == LOCK, 'Unknown freeze lock')
    locked = read(folder/'freeze-lock.json')['artifacts_sha256_lf']
    for name in ('test-manifest.json', 'generation-config.json'):
        require(text_hash(folder/name) == locked['experiments/independent-validation/'+name],
                'Frozen artifact changed: '+name)
    selected = [r for r in read(folder/'test-manifest.json')['samples'] if r['batch'] == batch]
    require(Counter(r['group'] for r in selected) == QUOTAS, 'Unexpected batch quotas')
    receipt = read(receipt_path)
    require(receipt['batch'] == batch and receipt['manifest_sha256_lf'] == text_hash(folder/'test-manifest.json'),
            'Reference receipt is for a different batch')
    evidence = {r['id']:r for r in receipt['samples']}
    require(len(evidence) == len(receipt['samples']) == len(selected) and
            set(evidence) == {r['id'] for r in selected}, 'Reference annotations missing, duplicated, or outside batch')
    for row in selected:
        entry = evidence[row['id']]
        require(entry['status'] == 'complete' and entry['image_sha256'] == row['image_sha256'],
                'Reference annotation pending or wrong image: '+row['id'])
        annotation = inside(receipt_path.parent, entry['annotation_path'])
        require(annotation.stat().st_size and file_hash(annotation) == entry['annotation_sha256'],
                'Reference annotation file differs: '+row['id'])
    preflight = read(preflight_path)
    require(preflight['archive_layer_sha256_lf'] == text_hash(Path(__file__).with_name('archive_generation.py')),
            'Archive implementation differs from development playback')
    require({x['case']:x['state'] for x in preflight['cases']} ==
            {x:('success' if x=='normalized' else x) for x in
             ('success','normalized','invalid_svg','incomplete_svg','truncated','cancelled','error','interrupted')},
            'Development preflight incomplete')
    return selected, evidence


def stage(cache, receipt, destination, batch='primary'):
    root = Path(__file__).resolve().parents[1]
    folder = root/'experiments/independent-validation'
    preflight = root/'experiments/independent-execution/archive-preflight.json'
    rows, evidence = inputs(folder, receipt, preflight, batch)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp)/'bundle'
        annotations = bundle/'annotations'
        annotations.mkdir(parents=True)
        shutil.copyfile(receipt, annotations/(batch+'-receipt.json'))
        if batch == 'reserve':
            shutil.copyfile(root/'experiments/primary-results/primary-baseline/reserve-decision.json', bundle/'reserve-decision.json')
            shutil.copyfile(root/'experiments/independent-execution/primary-batch-registration.json', bundle/'primary-registration.json')
        for entry in evidence.values():
            original = inside(receipt.parent, entry['annotation_path'])
            target = inside(annotations, entry['annotation_path'])
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(original, target)
        for name in ('generation-config.json','test-manifest.json','freeze-lock.json'):
            shutil.copyfile(folder/name, bundle/name)
        for name in ('archive_generation.py','run_primary_batch.py'):
            shutil.copyfile(Path(__file__).with_name(name), bundle/name)
        shutil.copyfile(preflight, bundle/preflight.name)
        (bundle/'images').mkdir()
        for row in rows:
            shutil.copyfile(inside(cache,row['image_cache_path']), bundle/'images'/(row['image_sha256']+'.png'))
        check_bundle(bundle, batch)
        bundle.rename(destination)
    return len(rows)


def check_bundle(bundle, batch='primary'):
    if batch == 'reserve':
        gate = bundle/'reserve-decision.json'
        registration = bundle/'primary-registration.json'
        require(text_hash(gate) == '0e007d44f5393ece7c796d67dfb746d1824e92496f309bc85109d4286cffd021'
                and read(gate)['activate_reserve'], 'Expected the recorded reserve activation')
        require(text_hash(registration) == '1ec897768ccfd07a4ab4854224333a16d11f652083d4ca244dfe0330ae855426',
                'Primary runtime registration changed')
    rows, _ = inputs(bundle, bundle/'annotations'/(batch+'-receipt.json'), bundle/'archive-preflight.json', batch)
    expected = {row['image_sha256']+'.png' for row in rows}
    require({p.name for p in (bundle/'images').iterdir()} == expected, 'Image payload differs from primary batch')
    for name in expected:
        require(file_hash(bundle/'images'/name) == name[:-4], 'Image hash differs: '+name)
    return rows


def cached(folder, row, runtime, tokenizer):
    status = folder/'status.json'
    require(status.is_file(), 'Existing job directory lacks status; reconcile before continuing: '+str(folder))
    record = read(status)
    require((record['sample_id'], record['input_sha256'], record['runtime']) ==
            (row['id'], row['image_sha256'], runtime), 'Previously recorded job identity or runtime changed')
    if record['state'] == 'running':
        record = seal_interrupted(folder, tokenizer)
    require(record['state'] in STATES, 'Unresolved archive state: '+record['state'])
    hashes = record['sha256']
    needed = {'tokens.jsonl','raw-decoded.txt','raw-output.txt'}
    require(needed.issubset(hashes) and ('result.svg' in hashes or record['state'] != 'success'),
            'Incomplete archived result')
    for name, sha in hashes.items():
        require(file_hash(inside(folder, name)) == sha, 'Archived file changed: '+name)
    return record


def run(bundle, studio, batch='primary'):
    rows = check_bundle(bundle, batch)
    engine, runtime = prepare(studio, bundle/'generation-config.json')
    require('4090' in runtime['gpu'], 'Expected the deployment RTX 4090')
    namespace = 'independent-validation'
    if batch == 'reserve':
        require(runtime == read(bundle/'primary-registration.json')['runtime'], 'Reserve runtime differs from primary')
        namespace = 'independent-validation-reserve'
    jobs = studio.resolve().parent/'outputs'/namespace/LOCK
    jobs.mkdir(parents=True, exist_ok=True)
    with job_lock(jobs):
        registration = dict(freeze_lock_sha256_lf=LOCK, runtime=runtime,
                            annotation_receipt_sha256=file_hash(bundle/'annotations'/(batch+'-receipt.json')),
                            runner_sha256_lf=text_hash(Path(__file__)),
                            archive_preflight_sha256_lf=text_hash(bundle/'archive-preflight.json'))
        if batch == 'reserve':
            registration.update(batch=batch, gate_sha256_lf=text_hash(bundle/'reserve-decision.json'))
        path = jobs/'batch.json'
        if path.exists():
            require(read(path) == registration, 'Registered batch runtime, inputs or annotations changed')
        else:
            with path.open('x', encoding='utf8') as stream:
                json.dump(registration, stream, indent=2)
        tokenizer, _ = engine.load_engine()
        counts = Counter()
        for row in rows:
            job = jobs/hashlib.sha256(row['id'].encode('utf8')).hexdigest()
            reused = job.exists()
            if reused:
                record = cached(job, row, runtime, tokenizer)
            else:
                sha = row['image_sha256']
                record = run_one(engine, runtime, bundle/'images'/(sha+'.png'), row['id'], sha, job)
            state = record['state']
            print(json.dumps(dict(sample=row['id'], job=job.name, state=state,
                                  tokens=record['output_tokens'], cached=reused)), flush=True)
            counts[state] += 1
            require(state != 'archive_error', 'Archive failure; see '+str(job))
            if not reused and (state == 'cancelled' or (state == 'error' and record['output_tokens'] == 0)):
                raise RuntimeError('Batch stopped on cancellation or pre-token failure; see '+str(job))
        print(json.dumps(dict(jobs=str(jobs), counts=counts, total=len(rows))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    staging = sub.add_parser('stage')
    for name in ('cache','receipt','bundle'):
        staging.add_argument('--'+name, required=True, type=Path)
    for name in ('check','run'):
        action = sub.add_parser(name)
        action.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent)
        if name == 'run':
            action.add_argument('--studio-dir', type=Path, required=True)
    for action in sub.choices.values():
        action.add_argument('--batch', choices=('primary', 'reserve'), default='primary')
    args = parser.parse_args()
    if args.command == 'stage':
        print(json.dumps(dict(staged=stage(args.cache,args.receipt,args.bundle,args.batch), bundle=str(args.bundle))))
    elif args.command == 'check':
        print(json.dumps(dict(verified=len(check_bundle(args.bundle,args.batch)))))
    else:
        run(args.bundle,args.studio_dir,args.batch)


if __name__ == '__main__':
    main()
