"""CPU regression of endpoint search against frozen PR #7 outputs.

The old manifests are exposed regression data, not a fresh holdout. Reference
identities are used only here, after recover() has produced its report.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import resvg_py

from benchmark_endpoints import documents, method_hashes, semantic_nodes
from diagnose_recovery import read, write
from recover_arrows import recover, atomic_write
from recovery_inputs import load_inputs


BASE = '19eb3af8ba1e918a6e69df6929b81791f50c940f'
ROOT = Path(__file__).resolve().parents[1]
FLAGS = dict(extraction='native', stroke_dedup=True, endpoint_recheck=True, endpoint_search=True)
METRICS = ('correct', 'wrong', 'duplicate', 'missed', 'pending', 'pending_duplicates')
EVALUATORS = ('benchmark_endpoint_search', 'benchmark_endpoints', 'benchmark_ownership',
              'benchmark_recovery', 'benchmark_native', 'screen_crossings', 'diagnose_recovery')
EVALUATOR_HASHES = {name: hashlib.sha256(Path(__file__).with_name(name+'.py').read_bytes()).hexdigest()
                    for name in EVALUATORS}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_digest_matches(data, expected):
    # Git may convert text between LF and CRLF on checkout. Only that byte
    # substitution is accepted; generated PNG/SVG inputs remain byte-exact.
    lf = data.replace(b'\r\n', b'\n')
    return expected in {digest(data), digest(lf), digest(lf.replace(b'\n', b'\r\n'))}


def baseline_data(path):
    """Reject changed baselines or source histories rather than silently compare."""
    relative = path.resolve().relative_to(ROOT).as_posix()
    frozen = subprocess.check_output(['git', 'show', f'{BASE}:{relative}'], cwd=ROOT)
    if path.read_bytes().replace(b'\r\n', b'\n') != frozen.replace(b'\r\n', b'\n'):
        raise ValueError('Baseline result differs from frozen PR #7: ' + relative)
    data = read(path)
    for name, expected in data['method_source_sha256'].items():
        source = subprocess.check_output(['git', 'show', f'{BASE}:tools/{name}.py'], cwd=ROOT)
        if not text_digest_matches(source, expected):
            raise ValueError('Recorded baseline source mismatch: ' + name)
    # IDs in saved decisions are meaningful only under the same parser.
    if not text_digest_matches((ROOT/'tools/recovery_inputs.py').read_bytes(), data['method_source_sha256']['recovery_inputs']):
        raise ValueError('Parser changed; recompute a paired baseline instead of reusing IDs')
    return data


def pair(identity, mapped):
    return (mapped.get(identity.get('source_id'), 'unknown'),
            mapped.get(identity.get('target_id'), 'unknown'))


def raw_pair(identity):
    return identity.get('source_id'), identity.get('target_id')


def replacement_key(decision):
    points = decision.get('replacement_points_svg')
    if not points:
        return None
    path = 'M' + ' L'.join(f'{x:.3f},{y:.3f}' for x, y in points)
    return (*raw_pair(decision.get('after', {})), digest(path.encode()))


def added_reattachments(variant, expected, mapped):
    """Count each actual correct output at most once, never a selected hypothesis."""
    available = Counter(map(tuple, variant['added'])) & Counter(expected)
    paths = Counter((*raw_pair(a), a['path_sha256']) for a in variant.get('output_paths', []))
    result = Counter()
    for decision in variant['decisions']:
        if decision.get('action') != 'reattach' or decision.get('final_outcome') != 'added':
            continue
        after = pair(decision.get('after', {}), mapped)
        path = replacement_key(decision)
        if raw_pair(decision.get('before', {})) == raw_pair(decision.get('after', {})):
            continue
        if available[after] and paths[path]:
            result[after] += 1
            available[after] -= 1
            paths[path] -= 1
    return result


def score_synthetic(report, truth, mapped):
    added = [pair(a, mapped) for a in report['added']]
    counts, remaining = Counter(), Counter(map(tuple, truth['expected']))
    existing = set(map(tuple, truth['existing']))
    expected = set(map(tuple, truth['expected']))
    for endpoints in added:
        if remaining[endpoints]:
            counts['correct'] += 1
            remaining[endpoints] -= 1
        elif endpoints in existing or endpoints in expected:
            counts['duplicate'] += 1
        else:
            counts['wrong'] += 1
    return dict(added=[list(p) for p in added], **{k: counts[k] for k in ('correct', 'wrong', 'duplicate')},
                output_paths=[dict(source_id=a['source_id'], target_id=a['target_id'],
                                   path_sha256=digest(a['d'].encode())) for a in report['added']],
                missed=sum(remaining.values()), pending=report['stages'].get('deferred_endpoints', 0),
                pending_duplicates=report['stages'].get('deferred_duplicates', 0),
                decisions=report.get('endpoint_decisions', []))


def paired_synthetic(before, after, expected, mapped):
    expected = Counter(map(tuple, expected))
    old_correct = Counter(map(tuple, before['added'])) & expected
    new_correct = Counter(map(tuple, after['added'])) & expected
    gained = new_correct - old_correct
    actual = added_reattachments(after, expected.elements(), mapped)
    new_actual = actual & gained
    opportunities, restored, seen = [], Counter(), set()
    for old in before['decisions']:
        if old.get('final_outcome') != 'deferred_endpoint':
            continue
        if old.get('target_evidence', {}).get('status') != 'supported':
            continue
        old_ids = raw_pair(old['before'])
        current = [d for d in after['decisions'] if raw_pair(d['before']) == old_ids]
        # This diagnostic measures source-identity search with an established
        # target, not all possible missing arrows in the diagram.
        for correct in (expected - old_correct):
            key = old_ids, correct
            if pair(old['before'], mapped)[1] != correct[1] or key in seen:
                continue
            seen.add(key)
            alternatives = [a for d in current for a in d.get('alternatives', [])]
            found = any(pair(a, mapped) == correct for a in alternatives)
            accepted = any(pair(a, mapped) == correct and a.get('accepted', False) for a in alternatives)
            emitted = any(d.get('final_outcome') == 'added' and d.get('action') == 'reattach'
                          and pair(d.get('after', {}), mapped) == correct for d in current)
            emitted = bool(emitted and restored[correct] < new_actual[correct])
            restored[correct] += int(emitted)
            opportunities.append(dict(before=old['before'], expected=list(correct),
                alternatives=len(alternatives), correct_endpoint_found=found,
                correct_endpoint_accepted=accepted, correct_reattach_added=emitted))
    old_wrong = max(0, before['wrong'] - after['wrong'])
    return dict(correct_gained=sum(gained.values()), correct_lost=sum((old_correct-new_correct).values()),
                correct_reattach_total=sum(actual.values()), new_correct_reattach=sum(new_actual.values()),
                recovered_from_prior_pending=sum(restored.values()),
                suppressed_wrong=max(0, old_wrong-sum(new_actual.values())),
                new_wrong=max(0, after['wrong']-before['wrong']),
                candidate_opportunities=len(opportunities),
                correct_endpoint_candidates=sum(p['correct_endpoint_found'] for p in opportunities),
                candidate_details=opportunities)


def sum_rows(rows):
    totals = {v: {k: sum(r['variants'][v][k] for r in rows) for k in METRICS}
              for v in ('pr7', 'search')}
    names = ('correct_gained', 'correct_lost', 'correct_reattach_total', 'new_correct_reattach',
             'recovered_from_prior_pending', 'suppressed_wrong', 'new_wrong',
             'candidate_opportunities', 'correct_endpoint_candidates')
    totals['paired'] = {k: sum(r['paired'][k] for r in rows) for k in names}
    return totals


def synthetic(args):
    baseline = baseline_data(args.baseline)
    if not text_digest_matches(args.manifest.read_bytes(), baseline['manifest_sha256']):
        raise ValueError('Manifest differs from PR #7')
    if not text_digest_matches((ROOT/'tools/benchmark_endpoints.py').read_bytes(), baseline['generator_source_sha256']):
        raise ValueError('Original fixture generator changed')
    prior = {r['id']: r for r in baseline['samples']}
    cases = read(args.manifest)['cases']
    if set(prior) != {c['id'] for c in cases} or len(cases) != len(prior):
        raise ValueError('Run every original condition exactly once')
    rows, hashes = [], method_hashes()
    for case in cases:
        old = prior[case['id']]
        source, prediction, truth = documents(case)
        png_bytes = resvg_py.svg_to_bytes(svg_string=source, zoom=case['native_zoom'], background='#ffffff')
        if digest(png_bytes) != old['input_sha256'] or digest(prediction.encode()) != old['prediction_sha256']:
            raise ValueError('Fixture bytes differ from PR #7: ' + case['id'])
        with tempfile.TemporaryDirectory() as tmp:
            png, svg = Path(tmp)/'input.png', Path(tmp)/'prediction.svg'
            png.write_bytes(png_bytes)
            svg.write_text(prediction, encoding='utf8')
            mapped = semantic_nodes(load_inputs(png, svg), truth)
            _, report = recover(png, svg, **FLAGS)
        current = score_synthetic(report, truth, mapped)
        row = dict(id=case['id'], kind=case['kind'], expected=truth['expected'],
                   input_sha256=old['input_sha256'], prediction_sha256=old['prediction_sha256'],
                   variants=dict(pr7=old['variants']['recheck'], search=current))
        row['paired'] = paired_synthetic(row['variants']['pr7'], current, truth['expected'], mapped)
        rows.append(row)
        print(case['id'], json.dumps(row['paired']), flush=True)
    finish(args.out, hashes, dict(scope='Previously exposed synthetic regression, not a new holdout.',
        baseline_commit=BASE, baseline_sha256=digest(args.baseline.read_bytes()),
        manifest_sha256=digest(args.manifest.read_bytes()),
        generator_source_sha256=baseline['generator_source_sha256'], summary=sum_rows(rows), samples=rows))


def finish(path, hashes, result):
    if method_hashes() != hashes:
        raise RuntimeError('Method changed during evaluation')
    result['method_source_sha256'] = hashes
    current = {name: digest(Path(__file__).with_name(name+'.py').read_bytes()) for name in EVALUATORS}
    if current != EVALUATOR_HASHES:
        raise RuntimeError('Evaluator or generator changed during evaluation')
    result['evaluator_source_sha256'] = EVALUATOR_HASHES
    write(path, result)


def adjudicated_additions(arrows, known, judged):
    """A second path for the same reference edge is a duplicate, not a recovery."""
    additions, seen = [], set()
    for arrow in arrows:
        sha = digest(arrow['d'].encode())
        annotation = judged.get(sha, known.get(sha, {}))
        status = annotation.get('status', 'unadjudicated')
        if status not in {'correct_new', 'wrong', 'duplicate', 'unadjudicated'}:
            raise ValueError('Invalid spatial adjudication status')
        ref, note = annotation.get('reference_edge'), annotation.get('note', 'New path requires spatial review.')
        if status == 'correct_new':
            if ref is None:
                raise ValueError('A correct real path requires a reference edge identity')
            if ref in seen:
                status, note = 'duplicate', 'Second output for an already recovered reference edge. ' + note
            seen.add(ref)
        additions.append(dict(source_id=arrow['source_id'], target_id=arrow['target_id'],
                              path_sha256=sha, status=status, reference_edge=ref, note=note))
    return additions


def real(args):
    """Run once; rerun --score-only after adjudicating new output paths."""
    baseline = baseline_data(args.baseline)
    adjudications = read(args.adjudication) if args.adjudication else []
    judged = {(a['source'], a['path_sha256']): a for a in adjudications}
    hashes, rows = method_hashes(), []
    for old in baseline['samples']:
        source = old['source']
        png, svg = args.archive/'images'/(source+'.png'), args.archive/'predictions'/(source+'.svg')
        if digest(png.read_bytes()) != old['input_sha256'] or digest(svg.read_bytes()) != old['prediction_sha256']:
            raise ValueError('Archived input differs from PR #7: ' + source)
        stem = args.out/(source+'-search')
        if args.score_only:
            report = read(stem.with_suffix('.json'))
            if report.get('evaluation_method_source_sha256') != hashes:
                raise ValueError('Saved report method differs from current source')
        else:
            result, report = recover(png, svg, trace_geometry=True, **FLAGS)
            report['evaluation_method_source_sha256'] = hashes
            atomic_write(stem.with_suffix('.svg'), result)
            write(stem.with_suffix('.json'), report)
        if report['input_sha256'] != old['input_sha256'] or report['prediction_sha256'] != old['prediction_sha256']:
            raise ValueError('Saved report inputs differ from baseline')
        if any(report.get(k) != v for k, v in FLAGS.items()):
            raise ValueError('Saved report did not enable the required endpoint search configuration')
        known = {a['path_sha256']: a for v in old['variants'].values() for a in v['added']}
        additions = adjudicated_additions(report['added'], known,
                                          {sha: row for (name, sha), row in judged.items() if name == source})
        prior = old['variants']['recheck']
        prior_correct = Counter(a['reference_edge'] for a in prior['added'] if a['status'] == 'correct_new')
        current_correct = Counter(a['reference_edge'] for a in additions if a['status'] == 'correct_new')
        gained = current_correct-prior_correct
        actual = Counter()
        old_pending = {raw_pair(d['before']) for d in prior['decisions'] if d.get('final_outcome') == 'deferred_endpoint'}
        restored = Counter()
        available = {(*raw_pair(a), a['path_sha256']): a['reference_edge'] for a in additions if a['status'] == 'correct_new'}
        for decision in report['endpoint_decisions']:
            if decision.get('action') != 'reattach' or decision.get('final_outcome') != 'added':
                continue
            endpoints = raw_pair(decision.get('after', {}))
            path = replacement_key(decision)
            if path not in available or endpoints == raw_pair(decision['before']):
                continue
            ref = available.pop(path)
            actual[ref] += 1
            if raw_pair(decision['before']) in old_pending:
                restored[ref] += 1
        new_actual = actual & gained
        counts = Counter(a['status'] for a in additions)
        row = dict(source=source, input_sha256=old['input_sha256'], prediction_sha256=old['prediction_sha256'],
            variants=dict(pr7=prior, search=dict(added=additions,
                counts={k: counts[k] for k in ('correct_new', 'wrong', 'duplicate', 'unadjudicated')},
                pending=report['stages']['deferred_endpoints'], pending_duplicates=report['stages']['deferred_duplicates'],
                decisions=report['endpoint_decisions'])),
            paired=dict(correct_gained=sum(gained.values()), correct_lost=sum((prior_correct-current_correct).values()),
                correct_reattach_total=sum(actual.values()), new_correct_reattach=sum(new_actual.values()),
                recovered_from_prior_pending=sum((restored & new_actual).values()),
                new_wrong=max(0, counts['wrong']-prior['counts']['wrong'])),
            requires_adjudication=bool(counts['unadjudicated']))
        rows.append(row)
        print(source, row['variants']['search']['counts'], row['paired'], flush=True)
    summary = {v: {k: sum(r['variants'][v]['counts'].get(k, 0) for r in rows)
                   for k in ('correct_new', 'wrong', 'duplicate', 'unadjudicated')} for v in ('pr7', 'search')}
    for v in summary:
        summary[v].update({k: sum(r['variants'][v].get(k, 0) for r in rows) for k in ('pending', 'pending_duplicates')})
    summary['paired'] = {k: sum(r['paired'][k] for r in rows) for k in rows[0]['paired']}
    finish(args.out/'summary.json', hashes, dict(scope='Previously exposed real-output regression; new paths require spatial review.',
        baseline_commit=BASE, baseline_sha256=digest(args.baseline.read_bytes()),
        adjudication_sha256=digest(args.adjudication.read_bytes()) if args.adjudication else None,
        summary=summary, samples=rows))


def regression(args):
    # Reuse the established deleted/intact generator without changing its inputs.
    import benchmark_ownership as benchmark
    baseline = baseline_data(args.baseline)
    if not text_digest_matches(args.manifest.read_bytes(), baseline['manifest_sha256']):
        raise ValueError('Graphviz manifest changed')
    prior = {r['source']: r for r in baseline['samples']}
    cases = read(args.manifest)
    if isinstance(cases, dict):
        cases = cases['samples']
    if set(prior) != {c['source'] for c in cases} or len(prior) != len(cases):
        raise ValueError('Run every original Graphviz condition exactly once')
    benchmark.VARIANTS = {'search': dict(stroke_dedup=True, endpoint_recheck=True, endpoint_search=True)}
    benchmark.pending_count = lambda r: r['stages'].get('deferred_duplicates', 0) + r['stages'].get('deferred_endpoints', 0)
    hashes, rows = method_hashes(), []
    for case in cases:
        current = benchmark.evaluate_case(case, args.screening)
        old = prior[case['source']]
        if current['input_sha256'] != old['input_sha256'] or current['layout_sha256'] != old['layout_sha256']:
            raise ValueError('Graphviz source differs from baseline')
        for condition in ('deleted', 'intact'):
            if current['search'][condition]['prediction_sha256'] != old['recheck'][condition]['prediction_sha256']:
                raise ValueError('Graphviz prediction differs from baseline')
        current['pr7'] = old['recheck']
        rows.append(current)
        print(case['source'], current['search']['deleted'], flush=True)
    totals = {v: dict(correct=sum(r[v]['deleted']['correct'] for r in rows),
                      reaches_both_nodes=sum(r[v]['deleted']['reaches_both_nodes'] for r in rows),
                      **{k: sum(r[v][c][k] for r in rows for c in ('deleted', 'intact'))
                         for k in ('wrong', 'duplicate', 'pending')}) for v in ('pr7', 'search')}
    totals['paired'] = dict(correct_lost=sum(max(0, r['pr7']['deleted']['correct']-r['search']['deleted']['correct']) for r in rows),
                          correct_gained=sum(max(0, r['search']['deleted']['correct']-r['pr7']['deleted']['correct']) for r in rows))
    finish(args.out, hashes, dict(scope='Previously exposed eight-diagram deleted/intact regression.',
        baseline_commit=BASE, baseline_sha256=digest(args.baseline.read_bytes()),
        manifest_sha256=digest(args.manifest.read_bytes()), summary=totals, samples=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    synth = commands.add_parser('synthetic')
    synth.add_argument('manifest', type=Path)
    real_parser = commands.add_parser('real')
    real_parser.add_argument('archive', type=Path)
    real_parser.add_argument('--score-only', action='store_true')
    real_parser.add_argument('--adjudication', type=Path)
    reg = commands.add_parser('regression')
    reg.add_argument('screening', type=Path)
    reg.add_argument('manifest', type=Path)
    for sub in (synth, real_parser, reg):
        sub.add_argument('--baseline', type=Path, required=True)
        sub.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    globals()[args.action](args)


if __name__ == '__main__':
    main()
