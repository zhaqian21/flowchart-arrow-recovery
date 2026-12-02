"""Frozen counterfactual diagrams for local endpoint hypothesis evaluation."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import resvg_py

from diagnose_recovery import read, write
from recover_arrows import recover
from recovery_inputs import load_inputs


VARIANTS = {'baseline': {}, 'recheck': {'endpoint_recheck': True}}
CONDITIONS = ('annotation', 'real_collinear', 'pale_frame', 'broken_frame',
              'no_continuation', 'parallel_distractor', 'crossing', 'duplicate_labels')


def documents(case):
    """Return PNG source SVG, imperfect prediction SVG and evaluator-only truth."""
    width, height = 720, 280
    rotation, shift = case['rotation'], case['shift']
    if rotation == 0:
        transform, canvas = f'translate({shift} 0)', (width, height)
        transform_point = lambda x, y: (x + shift, y)
    elif rotation == 90:
        transform, canvas = f'translate({height} 0) rotate(90) translate({shift} 0)', (height, width)
        transform_point = lambda x, y: (height-y, x+shift)
    elif rotation == 180:
        transform, canvas = f'translate({width} {height}) rotate(180) translate({shift} 0)', (width, height)
        transform_point = lambda x, y: (width-x-shift, height-y)
    else:
        raise ValueError('Unsupported frozen rotation')
    color, stroke = case['color'], case['width']
    prefix = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas[0]}" height="{canvas[1]}" '
              f'viewBox="0 0 {canvas[0]} {canvas[1]}"><defs><marker id="tip" markerUnits="userSpaceOnUse" '
              f'markerWidth="9" markerHeight="7" refX="9" refY="3.5" orient="auto">'
              f'<path d="M0 0L9 3.5L0 7Z" fill="{color}"/></marker></defs>'
              f'<g transform="{transform}" font-family="{case["font_family"]}" font-size="{case["font_size"]}">')
    boxes = {'source': (40., 105., 96., 50.), 'target': (566., 105., 96., 50.),
             'middle': (220., 110., 68., 40.), 'north': (300., 15., 60., 30.),
             'south': (300., 215., 60., 30.)}
    kind = case['kind']
    real = kind in {'real_collinear', 'pale_frame', 'broken_frame'}
    labels = {'source': 'Origin', 'target': 'Target', 'middle': 'relay', 'north': 'North', 'south': 'South'}
    if kind == 'duplicate_labels':
        labels.update(source='Stage', target='Stage', middle='Stage')

    def outline(key, *, pale=False, broken=False):
        x, y, w, h = boxes[key]
        paint = '#c6cbd0' if pale else color
        attrs = f'fill="white" stroke="{paint}" stroke-width="1.2"'
        if broken:
            attrs += ' stroke-dasharray="14 7"'
        shape = case['shape']
        if shape == 'rect':
            return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {attrs}/>'
        if shape == 'ellipse':
            return f'<ellipse cx="{x+w/2}" cy="{y+h/2}" rx="{w/2}" ry="{h/2}" {attrs}/>'
        return f'<polygon points="{x},{y+h/2} {x+w/2},{y} {x+w},{y+h/2} {x+w/2},{y+h}" {attrs}/>'

    def label(key):
        x, y, w, h = boxes[key]
        baseline = 124 if key == 'middle' and not real else y+h/2+5
        return f'<text x="{x+w/2}" y="{baseline}" text-anchor="middle">{labels[key]}</text>'

    def line(x1, y1, x2, y2):
        return (f'<path d="M{x1} {y1}L{x2} {y2}" fill="none" stroke="{color}" '
                f'stroke-width="{stroke}" stroke-dasharray="{case["dash"]} {case["gap"]}" marker-end="url(#tip)"/>')

    def side(key, y, right):
        x, top, w, h = boxes[key]
        deviation = abs(y-(top+h/2))/(h/2)
        fraction = {'rect': 1., 'ellipse': math.sqrt(max(0, 1-deviation**2)), 'diamond': 1-deviation}[case['shape']]
        return x+w/2 + (1 if right else -1)*w/2*fraction

    outer = outline('source') + label('source') + outline('target') + label('target')
    expected, existing = [('source', 'target')], []
    original_middle = (outline('middle', pale=kind=='pale_frame', broken=kind=='broken_frame') if real else '') + label('middle')
    predicted_middle = outline('middle') + label('middle')
    if real:
        retained = line(136, 130, 220, 130)
        source_lines = retained + line(288, 130, 566, 130)
        prediction_lines = retained
        expected, existing = [('middle', 'target')], [('source', 'middle')]
    else:
        start = 288 if kind in {'no_continuation', 'parallel_distractor'} else 136
        source_lines, prediction_lines = line(start, 130, 566, 130), ''
        if kind in {'no_continuation', 'parallel_distractor'}:
            expected = []
    if kind == 'parallel_distractor':
        parallel = line(side('source', 118, True), 118, side('target', 118, False), 118)
        source_lines += parallel
        prediction_lines += parallel
        existing.append(('source', 'target'))
    if kind == 'crossing':
        outer += outline('north') + label('north') + outline('south') + label('south')
        crossing = line(330, 45, 330, 215)
        source_lines += crossing
        prediction_lines += crossing
        existing.append(('north', 'south'))
    source = prefix + outer + original_middle + source_lines + '</g></svg>'
    prediction = prefix + outer + predicted_middle + prediction_lines + '</g></svg>'
    anchors = {key: transform_point(x+w/2, y+h/2) for key, (x,y,w,h) in boxes.items()
               if key not in {'north','south'} or kind == 'crossing'}
    truth = dict(expected=expected, existing=existing, anchors=anchors, annotation_is_node=real)
    return source, prediction, truth


def method_hashes():
    names = ['recover_arrows', 'recovery_inputs', 'recovery_native', 'recovery_trace',
             'recovery_endpoints', 'recovery_guards', 'recovery_ownership', 'recovery_boundary', 'recovery_endpoint_recheck']
    # New module names may be extended while developing; every recovery_ module
    # present is included, so a helper cannot change without altering the hash.
    files = {Path(__file__).with_name(name+'.py') for name in names}
    files.update(Path(__file__).parent.glob('recovery_*.py'))
    return {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files) if p.exists()}


def semantic_nodes(inputs, truth):
    """Map parsed prediction IDs to evaluator geometry, never by OCR text."""
    mapped = {}
    for index, node in enumerate(inputs.nodes):
        center = np.asarray(inputs.to_svg(node.center))
        key, distance = min(((key, float(np.linalg.norm(center-np.asarray(point))))
                             for key, point in truth['anchors'].items()), key=lambda row: row[1])
        if distance > 3:
            raise ValueError('Predicted fixture node does not match an evaluator anchor')
        mapped[node.uid or f'node-{index}'] = key
    return mapped


def evaluate_case(case):
    source, prediction, truth = documents(case)
    png_bytes = resvg_py.svg_to_bytes(svg_string=source, zoom=case['native_zoom'], background='#ffffff')
    row = dict(id=case['id'], kind=case['kind'], expected=[list(p) for p in truth['expected']],
               input_sha256=hashlib.sha256(png_bytes).hexdigest(),
               prediction_sha256=hashlib.sha256(prediction.encode()).hexdigest(), variants={})
    with tempfile.TemporaryDirectory() as tmp:
        png, svg = Path(tmp)/'input.png', Path(tmp)/'prediction.svg'
        png.write_bytes(png_bytes)
        svg.write_text(prediction, encoding='utf8')
        mapped = semantic_nodes(load_inputs(png, svg), truth)
        for name, flags in VARIANTS.items():
            _, report = recover(png, svg, extraction='native', stroke_dedup=True, **flags)
            pairs = [(mapped.get(a.get('source_id'), 'unknown'), mapped.get(a.get('target_id'), 'unknown'))
                     for a in report['added']]
            counts, remaining = Counter(), Counter(truth['expected'])
            for pair in pairs:
                if remaining[pair]:
                    counts['correct'] += 1
                    remaining[pair] -= 1
                elif pair in truth['existing'] or pair in truth['expected']:
                    counts['duplicate'] += 1
                else:
                    counts['wrong'] += 1
            row['variants'][name] = dict(added=[list(p) for p in pairs],
                **{k: counts[k] for k in ('correct','wrong','duplicate')}, missed=sum(remaining.values()),
                pending=report['stages'].get('deferred_endpoints', 0),
                pending_duplicates=report['stages'].get('deferred_duplicates', 0),
                decisions=report.get('endpoint_decisions', []))
        before, after = row['variants']['baseline'], row['variants']['recheck']
        gained = max(0, after['correct']-before['correct'])
        removed_wrong = max(0, before['wrong']-after['wrong'])
        row['paired'] = dict(correct_lost=max(0,before['correct']-after['correct']),
                             correct_reattach=min(gained,removed_wrong),
                             suppressed_wrong=max(0,removed_wrong-gained),
                             new_wrong=max(0,after['wrong']-before['wrong']))
    return row


def summary(rows):
    totals = {v: {k: sum(r['variants'][v][k] for r in rows)
                   for k in ('correct','wrong','duplicate','missed','pending','pending_duplicates')}
              for v in VARIANTS}
    totals['paired'] = {k: sum(r['paired'][k] for r in rows)
                        for k in ('correct_lost','correct_reattach','suppressed_wrong','new_wrong')}
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    hashes, rows = method_hashes(), []
    generator_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for case in read(args.manifest)['cases']:
        rows.append(evaluate_case(case))
        print(case['id'], json.dumps(summary(rows)), flush=True)
    if hashes != method_hashes() or generator_hash != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise RuntimeError('Method or generator changed during evaluation')
    write(args.out, dict(scope='New synthetic counterfactual cases; no new real-output generalization claim.',
                         manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                         method_source_sha256=hashes, generator_source_sha256=generator_hash,
                         summary=summary(rows), samples=rows))


if __name__ == '__main__':
    main()
