"""Generate independent annotation, port-gap and true-parallel controls."""
import argparse
from collections import Counter
from pathlib import Path
import tempfile

import resvg_py

from benchmark_guards import VARIANTS
from diagnose_recovery import write
from recover_arrows import recover


def documents(kind, font, gap, width):
    prefix = ('<svg xmlns="http://www.w3.org/2000/svg" width="650" height="170" viewBox="0 0 650 170">'
              '<defs><marker id="tip" markerUnits="userSpaceOnUse" viewBox="0 0 6 4" '
              'markerWidth="9" markerHeight="7" refX="6" refY="2" orient="auto">'
              '<path d="M0 0L6 2L0 4Z" fill="#222"/></marker></defs>')
    nodes = ('<rect x="20" y="60" width="80" height="50" fill="white" stroke="#222"/>'
             '<rect x="500" y="60" width="120" height="50" fill="white" stroke="#222"/>'
             '<g font-size="12"><text x="30" y="90">Source</text>'
             '<text x="510" y="90">Destination</text></g>')

    def line(y, start=100):
        return (f'<path d="M{start} {y}H500" fill="none" stroke="#222" '
                f'stroke-width="{width}" stroke-dasharray="4 2" marker-end="url(#tip)"/>')

    expected = [("Source", "Destination")]
    annotation = f'<text x="185" y="82" font-size="{font}">handling</text>'
    fake_box = (f'<rect x="180" y="{82-font}" width="{font*6}" height="{font+5}" '
                'fill="none" stroke="#222"/>')
    if kind == "annotation":
        source = nodes + annotation + line(85)
        prediction = nodes + fake_box + annotation
    elif kind == "port_gap":
        source = nodes + line(85)
        prediction = nodes + line(90, 100 + gap)
        expected = []
    elif kind == "parallel":
        source = nodes + line(80) + line(90)
        prediction = nodes + line(90)
    elif kind == "intact":
        source = nodes + line(80) + line(90)
        prediction = source
        expected = []
    else:
        raise ValueError(kind)
    return prefix + source + "</svg>", prefix + prediction + "</svg>", expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for font, gap, width in ((9, 14, .8), (13, 18, 1.2), (18, 22, 1.5)):
        for kind in ("annotation", "port_gap", "parallel", "intact"):
            source, prediction, expected = documents(kind, font, gap, width)
            row = dict(condition=kind, font=font, source_gap=gap, stroke_width=width,
                       expected=[list(pair) for pair in expected], variants={})
            with tempfile.TemporaryDirectory() as tmp:
                png, svg = Path(tmp) / "input.png", Path(tmp) / "prediction.svg"
                png.write_bytes(resvg_py.svg_to_bytes(svg_string=source, zoom=3, background="#ffffff"))
                svg.write_text(prediction, encoding="utf-8")
                for name, flags in VARIANTS.items():
                    _, report = recover(png, svg, extraction="native", **flags)
                    output = [(a["source"], a["target"]) for a in report["added"]]
                    hits = sum((Counter(output) & Counter(expected)).values())
                    wrong = sum(pair != ("Source", "Destination") for pair in output)
                    row["variants"][name] = dict(added=[list(pair) for pair in output],
                                                correct=hits, missed=len(expected)-hits,
                                                wrong=wrong, duplicate=len(output)-hits-wrong,
                                                false_additions=len(output)-hits)
            rows.append(row)
            print(kind, font, {v: row["variants"][v] for v in VARIANTS}, flush=True)
    summary = {v: {key: sum(r["variants"][v][key] for r in rows)
                   for key in ("correct", "missed", "wrong", "duplicate", "false_additions")} for v in VARIANTS}
    write(args.out, dict(scope="Independent parameterized controls, generated without dataset labels or coordinates.",
                         summary=summary, samples=rows))


if __name__ == "__main__":
    main()
