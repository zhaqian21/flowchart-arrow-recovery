"""Independent paired controls for ownership of original raster dash strokes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import resvg_py

from diagnose_recovery import write
from recover_arrows import recover


VARIANTS = {"baseline": {}, "ownership": {"stroke_dedup": True}}
PAIR = ("Origin", "Destination")


def cases():
    """Fixed one-factor sweeps plus declared interactions, with paired truths."""
    base = dict(width=1.2, gap=24, offset=10, color="#333333")
    configs = [("center", base)]
    for key, values in (("width", (.8, 1.5)), ("gap", (0, 12)),
                        ("offset", (-10, 14)), ("color", ("#245d9b", "#973c45"))):
        configs.extend((f"{key}-{value}", dict(base, **{key: value})) for value in values)
    configs.extend((f"interaction-{i}", dict(width=w, gap=g, offset=o, color=c))
                   for i, (w, g, o, c) in enumerate(((.8, 0, -10, "#245d9b"),
                                                     (1.5, 12, 14, "#973c45"),
                                                     (.8, 24, 14, "#973c45"))))
    rows = [dict(id=name + "-" + kind, kind=kind, **params)
            for name, params in configs for kind in ("duplicate", "parallel")]
    for kind in ("reversed", "missing", "noise", "intact"):
        for color in ("#333333", "#245d9b"):
            rows.append(dict(id=kind + "-" + color[1:], kind=kind, **dict(base, color=color)))
    assert len(rows) == 32
    return rows


def documents(case):
    color, width = case["color"], case["width"]
    gap, offset = case["gap"], case["offset"]
    prefix = ('<svg xmlns="http://www.w3.org/2000/svg" width="650" height="170" '
              'viewBox="0 0 650 170"><defs><marker id="tip" markerUnits="userSpaceOnUse" '
              'markerWidth="9" markerHeight="7" refX="9" refY="3.5" orient="auto">'
              f'<path d="M0 0L9 3.5L0 7Z" fill="{color}"/></marker></defs>')
    nodes = ('<rect x="20" y="45" width="100" height="70" fill="white" stroke="#333"/>'
             '<rect x="530" y="45" width="100" height="70" fill="white" stroke="#333"/>'
             '<g font-size="16"><text x="30" y="85">Origin</text>'
             '<text x="538" y="85">Destination</text></g>')

    def line(y, start_gap=0, reverse=False):
        path = f"M530 {y}H{120+start_gap}" if reverse else f"M{120+start_gap} {y}H530"
        return (f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" '
                'stroke-dasharray="6 4" marker-end="url(#tip)"/>')

    kind = case["kind"]
    source = nodes + line(80)
    prediction = nodes + line(80 + offset, gap)
    expected = []
    existing = [PAIR]
    if kind == "parallel":
        source += line(80 + offset)
        expected = [PAIR]
    elif kind == "reversed":
        source += line(80 + offset, reverse=True)
        prediction = nodes + line(80 + offset, reverse=True)
        expected, existing = [PAIR], [PAIR[::-1]]
    elif kind == "missing":
        prediction = nodes
        expected, existing = [PAIR], []
    elif kind == "ambiguous":
        source = nodes + line(70) + line(100)
        prediction = nodes + line(85, gap)
        expected = [PAIR]
    elif kind == "noise":
        noise = ('<text x="220" y="99" font-size="12">process result</text>'
                 '<circle cx="390" cy="88" r="2" fill="#333"/>'
                 '<path d="M425 86l3 4m17 -4l-3 4" stroke="#333" stroke-width="1"/>')
        source += noise
        prediction += noise
    elif kind == "intact":
        source += line(80 + offset)
        prediction = source
        existing = [PAIR, PAIR]
    elif kind != "duplicate":
        raise ValueError(kind)
    return prefix + source + "</svg>", prefix + prediction + "</svg>", expected, existing


def evaluate_case(case):
    source, prediction, expected, existing = documents(case)
    source_png = resvg_py.svg_to_bytes(svg_string=source, zoom=3, background="#ffffff")
    row = dict(case, expected=[list(p) for p in expected], variants={},
               input_sha256=hashlib.sha256(source_png).hexdigest(),
               prediction_sha256=hashlib.sha256(prediction.encode()).hexdigest())
    with tempfile.TemporaryDirectory() as tmp:
        png, svg = Path(tmp) / "input.png", Path(tmp) / "prediction.svg"
        png.write_bytes(source_png)
        svg.write_text(prediction, encoding="utf-8")
        for name, flags in VARIANTS.items():
            _, report = recover(png, svg, extraction="native", **flags)
            output = [(a["source"], a["target"]) for a in report["added"]]
            remaining = Counter(expected)
            counts = dict(correct=0, duplicate=0, wrong=0)
            for pair in output:
                if remaining[pair]:
                    counts["correct"] += 1
                    remaining[pair] -= 1
                elif pair in existing or pair in expected:
                    counts["duplicate"] += 1
                else:
                    counts["wrong"] += 1
            row["variants"][name] = dict(counts, added=[list(p) for p in output],
                missed=sum(remaining.values()), deferred=report["stages"].get("deferred_duplicates", 0),
                decisions=report.get("stroke_decisions", []))
    return row


def summary(rows):
    result = {}
    for mode in VARIANTS:
        result[mode] = {key: sum(r["variants"][mode][key] for r in rows)
                        for key in ("correct", "missed", "wrong", "duplicate", "deferred")}
        result[mode].update(
            expected_additions=sum(len(r["expected"]) for r in rows),
            parallel_recovered=sum(r["variants"][mode]["correct"] for r in rows if r["kind"] == "parallel"),
            parallel_expected=sum(len(r["expected"]) for r in rows if r["kind"] == "parallel"),
            correct_lost=sum(max(0, r["variants"]["baseline"]["correct"] - r["variants"][mode]["correct"])
                             for r in rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for case in cases():
        rows.append(evaluate_case(case))
        print(case["id"], json.dumps({m: {k: v for k, v in rows[-1]["variants"][m].items()
                                         if k != "decisions"} for m in VARIANTS}), flush=True)
    sources = ("recover_arrows", "recovery_ownership", "recovery_trace", "recovery_native",
               "recovery_guards", "recovery_inputs", "recovery_endpoints")
    hashes = {n: hashlib.sha256(Path(__file__).with_name(n + ".py").read_bytes()).hexdigest()
              for n in sources if Path(__file__).with_name(n + ".py").exists()}
    write(args.out, dict(scope="Fixed independent one-factor and interaction controls; no dataset labels or coordinates.",
                        case_definition_sha256=hashlib.sha256(json.dumps(cases(), sort_keys=True).encode()).hexdigest(),
                        generator_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        method_source_sha256=hashes, summary=summary(rows), samples=rows))


if __name__ == "__main__":
    main()
