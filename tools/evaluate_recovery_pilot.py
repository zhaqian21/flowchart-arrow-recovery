"""Score saved repair reports against an existing manual crossing audit."""
import argparse
import json
from pathlib import Path

from crossing_geometry import flatten_svg_path, proper_crossings


def score(baseline, reports):
    scores = []
    for sample in baseline["samples"]:
        report = json.loads((reports / Path(sample["image"]).with_suffix(".json")).read_text(encoding="utf-8"))
        if (sample["image_sha256"], sample["prediction_sha256"]) != (report["input_sha256"], report["prediction_sha256"]):
            raise ValueError(f"Input or prediction differs from baseline for {sample['image']}")
        paths = {}
        for edge in sample["target_edges"]:
            key = (edge["source"], edge["target"])
            paths[key] = [flatten_svg_path(edge["shaft_d"])] if edge["matched"] else []
        for addition in report["added"]:
            key = (addition["source"], addition["target"])
            if key in paths:
                paths[key].append(flatten_svg_path(addition["d"]))
        pair_hits = []
        for pair in sample["crossings"]:
            first, second = map(tuple, pair["target_edges"])
            pair_hits.append(any(proper_crossings(a,b) for a in paths[first] for b in paths[second]))
        scores.append(dict(image=sample["image"], baseline_edges=sum(e["matched"] for e in sample["target_edges"]),
                           repaired_edges=sum(map(bool, paths.values())), target_edges=len(paths),
                           baseline_pairs=sum(e["matched"] for e in sample["crossings"]),
                           repaired_pairs=sum(pair_hits), target_pairs=len(pair_hits),
                           additions=[[a["source"], a["target"]] for a in report["added"]]))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(json.loads(args.baseline.read_text(encoding="utf-8")), args.reports), indent=2))
