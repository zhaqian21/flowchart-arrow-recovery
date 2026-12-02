"""Aggregate independently allocated documents after the frozen paired endpoint comparison."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

SEED = "independent-endpoint-validation-bootstrap-v1"
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def report(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def review_keys(row, side):
    return Counter(tuple(x) for x in row.get(side, []))


def stats(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r)
    check(len({r["document"] for r in rows}) == len(rows), "Repeated document; group before resampling")
    seed = int.from_bytes(hashlib.sha256(SEED.encode()).digest(), "big")
    rng = np.random.default_rng(seed)
    bootstrap = np.zeros(10000, dtype=float)
    for source in sorted(groups):
        values = np.array([r["net_correct"] for r in groups[source]])
        bootstrap += rng.choice(values, size=(10000, len(values)), replace=True).sum(axis=1)
    lo, hi = np.percentile(bootstrap / len(rows), [2.5, 97.5])
    harms = sum(r["harm"] for r in rows)
    upper = float(beta.ppf(.95, harms + 1, len(rows) - harms)) if harms < len(rows) else 1.
    return dict(documents=len(rows), mean_correct_delta=float(np.mean([r["net_correct"] for r in rows])),
                paired_ci95=[float(lo), float(hi)], harmed_documents=harms,
                one_sided_harm_upper95=upper, passes_both_thresholds=bool(lo > 0 and upper < .05))


def count(rows):
    keys = ("valid_svg", "paired", "identical_svg", "opportunities", "correct_candidates", "search_attempts",
            "actual_correct_reattachments", "lost_correct", "new_wrong", "new_duplicate", "unresolved_changes",
            "old_endpoint_pending", "new_endpoint_pending", "old_duplicate_pending", "new_duplicate_pending",
            "raw_to_old_paths", "raw_to_new_paths", "net_correct", "harm")
    return {"documents":len(rows), **{k:sum(r[k] for r in rows) for k in keys}}


def evaluate(batch, data, paired, opportunity, changed, out):
    allocated = {r["id"]:r for r in read(ROOT/"experiments/independent-validation/test-manifest.json")["samples"]
                 if r["batch"] == batch}
    base = data / (batch + "-baseline")
    old = {r["sample_id"]:r for r in read(base/"baseline-execution.json")["samples"]}
    raw = {r["sample_id"]:r for r in read(base/"archive-verification.json")["samples"]}
    comparison = read(paired / (batch + ".json"))["samples"]
    check(len(comparison) == len({r["sample_id"] for r in comparison}) == len(allocated) == 60, batch)
    rows, opportunities = [], []
    for sample in comparison:
        sid = sample["sample_id"]
        spec, first, prev = allocated[sid], raw[sid], old[sid]
        ok = sample["state"] == "ran"
        check(ok == (prev["state"] == "ran"), "Asymmetric CPU failure requires an explicit outcome: " + sid)
        entries = [r for r in changed if r["sample_id"] == sid]
        for side in ("added","removed"):
            reviewed = Counter(tuple(e["path_key"]) for e in entries if e["side"] == side)
            check(reviewed == review_keys(sample, side), (sid, side))
        if ok:
            new_report = report(paired/batch/sample["job_id"]/"report.json.gz")
            check(sample["old_svg_sha256"] == sample["new_svg_sha256"] or entries,
                  "Nonidentical SVG without a reviewed path: " + sid)
        resolved = [r for r in opportunity if r["sample_id"] == sid and r["opportunity"]]
        possible = 0
        for r in resolved:
            check(ok, sid)
            decision = new_report["endpoint_decisions"][r["decision"]]
            old_decision = report(base/"old"/sample["job_id"]/"report.json.gz")["endpoint_decisions"][r["decision"]]
            check(old_decision["before"] == decision["before"], "Changed proposal identity: " + sid)
            correct_ids = (r["correct_source_in_prediction"],r["correct_target_in_prediction"])
            reached = any((x["source_id"],x["target_id"]) == correct_ids for x in decision["alternatives"])
            possible += int(reached)
            opportunities.append(dict(sample_id=sid,reference_edge=r["reference_edge"],
                 true_source_svg=correct_ids[0],true_target_svg=correct_ids[1],old_source=old_decision["before"]["source_id"],
                 source_evidence=decision["source_evidence"]["status"],target_evidence=decision["target_evidence"]["status"],
                 search_attempted=decision.get("search_attempted",False),alternatives=len(decision["alternatives"]),
                 correct_candidate=reached,action=decision["action"],final_outcome=decision["final_outcome"]))
        gains = {e["reference_edge"] for e in entries if e["side"] == "added" and e["classification"] == "new_correct"}
        actual = {e["reference_edge"] for e in entries if e["side"] == "added" and e["classification"] == "new_correct"
                  and e["action"] == "reattach" and e["final_outcome"] == "added"}
        losses = {e["reference_edge"] for e in entries if e["side"] == "removed" and e["classification"] == "lost_correct"}
        wrong = sum(e["side"] == "added" and e["classification"] == "wrong" for e in entries)
        dups = sum(e["side"] == "added" and e["classification"] == "duplicate" for e in entries)
        undecided = sum(e["classification"] == "unresolved" for e in entries)
        po, pn = sample.get("old_pending",(0,0)),sample.get("new_pending",(0,0))
        row = dict(sample_id=sid, document=spec.get("document_key") or spec["orig_document_key"], source=spec["group"], role=spec["role"],
            generation=first["state"], valid_svg=int(first["state"] == "success"), old_state=prev["state"],
            new_state=sample["state"], paired=int(ok), identical_svg=int(ok and sample["old_svg_sha256"] == sample["new_svg_sha256"]),
            old_seconds=prev.get("seconds"), new_seconds=sample.get("seconds"), tokens=first["tokens"],
            old_svg_sha256=prev.get("result_sha256"),new_svg_sha256=sample.get("new_svg_sha256"),
            opportunities=len(resolved),correct_candidates=possible,search_attempts=sum(d.get("search_attempted",False) for d in new_report["endpoint_decisions"]) if ok else 0,
            actual_correct_reattachments=len(actual),lost_correct=len(losses),new_wrong=wrong,new_duplicate=dups,
            unresolved_changes=undecided,net_correct=len(gains-losses)-len(losses-gains),harm=int(bool(losses or wrong or dups)),
            old_endpoint_pending=po[0],new_endpoint_pending=pn[0],old_duplicate_pending=po[1],new_duplicate_pending=pn[1],
            raw_to_old_paths=prev.get("added",0),raw_to_new_paths=len(new_report["added"]) if ok else 0)
        rows.append(row)
    with (out/(batch+"-documents.csv")).open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    save(out/(batch+"-opportunity-outcomes.json"),opportunities)
    eligible=[r for r in rows if r["paired"]]
    return dict(full=count(rows),conditional_on_both_cpu_outputs=count(eligible),
                source={s:count([r for r in rows if r["source"] == s]) for s in sorted({r["source"] for r in rows})},
                role={s:count([r for r in rows if r["role"] == s]) for s in sorted({r["role"] for r in rows})},
                inference_states=dict(Counter(r["generation"] for r in rows)),
                new_states=dict(Counter(r["new_state"] for r in rows)),
                stats=stats(rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("data","paired","gate","changes","out"):
        parser.add_argument("--"+option,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    gate=read(args.gate)
    primary=read(ROOT/"experiments/primary-results/primary-baseline/baseline-spatial-review.json")["decisions"]
    reserve=read(args.gate.parent/gate["review_filename"])["decisions"]
    changes=read(args.changes)
    results={batch:evaluate(batch,args.data,args.paired,refs,changes,args.out)
             for batch,refs in (("primary",primary),("reserve",reserve))}
    save(args.out/"paired-summary.json",dict(seed=SEED,bootstrap_repetitions=10000,
         rng="NumPy default_rng(PCG64), full SHA-256 seed interpreted as a big-endian integer",batches=results))


if __name__ == "__main__":
    main()
