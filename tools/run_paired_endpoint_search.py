"""Apply the frozen search variant to cached SVGs after locking reserve opportunities."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from archive_generation import file_hash, text_hash
from recover_arrows import atomic_write, recover
from run_primary_batch import LOCK, read, require

FLAGS = dict(method="v2", extraction="native", node_check=False, port_dedup=False,
             stroke_dedup=True, endpoint_recheck=True, endpoint_search=True)
ROOT = Path(__file__).resolve().parents[1]


def save(path, data):
    atomic_write(path, (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode())


def path_key(arrow):
    return (arrow["source_id"], arrow["target_id"], hashlib.sha256(arrow["d"].encode()).hexdigest())


def worker(item):
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    row, old, bundle, baseline, dest = item
    job = row["job_id"]
    result = dict(sample_id=row["sample_id"], job_id=job, group=row["group"], role=row["role"],
                  generation=row["state"], old_state=old["state"])
    if row["state"] != "success":
        return dict(result, state="generation_" + row["state"])
    png = bundle/"images"/(row["image_sha256"]+".png")
    svg = baseline/"archive"/LOCK/job/"result.svg"
    require(file_hash(png)==row["image_sha256"] and file_hash(svg)==row["file_sha256"]["result.svg"],job)
    start=time.perf_counter()
    try:
        output, report = recover(png, svg, trace_geometry=True, **FLAGS)
    except Exception as exc:
        return dict(result, state="search_error", error=type(exc).__name__, detail=str(exc),
                    seconds=round(time.perf_counter()-start,3))
    require(all(report[k]==v for k,v in FLAGS.items()) and
            report["input_sha256"]==row["image_sha256"] and report["prediction_sha256"]==file_hash(svg),job)
    previous=baseline/"old"/job
    if old["state"] == "ran":
        require(file_hash(previous/"old.svg")==old["result_sha256"] and
                file_hash(previous/"report.json.gz")==old["report_sha256"],job)
        with gzip.open(previous/"report.json.gz","rt",encoding="utf8") as f:
            prior=json.load(f)
        require(not prior["endpoint_search"] and all(prior[k]==v for k,v in FLAGS.items() if k!="endpoint_search"),job)
        old_keys=Counter(path_key(a) for a in prior["added"])
        old_pending=[prior["stages"][k] for k in ("deferred_endpoints", "deferred_duplicates")]
    else:
        old_keys=Counter()
        old_pending=[0,0]
    new_keys=Counter(path_key(a) for a in report["added"])
    def rendered_paths(payload):
        return Counter((el.get("data-recovery-source"), el.get("data-recovery-target"), el.get("d"))
                       for el in ET.fromstring(payload).iter() if "data-recovery-source" in el.attrib)
    written = rendered_paths(output) - rendered_paths(svg.read_bytes())
    declared = Counter((a["source"], a["target"], a["d"]) for a in report["added"])
    require(written == declared, "Path geometry or endpoint labels differ in final XML: " + job)
    where=dest/job
    atomic_write(where/"search.svg",output)
    packed=gzip.compress(json.dumps(report,ensure_ascii=False,separators=(",",":")).encode(),mtime=0)
    atomic_write(where/"report.json.gz",packed)
    return dict(result,state="ran" if old["state"]=="ran" else "search_only",seconds=round(time.perf_counter()-start,3),
                old_svg_sha256=old.get("result_sha256"),new_svg_sha256=hashlib.sha256(output).hexdigest(),
                report_sha256=hashlib.sha256(packed).hexdigest(),
                added=list((new_keys-old_keys).elements()),removed=list((old_keys-new_keys).elements()),
                old_pending=old_pending,
                new_pending=[report["stages"][k] for k in ("deferred_endpoints","deferred_duplicates")])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("data","gate","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--batch",choices=("primary","reserve"),help="Run one registered batch on its old CPU platform.")
    args=parser.parse_args()
    gate=read(args.gate)
    require(gate["stage"]=="reserve_old_only_locked" and gate["freeze_lock"]==LOCK,"Reserve gate")
    locked=ROOT/"experiments/independent-validation/freeze-lock.json"
    require(text_hash(locked)==LOCK,"Freeze changed")
    require(file_hash(args.gate.parent / gate["review_filename"]) == gate["review_sha256"],
            "Reserve opportunity review changed")
    for name,digest in read(locked)["method_source_sha256_lf"].items():
        require(text_hash(ROOT/name)==digest,name)
    args.out.mkdir(parents=True,exist_ok=True)
    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[var]="1"
    for batch in ((args.batch,) if args.batch else ("primary","reserve")):
        base=args.data/(batch+"-baseline")
        bundle=args.data/(batch+"-dispatch")
        verification=read(base/"archive-verification.json")
        execution=read(base/"baseline-execution.json")
        require(file_hash(base/"baseline-execution.json")==gate["old_execution_sha256"][batch],batch)
        require(verification["freeze_lock"]==LOCK and verification["archive_sha256"]==execution["archive_sha256"],batch)
        old={o["job_id"]:o for o in execution["samples"]}
        rows=verification["samples"]
        require(len(rows)==len(old)==60 and len({r["job_id"] for r in rows})==60,batch)
        items=[(r,old[r["job_id"]],bundle,base,args.out/batch) for r in rows]
        started = datetime.now(timezone.utc).isoformat()
        with ProcessPoolExecutor(max_workers=3) as pool:
            result=list(pool.map(worker,items))
        save(args.out/(batch+".json"),dict(batch=batch, flags=FLAGS, gate_sha256=file_hash(args.gate),
             started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(),
             runner_sha256_lf=text_hash(Path(__file__)),counts=dict(Counter(r["state"] for r in result)),samples=result))
        print(batch,Counter(r["state"] for r in result),flush=True)


if __name__=="__main__":
    main()
