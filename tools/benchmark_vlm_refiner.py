"""VLM-as-a-Refiner post-processing baseline on Unlimited-SVG Reserve-60.

Feeds both the original flowchart PNG and the existing Unlimited-SVG XML to a
multimodal LLM (e.g., gpt-4o) and asks it to recover any missing solid/dashed
directed arrows and fix reversed arrowheads while preserving existing nodes.
Evaluates the refined SVGs with the unified 1-to-1 Hungarian full-graph evaluator.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

from PIL import Image

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evaluate_full_graph import extract_svg_directed_edges, score_full_graph_batch
from upstream_vlm_svg import _extract_svg, _read_api_key


def _refine_one(
    png_path: Path,
    svg_text: str,
    *,
    base_url: str,
    model: str,
    api_key: str,
    max_tokens: int = 14000,
    timeout: int = 240,
    retries: int = 2,
) -> tuple[str | None, str, dict]:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    # Truncate extraordinarily long SVGs only if they exceed ~60k chars to stay inside context
    svg_prompt = svg_text if len(svg_text) <= 60000 else svg_text[:60000] + "\n<!-- truncated -->\n</svg>"
    prompt = (
        "You are given a flowchart image and an existing vectorized SVG produced by an upstream vectorizer. "
        "Your task is to refine ONLY the directed arrows in the SVG: "
        "(1) add any missing solid or dashed directed arrows visible in the image, and "
        "(2) fix any reversed arrowhead directions. "
        "Preserve the exact viewBox, width, height, and all existing node boxes, text labels, and correct arrows. "
        "Output ONLY the complete valid <svg ...>...</svg> XML with no markdown fences or explanation.\n\n"
        f"Existing SVG:\n{svg_prompt}"
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = data["choices"][0]["message"]["content"] or ""
            return _extract_svg(raw), raw, data.get("usage", {})
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "ignore")[:300]
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(4 * (attempt + 1))
                continue
            raise last_err
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(3 * (attempt + 1))
                continue
            raise last_err
    raise last_err


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p.add_argument("--api-key-file", type=Path, default=None)
    p.add_argument("--repo", type=Path, default=TOOLS.parent)
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--svg-out", type=Path, default=Path(r"D:\ICME\independent-validation-data\gpt4o-refiner-reserve-svgs"))
    p.add_argument("--out", type=Path, default=TOOLS.parent / "experiments" / "reserve-gpt4o-refiner.json")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--cache-only", action="store_true", help="Rescore saved valid and failed attempts offline")
    args = p.parse_args()

    api_key = None if args.cache_only else _read_api_key(args.api_key, args.api_key_file)
    manifest = json.loads((args.repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    samples = [d for d in manifest["samples"] if d.get("batch") == "reserve"]
    reserve_shas = {d["image_sha256"] for d in samples}
    sid_by_sha = {d["image_sha256"]: d.get("sample_id") or d.get("id") for d in samples}

    png_by_sha, size_by_sha = {}, {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                h = hashlib.sha256(fp.read_bytes()).hexdigest()
                if h in reserve_shas:
                    png_by_sha[h] = fp
                    with Image.open(fp) as im:
                        size_by_sha[h] = im.size

    annos = {}
    for root, _, fs in os.walk(args.repo / "experiments/reserve-annotations"):
        for fn in fs:
            if fn.endswith(".json"):
                d = json.loads(Path(root, fn).read_text(encoding="utf-8"))
                if "image_sha256" in d:
                    annos[d["image_sha256"]] = d

    crossings_by_sid = {}
    with open(args.repo / "experiments/paired-validation/reserve-crossings.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            crossings_by_sid.setdefault(r["sample_id"], []).append((r["edge_a"], r["edge_b"]))

    raw_bytes, raw_edges = {}, {}
    with tarfile.open(args.repo / "experiments/paired-validation/reserve-60.tar.gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name, m in members.items():
            if not name.endswith("/status.json"):
                continue
            st = json.loads(tf.extractfile(m).read())
            sha = st.get("input_sha256")
            svg_name = name.replace("/status.json", "/result.svg")
            if sha in reserve_shas and svg_name in members and st.get("final_svg_valid"):
                sb = tf.extractfile(members[svg_name]).read()
                raw_bytes[sha] = sb
                raw_edges[sha] = extract_svg_directed_edges(sb)

    if not args.cache_only:
        args.svg_out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def _work(sha):
        out_dir = args.svg_out / sha
        out_svg = out_dir / "result.svg"
        out_st = out_dir / "status.json"
        if args.cache_only:
            st = json.loads(out_st.read_text(encoding="utf-8"))
            if st["sha"] != sha:
                raise ValueError(f"Cached result does not match input {sha}")
            return sha, st["valid"], out_svg.read_bytes() if st["valid"] else None, st
        if out_svg.exists() and out_st.exists():
            st = json.loads(out_st.read_text(encoding="utf-8"))
            return sha, st.get("valid", False), out_svg.read_bytes(), st
        out_dir.mkdir(parents=True, exist_ok=True)
        t_s = time.perf_counter()
        try:
            svg_str, raw_txt, usage = _refine_one(
                png_by_sha[sha],
                raw_bytes[sha].decode("utf-8", "replace"),
                base_url=args.base_url,
                model=args.model,
                api_key=api_key,
            )
            dt_s = time.perf_counter() - t_s
            valid = svg_str is not None
            if valid:
                out_svg.write_text(svg_str, encoding="utf-8")
            st = dict(sha=sha, sample_id=sid_by_sha.get(sha), valid=valid, elapsed_sec=round(dt_s, 2), usage=usage)
            out_st.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
            return sha, valid, (svg_str.encode("utf-8") if valid else None), st
        except Exception as exc:
            dt_s = time.perf_counter() - t_s
            st = dict(sha=sha, sample_id=sid_by_sha.get(sha), valid=False, elapsed_sec=round(dt_s, 2), error=str(exc)[:250])
            out_st.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
            return sha, False, None, st

    refined_edges_strict = {}
    refined_edges_fallback = {}
    valid_cnt = 0
    fail_cnt = 0
    shas = sorted(raw_bytes.keys())
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_work, sha): sha for sha in shas}
        done = 0
        for fut in as_completed(futs):
            done += 1
            sha, ok, sb, st = fut.result()
            if ok and sb is not None:
                valid_cnt += 1
                edges_t = extract_svg_directed_edges(sb)
                refined_edges_strict[sha] = edges_t
                refined_edges_fallback[sha] = edges_t
            else:
                fail_cnt += 1
                # Fallback to original raw SVG when VLM output is truncated/invalid XML
                refined_edges_fallback[sha] = raw_edges[sha]
            if done % 10 == 0 or done == len(shas):
                print(f"[{done:2d}/{len(shas)}] valid={valid_cnt} fail={fail_cnt} ({time.perf_counter()-t0:.1f}s)")

    sc_raw = score_full_graph_batch(raw_edges, {}, samples, annos, size_by_sha, crossings_by_sid)
    sc_strict = score_full_graph_batch(refined_edges_strict, {}, samples, annos, size_by_sha, crossings_by_sid)
    sc_fallback = score_full_graph_batch(refined_edges_fallback, {}, samples, annos, size_by_sha, crossings_by_sid)

    print("\n=== VLM-as-a-Refiner Results (Reserve-60) ===")
    for label, sc in [
        ("Unlimited-SVG (Raw)", sc_raw),
        (f"Unlimited-SVG + {args.model} Refiner (strict valid={valid_cnt}/60)", sc_strict),
        (f"Unlimited-SVG + {args.model} Refiner (w/ raw fallback on invalid)", sc_fallback),
    ]:
        print(
            f"{label:62s} | TP={sc['TP']:4d} REV={sc['REV']:3d} P={sc['precision']*100:5.1f}% "
            f"R={sc['recall']*100:5.1f}% F1={sc['f1']*100:5.1f}% X-Comp={sc['complete_crossings']:2d}/{sc['crossings_total']}"
        )

    payload = dict(
        model=args.model,
        valid_refined_svgs=valid_cnt,
        invalid_refined_svgs=fail_cnt,
        elapsed_sec=None if args.cache_only else round(time.perf_counter() - t0, 1),
        raw=sc_raw,
        refined_strict=sc_strict,
        refined_with_raw_fallback=sc_fallback,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Saved VLM refiner report to", args.out)


if __name__ == "__main__":
    main()
