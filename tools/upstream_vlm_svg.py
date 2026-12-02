"""Generic OpenAI-compatible VLM-to-SVG runner (works with local vLLM Qwen2.5-VL, DashScope, OpenAI, etc.).

Usage example (against local vLLM on RTX 4090 forwarded to port 8000):
  python tools/upstream_vlm_svg.py --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-VL-7B-Instruct --batch reserve --out outputs/vlm-reserve
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request
import xml.etree.ElementTree as ET


PROMPT = (
    "Convert this flowchart image into a clean, self-contained SVG document. "
    "Preserve the exact layout coordinates, node boxes, node text labels, and directed arrows. "
    "Output ONLY valid <svg ...>...</svg> XML with no markdown fences or explanation."
)


def _extract_svg(text: str) -> str | None:
    m = re.search(r"<svg\b[\s\S]*?</svg>", text, re.IGNORECASE)
    if not m:
        return None
    svg = m.group(0).strip()
    try:
        ET.fromstring(svg.encode("utf-8"))
        return svg
    except ET.ParseError:
        return None


def call_vlm_svg(png_path: Path, *, base_url: str, model: str, api_key: str, max_tokens: int = 8192, timeout: int = 180) -> tuple[str | None, str]:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'EMPTY'}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["choices"][0]["message"]["content"]
    return _extract_svg(raw), raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint base URL, e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--model", required=True, help="Model name served by vLLM or API")
    p.add_argument("--api-key", default=os.environ.get("VLM_API_KEY", os.environ.get("OPENAI_API_KEY", "EMPTY")))
    p.add_argument("--batch", choices=["primary", "reserve"], default="reserve")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="Optional cap on number of diagrams (0 = all)")
    args = p.parse_args()

    manifest = json.loads((args.repo / "experiments/independent-validation/test-manifest.json").read_text(encoding="utf-8"))
    samples = [d for d in manifest["samples"] if d.get("batch") == args.batch]
    if args.limit > 0:
        samples = samples[: args.limit]

    png_by_sha = {}
    for root, _, fs in os.walk(args.cache):
        for fn in fs:
            if fn.lower().endswith(".png"):
                fp = Path(root, fn)
                png_by_sha[hashlib.sha256(fp.read_bytes()).hexdigest()] = fp

    args.out.mkdir(parents=True, exist_ok=True)
    ok, fail = 0, 0
    for idx, doc in enumerate(samples, 1):
        sha = doc["image_sha256"]
        png_p = png_by_sha.get(sha)
        if not png_p:
            continue
        task_dir = args.out / sha
        svg_file = task_dir / "result.svg"
        if svg_file.exists():
            ok += 1
            continue
        task_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            svg, raw = call_vlm_svg(png_p, base_url=args.base_url, model=args.model, api_key=args.api_key)
            (task_dir / "raw-output.txt").write_text(raw, encoding="utf-8")
            if svg:
                svg_file.write_text(svg, encoding="utf-8")
                ok += 1
                st = "ok"
            else:
                fail += 1
                st = "invalid_svg"
        except Exception as exc:
            fail += 1
            st = f"error:{exc}"
        print(f"[{idx:2d}/{len(samples)}] {os.path.basename(doc['id']):22s} | {st} ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"Done: ok={ok}, fail={fail}, saved to {args.out}")


if __name__ == "__main__":
    main()
