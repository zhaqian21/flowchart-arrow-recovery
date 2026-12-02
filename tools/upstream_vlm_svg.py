"""Generic OpenAI-compatible VLM-to-SVG runner (supports local vLLM, OpenAI GPT-6, DashScope, etc.).

Usage example:
  python tools/upstream_vlm_svg.py --base-url https://api.openai.com/v1 --model gpt-6.2-sol --api-key-file key.txt --batch reserve --workers 6 --out outputs/gpt62sol-reserve
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

from PIL import Image


def _build_prompt(width: int, height: int) -> str:
    return (
        f"Convert this {width}x{height} flowchart image into a clean, self-contained SVG document. "
        f"Set width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" and preserve the exact "
        "pixel coordinates, node boxes, node text labels, and directed arrows (solid and dashed). "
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


def _read_api_key(api_key: str, api_key_file: Path | None) -> str:
    if api_key_file is not None:
        raw = api_key_file.read_text(encoding="utf-8").strip()
        for line in raw.splitlines():
            s = line.strip()
            if not s or s.lower().startswith("http"):
                continue
            if s.startswith("sk-"):
                return s
            if "=" in s and "key" in s.split("=", 1)[0].lower():
                return s.split("=", 1)[1].strip()
        return raw.splitlines()[0].strip()
    return api_key or "EMPTY"


def call_vlm_svg(
    png_path: Path,
    *,
    base_url: str,
    model: str,
    api_key: str,
    max_tokens: int = 12000,
    timeout: int = 240,
    retries: int = 2,
) -> tuple[str | None, str, dict]:
    with Image.open(png_path) as im:
        w, h = im.size
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    use_completion_tokens = model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _build_prompt(w, h)},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    if use_completion_tokens:
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["max_tokens"] = max_tokens
        payload["temperature"] = 0.0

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
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default=os.environ.get("VLM_API_KEY", os.environ.get("OPENAI_API_KEY", "EMPTY")))
    p.add_argument("--api-key-file", type=Path, default=None)
    p.add_argument("--batch", choices=["primary", "reserve"], default="reserve")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--cache", type=Path, default=Path(r"D:\ICME\independent-validation-data\frozen-inputs"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=12000)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    api_key = _read_api_key(args.api_key, args.api_key_file)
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

    def _process(idx_doc):
        idx, doc = idx_doc
        sha = doc["image_sha256"]
        png_p = png_by_sha.get(sha)
        if not png_p:
            return idx, doc["id"], "missing_png", 0.0, {}
        task_dir = args.out / sha
        svg_file = task_dir / "result.svg"
        if svg_file.exists():
            return idx, doc["id"], "cached_ok", 0.0, {}
        task_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            svg, raw, usage = call_vlm_svg(
                png_p,
                base_url=args.base_url,
                model=args.model,
                api_key=api_key,
                max_tokens=args.max_tokens,
            )
            (task_dir / "raw-output.txt").write_text(raw, encoding="utf-8")
            (task_dir / "usage.json").write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")
            if svg:
                svg_file.write_text(svg, encoding="utf-8")
                return idx, doc["id"], "ok", time.perf_counter() - t0, usage
            return idx, doc["id"], "invalid_svg", time.perf_counter() - t0, usage
        except Exception as exc:
            return idx, doc["id"], f"error:{exc}", time.perf_counter() - t0, {}

    ok, fail = 0, 0
    total_prompt, total_comp = 0, 0
    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_process, (i, d)) for i, d in enumerate(samples, 1)]
        for fut in as_completed(futs):
            idx, sid, st, dt, usage = fut.result()
            if st in ("ok", "cached_ok"):
                ok += 1
            else:
                fail += 1
            total_prompt += int(usage.get("prompt_tokens", 0))
            total_comp += int(usage.get("completion_tokens", 0))
            print(f"[{ok+fail:2d}/{len(samples)}] #{idx:2d} {os.path.basename(sid):22s} | {st} ({dt:.1f}s)", flush=True)
    print(f"Done in {time.perf_counter()-t_all:.1f}s: ok={ok}, fail={fail}, prompt_tok={total_prompt}, comp_tok={total_comp}", flush=True)


if __name__ == "__main__":
    main()
