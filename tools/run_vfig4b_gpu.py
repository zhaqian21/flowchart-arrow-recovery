"""Batch runner for XunmeiLiu/VFIG-4B (He et al. 2026) on a single GPU.

Uses the exact official VFIG-4B prompt ("Generate the SVG code for this image.")
via HuggingFace transformers (or an OpenAI-compatible vLLM server if --vllm-url
is provided) to vectorize a folder of PNGs into <out>/<stem>/result.svg.

Example (direct transformers on a single RTX 4090 / 3090, ~10 GB VRAM):
  python run_vfig4b_gpu.py --img-dir ./inputs --out ./vfig4b-outputs --model XunmeiLiu/VFIG-4B --max-tokens 6144
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET


PROMPT = "Generate the SVG code for this image."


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--img-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="XunmeiLiu/VFIG-4B")
    p.add_argument("--max-tokens", type=int, default=6144)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    imgs = sorted(args.img_dir.glob("*.png"))
    if args.limit > 0:
        imgs = imgs[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Loading {args.model} on CUDA for {len(imgs)} images...", flush=True)
    t_load = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(args.model)
    model.eval()
    print(f"Loaded in {time.perf_counter() - t_load:.1f}s.", flush=True)

    ok_cnt = fail_cnt = 0
    t0 = time.perf_counter()
    for idx, png_path in enumerate(imgs, 1):
        stem = png_path.stem
        out_dir = args.out / stem
        out_svg = out_dir / "result.svg"
        out_st = out_dir / "status.json"
        if out_svg.exists() and out_st.exists():
            ok_cnt += 1
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.perf_counter()
        try:
            image = Image.open(png_path).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False)
            gen = outputs[0][inputs["input_ids"].shape[1] :]
            raw = processor.decode(gen, skip_special_tokens=True)
            svg = _extract_svg(raw)
            dt = time.perf_counter() - ts
            valid = svg is not None
            if valid:
                out_svg.write_text(svg, encoding="utf-8")
                ok_cnt += 1
            else:
                fail_cnt += 1
            out_st.write_text(
                json.dumps(
                    dict(id=stem, valid=valid, elapsed_sec=round(dt, 2), raw_len=len(raw)),
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"[{idx:3d}/{len(imgs)}] {stem[:42]:42s} | {'ok' if valid else 'invalid_svg':11s} "
                f"({dt:.1f}s, ok={ok_cnt}, fail={fail_cnt})",
                flush=True,
            )
        except Exception as exc:
            dt = time.perf_counter() - ts
            fail_cnt += 1
            out_st.write_text(
                json.dumps(dict(id=stem, valid=False, elapsed_sec=round(dt, 2), error=str(exc)[:250]), indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[{idx:3d}/{len(imgs)}] {stem[:42]:42s} | ERROR: {str(exc)[:100]}", flush=True)

    print(f"Finished {len(imgs)} images in {time.perf_counter() - t0:.1f}s: ok={ok_cnt}, fail={fail_cnt}", flush=True)


if __name__ == "__main__":
    main()
