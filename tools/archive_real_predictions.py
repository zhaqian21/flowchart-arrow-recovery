"""Render a fixed layout manifest and archive one Studio generation per image."""
import argparse
import hashlib
import json
import os
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import resvg_py

ET.register_namespace("", "http://www.w3.org/2000/svg")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            temp.write(data)
            temp.close()
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)


def save_record(path, record):
    save(path, (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode())


def request(url, png=None):
    headers = {"Content-Type": "image/png"} if png is not None else {}
    with urlopen(Request(url, data=png, headers=headers), timeout=30) as response:
        return response.read()


def read_service(url):
    # Only repeat reads. If a submission times out it might already be running.
    for attempt in range(5):
        try:
            return request(url)
        except HTTPError as exc:
            if exc.code < 500 or attempt == 4:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise
        time.sleep(5)


def archive(case, screening, destination, service, interval):
    stem = Path(case["source"]).stem
    layout = (screening / case["layout"]).read_bytes()
    if digest(layout) != case["layout_sha256"]:
        raise ValueError(f"{stem}: layout differs from manifest")
    image = destination / "images" / (stem + ".png")
    prediction = destination / "predictions" / (stem + ".svg")
    ledger = destination / "jobs" / (stem + ".json")
    record = json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else {}
    if record and record["layout_sha256"] != case["layout_sha256"]:
        raise ValueError(f"{stem}: archived layout differs from manifest")
    if not image.exists():
        # Graphviz writes rounded point dimensions. Use two pixels per point,
        # matching the pilot data, without depending on the renderer's DPI.
        drawing = ET.fromstring(layout)
        for axis in ("width", "height"):
            drawing.set(axis, drawing.attrib[axis].removesuffix("pt"))
        png = resvg_py.svg_to_bytes(svg_string=ET.tostring(drawing, encoding="unicode"),
                                    zoom=2, background="#ffffff")
        save(image, png)
    png = image.read_bytes()
    if record and record["input_sha256"] != digest(png):
        raise ValueError(f"{stem}: archived input has changed")
    if prediction.exists() and record.get("prediction_sha256") == digest(prediction.read_bytes()):
        return "done"
    if prediction.exists() and not record.get("job_id"):
        raise ValueError(f"{stem}: untracked prediction in archive")
    if record.get("state") in {"cancelled", "error"}:
        return record["state"]
    if record.get("state") == "submitting" and not record.get("job_id"):
        raise RuntimeError(f"{stem}: submission status unknown; reconcile with Studio before resuming")
    if not record.get("job_id"):
        while True:
            health = json.loads(read_service(service + "/api/health"))
            if health["busy"]:
                time.sleep(interval)
                continue
            record = dict(source=case["source"], layout_sha256=case["layout_sha256"],
                          input_sha256=digest(png), model=health["model"], gpu=health["gpu"],
                          state="submitting")
            save_record(ledger, record)
            try:
                job = json.loads(request(service + "/api/jobs", png))
            except HTTPError as exc:
                if exc.code != 409:
                    raise
                record["state"] = "waiting"
                save_record(ledger, record)
                time.sleep(interval)
                continue
            record.update(state="running", job_id=job["id"])
            save_record(ledger, record)
            break
    url = service + "/api/jobs/" + record["job_id"]
    while True:
        job = json.loads(read_service(url))
        if job["state"] in {"done", "cancelled", "error"}:
            break
        time.sleep(interval)
    record.update(state=job["state"], elapsed_seconds=job.get("elapsed"),
                  output_tokens=job.get("output_tokens"), error=job.get("error"))
    if job["state"] == "done":
        svg = read_service(url + "/result.svg")
        if ET.fromstring(svg).tag.rsplit("}", 1)[-1] != "svg":
            raise ValueError(f"{stem}: Studio returned an invalid result")
        save(prediction, svg)
        record["prediction_sha256"] = digest(svg)
    save_record(ledger, record)
    return record["state"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--studio", default="http://127.0.0.1:17860")
    parser.add_argument("--poll", type=int, default=15)
    args = parser.parse_args()
    if args.poll < 1:
        parser.error("--poll must be positive")
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))["samples"]
    if len({Path(row["source"]).stem for row in cases}) != len(cases):
        parser.error("source stems must be unique")
    for folder in ("images", "predictions", "jobs"):
        (args.archive / folder).mkdir(parents=True, exist_ok=True)
    lock = args.archive / ".writer.lock"
    try:
        handle = lock.open("x")
    except FileExistsError:
        parser.error(f"another writer may be active; check before clearing {lock}")
    try:
        with handle:
            handle.write(str(os.getpid()))
        states = []
        for index, case in enumerate(cases, 1):
            state = archive(case, args.screening, args.archive, args.studio.rstrip("/"), args.poll)
            states.append(state)
            print(f"{index}/{len(cases)} {case['source']} {state}", flush=True)
    finally:
        lock.unlink(missing_ok=True)
    if any(state != "done" for state in states):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
