"""Run a single sequential Studio generation with a write-once job directory.

prepare() once per batch. Call run_one() for each native input in order.
The token journal contains one generated integer per line, including EOS.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import importlib.metadata
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from xml.etree.ElementTree import ParseError

from PIL import Image


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def text_hash(path):
    return digest(path.read_bytes().replace(b'\r\n', b'\n'))


def write_status(folder, record):
    temporary = folder/'.status.tmp'
    with temporary.open('w', encoding='utf8', newline='\n') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(folder/'status.json')


@contextmanager
def job_lock(folder):
    """Only the sole writer can close a job, including after a process crash."""
    with (folder/'.owner').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def cancel_on_sigterm(progress):
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGTERM, lambda *_: progress.cancel())
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def prepare(studio_dir, config_path):
    """Validate code and model identities once, without running inference."""
    studio_dir = Path(studio_dir).resolve()
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding='utf8'))
    adapters = {name: text_hash(studio_dir/name)
                for name in config['local_adapter_source_sha256_lf']}
    if adapters != config['local_adapter_source_sha256_lf']:
        raise ValueError('Studio adapter differs from the frozen configuration')
    sys.path.insert(0, str(studio_dir))
    try:
        engine = importlib.import_module('engine')
        svg_output = importlib.import_module('svg_output')
    finally:
        sys.path.pop(0)
    for module in (engine, svg_output):
        if Path(module.__file__).resolve().parent != studio_dir:
            raise ValueError('Unexpected imported adapter: ' + str(module.__file__))
    shards = list(engine.MODEL.glob('model*.safetensors'))
    if len(shards) != 1 or file_hash(shards[0]) != config['expected_weights_sha256']:
        raise ValueError('Model weights differ from the frozen configuration')
    if file_hash(engine.MODEL/'tokenizer.json') != config['expected_tokenizer_json_sha256']:
        raise ValueError('Tokenizer differs from the frozen configuration')
    sources = {path.relative_to(engine.MODEL).as_posix(): file_hash(path)
               for path in sorted(engine.MODEL.rglob('*.py'))}
    runtime = dict(
        archive_layer_sha256_lf=text_hash(Path(__file__)),
        generation_config_sha256_lf=text_hash(config_path),
        studio_source_sha256_lf=adapters, model_source_sha256=sources,
        model_config_sha256={p.name: file_hash(p) for p in sorted(engine.MODEL.glob('*.json'))},
        weights_sha256=config['expected_weights_sha256'],
        tokenizer_sha256=config['expected_tokenizer_json_sha256'],
        packages={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'Pillow')},
        cuda=engine.torch.version.cuda, gpu=engine.torch.cuda.get_device_name(0),
    )
    return engine, runtime


class Capture:
    """Capture the causal continuation only, independently of preview cadence."""
    def __init__(self, folder, journal):
        self.folder = folder
        self.journal = journal
        self.ids = []
        self.tokenizer = None
        self.raw_returned = False
        self.raw_svg_valid = None
        self.normalized = False
        self.complete_sequence = False

    def append(self, ids):
        if ids:
            self.journal.write(''.join(f'{value}\n' for value in ids).encode('ascii'))
            self.ids.extend(ids)

    def final(self, raw, finalize):
        (self.folder/'raw-output.txt').write_bytes(raw.encode('utf8'))
        self.raw_returned = True
        self.raw_svg_valid = False
        svg, self.normalized = finalize(raw)
        self.raw_svg_valid = not self.normalized
        return svg, self.normalized

    def save_text(self):
        decoded = (self.tokenizer.decode(self.ids, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False) if self.ids else '')
        (self.folder/'raw-decoded.txt').write_bytes(decoded.encode('utf8'))
        if not self.raw_returned:
            (self.folder/'raw-output.txt').write_bytes(decoded.encode('utf8'))


@contextmanager
def capture_engine(engine, capture):
    """Temporarily instrument the frozen adapter in the dedicated batch process."""
    original_observer = engine._CountGeneratedTokens
    original_finalize = engine.finalize_svg

    class JournalObserver(original_observer):
        def __init__(self, progress, input_ids, tokenizer):
            super().__init__(progress, input_ids, tokenizer)
            if capture.tokenizer is not None:
                raise RuntimeError('Unexpected second generate call for one image')
            capture.tokenizer = tokenizer

        def __call__(self, input_ids, scores, **kwargs):
            start = self.prompt_length + len(capture.ids)
            capture.append(input_ids[0, start:].tolist())
            return super().__call__(input_ids, scores, **kwargs)

        def finish_preview(self, result):
            sequences = getattr(result, 'sequences', result)
            ids = sequences[0, self.prompt_length:].tolist()
            if ids[:len(capture.ids)] != capture.ids:
                raise RuntimeError('Token journal disagrees with generated continuation')
            capture.append(ids[len(capture.ids):])
            capture.complete_sequence = True
            return super().finish_preview(result)

    engine._CountGeneratedTokens = JournalObserver
    engine.finalize_svg = lambda raw: capture.final(raw, original_finalize)
    try:
        yield
    finally:
        engine._CountGeneratedTokens = original_observer
        engine.finalize_svg = original_finalize


def run_one(engine, runtime, image_path, sample_id, expected_sha256, job_dir):
    """Archive all observed tokens and return a terminal job record. No retries."""
    content = Path(image_path).read_bytes()
    if digest(content) != expected_sha256:
        raise ValueError(f'Unexpected image hash for {sample_id}')
    folder = Path(job_dir)
    folder.mkdir(parents=True, exist_ok=False)
    with job_lock(folder):
        return _run_owned_job(engine, runtime, content, sample_id, expected_sha256, folder)


def _run_owned_job(engine, runtime, content, sample_id, expected_sha256, folder):
    record = dict(sample_id=sample_id, job_id=folder.name, input_sha256=expected_sha256,
                  runtime=runtime, pid=os.getpid(), started_unix=time.time(), state='running')
    write_status(folder, record)
    started = time.monotonic()
    progress = engine.GenerationProgress()
    with (folder/'tokens.jsonl').open('xb', buffering=0) as journal:
        capture = Capture(folder, journal)
        try:
            with cancel_on_sigterm(progress), capture_engine(engine, capture), Image.open(BytesIO(content)) as image:
                svg = engine.convert(image, progress)
            if not capture.complete_sequence or not capture.raw_returned:
                raise RuntimeError('Decoder or finalizer returned without archive instrumentation')
            (folder/'result.svg').write_bytes(svg.encode('utf8'))
            state = 'success'
        except (KeyboardInterrupt, engine.GenerationCancelled):
            state = 'cancelled'
        except Exception as exc:
            record['error'] = dict(type=type(exc).__name__, detail=str(exc))
            if capture.raw_returned and isinstance(exc, ParseError):
                state = 'invalid_svg'
            elif capture.raw_returned and type(exc).__name__ == 'IncompleteSVGError':
                state = 'truncated' if len(capture.ids) >= engine.MAX_NEW_TOKENS else 'incomplete_svg'
            else:
                state = 'error'
        try:
            os.fsync(journal.fileno())
            capture.save_text()
        except Exception as exc:
            record.update(archive_error=str(exc), generation_state=state)
            state = 'archive_error'
    hashes = {name: file_hash(folder/name) for name in
              ('tokens.jsonl', 'raw-decoded.txt', 'raw-output.txt', 'result.svg')
              if (folder/name).is_file()}
    record.update(state=state, elapsed_seconds=round(time.monotonic()-started, 3),
                  output_tokens=len(capture.ids), input_tokens=progress.snapshot()['input_tokens'],
                  token_limit=engine.MAX_NEW_TOKENS, complete_sequence=capture.complete_sequence,
                  raw_text_source='model.infer' if capture.raw_returned else 'observed_tokens',
                  raw_svg_valid=capture.raw_svg_valid, identical_attributes_normalized=capture.normalized,
                  final_svg_valid=(folder/'result.svg').is_file(), sha256=hashes)
    write_status(folder, record)
    return record


def seal_interrupted(job_dir, tokenizer):
    """Finish the durable prefix after an uncatchable process death, without generation."""
    folder = Path(job_dir)
    with job_lock(folder):
        record = json.loads((folder/'status.json').read_text(encoding='utf8'))
        if record['state'] != 'running':
            return record
        journal = folder/'tokens.jsonl'
        journal.touch(exist_ok=True)
        raw = journal.read_bytes()
        # A torn last write is not an observed complete token. Preserve original journal bytes.
        lines = raw.split(b'\n')
        ids = [int(line) for line in lines[:-1]]
        decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) if ids else ''
        (folder/'raw-decoded.txt').write_bytes(decoded.encode('utf8'))
        output = folder/'raw-output.txt'
        if output.exists():
            raw_source = 'file_preserved_after_interrupt'
        else:
            output.write_bytes(decoded.encode('utf8'))
            raw_source = 'observed_tokens'
        record.update(state='interrupted', output_tokens=len(ids), complete_sequence=False,
                      raw_text_source=raw_source, partial_journal_tail_bytes=len(lines[-1]),
                      elapsed_seconds=None, sealed_unix=time.time(), final_svg_valid=None,
                      sha256={name: file_hash(folder/name) for name in
                              ('tokens.jsonl', 'raw-decoded.txt', 'raw-output.txt', 'result.svg')
                              if (folder/name).is_file()})
        write_status(folder, record)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('image', 'job-dir', 'studio-dir', 'config'):
        parser.add_argument('--'+arg, type=Path, required=True)
    for arg in ('sample-id', 'sha256'):
        parser.add_argument('--'+arg, required=True)
    args = parser.parse_args()
    engine, runtime = prepare(args.studio_dir, args.config)
    report = run_one(engine, runtime, args.image, args.sample_id, args.sha256, args.job_dir)
    print(json.dumps({k: report[k] for k in ('sample_id', 'state', 'output_tokens', 'sha256')}))
    return 0 if report['state'] == 'success' else 1


if __name__ == '__main__':
    sys.exit(main())
