"""Exercise the batch archive on exposed recordings with a CPU decoder double."""
import argparse
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np

from archive_generation import digest, file_hash, run_one, seal_interrupted, text_hash


class Array(np.ndarray):
    def new_zeros(self, shape, *, dtype):
        return np.zeros(shape, dtype=dtype)


def load_adapter(studio_dir):
    """Exercise actual image preprocessing, conversion, observer and finalizer."""
    mocks = {name: MagicMock() for name in ('safetensors', 'safetensors.torch', 'torch', 'transformers')}
    mocks['torch'].inference_mode = nullcontext
    mocks['torch'].ones_like = np.ones_like
    mocks['torch'].bool = bool
    mocks['transformers'].StoppingCriteria = object
    with patch.dict(sys.modules, mocks):
        for name in ('svg_output', 'engine'):
            spec = importlib.util.spec_from_file_location(name, studio_dir/(name+'.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
    return module


class Playback:
    """Token IDs refer to pieces of a historical text. They are test fixtures."""
    def __init__(self, engine, text, count, outcome):
        self.engine = engine
        self.count = count
        self.text = text
        self.outcome = outcome
        self.pieces = [text[i*len(text)//count:(i+1)*len(text)//count] for i in range(count)]

    def decode(self, ids, **kwargs):
        return ''.join(self.pieces[i] for i in ids)

    def infer(self, tokenizer, **kwargs):
        prompt = np.array([[123, 456]]).view(Array)
        emitted = np.concatenate([prompt, np.arange(self.count)[None, :]], axis=1).view(Array)
        progress = self.engine._active_progress.get()
        observer = self.engine._CountGeneratedTokens(progress, prompt, tokenizer)
        boundary = self.count//2 + prompt.shape[1]
        observer(emitted[:, :boundary], None)
        if self.outcome == 'cancelled':
            progress.cancel()
            progress.raise_if_cancelled()
        if self.outcome == 'error':
            raise RuntimeError('Injected decoder interruption')
        observer(emitted, None)
        observer.finish_preview(emitted)
        return self.text


def check(studio, old, root):
    engine = load_adapter(studio)
    cfg = json.loads((root/'experiments/independent-validation/generation-config.json').read_text(encoding='utf8'))
    for name, expected in cfg['local_adapter_source_sha256_lf'].items():
        assert text_hash(studio/name) == expected
    ledger = json.loads((root/'experiments/dashed-recovery-v2/generation.json').read_text(encoding='utf8'))
    prior = {r['source']: r for r in ledger['samples']}
    valid = (old/'predictions/graphviz_193.svg').read_bytes()
    assert digest(valid) == prior['graphviz_193.dot']['prediction_sha256']
    truncated = (old/'live-text/graphviz_72.txt').read_bytes()
    valid = valid.decode('utf8')
    cases = [
        ('success', 193, valid),
        ('normalized', 193, 'prefix\n<svg width="1" width="1"></svg>\ntrailer'),
        ('invalid_svg', 193, '<svg><g></svg>'),
        ('incomplete_svg', 193, valid[:100]),
        ('truncated', 72, truncated.decode('utf8')),
        ('cancelled', 193, valid),
        ('error', 193, valid),
    ]
    results = []
    with TemporaryDirectory() as temp:
        for label, number, text in cases:
            source = f'graphviz_{number}'
            old_run = prior[source+'.dot']
            count = old_run['output_tokens']
            playback = Playback(engine, text, count, label)
            folder = Path(temp)/label
            image = old/'images'/(source+'.png')
            with patch.object(engine, 'load_engine', return_value=(playback, playback)):
                report = run_one(engine, {'mode':'CPU fixture'}, image, source, old_run['input_sha256'], folder)
            assert report['state'] == ('success' if label == 'normalized' else label), report
            ids = [int(v) for v in (folder/'tokens.jsonl').read_bytes().splitlines()]
            expected_count = count//2 if label in ('cancelled', 'error') else count
            assert ids == list(range(expected_count))
            expected_text = playback.decode(ids)
            assert (folder/'raw-output.txt').read_bytes() == expected_text.encode('utf8')
            assert (folder/'raw-decoded.txt').read_bytes() == expected_text.encode('utf8')
            assert report['identical_attributes_normalized'] == (label == 'normalized')
            assert report['final_svg_valid'] == (label in ('success', 'normalized'))
            for name, value in report['sha256'].items():
                assert file_hash(folder/name) == value
            try:
                run_one(engine, {}, image, source, old_run['input_sha256'], folder)
            except FileExistsError:
                pass
            else:
                raise AssertionError('Repeated generation was allowed')
            results.append(dict(case=label, state=report['state'], sample=source,
                                input_sha256=old_run['input_sha256'], archived_sha256=report['sha256'],
                                archived_tokens=expected_count))
        crash = Path(temp)/'crashed'
        crash.mkdir()
        (crash/'status.json').write_text('{"state":"running"}')
        (crash/'tokens.jsonl').write_bytes(b'0\n1\n2')
        report = seal_interrupted(crash, playback)
        assert report['state'] == 'interrupted' and report['output_tokens'] == 2
        assert (crash/'raw-decoded.txt').read_bytes() == playback.decode([0, 1]).encode('utf8')
        results.append(dict(case='interrupted', state='interrupted', archived_tokens=2))
    return dict(mode='CPU, registry-bound Studio source and exposed recordings; simulated token IDs, no model inference',
                archive_layer_sha256_lf=text_hash(Path(__file__).with_name('archive_generation.py')),
                exposed_svg_sha256=digest(valid.encode('utf8')), exposed_truncated_preview_sha256=digest(truncated),
                cases=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studio-dir', type=Path, required=True)
    parser.add_argument('--old-data', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    result = check(args.studio_dir, args.old_data, Path(__file__).resolve().parents[1])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps([(r['case'], r['state']) for r in result['cases']]))
