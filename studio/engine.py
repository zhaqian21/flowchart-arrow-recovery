"""Single-GPU adapter using the project's verified BF16 inference configuration."""
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic
from xml.etree import ElementTree
import logging
import re

from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from transformers import AutoModel, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models' / 'Unlimited-SVG'
MAX_NEW_TOKENS = 30000
PREVIEW_INTERVAL = 0.2
_active_progress = ContextVar('generation_progress', default=None)


class GenerationCancelled(Exception):
    """The caller requested cancellation of this conversion."""


class IncompleteSVGError(ValueError):
    """Generation ended before a complete SVG element was available."""


class GenerationProgress:
    def __init__(self):
        self._lock = Lock()
        self._cancelled = Event()
        self._input_tokens = None
        self._output_tokens = 0
        self._preview_version = 0
        self._preview_text = ''

    def snapshot(self):
        with self._lock:
            return {'input_tokens': self._input_tokens, 'output_tokens': self._output_tokens,
                    'max_new_tokens': MAX_NEW_TOKENS}

    def preview_snapshot(self) -> tuple[int, str]:
        with self._lock:
            return self._preview_version, self._preview_text

    def _publish_preview(self, text):
        with self._lock:
            if text != self._preview_text:
                self._preview_text = text
                self._preview_version += 1

    def cancel(self):
        self._cancelled.set()

    def raise_if_cancelled(self):
        if self._cancelled.is_set():
            raise GenerationCancelled()

    def _start(self, input_length):
        self._publish_preview('')
        with self._lock:
            self._input_tokens = input_length
            self._output_tokens = 0

    def _record_step(self, sequence_length):
        with self._lock:
            self._output_tokens = sequence_length - self._input_tokens
        return self._cancelled.is_set()


class _CountGeneratedTokens(StoppingCriteria):
    def __init__(self, progress, input_ids, tokenizer):
        self.progress = progress
        self.tokenizer = tokenizer
        self.prompt_length = input_ids.shape[-1]
        self.cursor = self.prompt_length
        self.window_ids = []
        self.prefix = ''
        self.skip_chars = 0
        self.next_preview = monotonic() + PREVIEW_INTERVAL
        progress._start(self.prompt_length)
        # The studio generates one sequence per image, with greedy decoding.
        self.keep_going = input_ids.new_zeros((input_ids.shape[0],), dtype=torch.bool)

    def _update_preview(self, input_ids):
        self.window_ids.extend(input_ids[0, self.cursor:].tolist())
        self.cursor = input_ids.shape[-1]
        window_text = self.tokenizer.decode(self.window_ids, skip_special_tokens=True)
        text = self.prefix + window_text[self.skip_chars:]
        self.progress._publish_preview(text)

        # Bound repeated decoding and retain enough context for byte-split Unicode.
        if len(self.window_ids) >= 256:
            self.window_ids = self.window_ids[-32:]
            overlap = self.tokenizer.decode(self.window_ids, skip_special_tokens=True)
            # In isolation the overlap can start partway through a UTF-8 character.
            skip = 0
            while not text.endswith(overlap[skip:]):
                skip += 1
            self.skip_chars = skip
            self.prefix = text[:len(text) - (len(overlap) - skip)]

    def finish_preview(self, result):
        try:
            sequences = getattr(result, 'sequences', result)
            generated_ids = sequences[0, self.prompt_length:].tolist()
            self.progress._publish_preview(self.tokenizer.decode(generated_ids, skip_special_tokens=True))
        except Exception:
            logging.getLogger(__name__).warning('Could not decode final preview', exc_info=True)

    def __call__(self, input_ids, scores, **kwargs):
        if self.progress._record_step(input_ids.shape[-1]):
            return torch.ones_like(self.keep_going)
        if monotonic() >= self.next_preview:
            try:
                self._update_preview(input_ids)
                self.next_preview = monotonic() + PREVIEW_INTERVAL
            except Exception:
                self.next_preview = float('inf')
                logging.getLogger(__name__).warning('Could not decode live preview', exc_info=True)
        return self.keep_going


@lru_cache(maxsize=1)
def load_engine():
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    shards = list(MODEL.glob('model*.safetensors'))
    options = {'low_cpu_mem_usage': True}
    if len(shards) == 1:
        with safe_open(shards[0], framework='pt', device='cpu') as shard:
            has_metadata = shard.metadata() is not None
        if not has_metadata:
            options = {'low_cpu_mem_usage': False, 'state_dict': load_file(shards[0])}
    model = AutoModel.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True,
                                      use_safetensors=True, torch_dtype=torch.bfloat16,
                                      attn_implementation='eager', **options).eval().cuda()
    original_generate = model.generate
    def generate(*args, **kwargs):
        kwargs.pop('temperature', None)
        kwargs.update(max_new_tokens=MAX_NEW_TOKENS, no_repeat_ngram_size=0, do_sample=False, repetition_penalty=1)
        progress = _active_progress.get()
        if progress is None:
            return original_generate(*args, **kwargs)
        progress.raise_if_cancelled()
        input_ids = args[0] if args else kwargs.get('input_ids', kwargs.get('inputs'))
        criteria = StoppingCriteriaList(kwargs.get('stopping_criteria') or ())
        observer = _CountGeneratedTokens(progress, input_ids, tokenizer)
        criteria.append(observer)
        kwargs['stopping_criteria'] = criteria
        result = original_generate(*args, **kwargs)
        progress.raise_if_cancelled()
        observer.finish_preview(result)
        return result
    model.generate = generate
    return tokenizer, model

def convert(image, progress=None):
    if progress is None:
        progress = GenerationProgress()
    progress.raise_if_cancelled()
    tokenizer, model = load_engine()
    progress.raise_if_cancelled()
    image = ImageOps.exif_transpose(image).convert('RGBA')
    background = Image.new('RGB', image.size, 'white')
    background.paste(image, mask=image.getchannel('A'))
    with TemporaryDirectory() as working:
        source = Path(working) / 'input.png'
        ImageOps.pad(background, (2048, 2048), method=Image.Resampling.BICUBIC,
                     color=(127, 127, 127)).save(source)
        progress.raise_if_cancelled()
        token = _active_progress.set(progress)
        try:
            with torch.inference_mode():
                raw = model.infer(tokenizer, prompt='<image> SVG:', image_file=str(source),
                                  output_path=working, base_size=2048, image_size=2048,
                                  crop_mode=False, eval_mode=True)
        finally:
            _active_progress.reset(token)
    progress.raise_if_cancelled()
    match = re.search(r'<svg\b.*?</svg>', raw, re.DOTALL)
    if not match: raise IncompleteSVGError('The model returned an incomplete SVG')
    svg = match.group()
    root = ElementTree.fromstring(svg)
    if root.tag.rsplit('}', 1)[-1] != 'svg': raise ValueError('Invalid SVG root')
    return svg
