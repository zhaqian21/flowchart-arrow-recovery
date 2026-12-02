from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import asyncio
import json
import logging
import time
import uuid
from urllib.parse import urlsplit
from xml.etree.ElementTree import ParseError

from PIL import Image, UnidentifiedImageError
import tornado.httpserver
import tornado.web
from tornado.iostream import StreamClosedError
import torch

from engine import ROOT, GenerationCancelled, GenerationProgress, convert
from svg_output import IncompleteSVGError

STUDIO = ROOT / 'studio'
JOBS = ROOT / 'outputs' / 'web'
LIMIT = 16 * 1024 * 1024
POOL = ThreadPoolExecutor(max_workers=1)
GPU = torch.cuda.get_device_name(0)
ACTIVE = {}

def save_job(folder, state):
    tmp = folder / '.status.tmp'
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding='utf-8')
    tmp.replace(folder / 'status.json')

class ActiveJob:
    def __init__(self, job):
        self.id = job
        self.started = time.monotonic()
        self.progress = GenerationProgress()
        self.state = 'running'

    def snapshot(self):
        return {'id': self.id, 'state': self.state,
                'live_preview': self.state in ('running', 'cancelling'),
                'elapsed': round(time.monotonic() - self.started, 1),
                **self.progress.snapshot()}

    def cancel(self):
        self.state = 'cancelling'
        self.progress.cancel()

def read_job(job):
    if job in ACTIVE:
        return ACTIVE[job].snapshot()
    path = JOBS / job / 'status.json'
    if not path.is_file():
        raise tornado.web.HTTPError(404)
    state = json.loads(path.read_text(encoding='utf-8'))
    if state['state'] in ('running', 'cancelling'):
        state.update(state='error', error='服务已重新启动，请再次转换。')
    return state

def work(body, progress, raw_output_path):
    progress.raise_if_cancelled()
    with Image.open(BytesIO(body)) as image:
        return convert(image, progress, raw_output_path=raw_output_path)

async def run_job(folder, body):
    job = ACTIVE[folder.name]
    error = None
    try:
        svg = await asyncio.get_running_loop().run_in_executor(
            POOL, work, body, job.progress, folder / 'raw-output.txt'
        )
        job.progress.raise_if_cancelled()
        tmp = folder / '.result.tmp'
        tmp.write_text(svg, encoding='utf-8')
        tmp.replace(folder / 'result.svg')
        job.state = 'done'
    except GenerationCancelled:
        job.state = 'cancelled'
    except Exception as exc:
        if job.state == 'cancelling':
            job.state = 'cancelled'
        else:
            logging.exception('Conversion failed for %s', folder.name)
            job.state = 'error'
            if isinstance(exc, IncompleteSVGError):
                counts = job.progress.snapshot()
                if counts['output_tokens'] >= counts['max_new_tokens']:
                    error = '已达到生成上限，模型返回的 SVG 仍不完整。'
                else:
                    error = '模型已结束生成，但返回的 SVG 不完整。'
            elif isinstance(exc, ParseError):
                error = '模型生成的 SVG 格式无效，无法自动修复。'
            else:
                error = '转换失败，请换一张图片重试。'
    finally:
        state = job.snapshot()
        if error:
            state['error'] = error
        try:
            save_job(folder, state)
        finally:
            ACTIVE.pop(folder.name, None)

class Base(tornado.web.RequestHandler):
    def set_default_headers(self):
        self.set_header('X-Content-Type-Options','nosniff')
        self.set_header('Cache-Control','no-store')
        self.set_header('Referrer-Policy','no-referrer')
    def prepare(self):
        if self.request.host_name.lower() not in ('127.0.0.1', 'localhost', '::1'):
            raise tornado.web.HTTPError(403)
        if self.request.method == 'POST':
            origin = self.request.headers.get('Origin')
            if ((origin and urlsplit(origin).netloc != self.request.host)
                    or self.request.headers.get('Sec-Fetch-Site') == 'cross-site'):
                raise tornado.web.HTTPError(403)
    def write_error(self, status_code, **kwargs):
        reason = {400:'图片无效。',403:'此地址不允许访问服务。',404:'没有找到该任务或文件。',
                  409:'4090 正在处理另一张图，请稍后再试。',413:'图片过大，请缩小后重试。',
                  415:'请选择 PNG、JPEG、WebP 或 BMP 图片。'}.get(status_code, '服务暂时不可用。')
        self.finish({'error':reason})

class Home(Base):
    def get(self):
        self.set_header('Content-Type','text/html; charset=utf-8')
        self.finish((STUDIO/'index.html').read_bytes())

class Health(Base):
    def get(self):
        self.finish({'gpu':GPU,'model':'baidu/Unlimited-SVG','busy':bool(ACTIVE),
                     'live_preview':True})

class PreviewScript(Base):
    def get(self):
        self.set_header('Content-Type','application/javascript; charset=utf-8')
        self.finish((STUDIO / 'svg-preview.js').read_bytes())

class PreviewNotice(Base):
    def get(self):
        self.set_header('Content-Type','text/plain; charset=utf-8')
        self.finish((STUDIO / 'BAIDU-NOTICE.txt').read_bytes())

class Example(Base):
    def get(self):
        example = STUDIO / 'example.png'
        if not example.exists(): example = ROOT / 'examples' / 'logo.png'
        self.set_header('Content-Type','image/png')
        self.finish(example.read_bytes())

class Submit(Base):
    def post(self):
        mime = self.request.headers.get('Content-Type','').partition(';')[0].lower()
        if mime not in ('application/octet-stream','image/png','image/jpeg','image/webp','image/bmp','image/x-ms-bmp'):
            raise tornado.web.HTTPError(415)
        if ACTIVE: raise tornado.web.HTTPError(409)
        body = self.request.body
        if len(body) > LIMIT: raise tornado.web.HTTPError(413)
        try:
            with Image.open(BytesIO(body)) as img:
                if img.format not in ('PNG','JPEG','WEBP','BMP'): raise tornado.web.HTTPError(415)
                if img.width * img.height > 32_000_000: raise tornado.web.HTTPError(413)
                img.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            raise tornado.web.HTTPError(400)
        job = uuid.uuid4().hex
        folder = JOBS / job
        folder.mkdir(mode=0o700)
        active = ActiveJob(job)
        state = active.snapshot()
        save_job(folder, state)
        ACTIVE[job] = active
        tornado.ioloop.IOLoop.current().spawn_callback(run_job, folder, body)
        self.set_status(202)
        self.finish(state)

class Status(Base):
    def get(self, job):
        self.finish(read_job(job))

class LiveStream(Base):
    """Stream only decoder text; each connection starts with a full prefix."""
    def on_connection_close(self):
        self.disconnected = True
        super().on_connection_close()

    async def send_record(self, record):
        self.write(json.dumps(record, ensure_ascii=False) + '\n')
        await self.flush()

    async def get(self, job):
        active = ACTIVE.get(job)
        if active is None:
            read_job(job)  # Distinguish a finished job from an unknown ID.
        self.set_header('Content-Type', 'application/x-ndjson; charset=utf-8')
        self.set_header('X-Accel-Buffering', 'no')
        version, sent = -1, ''
        last_write = time.monotonic()
        self.disconnected = False
        try:
            while active is not None and not self.disconnected:
                current, text = active.progress.preview_snapshot()
                if current != version:
                    if version < 0 or not text.startswith(sent):
                        record = {'reset': text}
                    else:
                        record = {'text': text[len(sent):]}
                    await self.send_record(record)
                    sent, version = text, current
                    last_write = time.monotonic()
                elif time.monotonic() - last_write >= 10:
                    await self.send_record({})
                    last_write = time.monotonic()
                if ACTIVE.get(job) is not active:
                    break
                await asyncio.sleep(0.12)
            if not self.disconnected:
                await self.send_record({'end': True})
        except StreamClosedError:
            pass

class Cancel(Base):
    def post(self, job):
        active = ACTIVE.get(job)
        if active is not None:
            active.cancel()
            self.set_status(202)
        self.finish(read_job(job))

class Result(Base):
    def get(self, job):
        path=JOBS/job/'result.svg'
        if not path.is_file(): raise tornado.web.HTTPError(404)
        self.set_header('Content-Type','image/svg+xml; charset=utf-8')
        self.set_header('Content-Security-Policy',"sandbox; default-src 'none'; style-src 'unsafe-inline'")
        if self.get_argument('download','')=='1':
            self.set_header('Content-Disposition','attachment; filename="result.svg"')
        self.finish(path.read_bytes())

async def main():
    JOBS.mkdir(parents=True, exist_ok=True)
    app = tornado.web.Application([(r'/',Home),(r'/api/health',Health),(r'/example.png',Example),
        (r'/svg-preview\.js',PreviewScript),(r'/BAIDU-NOTICE\.txt',PreviewNotice),
        (r'/api/jobs',Submit),(r'/api/jobs/([a-f0-9]{32})',Status),
        (r'/api/jobs/([a-f0-9]{32})/stream',LiveStream),
        (r'/api/jobs/([a-f0-9]{32})/cancel',Cancel),
        (r'/api/jobs/([a-f0-9]{32})/result\.svg',Result)])
    server = tornado.httpserver.HTTPServer(app, max_body_size=LIMIT + 65536)
    server.listen(17860, address='127.0.0.1')
    print('Unlimited-SVG Studio listening on 127.0.0.1:17860 / '+GPU, flush=True)
    await asyncio.Event().wait()
if __name__=='__main__':
    asyncio.run(main())
