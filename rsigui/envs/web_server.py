from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urljoin, urlparse

ROOT = Path(__file__).resolve().parents[2]
VWA = ROOT / 'third_party/visualwebarena'
WAV = ROOT / 'third_party/webarena-verified'
VWA_CONFIGS = VWA / 'config_files/vwa/test_shopping.raw.json'
WAV_DATASET = WAV / 'assets/dataset/webarena-verified.json'
os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(ROOT / 'envs/ms-playwright'))

JUDGE_URL, JUDGE_MODEL = 'http://localhost:8001/v1', 'qwen3.8-27b-author'
ACCOUNTS = {'shopping': ('emma.lopez@gmail.com', 'Password.123'), 'reddit': ('MarvelsGrantMan136', 'test1234'),
            'shopping_admin': ('admin', 'admin1234')}
PANEL_W = 360
SAFE_STATIC = re.compile(r'^(?!.*\.(css|js|png|jpe?g|gif|svg|woff2?|ttf|ico|webp)(\?.*)?$).*$')
KEY_NAMES = {'ctrl': 'Control', 'control': 'Control', 'alt': 'Alt', 'shift': 'Shift', 'cmd': 'Meta', 'meta': 'Meta',
             'enter': 'Enter', 'return': 'Enter', 'esc': 'Escape', 'escape': 'Escape', 'tab': 'Tab',
             'backspace': 'Backspace', 'delete': 'Delete', 'del': 'Delete', 'space': 'Space', 'pageup': 'PageUp',
             'pagedown': 'PageDown', 'home': 'Home', 'end': 'End', 'up': 'ArrowUp', 'down': 'ArrowDown',
             'left': 'ArrowLeft', 'right': 'ArrowRight'}

ELEMENTS_JS = """() => {
  const out = [], W = innerWidth, H = innerHeight;
  for (const e of document.querySelectorAll('a,button,input,select,textarea,[role=button],[role=link],[onclick]')) {
    const r = e.getBoundingClientRect();
    if (r.width < 2 || r.height < 2 || r.bottom < 0 || r.right < 0 || r.top > H || r.left > W) continue;
    const s = getComputedStyle(e); if (s.visibility === 'hidden' || s.display === 'none') continue;
    let t = (e.innerText || e.value || e.placeholder || e.getAttribute('aria-label') || e.title || '').trim();
    if (e.tagName === 'SELECT') t = [...e.options].map(o => (o.selected ? '*' : '') + o.text.trim()).join('|');
    out.push({tag: e.tagName.toLowerCase(), type: e.type || null, text: t.replace(/\\s+/g, ' ').slice(0, 80),
              x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2)});
    if (out.length >= 150) break;
  }
  return out;
}"""
KIND_JS = """() => { const c = [...document.body.classList].filter(x => /^[a-z_]+(-[a-z_]+){2,}$/.test(x) &&
  !/^(page|layout|cms-page|navigation|product|category|categorypath)-/.test(x)); return c.length ? c[c.length - 1] : null; }"""
SELECT_JS = """([x, y, text]) => {
  let e = document.elementFromPoint(x, y);
  while (e && e.tagName !== 'SELECT') e = e.parentElement;
  if (!e) return 'no <select> at this point';
  const t = text.trim().toLowerCase();
  const o = [...e.options].find(o => o.text.trim().toLowerCase() === t) ||
            [...e.options].find(o => o.text.trim().toLowerCase().includes(t));
  if (!o) return 'no option ' + JSON.stringify(text) + '; options: ' + [...e.options].map(o => o.text.trim()).join(' | ');
  e.value = o.value; e.dispatchEvent(new Event('input', {bubbles: true})); e.dispatchEvent(new Event('change', {bubbles: true}));
  return null;
}"""

def _judge_client():
    from openai import OpenAI
    return OpenAI(base_url=os.environ.get('RSIGUI_WEB_JUDGE_URL', JUDGE_URL), api_key='EMPTY', timeout=600)

JUDGE_LOG: list[dict] = []

def _vote(messages) -> tuple[str, list[str]]:
    import collections
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rsigui.sampling import JUDGE_MAX_TOKENS, JUDGE_VOTES, WRITER, request_kwargs
    kw, xb = request_kwargs(WRITER)
    outs = []
    for _ in range(2):
        try:
            r = _judge_client().chat.completions.create(
                model=os.environ.get('RSIGUI_WEB_JUDGE_MODEL', JUDGE_MODEL), messages=messages, n=JUDGE_VOTES,
                max_tokens=JUDGE_MAX_TOKENS, reasoning_effort=WRITER['reasoning_effort'], extra_body=xb, **kw)
            outs = [o for o in ((c.message.content or '').strip() for c in r.choices) if o]
        except Exception:
            outs = []
        if outs:
            break
    if not outs:
        raise RuntimeError('judge: no usable vote')
    norm = [_verdict(o) for o in outs]
    best = collections.Counter(norm).most_common(1)[0][0]
    return outs[norm.index(best)], outs

def _verdict(text: str) -> str:
    t = text.lower()
    if 'partially correct' in t:
        return 'incorrect'
    for k in ('incorrect', 'correct', 'different', 'same'):
        if k in t:
            return k
    first = re.findall(r'[a-z0-9]+', t)[:3]
    return ' '.join(first) or t.strip()

def judge_chat(model=None, messages=None, temperature=0, max_tokens=768, top_p=1.0, context_length=0,
               stop_token=None, **_) -> str:
    out, votes = _vote(messages)
    JUDGE_LOG.append({'kind': 'fuzzy', 'replaces': model, 'prompt': messages[-1]['content'], 'response': out,
                      'votes': votes})
    return out

def judge_vqa(images, prompts, max_new_tokens: int = 32) -> list[str]:
    from PIL import Image
    cl, outs = _judge_client(), []
    for img, prompt in zip(images, prompts or [None] * len(images)):
        img = img.convert('RGB')
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        q = prompt or 'Describe the image in one sentence.'
        out, votes = _vote([{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()}},
            {'type': 'text', 'text': f'{q}\nAnswer in a few words (for a yes/no question: yes or no).'}]}])
        JUDGE_LOG.append({'kind': 'vqa', 'replaces': 'Salesforce/blip2-flan-t5-xl', 'prompt': q, 'response': out,
                          'votes': votes})
        outs.append(out)
    return outs

def load_vwa_evaluators(shopping_url: str):
    os.environ.update(DATASET='visualwebarena', SHOPPING=shopping_url, REDDIT='http://unused-reddit',
                      WIKIPEDIA='http://unused-wikipedia', HOMEPAGE='http://unused-homepage',
                      CLASSIFIEDS='http://unused-classifieds', CLASSIFIEDS_RESET_TOKEN='unused')

    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        m.__path__ = []
        sys.modules[name] = m
        return m

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m

    def no_ssim(*_):
        raise NotImplementedError('eval_fuzzy_image_match (SSIM) is not used by the RSIGUI web splits')

    stub('browser_env')
    stub('browser_env.actions', Action=dict)
    stub('browser_env.utils', StateInfo=dict)
    load('browser_env.env_config', VWA / 'browser_env/env_config.py')
    stub('llms')
    stub('llms.providers')
    stub('llms.providers.openai_utils', generate_from_openai_chat_completion=judge_chat)
    stub('evaluate', load=lambda *a, **k: (_ for _ in ()).throw(NotImplementedError('StringSoftEvaluator')))
    stub('evaluation_harness')
    stub('evaluation_harness.image_utils', get_image_ssim=no_ssim)
    load('evaluation_harness.helper_functions', VWA / 'evaluation_harness/helper_functions.py')
    return load('evaluation_harness.evaluators', VWA / 'evaluation_harness/evaluators.py')

class WebServerEnv:
    def __init__(self, site: str, site_port: int, container: str | None, reset: str, viewport: tuple[int, int],
                 run_dir: Path, host: str = 'localhost'):
        from playwright.sync_api import sync_playwright
        self.site, self.site_port, self.container, self.reset_mode = site, site_port, container, reset
        self.base = f'http://{host}:{site_port}'
        self.vw, self.vh = viewport
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self.pw = sync_playwright().start()
        self.browser = None
        self.context = self.page = None
        self.task: dict | None = None
        self.answer_text: str | None = None
        self.panel = None
        self.score_cache: dict | None = None
        self.dirty = reset == 'episode'
        self.reset_thread: threading.Thread | None = None
        self.reset_log: list[dict] = []
        self.vwa = load_vwa_evaluators(self.base) if site == 'shopping' else None
        self.vwa_tasks = {t['task_id']: t for t in json.loads(VWA_CONFIGS.read_text())}
        self.wav = None
        self.wav_tasks = {t['task_id']: t for t in json.loads(WAV_DATASET.read_text())}
        if self.dirty:
            self.reset_async()

    def _reset(self):
        t0 = time.time()
        env = dict(os.environ, DB_RAM='1')
        ok = False
        for _ in range(2):
            p = subprocess.run(['bash', str(ROOT / 'scripts/web_env.sh'), 'one', self.site, self.container,
                                str(self.site_port)], env=env, capture_output=True, text=True, timeout=900)
            if p.returncode == 0:
                ok = True
                break
        self.reset_log.append({'ok': ok, 'sec': round(time.time() - t0, 1), 'out': p.stdout.strip()[-200:]})
        self.dirty = not ok

    def reset_async(self):
        if self.reset_mode != 'episode' or (self.reset_thread and self.reset_thread.is_alive()):
            return
        self.reset_thread = threading.Thread(target=self._reset, daemon=True)
        self.reset_thread.start()

    def wait_clean(self, timeout: float = 900):
        if self.reset_mode != 'episode':
            return
        if self.dirty and not (self.reset_thread and self.reset_thread.is_alive()):
            self.reset_async()
        if self.reset_thread:
            self.reset_thread.join(timeout)
        if self.dirty:
            raise RuntimeError(f'site reset failed: {self.reset_log[-1:]}')

    def _browser(self):
        if self.browser is None or not self.browser.is_connected():
            self.browser = self.pw.chromium.launch(headless=True, args=['--disable-dev-shm-usage'])
        return self.browser

    def _login_state(self) -> dict:
        user, pw = ACCOUNTS[self.site]
        ctx = self._browser().new_context(viewport={'width': 1280, 'height': 720})
        page = ctx.new_page()
        try:
            if self.site == 'shopping':
                page.goto(f'{self.base}/customer/account/login/')
                page.get_by_label('Email', exact=True).fill(user)
                page.get_by_label('Password', exact=True).fill(pw)
                page.get_by_role('button', name='Sign In').click()
            elif self.site == 'shopping_admin':
                page.goto(f'{self.base}/admin')
                page.get_by_placeholder('user name').fill(user)
                page.get_by_placeholder('password').fill(pw)
                page.get_by_role('button', name='Sign in').click()
            else:
                page.goto(f'{self.base}/login')
                page.get_by_label('Username').fill(user)
                page.get_by_label('Password').fill(pw)
                page.get_by_role('button', name='Log in').click()
            page.wait_for_load_state('load', timeout=30000)
            time.sleep(1)
            return ctx.storage_state()
        finally:
            ctx.close()

    def _close_context(self):
        if self.context is not None:
            try:
                self.context.close()
            except Exception:
                pass
        self.context = self.page = None

    def _on_page(self, page):
        page.on('dialog', lambda d: d.accept())
        self.page = page

    def _settle(self, timeout_ms: int = 5000):
        time.sleep(0.4)
        try:
            self._page().wait_for_load_state('load', timeout=timeout_ms)
        except Exception:
            pass

    def _render(self, s: str) -> str:
        admin = self.base + '/admin'
        return s.replace('__SHOPPING_ADMIN__', admin).replace('__SHOPPING__', self.base).replace('__REDDIT__', self.base)

    def start(self, source: str, task_id: int) -> dict:
        self.wait_clean()
        self._close_context()
        self.answer_text, self.score_cache, self.panel = None, None, None
        JUDGE_LOG.clear()
        if source == 'vwa':
            raw = self.vwa_tasks[task_id]
            cfg = json.loads(self._render(json.dumps(raw)))
            cfg['storage_state'] = None
            cfg_file = self.run_dir / 'task.json'
            cfg_file.write_text(json.dumps(cfg))
            urls = cfg['start_url'].split(' |AND| ')
            images = cfg.get('image') or []
            images = [images] if isinstance(images, str) else images
            self.panel = self._make_panel(images) if images else None
            self.task = {'source': 'vwa', 'task_id': task_id, 'config_file': str(cfg_file), 'config': cfg}
            har = None
        else:
            raw = self.wav_tasks[task_id]
            urls = [self._render(u) for u in raw['start_urls']]
            har = self.run_dir / 'network.har'
            har.unlink(missing_ok=True)
            self.task = {'source': 'wav', 'task_id': task_id, 'har': str(har)}
        state = self._login_state()
        kw = dict(viewport={'width': self.vw, 'height': self.vh}, storage_state=state, device_scale_factor=1)
        if har is not None:
            kw.update(record_har_path=str(har), record_har_content='embed', record_har_url_filter=SAFE_STATIC)
        self.context = self._browser().new_context(**kw)
        self.context.on('page', self._on_page)
        self.context.set_default_timeout(30000)
        for u in urls:
            p = self.context.new_page()
            self._on_page(p)
            try:
                p.goto(u, wait_until='load', timeout=60000)
            except Exception:
                pass
        self.page = self.context.pages[0]
        self.page.bring_to_front()
        if self.reset_mode == 'episode':
            self.dirty = True
        return {'url': self.page.url}

    def _make_panel(self, paths: list[str]):
        from PIL import Image, ImageDraw, ImageFont
        panel = Image.new('RGB', (PANEL_W, self.vh), (245, 245, 245))
        d, font = ImageDraw.Draw(panel), ImageFont.load_default(size=18)
        d.line([(0, 0), (0, self.vh)], fill=(120, 120, 120), width=3)
        y, slot = 8, (self.vh - 8) // max(1, len(paths))
        for i, p in enumerate(paths):
            img = Image.open(VWA / p if not p.startswith('http') else io.BytesIO(
                __import__('requests').get(p, timeout=60).content)).convert('RGB')
            d.text((12, y), f'Input image {i + 1}' if len(paths) > 1 else 'Input image', fill=(0, 0, 0), font=font)
            img.thumbnail((PANEL_W - 24, slot - 36))
            panel.paste(img, (12, y + 26))
            y += slot
        return panel

    def finish(self) -> dict:
        self._close_context()
        self.task = None
        self.reset_async()
        return {}

    def _page(self):
        if self.page is None or self.page.is_closed():
            pages = [p for p in (self.context.pages if self.context else []) if not p.is_closed()]
            if pages:
                self.page = pages[-1]
            elif self.context is not None:
                self._on_page(self.context.new_page())
                self.page.goto(self.base)
        return self.page

    def screen(self, with_elements: bool) -> dict:
        from PIL import Image
        page = self._page()
        try:
            png = page.screenshot(timeout=20000)
        except Exception:
            time.sleep(1)
            png = page.screenshot(timeout=20000)
        if self.panel is not None:
            img = Image.open(io.BytesIO(png)).convert('RGB')
            out = Image.new('RGB', (img.width + PANEL_W, img.height), (255, 255, 255))
            out.paste(img, (0, 0))
            out.paste(self.panel.resize((PANEL_W, img.height)) if self.panel.height != img.height else self.panel,
                      (img.width, 0))
            buf = io.BytesIO()
            out.save(buf, format='PNG')
            png = buf.getvalue()
        try:
            title = page.title()
            kind = page.evaluate(KIND_JS) if self.site != 'reddit' else None
        except Exception:
            title, kind = '', None
        if not kind:
            seg = [s for s in urlparse(page.url).path.split('/') if s and s != 'admin']
            kind = ('forum' if len(seg) <= 2 else 'submission') if seg[:1] == ['f'] else (seg[0] if seg else 'home')
        d = {'png': base64.b64encode(png).decode(), 'url': page.url, 'title': title, 'kind': kind,
             'viewport': [self.vw, self.vh], 'tabs': len(self.context.pages) if self.context else 0}
        if with_elements:
            try:
                d['elements'] = page.evaluate(ELEMENTS_JS)
            except Exception:
                d['elements'] = []
        return d

    def _xy(self, a) -> tuple[float, float]:
        x, y = float(a['x']), float(a['y'])
        if not (0 <= x < self.vw and 0 <= y < self.vh):
            raise ValueError(f'({x:.0f}, {y:.0f}) is outside the web page')
        return x, y

    def _same_site(self, url: str) -> str:
        url = urljoin(self.base + '/', url.strip())
        if not urlparse(url).scheme:
            url = 'http://' + url
        u, b = urlparse(url), urlparse(self.base)
        if (u.hostname, u.port) != (b.hostname, b.port):
            raise ValueError(f'goto is limited to the task site {self.base}')
        return url

    def act(self, a: dict) -> dict:
        t = a.get('action_type')
        page = self._page()
        if t == 'click':
            page.mouse.click(*self._xy(a))
        elif t == 'type':
            if 'x' in a:
                page.mouse.click(*self._xy(a))
                page.evaluate("() => { const e = document.activeElement; if (e && e.select) e.select(); }")
            page.keyboard.type(a.get('text', ''), delay=10)
            if a.get('press_enter'):
                page.keyboard.press('Enter')
        elif t == 'key':
            keys = [k.strip() for k in str(a.get('keys', '')).replace(' ', '+').split('+') if k.strip()]
            page.keyboard.press('+'.join(KEY_NAMES.get(k.lower(), k) for k in keys))
        elif t == 'scroll':
            x, y = self._xy(a) if 'x' in a else (self.vw / 2, self.vh / 2)
            page.mouse.move(x, y)
            page.mouse.wheel(0, (1 if a.get('direction', 'down') == 'down' else -1) * int(self.vh * 0.66))
        elif t == 'select':
            err = page.evaluate(SELECT_JS, [*self._xy(a), a.get('text', '')])
            if err:
                raise ValueError(err)
        elif t == 'go_back':
            page.go_back(timeout=30000)
        elif t == 'goto':
            page.goto(self._same_site(a.get('url', '')), timeout=60000)
        elif t == 'wait':
            time.sleep(float(a.get('time', 2)))
        elif t == 'answer':
            self.answer_text = a.get('text', '')
        else:
            raise ValueError(f'unknown action {t}')
        self._settle()
        return {'url': self._page().url}

    def score(self) -> dict:
        if self.score_cache is not None:
            return self.score_cache
        t0 = time.time()
        if self.task['source'] == 'vwa':
            ev = self.vwa.evaluator_router(self.task['config_file'], captioning_fn=judge_vqa)
            traj = [{'observation': {}, 'info': {}}, {'answer': self.answer_text or ''}]
            try:
                s, err = float(ev(traj, self.task['config_file'], self._page())), None
            except Exception as e:
                s, err = 0.0, f'{type(e).__name__}: {e}'
        else:
            from webarena_verified.api import WebArenaVerified
            from webarena_verified.types.config import WebArenaVerifiedConfig
            if self.wav is None:
                key = {'reddit': '__REDDIT__', 'shopping_admin': '__SHOPPING_ADMIN__', 'shopping': '__SHOPPING__'}
                url = self.base + ('/admin' if self.site == 'shopping_admin' else '')
                self.wav = WebArenaVerified(config=WebArenaVerifiedConfig(environments={key[self.site]: {'urls': [url]}}))
            self._close_context()
            r = self.wav.evaluate_task(task_id=self.task['task_id'], agent_response=self.answer_text,
                                       network_trace=Path(self.task['har']))
            s, err = float(r.score), r.error_msg
        self.score_cache = {'score': s, 'error': err, 'answer': self.answer_text, 'judge_calls': list(JUDGE_LOG),
                            'sec': round(time.time() - t0, 1)}
        return self.score_cache

    def healthy(self) -> dict:
        self.wait_clean()
        state = self._login_state()
        ctx = self._browser().new_context(viewport={'width': self.vw, 'height': self.vh}, storage_state=state)
        try:
            page = ctx.new_page()
            r = page.goto(self.base + ('/admin' if self.site == 'shopping_admin' else '/'), timeout=60000)
            ok = bool(r and r.status == 200)
            return {'ok': ok, 'url': page.url, 'title': page.title()}
        finally:
            ctx.close()

def make_handler(env: WebServerEnv):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _route(self, body):
            p = urlparse(self.path).path
            if p == '/health':
                busy = bool(env.reset_thread and env.reset_thread.is_alive())
                return {'status': 'ok', 'site': env.site, 'base': env.base, 'resetting': busy, 'dirty': env.dirty,
                        'reset_log': env.reset_log[-3:]}
            if p == '/healthy':
                return env.healthy()
            if p == '/start':
                return env.start(body['source'], int(body['task_id']))
            if p == '/screen':
                return env.screen(bool(body.get('with_elements')))
            if p == '/act':
                return env.act(body)
            if p == '/answer':
                env.answer_text = body.get('text', '')
                return {}
            if p == '/score':
                return env.score()
            if p == '/finish':
                return env.finish()
            raise KeyError(p)

        def _handle(self):
            n = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(n) or b'{}') if n else {}
            try:
                self._send(200, self._route(body))
            except KeyError as e:
                self._send(404, {'error': f'not found: {e}'})
            except Exception as e:
                self._send(500, {'error': f'{type(e).__name__}: {e}', 'trace': traceback.format_exc()[-1500:]})

        do_GET = do_POST = _handle

    return H

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--site', choices=['shopping', 'shopping_admin', 'reddit'], default='shopping')
    ap.add_argument('--site-port', type=int, required=True)
    ap.add_argument('--container', default=None, help='site container (required for --reset episode)')
    ap.add_argument('--reset', choices=['episode', 'none'], default='none')
    ap.add_argument('--viewport', default='1280x1440')
    a = ap.parse_args()
    if a.reset == 'episode' and not a.container:
        ap.error('--reset episode needs --container')
    vw, vh = (int(v) for v in a.viewport.split('x'))
    env = WebServerEnv(a.site, a.site_port, a.container, a.reset, (vw, vh), ROOT / f'envs/web/run/{a.port}')
    srv = HTTPServer(('127.0.0.1', a.port), make_handler(env))
    print(f'web server :{a.port} site={a.site} base={env.base} reset={a.reset}', flush=True)
    srv.serve_forever()

if __name__ == '__main__':
    main()
