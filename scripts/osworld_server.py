from __future__ import annotations

import argparse
import atexit
import io
import json
import logging
import os
import shutil
import signal
import sys
import threading
import time
import traceback
import uuid
from hashlib import sha1
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party' / 'OSWorld'))
sys.path.insert(0, str(ROOT))

import docker
import requests
from flask import Flask, Response, jsonify, request
from PIL import Image, ImageChops

import desktop_env.desktop_env as dmod
from desktop_env.evaluators import getters, metrics
from desktop_env.providers.base import Provider
from rsigui.envs import osworld_checks

API_PORT, VM_PORT, CDP_PORT, VNC_PORT, VLC_PORT = 18000, 18100, 18200, 18300, 18400
IMAGE = 'rsigui/osworld-docker:sec1'
OSW = ROOT / 'envs' / 'osworld'
log = logging.getLogger('rsig.osworld')

class FixedDockerProvider(Provider):

    def __init__(self, index: int, ram: str = '4G', cpus: int = 4, disk: str = '32G'):
        super().__init__(None)
        self.client = docker.from_env()
        self.name = f'rsigui_osw_{index}'
        self.ports = {5000: VM_PORT + index, 9222: CDP_PORT + index, 8006: VNC_PORT + index,
                      8080: VLC_PORT + index}
        self.env = {'DISK_SIZE': disk, 'RAM_SIZE': ram, 'CPU_CORES': str(cpus)}

    def start_emulator(self, path_to_vm: str, headless: bool, os_type: str):
        self.stop_emulator(path_to_vm)
        self.client.containers.run(
            IMAGE, name=self.name, environment=self.env, cap_add=['NET_ADMIN'], devices=['/dev/kvm'],
            volumes={os.path.abspath(path_to_vm): {'bind': '/System.qcow2', 'mode': 'ro'}},
            ports={k: ('127.0.0.1', v) for k, v in self.ports.items()}, labels={'rsigui': 'osworld'},
            detach=True, auto_remove=True)
        t0 = time.time()
        while time.time() - t0 < 300:
            try:
                if requests.get(f'http://localhost:{self.ports[5000]}/screenshot', timeout=(5, 10)).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise TimeoutError(f'{self.name}: VM not ready after 300 s')

    def get_ip_address(self, path_to_vm: str) -> str:
        p = self.ports
        return f'localhost:{p[5000]}:{p[9222]}:{p[8006]}:{p[8080]}'

    def save_state(self, path_to_vm: str, snapshot_name: str):
        raise NotImplementedError

    def revert_to_snapshot(self, path_to_vm: str, snapshot_name: str):
        self.stop_emulator(path_to_vm)

    def stop_emulator(self, path_to_vm: str = '', *args, **kwargs):
        for _ in range(60):
            try:
                c = self.client.containers.get(self.name)
            except docker.errors.NotFound:
                return
            try:
                if c.status == 'running':
                    c.kill()
                else:
                    c.remove(force=True, v=True)
            except docker.errors.APIError:
                pass
            time.sleep(1)
        raise RuntimeError(f'could not remove {self.name}')

def _mirror(url: str) -> Path:
    d = OSW / 'mirror'
    d.mkdir(parents=True, exist_ok=True)
    p = d / (sha1(url.encode()).hexdigest()[:16] + '_' + os.path.basename(url.split('?')[0])[-80:])
    if not p.exists():
        tmp = p.with_name(p.name + f'.tmp{uuid.uuid4().hex[:8]}')
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(tmp, 'wb') as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        os.replace(tmp, p)
    return p

def _link(src: Path, dst: str) -> None:
    if not os.path.exists(dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy(src, dst)

def prefetch(task: dict, cache_dir: str) -> None:
    for step in task.get('config', []) + task.get('evaluator', {}).get('postconfig', []):
        if step['type'] == 'download':
            for f in step['parameters']['files']:
                _link(_mirror(f['url']), os.path.join(cache_dir, '{}_{}'.format(
                    uuid.uuid5(uuid.NAMESPACE_URL, f['url']), os.path.basename(f['path']))))
    ev = task.get('evaluator', {})
    for key in ('result', 'expected'):
        gs = ev.get(key) or []
        for g in gs if isinstance(gs, list) else [gs]:
            if g and g.get('type') == 'cloud_file':
                paths, dests = (g['path'], g['dest']) if g.get('multi') else ([g['path']], [g['dest']])
                for u, dname in zip(paths, dests):
                    _link(_mirror(u), os.path.join(cache_dir, dname))

def resolve_local(task: dict) -> dict:
    task = json.loads(json.dumps(task))
    for step in task.get('config', []):
        if step['type'] == 'upload_file':
            for f in step['parameters']['files']:
                if not os.path.isabs(f['local_path']):
                    f['local_path'] = str(ROOT / f['local_path'])
    return task

class VM:
    def __init__(self, index: int, vm_path: str, ram: str, cpus: int, settle: float):
        self.index, self.settle = index, settle
        self.provider = FixedDockerProvider(index, ram=ram, cpus=cpus)
        dmod.create_vm_manager_and_provider = lambda *a, **k: (None, self.provider)
        self.cache_base = str(OSW / 'cache' / f'vm{index}')
        shutil.rmtree(self.cache_base, ignore_errors=True)
        self.env = dmod.DesktopEnv(provider_name='docker', path_to_vm=vm_path, action_space='pyautogui',
                                   cache_dir=self.cache_base, require_a11y_tree=False, os_type='Ubuntu')
        self.task: dict | None = None

    def fresh(self) -> None:
        e = self.env
        if self.task is not None:
            shutil.rmtree(e.cache_dir, ignore_errors=True)
        if e.is_environment_used or self.task is not None:
            e._revert_to_snapshot()
            e._start_emulator()
            e.is_environment_used = False
        self.task = None
        e.action_history.clear()

    def start(self, task: dict) -> float:
        t0 = time.time()
        task = resolve_local(task)
        for attempt in range(2):
            self.fresh()
            e = self.env
            e._set_task_info(task)
            shutil.rmtree(e.cache_dir, ignore_errors=True)
            os.makedirs(e.cache_dir, exist_ok=True)
            prefetch(task, e.cache_dir)
            e.setup_controller.reset_cache_dir(e.cache_dir)
            self.task = task
            e.is_environment_used = True
            try:
                e.setup_controller.setup(e.config, False)
                break
            except Exception:
                if attempt == 1:
                    raise
                log.warning('setup failed, retrying on a fresh VM:\n%s', traceback.format_exc())
        self.wait_stable()
        e.action_history.clear()
        return time.time() - t0

    def screenshot(self) -> bytes:
        return self.env.controller.get_screenshot()

    def wait_stable(self) -> None:
        time.sleep(3)
        t0, prev = time.time(), None
        while time.time() - t0 < self.settle:
            png = self.screenshot()
            cur = Image.open(io.BytesIO(png)).convert('L').resize((192, 108)) if png else None
            if cur is not None and prev is not None:
                diff = ImageChops.difference(cur, prev).point(lambda v: 255 if v > 24 else 0)
                if sum(diff.histogram()[255:]) < 20:
                    return
            prev = cur
            time.sleep(2)

    def window(self) -> dict:
        out = self.env.controller.execute_python_command(
            "import subprocess as s; w = s.run(['xprop', '-root', '_NET_ACTIVE_WINDOW'], capture_output=True, "
            "text=True).stdout.split()[-1]; print(s.run(['xprop', '-id', w, 'WM_CLASS', '_NET_WM_NAME'], "
            "capture_output=True, text=True).stdout)") or {}
        wm_class, title = '', ''
        for line in (out.get('output') or '').splitlines():
            if line.startswith('WM_CLASS'):
                wm_class = line.split('=', 1)[1].split(',')[-1].strip().strip('"')
            elif line.startswith('_NET_WM_NAME'):
                title = line.split('=', 1)[1].strip().strip('"')
        return {'wm_class': wm_class, 'title': title}

    def act(self, action: dict) -> None:
        e = self.env
        e.is_environment_used = True
        if action.get('action_type') in ('WAIT', 'FAIL', 'DONE'):
            e.action_history.append({'action_type': action['action_type']})
            if action['action_type'] == 'WAIT':
                time.sleep(float(action.get('seconds', 2)))
            return
        e.action_history.append(action)
        e.controller.execute_python_command(action['command'])

    def score(self) -> float:
        if self.task is None:
            raise RuntimeError('no task started')
        return float(max(0.0, min(1.0, float(self.env.evaluate()))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, required=True)
    ap.add_argument('--vm', default=str(OSW / 'Ubuntu.qcow2'))
    ap.add_argument('--ram', default='4G')
    ap.add_argument('--cpus', type=int, default=4)
    ap.add_argument('--settle', type=float, default=20.0)
    ap.add_argument('--judge-url', default='http://localhost:8001/v1')
    a = ap.parse_args()
    os.chdir(ROOT / 'third_party' / 'OSWorld')
    logging.basicConfig(level=logging.INFO, format=f'%(asctime)s vm{a.index} %(name)s %(levelname)s %(message)s')
    logging.getLogger('werkzeug').setLevel(logging.WARNING)
    osworld_checks.register(metrics, getters, a.judge_url)

    vm = VM(a.index, a.vm, a.ram, a.cpus, a.settle)
    lock = threading.Lock()

    def shutdown(*_):
        try:
            vm.provider.stop_emulator()
        finally:
            os._exit(0)
    atexit.register(vm.provider.stop_emulator)
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    app = Flask(__name__)

    def guarded(fn):
        def wrap(*args, **kw):
            with lock:
                try:
                    return fn(*args, **kw)
                except Exception as ex:
                    log.error('%s failed:\n%s', fn.__name__, traceback.format_exc())
                    return jsonify({'status': 'error', 'error': f'{type(ex).__name__}: {ex}'[:2000]}), 500
        wrap.__name__ = fn.__name__
        return wrap

    @app.get('/health')
    def health():
        return jsonify({'status': 'ok', 'domain': 'osworld', 'index': a.index, 'task': (vm.task or {}).get('id')})

    @app.post('/reset')
    @guarded
    def reset():
        vm.fresh()
        ok = len(vm.screenshot() or b'') > 1000
        return jsonify({'status': 'ok' if ok else 'error'}), 200 if ok else 500

    @app.post('/start')
    @guarded
    def start():
        sec = vm.start(request.get_json())
        return jsonify({'status': 'ok', 'sec': round(sec, 1)})

    @app.get('/screenshot')
    @guarded
    def screenshot():
        return Response(vm.screenshot(), mimetype='image/png')

    @app.get('/window')
    @guarded
    def window():
        return jsonify(vm.window())

    @app.post('/act')
    @guarded
    def act():
        vm.act(request.get_json())
        return jsonify({'status': 'ok'})

    @app.post('/score')
    @guarded
    def score():
        return jsonify({'status': 'ok', 'score': vm.score()})

    @app.post('/finish')
    @guarded
    def finish():
        vm.fresh()
        return jsonify({'status': 'ok'})

    @app.post('/exec')
    @guarded
    def exec_():
        d = request.get_json()
        r = requests.post(f'http://localhost:{VM_PORT + a.index}/execute',
                          json={'command': d['command'], 'shell': d.get('shell', False)}, timeout=180)
        vm.env.is_environment_used = True
        return Response(r.content, status=r.status_code, mimetype='application/json')

    @app.post('/shutdown')
    def stop():
        threading.Thread(target=shutdown, daemon=True).start()
        return jsonify({'status': 'ok'})

    app.run(host='127.0.0.1', port=API_PORT + a.index, threaded=True)

if __name__ == '__main__':
    main()
