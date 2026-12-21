from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

LOCK = threading.Lock()
BACKENDS: list[str] = []
INFLIGHT: dict[str, int] = {}
SESSION = requests.Session()
SESSION.mount('http://', requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=512))

def pick() -> str:
    with LOCK:
        b = min(BACKENDS, key=lambda x: INFLIGHT[x])
        INFLIGHT[b] += 1
        return b

def done(b: str) -> None:
    with LOCK:
        INFLIGHT[b] -= 1

class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str = 'application/json'):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> bytes:
        n = int(self.headers.get('Content-Length') or 0)
        return self.rfile.read(n) if n else b''

    def do_GET(self):
        try:
            if self.path.rstrip('/') == '/v1/models':
                lists = [SESSION.get(b + '/v1/models', timeout=30).json() for b in BACKENDS]
                ids = set.intersection(*[{m['id'] for m in x['data']} for x in lists])
                out = {**lists[0], 'data': [m for m in lists[0]['data'] if m['id'] in ids]}
                return self._send(200, json.dumps(out).encode())
            r = SESSION.get(BACKENDS[0] + self.path, timeout=60)
            return self._send(r.status_code, r.content, r.headers.get('Content-Type', 'text/plain'))
        except Exception as e:
            return self._send(502, json.dumps({'error': repr(e)}).encode())

    def do_POST(self):
        body = self._body()
        hdr = {'Content-Type': self.headers.get('Content-Type', 'application/json')}
        p = self.path.rstrip('/')
        try:
            if p in ('/v1/load_lora_adapter', '/v1/unload_lora_adapter'):
                res = []
                for b in BACKENDS:
                    r = SESSION.post(b + self.path, data=body, headers=hdr, timeout=900)
                    t = r.text.lower()
                    ok = r.status_code == 200 or 'already' in t or ('not found' in t and 'unload' in p) \
                        or ('does not exist' in t and 'unload' in p)
                    res.append((b, r.status_code, r.text[:300], ok))
                if all(x[3] for x in res):
                    return self._send(200, res[0][2].encode() if res[0][1] == 200 else b'"ok"', 'text/plain')
                return self._send(500, json.dumps({'error': [x[:3] for x in res if not x[3]]}).encode())
            b = pick()
            try:
                r = SESSION.post(b + self.path, data=body, headers=hdr, timeout=1800)
            finally:
                done(b)
            return self._send(r.status_code, r.content, r.headers.get('Content-Type', 'application/json'))
        except Exception as e:
            return self._send(502, json.dumps({'error': repr(e)}).encode())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8020)
    ap.add_argument('--backends', required=True, help='comma list of local ports')
    a = ap.parse_args()
    BACKENDS.extend(f'http://127.0.0.1:{p}' for p in a.backends.split(','))
    INFLIGHT.update({b: 0 for b in BACKENDS})
    ThreadingHTTPServer.request_queue_size = 1024
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), H)
    srv.daemon_threads = True
    print(f'lora_proxy on 127.0.0.1:{a.port} -> {BACKENDS}', flush=True)
    srv.serve_forever()

if __name__ == '__main__':
    main()
