from __future__ import annotations

import fcntl
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCKS = ROOT / 'envs' / 'locks'

def install() -> None:
    from rsigui.baselines import policy_loop as PL
    if getattr(PL.Trainer.update, '_gpulock', False):
        return
    orig = PL.Trainer.update

    def update(self, request, req_path):
        out = Path(request['out'])
        if (out / 'DONE').exists() or self.dry_run:
            return orig(self, request, req_path)
        LOCKS.mkdir(parents=True, exist_ok=True)
        fds = []
        t0 = time.time()
        try:
            for g in sorted(self.gpus):
                f = open(LOCKS / f'gpu_{g}.lock', 'a')
                fcntl.flock(f, fcntl.LOCK_EX)
                fds.append(f)
            waited = time.time() - t0
            if waited > 60:
                print(f'[gpulock] {Path(req_path).name}: waited {waited / 60:.0f} min for GPU {",".join(self.gpus)}',
                      flush=True)
            return orig(self, request, req_path)
        finally:
            for f in fds:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
    update._gpulock = True
    PL.Trainer.update = update
