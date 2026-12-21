import hashlib
import json
from pathlib import Path

import baba
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

def layout_hash(task: str, seed: int) -> str:
    env = baba.make(task)
    env.reset(seed=seed)
    return f'{task}:' + hashlib.md5(np.asarray(env.unwrapped.grid.encode()).tobytes()).hexdigest()[:16]

def main():
    br = json.loads((ROOT / 'splits/balrog.json').read_text())
    pairs = [(t, s) for d in (br['iid_eval']['babaisai'], br['val']['babaisai']) for t, seeds in d.items()
             for s in seeds]
    hashes = sorted({layout_hash(t, s) for t, s in pairs})
    (ROOT / 'splits/baba_eval_layout_hashes.json').write_text(json.dumps(hashes, indent=0) + '\n')
    print(f'{len(pairs)} eval/val instances -> {len(hashes)} distinct layouts')

if __name__ == '__main__':
    main()
