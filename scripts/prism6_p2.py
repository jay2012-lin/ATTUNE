from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import prism5_e8 as E

class P2(E.E8):
    def __init__(self, a):
        super().__init__(a)
        aw = json.loads((ROOT / 'splits/androidworld.json').read_text())
        tpl = aw['templates']
        allt = os.environ.get('PRISM_BASELINE_SAMPLER') == '1'
        self.templates = [t for t in sorted(aw['train_pool']['templates']) if allt or not tpl[t].get('single_instance')]
        self.reuse_ok = {t for t in self.templates if tpl[t].get('single_instance')} if allt else set()
        assert not set(self.templates) & set(aw['ood_test_unseen_app'])
        self.log(f'P2: {len(self.templates)} train-app templates, {len(self.block)} eval/val hashes blocked')

    def template_p(self, k: int) -> dict:
        acc: dict = {}
        for j in range(1, k):
            f = self.out / f'iter{j:02d}' / 'scores.jsonl'
            if not f.exists():
                continue
            for r in map(json.loads, open(f)):
                a = acc.setdefault(r['template'], [0.0, 0])
                a[0] += E.sv(r)
                a[1] += 1
        return acc

if __name__ == '__main__':
    E.E8 = P2
    E.main()
