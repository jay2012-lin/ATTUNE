import json
import os

SPLITS = [('androidworld', 'iid_new_instance'), ('androidworld', 'iid_unseen_template'), ('babaisai', 'iid_eval'),
          ('crafter', 'iid_eval'), ('osworld', 'iid_eval'), ('vwa_shopping', 'iid_eval'),
          ('androidworld', 'ood_test_unseen_app'), ('minihack', 'ood_test'), ('mobileworld', 'ood_gui_only'),
          ('osworld', 'ood_multi_apps'), ('osworld', 'ood_unseen_app'), ('webarena_reddit', 'ood_reddit'),
          ('webarena_shopping_admin', 'ood_shopping_admin')]
N_IID = 6
ROWS = [('PRISM v12 (v11 + 27B corr.)', 'runs/prism11/test/j12'), ('PRISM v11 (3 iter)', 'runs/prism11/test/j11'), ('PRISM v11 (6 iter)', 'runs/prism11/test/j11s6'), ('PRISM v10 (fmt-aug s3)', 'runs/prism10/test/fmtaug_s3'), ('PRISM v9 (GRPO g2 k02)', 'runs/prism9/test/grpo_g2k02'), ('PRISM v8 (final)', 'runs/prism8/test/final_s3k01'), ('  - no teacher', 'runs/prism8/test/noteach_s7')] + \
       [(m, f'runs/eval_rsi_4b/{m}') for m in ('skillmaster', 'reasoningbank', 'skillrl', 'ui_voyager', 'agent0',
                                                'mm_opsd', 'evolver', 'evoskill_gui', 'ace')] + \
       [('raw 4B', 'runs/baselines/qwen3.5-4b'), ('raw 27B (reference)', 'runs/baselines/qwen3.8-27b')]

def rewards(root, d, s):
    f = f'{root}/{d}/{s}/results.jsonl'
    return [float(r['reward']) for r in map(json.loads, open(f)) if 'reward' in r] if os.path.exists(f) else []

def main():
    head = ['method'] + [f'{d[:6]}/{s[:8]}' for d, s in SPLITS] + ['IID', 'OOD', 'ALL']
    print(' | '.join(head))
    for name, root in ROWS:
        cells, pooled = [], [[], []]
        for i, (d, s) in enumerate(SPLITS):
            r = rewards(root, d, s)
            cells.append(f'{100 * sum(r) / len(r):.2f} (n={len(r)})' if r else '-')
            pooled[0 if i < N_IID else 1] += r
        w = [f'{100 * sum(x) / len(x):.2f}' if x else '-' for x in (pooled[0], pooled[1], pooled[0] + pooled[1])]
        print(' | '.join([name] + cells + w))

if __name__ == '__main__':
    main()
