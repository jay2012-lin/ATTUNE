import argparse, json, shutil
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--rank', type=int, default=64)
ap.add_argument('--root', default='runs/veritas/adapters')
ap.add_argument('arms', nargs='+')
a = ap.parse_args()
V = Path(a.root)
sds = [load_file(str(V / x / 'policy/adapter_model.safetensors')) for x in a.arms]
cfg = json.loads((V / a.arms[0] / 'policy/adapter_config.json').read_text())
sc = cfg['lora_alpha'] / cfg['r']
out, kept = {}, []
for kA in [k for k in sds[0] if 'lora_A' in k]:
    kB = kA.replace('lora_A', 'lora_B')
    Bc = torch.cat([sc * sd[kB].double() for sd in sds], 1) / len(sds)
    Ac = torch.cat([sd[kA].double() for sd in sds], 0)
    Qb, Rb = torch.linalg.qr(Bc); Qa, Ra = torch.linalg.qr(Ac.T)
    Um, S, Vmh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    U, Vh = Qb @ Um, Vmh @ Qa.T
    R = a.rank
    kept.append(float((S[:R] ** 2).sum() / (S ** 2).sum()))
    s = S[:R].sqrt()
    newsc = (2 * R) / R
    out[kB] = (U[:, :R] * s / newsc ** 0.5).to(sds[0][kB].dtype).contiguous()
    out[kA] = (s[:, None] * Vh[:R] / newsc ** 0.5).to(sds[0][kA].dtype).contiguous()
    k = out[kA].shape[0]
    if k < R:
        out[kA] = torch.cat([out[kA], out[kA].new_zeros(R - k, out[kA].shape[1])]).contiguous()
        out[kB] = torch.cat([out[kB], out[kB].new_zeros(out[kB].shape[0], R - k)], 1).contiguous()
o = Path(a.out) / 'policy'
o.mkdir(parents=True, exist_ok=True)
save_file(out, str(o / 'adapter_model.safetensors'))
(o / 'adapter_config.json').write_text(json.dumps(dict(cfg, r=a.rank, lora_alpha=2 * a.rank), indent=1))
(Path(a.out) / 'result.json').write_text(json.dumps({'kind': 'soup', 'arms': a.arms, 'rank': a.rank,
    'energy_kept_min': min(kept), 'energy_kept_mean': sum(kept) / len(kept)}, indent=1))
(Path(a.out) / 'DONE').write_text('soup')
print('SOUP_DONE', a.out, len(kept), 'modules, energy kept min %.4f mean %.4f' % (min(kept), sum(kept) / len(kept)))
