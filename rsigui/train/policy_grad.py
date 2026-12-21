from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

END_OF_TURN = '<|im_end|>'

@dataclass
class PGConfig:
    lora_rank: int = 16
    lora_alpha: int = 32
    lr: float = 1e-5
    beta_kl: float = 0.0
    adv_eps: float = 1e-4
    max_grad_norm: float = 1.0
    max_steps_per_traj: int | None = 8
    seed: int = 0
    target_modules: str = (r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|'
                           r'in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj)')

@dataclass
class Step:
    messages: list[dict]
    image: Image.Image
    raw: str
    truncated: bool = False

def group_advantages(rewards: list[float], groups: list[str], eps: float = 1e-4) -> list[float]:
    by: dict[str, list[float]] = {}
    for r, g in zip(rewards, groups):
        by.setdefault(g, []).append(r)
    out = []
    for r, g in zip(rewards, groups):
        v = by[g]
        sd = statistics.pstdev(v) if len(v) > 1 else 0.0
        out.append(0.0 if sd < eps else (r - statistics.fmean(v)) / (sd + eps))
    return out

class ExecutorPolicy:
    def __init__(self, model_path: str, cfg: PGConfig, device: str = 'cuda', adapter_init: str | None = None):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.cfg, self.device = cfg, device
        self.processor = AutoProcessor.from_pretrained(model_path)
        base = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, device_map=device)
        base.requires_grad_(False)
        if adapter_init:
            self.model = PeftModel.from_pretrained(base, adapter_init, adapter_name='policy', is_trainable=True)
        else:
            self.model = get_peft_model(base, LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=0.0,
                                                         target_modules=cfg.target_modules, bias='none'),
                                        adapter_name='policy')
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.enable_input_require_grads()
        self.model.train()
        self.params = [p for n, p in self.model.named_parameters() if 'lora_' in n]
        for p in self.params:
            p.requires_grad_(True)
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=0.0)

    def _encode(self, step: Step):
        prompt = self.processor.apply_chat_template(step.messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
        enc_p = self.processor(text=[prompt], images=[step.image], return_tensors='pt')
        enc = self.processor(text=[prompt + step.raw + ('' if step.truncated else END_OF_TURN)], images=[step.image], return_tensors='pt')
        n_p, n = enc_p['input_ids'].shape[1], enc['input_ids'].shape[1]
        return {k: v.to(self.device) for k, v in enc.items()}, slice(n_p, n)

    def _token_logprobs(self, enc, sl: slice, adapter: bool = True) -> torch.Tensor:
        ctx = self.model.disable_adapter() if not adapter else _null()
        with ctx:
            out = self.model(**enc, use_cache=False, logits_to_keep=enc['input_ids'].shape[1] - sl.start + 1)
        ids = enc['input_ids'][0, sl]
        logits = out.logits[0].float()[:-1][: ids.numel()]
        return torch.log_softmax(logits, dim=-1).gather(1, ids[:, None]).squeeze(1)

    def n_tokens(self, step: Step) -> int:
        _, sl = self._encode(step)
        return sl.stop - sl.start

    def backward_step(self, step: Step, coef: float, kl_weight: float = 0.0) -> float:
        enc, sl = self._encode(step)
        lp = self._token_logprobs(enc, sl)
        loss = -coef * lp.sum()
        if kl_weight > 0 and self.cfg.beta_kl > 0:
            with torch.no_grad():
                ref = self._token_logprobs(enc, sl, adapter=False)
            d = ref - lp
            loss = loss + kl_weight * self.cfg.beta_kl * (torch.exp(d) - d - 1).sum()
        if loss.requires_grad:
            loss.backward()
        return float(lp.sum())

    def grpo_backward(self, trajectories: list[list[Step]], rewards: list[float], groups: list[str],
                      advantages: list[float] | None = None) -> dict:
        import random
        rng = random.Random(f'{self.cfg.seed}:{len(trajectories)}:{sum(len(t) for t in trajectories)}')
        adv = advantages if advantages is not None else group_advantages(rewards, groups, self.cfg.adv_eps)
        k = self.cfg.max_steps_per_traj
        picked = []
        for traj in trajectories:
            idx = list(range(len(traj))) if not k or len(traj) <= k else sorted(rng.sample(range(len(traj)), k))
            picked.append((idx, len(traj) / max(1, len(idx))))
        n_tok = sum(scale * self.n_tokens(traj[i]) for traj, (idx, scale) in zip(trajectories, picked) for i in idx) or 1
        for traj, a, (idx, scale) in zip(trajectories, adv, picked):
            if a == 0.0 and self.cfg.beta_kl == 0:
                continue
            for i in idx:
                self.backward_step(traj[i], scale * a / n_tok, kl_weight=scale / n_tok)
        return {'advantages': adv, 'tokens': n_tok, 'scored_steps': sum(len(i) for i, _ in picked)}

    def allreduce_grads(self):
        import torch.distributed as dist
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            return
        for p in self.params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= dist.get_world_size()

    def step(self) -> float:
        self.allreduce_grads()
        norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm))
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return norm if math.isfinite(norm) else float('nan')

    def save(self, out: Path):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out), selected_adapters=['policy'])
        return out / 'policy' if (out / 'policy').exists() else out

class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
