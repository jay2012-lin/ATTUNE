from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from rsigui.agent.executor import GUIExecutor, downscale
from rsigui.agent.supervisor import Supervisor, render_messages
from rsigui.core.sigma import CanonicalEvent, in_edge_count, norm_text, sigma
from rsigui.skills.library import visible

@dataclass
class EpisodeConfig:
    max_turns: int = 8
    executor_steps: int = 10
    budget_factor: float = 1.0
    image_side: int = 1280
    exec_sampling: dict | None = None
    router_sampling: dict | None = None
    fixed_seed: bool = True

    def __post_init__(self):
        from rsigui.sampling import TEST
        self.exec_sampling = self.exec_sampling or dict(TEST)
        self.router_sampling = self.router_sampling or dict(TEST)

def train_config(**kw) -> EpisodeConfig:
    from rsigui.sampling import EXEC_TRAIN, POLICY_TRAIN
    return EpisodeConfig(exec_sampling=dict(EXEC_TRAIN), router_sampling=dict(POLICY_TRAIN), fixed_seed=False, **kw)

def _seed_key(cfg: EpisodeConfig, domain: str, task) -> str | None:
    return f'{domain}|{task.template}|{task.seed}' if cfg.fixed_seed else None

def _apps(*screens) -> frozenset:
    from rsigui.core.sigma import LAUNCHER
    return frozenset(p for s in screens for p in [s.package()] if p not in LAUNCHER)

def run_r2flow_episode(env, task, supervisor: Supervisor, executor: GUIExecutor, library,
                       cfg: EpisodeConfig, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    env.start(task)
    budget = max(1, int(cfg.budget_factor * task.step_budget))
    skill_by_id = {s.skill_id: s for s in visible(library)}
    history: list[CanonicalEvent] = []
    spans: dict[str, str] = {}
    turns, t0 = [], time.time()
    screen = env.screen()
    state = sigma(history, screen.package())
    for turn in range(1, cfg.max_turns + 1):
        img = downscale(screen.image, cfg.image_side)
        img_path = out_dir / f'turn{turn:02d}.png'
        img.save(img_path)
        msgs, user_text = render_messages(task.goal, library, state, screen, turn, cfg.max_turns, budget)
        raw, reasoning, ev, span, usage = supervisor.act(msgs, img, set(skill_by_id))
        rec = {'turn': turn, 'state_key': state.key(), 'in_edges': in_edge_count(state),
               'image': img_path.name, 'messages': msgs, 'raw': raw, 'reasoning': reasoning,
               'event': ev.to_json(), 'event_span': span, 'usage': usage, 'budget_before': budget}
        if ev.name in ('gui_do', 'invoke_skill'):
            before = screen
            skill = skill_by_id.get(ev.args.get('skill_id'))
            steps = min(cfg.executor_steps, budget)
            if steps <= 0:
                rec['report'] = {'status': 'no-budget'}
                ce = CanonicalEvent(ev.name, ev.args.get('skill_id'), norm_text(ev.args['subgoal']),
                                    'no-budget', frozenset())
            else:
                rep = executor.run(env, ev.args['subgoal'], steps, procedure=skill.body if skill else None,
                                   skill_id=ev.args.get('skill_id'))
                budget -= len(rep.steps)
                screen = env.screen()
                rec['report'] = rep.to_json()
                ce = CanonicalEvent(ev.name, ev.args.get('skill_id'), norm_text(ev.args['subgoal']), rep.status,
                                    _apps(before, screen), answer=rep.answer)
                if rep.answer:
                    env.act({'action_type': 'answer', 'text': rep.answer})
        elif ev.name == 'answer':
            env.act({'action_type': 'answer', 'text': ev.args['text']})
            ce = CanonicalEvent('answer', None, norm_text(ev.args['text']), None, frozenset())
            screen = env.screen()
        else:
            ce = CanonicalEvent('finish', None, '', None, frozenset())
        history.append(ce)
        spans[ce.label()] = span
        state = sigma(history, screen.package())
        rec['next_state_key'] = state.key()
        rec['next_in_edges'] = in_edge_count(state)
        rec['in_edge_candidate_spans'] = [spans.get(state.events[i].label(), '') for i in state.maximal()
                                          if state.events[i].label() != ce.label()]
        turns.append(rec)
        if ev.name == 'finish':
            break
    downscale(screen.image, cfg.image_side).save(out_dir / 'final.png')
    score = env.score(task)
    traj = {'kind': 'r2flow', 'template': task.template, 'seed': task.seed, 'goal': task.goal,
            'param_hash': task.param_hash, 'library_version': library.version, 'reward': score,
            'n_turns': len(turns), 'executor_steps': int(cfg.budget_factor * task.step_budget) - budget,
            'step_budget': int(cfg.budget_factor * task.step_budget), 'wall_sec': round(time.time() - t0, 1),
            'finished': bool(turns and turns[-1]['event']['name'] == 'finish'), 'turns': turns}
    env.finish(task)
    (out_dir / 'traj.json').write_text(json.dumps(traj, ensure_ascii=False, indent=1))
    return traj

def run_executor_episode(env, task, executor: GUIExecutor, cfg: EpisodeConfig, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    env.start(task)
    budget = max(1, int(cfg.budget_factor * task.step_budget))
    t0 = time.time()
    rep = executor.run(env, task.goal, budget, sampling=cfg.exec_sampling,
                       seed_key=_seed_key(cfg, getattr(env, 'domain', 'androidworld'), task))
    if rep.answer:
        env.answer(rep.answer)
    score = env.score(task)
    traj = {'kind': 'executor', 'domain': getattr(env, 'domain', 'androidworld'), 'template': task.template, 'seed': task.seed, 'goal': task.goal,
            'param_hash': task.param_hash, 'reward': score, 'executor_steps': len(rep.steps),
            'step_budget': budget, 'wall_sec': round(time.time() - t0, 1), 'report': rep.to_json()}
    env.finish(task)
    (out_dir / 'traj.json').write_text(json.dumps(traj, ensure_ascii=False, indent=1))
    return traj

def run_route_episode(env, task, router, executor: GUIExecutor, library, cfg: EpisodeConfig, out_dir: Path,
                      max_turns: int = 4) -> dict:
    from rsigui.agent import router as R
    domain = getattr(env, 'domain', 'androidworld')
    out_dir.mkdir(parents=True, exist_ok=True)
    env.start(task)
    budget_total = max(1, int(cfg.budget_factor * task.step_budget))
    budget = budget_total
    skills = {s.skill_id: s for s in R.domain_skills(library, domain)}
    from rsigui.sampling import seed_for
    seed_key = _seed_key(cfg, domain, task)
    history: list[CanonicalEvent] = []
    runs, prior, turns, t0 = [], [], [], time.time()
    screen = env.screen()
    state = sigma(history, screen.package())
    for turn in range(1, max_turns + 1):
        img = downscale(screen.image, cfg.image_side)
        img.save(out_dir / f'turn{turn:02d}.png')
        msgs = R.render_messages(task.goal, library, runs, screen, turn, max_turns, budget, domain)
        allow_finish = bool(runs)
        legal = R.legal_events(library, allow_finish, domain)
        if budget <= 0 or getattr(env, 'done', False):
            ch = R.RouterChoice('Thought: nothing left to run.\n' + R.span(R.Event('finish', {})),
                                'Thought: nothing left to run.', R.Event('finish', {}),
                                R.span(R.Event('finish', {})), (0, 0))
            forced = True
        elif len(legal) == 1:
            ch = R.RouterChoice('Thought: start the executor.\n' + R.span(legal[0]), 'Thought: start the executor.',
                                legal[0], R.span(legal[0]), (0, 0))
            forced = True
        else:
            ch, forced = router.act(msgs, img, library, allow_finish, domain, sampling=cfg.router_sampling,
                                    seed=None if seed_key is None else seed_for(seed_key, 'router', turn)), False
        rec = {'turn': turn, 'state_key': state.key(), 'in_edges': in_edge_count(state), 'image': f'turn{turn:02d}.png',
               'messages': msgs, 'raw': ch.raw, 'reasoning': ch.reasoning, 'event': ch.event.to_json(),
               'event_span': ch.span, 'legal_spans': [] if forced else R.legal_spans(library, allow_finish, domain),
               'forced': forced,
               'usage': ch.usage, 'budget_before': budget}
        if screen.text:
            rec['screen_text'] = screen.text[:4000]
        if ch.event.name == 'run':
            sid = ch.event.args['skill_id']
            before = screen
            rep = executor.run(env, task.goal, budget, procedure=skills[sid].body if sid in skills else None,
                               skill_id=None if sid == 'none' else sid, prior=prior,
                               sampling=cfg.exec_sampling, seed_key=seed_key)
            budget -= len(rep.steps)
            prior += [s.summary for s in rep.steps]
            screen = env.screen()
            if rep.answer:
                env.answer(rep.answer)
            rec['report'] = rep.to_json()
            runs.append({'skill_id': sid, 'status': rep.status, 'n_steps': len(rep.steps), 'answer': rep.answer,
                         'tail': '; '.join(s.summary for s in rep.steps[-3:] if s.summary)[:300]})
            ce = CanonicalEvent('invoke_skill' if sid != 'none' else 'gui_do', None if sid == 'none' else sid,
                                f'run:{sid}', rep.status, _apps(before, screen), answer=rep.answer)
        else:
            ce = CanonicalEvent('finish', None, '', None, frozenset())
        history.append(ce)
        state = sigma(history, screen.package())
        rec['next_state_key'] = state.key()
        rec['next_in_edges'] = in_edge_count(state)
        rec['in_edge_candidate_spans'] = []
        turns.append(rec)
        if ch.event.name == 'finish':
            break
    downscale(screen.image, cfg.image_side).save(out_dir / 'final.png')
    score = env.score(task)
    traj = {'kind': 'route', 'final_text': (screen.text or '')[:4000] or None, 'domain': domain, 'template': task.template, 'seed': task.seed, 'goal': task.goal,
            'param_hash': task.param_hash, 'library_version': library.version, 'reward': score,
            'n_turns': len(turns), 'executor_steps': budget_total - budget, 'step_budget': budget_total,
            'wall_sec': round(time.time() - t0, 1),
            'finished': bool(turns and turns[-1]['event']['name'] == 'finish'), 'turns': turns}
    env.finish(task)
    (out_dir / 'traj.json').write_text(json.dumps(traj, ensure_ascii=False, indent=1))
    return traj
