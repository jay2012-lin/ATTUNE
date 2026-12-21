from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

LAUNCHER = {'com.google.android.apps.nexuslauncher', 'com.android.launcher3', None, ''}
GUI_KINDS = {'gui_do', 'invoke_skill'}

@dataclass(frozen=True)
class CanonicalEvent:
    kind: str
    skill_id: str | None
    text: str
    status: str | None
    apps: frozenset
    answer: str | None = None

    def label(self) -> str:
        core = {'k': self.kind, 's': self.skill_id, 't': self.text, 'o': self.status,
                'a': sorted(self.apps), 'ans': self.answer}
        return json.dumps(core, sort_keys=True, ensure_ascii=False)

def norm_text(t: str | None) -> str:
    return re.sub(r'\s+', ' ', (t or '').strip().lower())

def depends(a: CanonicalEvent, b: CanonicalEvent) -> bool:
    if a.kind not in GUI_KINDS or b.kind not in GUI_KINDS:
        return True
    if not a.apps or not b.apps:
        return True
    if a.apps & b.apps:
        return True
    if a.answer and norm_text(a.answer) and norm_text(a.answer) in b.text:
        return True
    return False

@dataclass(frozen=True)
class SharedState:
    events: tuple[CanonicalEvent, ...]
    edges: tuple[tuple[int, int], ...]
    omega: str | None
    facts: tuple = ()

    def key(self) -> str:
        v = {'e': [e.label() for e in self.events], 'd': list(self.edges), 'o': self.omega,
             'f': list(self.facts)}
        return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:20]

    def maximal(self) -> list[int]:
        has_succ = {i for i, _ in self.edges}
        return [i for i in range(len(self.events)) if i not in has_succ]

def sigma(history: list[CanonicalEvent], omega: str | None, facts: tuple = ()) -> SharedState:
    n = len(history)
    dep = {(i, j) for j in range(n) for i in range(j) if depends(history[i], history[j])}
    closure = set(dep)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if (i, k) in closure and (k, j) in closure:
                    closure.add((i, j))
    preds = {j: {i for i, jj in closure if jj == j} for j in range(n)}
    order, done = [], set()
    while len(order) < n:
        ready = sorted((history[j].label(), j) for j in range(n) if j not in done and preds[j] <= done)
        j = ready[0][1]
        order.append(j)
        done.add(j)
    pos = {j: p for p, j in enumerate(order)}
    reduced = {(i, j) for i, j in closure
               if not any((i, k) in closure and (k, j) in closure for k in range(n))}
    edges = tuple(sorted((pos[i], pos[j]) for i, j in reduced))
    return SharedState(events=tuple(history[j] for j in order), edges=edges, omega=omega, facts=facts)

def in_edge_count(state: SharedState) -> int:
    return max(1, len(state.maximal()))
