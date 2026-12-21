from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class DomainSpec:
    name: str
    family: str
    agent: str
    where: str
    context: str
    success_at: float = 1.0

DOMAINS = {
    'androidworld': DomainSpec('androidworld', 'gui-mobile', 'a phone-use agent', 'on the phone', 'app'),
    'osworld': DomainSpec('osworld', 'gui-desktop', 'a computer-use agent', 'on the Ubuntu desktop', 'window'),
    'vwa_shopping': DomainSpec('vwa_shopping', 'gui-web', 'a web-browsing agent', 'in the web browser', 'page'),
    'crafter': DomainSpec('crafter', 'game-crafter', 'a game-playing agent', 'in the game Crafter', 'state', 0.3),
    'babaisai': DomainSpec('babaisai', 'game-baba', 'a game-playing agent', 'in the puzzle game Baba Is AI',
                           'state'),
    'minihack': DomainSpec('minihack', 'game-minihack', 'a game-playing agent', 'in the game MiniHack', 'level'),
    'mobileworld': DomainSpec('mobileworld', 'gui-mobile', 'a phone-use agent', 'on the phone', 'app'),
    'webarena_reddit': DomainSpec('webarena_reddit', 'gui-web', 'a web-browsing agent', 'in the web browser', 'page'),
    'webarena_shopping_admin': DomainSpec('webarena_shopping_admin', 'gui-web', 'a web-browsing agent',
                                          'in the web browser', 'page'),
}

def family_of(domain: str) -> str:
    return DOMAINS[domain].family

def success(domain: str, reward: float) -> bool:
    return reward >= DOMAINS[domain].success_at

def query_id(traj: dict) -> str:
    d = traj.get('domain', 'androidworld')
    base = f"{traj['template']}_{traj['seed']}"
    return base if d == 'androidworld' else f'{d}:{base}'
