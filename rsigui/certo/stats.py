from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

def conformal_threshold(neg_scores: list[float], alpha: float) -> float | None:
    n = len(neg_scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return None
    s = sorted(neg_scores)[k - 1]
    return math.nextafter(s, math.inf)

def gate_selectivity(pos_scores: list[float], tau: float | None) -> float:
    if tau is None or not pos_scores:
        return 1.0
    return sum(s >= tau for s in pos_scores) / len(pos_scores)

@dataclass
class BettingEProcess:
    m0: float = 0.0
    lo: float = -1.0
    hi: float = 1.0
    c: float = 0.5
    lam_init: float = 0.1
    xs: list = field(default_factory=list)
    log_k: float = 0.0
    max_log_k: float = 0.0

    @property
    def cap(self) -> float:
        return self.c / (self.m0 - self.lo)

    def next_bet(self) -> float:
        n = len(self.xs)
        if n == 0:
            return self.lam_init * self.cap
        mu = sum(self.xs) / (n + 1)
        var = (0.25 + sum((x - mu) ** 2 for x in self.xs)) / (n + 1)
        lam = mu / (var + mu * mu) if mu > 0 else 0.0
        return min(max(lam, 0.0), self.cap)

    def update(self, d: float) -> float:
        if not (self.lo - 1e-9 <= d <= self.hi + 1e-9):
            raise ValueError(f'd={d} outside [{self.lo}, {self.hi}]')
        lam = self.next_bet()
        x = d - self.m0
        self.log_k += math.log1p(lam * x)
        self.max_log_k = max(self.max_log_k, self.log_k)
        self.xs.append(x)
        return self.log_k

    @property
    def e_value(self) -> float:
        return math.exp(min(self.log_k, 700.0))

    def rejects(self, alpha: float) -> bool:
        return self.log_k >= math.log(1.0 / alpha)

    def state(self) -> dict:
        return {'m0': self.m0, 'n': len(self.xs), 'log_e': round(self.log_k, 4), 'max_log_e': round(self.max_log_k, 4)}

@dataclass
class MixtureEProcess:
    m0: float = 0.0
    lo: float = -1.0
    hi: float = 1.0
    c: float = 0.9
    fracs: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    logs: list = field(default_factory=list)
    n: int = 0
    log_k: float = 0.0
    max_log_k: float = 0.0

    def __post_init__(self):
        cap = self.c / (self.m0 - self.lo)
        self.lams = [f * cap for f in self.fracs]
        if not self.logs:
            self.logs = [0.0] * len(self.lams)

    def update(self, d: float) -> float:
        if not (self.lo - 1e-9 <= d <= self.hi + 1e-9):
            raise ValueError(f'd={d} outside [{self.lo}, {self.hi}]')
        x = d - self.m0
        self.logs = [lg + math.log1p(lam * x) for lg, lam in zip(self.logs, self.lams)]
        m = max(self.logs)
        self.log_k = m + math.log(sum(math.exp(lg - m) for lg in self.logs) / len(self.logs))
        self.max_log_k = max(self.max_log_k, self.log_k)
        self.n += 1
        return self.log_k

    @property
    def e_value(self) -> float:
        return math.exp(min(self.log_k, 700.0))

    def rejects(self, alpha: float) -> bool:
        return self.log_k >= math.log(1.0 / alpha)

    def state(self) -> dict:
        return {'m0': self.m0, 'n': self.n, 'log_e': round(self.log_k, 4), 'max_log_e': round(self.max_log_k, 4)}

def acceptance_process(lo: float = -1.0, hi: float = 1.0) -> MixtureEProcess:
    return MixtureEProcess(m0=0.0, lo=lo, hi=hi)

class FutilityProcess:

    def __init__(self, eps: float, lo: float = -1.0, hi: float = 1.0):
        self.p = MixtureEProcess(m0=-eps, lo=-hi, hi=-lo)

    def update(self, d: float) -> float:
        return self.p.update(-d)

    def rejects(self, alpha: float) -> bool:
        return self.p.rejects(alpha)

    def state(self) -> dict:
        return self.p.state()

class PrPlEBCS:

    def __init__(self, alpha: float = 0.05, lo: float = -1.0, hi: float = 1.0, c: float = 0.5):
        self.alpha, self.lo, self.hi, self.c = alpha, lo, hi, c
        self.n = 0
        self.sum_x = 0.0
        self.sum_sq = 0.0
        self.mu_prev, self.var_prev = 0.5, 0.25
        self.sum_lam = self.sum_lam_x = self.sum_vpsi = 0.0
        self.low, self.up = 0.0, 1.0

    def update(self, x: float) -> tuple[float, float]:
        x = (x - self.lo) / (self.hi - self.lo)
        t = self.n + 1
        log_term = math.log(2 / self.alpha)
        lam = min(math.sqrt(2 * log_term / (self.var_prev * t * math.log1p(t))), self.c)
        v = 4 * (x - self.mu_prev) ** 2
        psi = (-math.log1p(-lam) - lam) / 4
        self.sum_lam += lam
        self.sum_lam_x += lam * x
        self.sum_vpsi += v * psi
        self.n = t
        self.sum_x += x
        mu = (0.5 + self.sum_x) / (t + 1)
        self.sum_sq += (x - mu) ** 2
        self.mu_prev, self.var_prev = mu, (0.25 + self.sum_sq) / (t + 1)
        center = self.sum_lam_x / self.sum_lam
        radius = (log_term + self.sum_vpsi) / self.sum_lam
        self.low, self.up = max(self.low, center - radius), min(self.up, center + radius)
        return self.bounds()

    def bounds(self) -> tuple[float, float]:
        s = self.hi - self.lo
        return self.lo + s * self.low, self.lo + s * self.up

@dataclass
class SpendingLedger:
    delta: float
    horizon: int
    used: list = field(default_factory=list)

    def next_alpha(self) -> float:
        r = len(self.used) + 1
        return self.delta / self.horizon if r <= self.horizon else 0.0

    def spend(self, tag: str) -> float:
        for u in self.used:
            if u['tag'] == tag:
                return u['alpha']
        a = self.next_alpha()
        self.used.append({'tag': tag, 'alpha': a})
        return a

    def to_json(self) -> dict:
        return {'delta': self.delta, 'horizon': self.horizon, 'used': self.used}

    @classmethod
    def from_json(cls, d: dict) -> 'SpendingLedger':
        return cls(d['delta'], d['horizon'], list(d.get('used', [])))

def _betacf(a: float, b: float, x: float) -> float:
    m_max, eps, fpmin = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, m_max + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h

def betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1 - x) / b

def t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2, 0.5, x)
    return 1 - tail if t > 0 else tail

def t_ppf(p: float, df: float) -> float:
    if df <= 0:
        raise ValueError('df must be > 0')
    lo, hi = -1e4, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

def random_effects(groups: dict[str, list[float]], alpha: float = 0.1, min_var: float = 0.25) -> dict | None:
    est = []
    for g, ds in groups.items():
        n = len(ds)
        if n == 0:
            continue
        m = sum(ds) / n
        s2 = sum((x - m) ** 2 for x in ds) / (n - 1) if n > 1 else min_var
        s2 = (s2 * (n - 1) + min_var) / n
        est.append((g, m, s2 / n, n))
    k = len(est)
    if k < 2:
        return None
    w = [1 / v for _, _, v, _ in est]
    sw = sum(w)
    mu_fe = sum(wi * m for wi, (_, m, _, _) in zip(w, est)) / sw
    q = sum(wi * (m - mu_fe) ** 2 for wi, (_, m, _, _) in zip(w, est))
    c = sw - sum(wi * wi for wi in w) / sw
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    ws = [1 / (v + tau2) for _, _, v, _ in est]
    mu = sum(wi * m for wi, (_, m, _, _) in zip(ws, est)) / sum(ws)
    se = math.sqrt(1 / sum(ws))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    out = {'k': k, 'mu': mu, 'se': se, 'tau2': tau2, 'I2': i2, 'Q': q,
           'groups': {g: {'mean': m, 'n': n} for g, m, _, n in est}}
    if k >= 3:
        out['pred_lower'] = mu - t_ppf(1 - alpha, k - 2) * math.sqrt(tau2 + se * se)
    else:
        out['pred_lower'] = None
    out['mean_lower'] = mu - NormalDist().inv_cdf(1 - alpha) * se
    return out

def naive_acceptance_gain(mu: float, s: float, sigma: float) -> dict:
    nd = NormalDist()
    tot = math.sqrt(s * s + sigma * sigma)
    p_acc = nd.cdf(mu / tot)
    gain = mu * p_acc + (s * s / tot) * nd.pdf(mu / tot)
    n, lo, hi = 4000, mu - 8 * s, min(0.0, mu + 8 * s)
    harm = 0.0
    if hi > lo:
        h = (hi - lo) / n
        for i in range(n):
            x = lo + (i + 0.5) * h
            harm += nd.pdf((x - mu) / s) / s * nd.cdf(x / sigma) * h
    return {'gain_per_proposal': gain, 'accept_rate': p_acc,
            'harmful_given_accept': harm / p_acc if p_acc > 0 else 0.0}

@dataclass
class NormalPrior:
    mu: float = 0.0
    tau2: float = 0.01
    tau2_floor: float = 0.0025
    n_obs: int = 0

    @classmethod
    def fit(cls, obs: list[tuple[float, float]], mu0: float = 0.0, tau0: float = 0.1, min_obs: int = 5) -> 'NormalPrior':
        if len(obs) < min_obs:
            return cls(mu=mu0, tau2=tau0 * tau0, n_obs=len(obs))
        ms = [m for m, _ in obs]
        mu = sum(ms) / len(ms)
        var_m = sum((m - mu) ** 2 for m in ms) / (len(ms) - 1)
        tau2 = max(cls.tau2_floor, var_m - sum(v for _, v in obs) / len(obs))
        return cls(mu=mu, tau2=tau2, n_obs=len(obs))

    def posterior(self, mean: float, var: float) -> tuple[float, float]:
        w = self.tau2 / (self.tau2 + var)
        return w * mean + (1 - w) * self.mu, w * var

    def lfdr(self, mean: float, var: float) -> float:
        m, v = self.posterior(mean, var)
        return NormalDist().cdf(-m / math.sqrt(v))

    def p_at_least(self, mean: float, var: float, delta: float) -> float:
        m, v = self.posterior(mean, var)
        return 1 - NormalDist().cdf((delta - m) / math.sqrt(v))

def sample_stats(ds: list[float], var_floor: float = 0.05) -> tuple[float, float]:
    n = len(ds)
    m = sum(ds) / n
    s2 = sum((x - m) ** 2 for x in ds) / (n - 1) if n > 1 else 0.25
    return m, max(s2, var_floor) / n
