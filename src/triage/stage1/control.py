"""Arrival decisions for the Stage 1 shared-KV experiment (seconds, MiB, accuracy points).

Only ``fit`` reads development responses. The fitted model retains a score line and
paired calibration moments, not questions, answers, or a table of actions keyed by ID.
"""
from bisect import bisect_right
from dataclasses import dataclass
from math import floor, isfinite
from statistics import fmean

from ..control import DELAY_COEFFICIENT
from ..data import question_id

CAPS = (0, 512, 2048, 4096)
POLICIES = ('space-time', 'constant-footprint', 'static-cascade', 'static-triage',
            'mean-cmu', 'least-kv')
_IDLE = ((0, 0, 0.), (0, 0, 0.))


def _count(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _number(value, name, *, positive=False):
    if type(value) not in (int, float) or not isfinite(value) or value < 0 or (positive and not value):
        raise ValueError(f'invalid {name}: {value!r}')
    return value


@dataclass(frozen=True)
class Tier:
    gamma: float  # measured MiB per token of paged allocation
    capacity: float  # active KV pool in MiB, not total device memory
    setup: float  # cold seconds per visit
    fixed: float  # MiB per sequence in addition to token pages
    block_tokens: int
    max_num_seqs: int
    knots: tuple[tuple[int, float], ...]  # (observed active streams, tokens/s/stream)

    @classmethod
    def from_probe(cls, probe):
        limit = _count(probe['max_num_seqs'], 'max_num_seqs', 1)
        if limit > 8:
            raise ValueError('Stage 1 allows at most eight concurrent sequences per tier')
        rates = {}
        sizes = {str(i): i for i in range(1, limit + 1)}
        # The native probe writes both a filled rate_by_batch table and the
        # smaller set of measurements. Never count an interpolant as evidence.
        knots = probe['measured_rates'] if 'measured_rates' in probe else probe['rate_by_batch']
        for key, rate in knots.items():
            b = sizes.get(str(key))
            if b is None or b in rates:
                raise ValueError(f'invalid measured batch size: {key!r}')
            rates[b] = _number(rate, 'measured per-stream rate', positive=True)
        if not rates:
            raise ValueError('at least one measured batch rate is required')
        return cls(_number(probe['gamma_mib_per_token'], 'gamma', positive=True),
                   _number(probe['capacity_mib'], 'capacity', positive=True),
                   _number(probe['setup_seconds'], 'setup'),
                   _number(probe['fixed_mib_per_sequence'], 'fixed allocation'),
                   _count(probe['block_tokens'], 'block_tokens', 1), limit, tuple(sorted(rates.items())))

    def rate(self, b: int) -> float:
        """Per-active-stream tok/s; linear between observations, terminal knot outside.

        Holding an endpoint fixed is a forecast, not a measurement at the requested b.
        Only the actual knots, not this interpolation, enter the load manifest.
        """
        _count(b, 'active batch', 1)
        if b <= self.knots[0][0]:
            return self.knots[0][1]
        for (lo, slow), (hi, shigh) in zip(self.knots, self.knots[1:]):
            if b == hi:
                return shigh
            if b < hi:
                return slow + (shigh - slow) * ((b - lo) / (hi - lo))
        return self.knots[-1][1]

    def reserved(self, prompt: int, generated: int) -> float:
        """Physical allocation in MiB for a live sequence, including a partial last page."""
        n = _count(prompt, 'prompt tokens') + _count(generated, 'generated tokens')
        pages = (n + self.block_tokens - 1) // self.block_tokens
        return self.fixed + self.gamma * self.block_tokens * pages

    def throughput(self, z):
        """Best nominal completed visits/s over measured batch sizes, cold setup included."""
        if self.setup == 0 and z == 0:
            raise ValueError('zero mean cold service time: cannot estimate visit rate')
        return max(b / (self.setup + z / rate) for b, rate in self.knots)


@dataclass(frozen=True)
class _Line:
    math_intercept: float
    code_intercept: float
    slope: float

    def score(self, domain, question):
        if domain not in ('math', 'code') or not isinstance(question, str) or not question.strip():
            raise ValueError('expected domain math/code and a nonempty question')
        intercept = self.code_intercept if domain == 'code' else self.math_intercept
        return max(0., min(1., intercept + self.slope * len(question.split())))


def _line(train):
    # OLS on the gate-unresolved flag. Distinct domain intercepts allow for
    # different question formats; the within-domain word-count slope is shared.
    groups = {}
    for row in train:
        groups.setdefault(row['domain'], []).append((len(row['question'].split()), row['gate']['unresolved']))
    means = {d: (fmean(x for x, y in pairs), fmean(y for x, y in pairs)) for d, pairs in groups.items()}
    xx = xy = 0.
    for d, pairs in groups.items():
        xb, yb = means[d]
        for x, y in pairs:
            xx += (x - xb) ** 2
            xy += (x - xb) * (y - yb)
    slope = xy / xx if xx else 0.
    intercept = {d: yb - slope * xb for d, (xb, yb) in means.items()}
    # A single-domain training panel cannot identify a domain effect.
    single = next(iter(intercept.values()))
    return _Line(intercept.get('math', single), intercept.get('code', single), slope)


@dataclass(frozen=True)
class _Visit:
    # All moments are divided by the whole cell size, including absent visits.
    prob: float
    quality: float
    z: float
    z2: float
    m0: float
    m0z: float

    def delay2(self, offset, r):
        return self.prob * offset**2 + 2 * offset * self.z / r + self.z2 / r**2

    def volume(self, tier, rate, constant):
        # Prompt pages persist through setup and decode. Beyond the rounded
        # prompt, the price calculation uses continuous growth, not a page-step integral.
        growth = 0. if constant else .5 * tier.gamma * self.z2
        return tier.setup * self.m0 + (self.m0z + growth) / rate


def _visit(obs, n, tier):
    m = [tier.reserved(o['prompt_tokens'], 0) for o in obs]
    return _Visit(len(obs) / n, 100 * sum(o['correct'] for o in obs) / n,
                  sum(o['tokens'] for o in obs) / n, sum(o['tokens']**2 for o in obs) / n,
                  sum(m) / n, sum(p * o['tokens'] for p, o in zip(m, obs)) / n)


@dataclass(frozen=True)
class _Depth:
    all: _Visit
    unresolved: _Visit
    zz: float  # E[I(unresolved) * Zg * Zs] from paired responses


@dataclass(frozen=True)
class _Cell:
    gate: _Visit
    gate_u: _Visit
    depths: tuple[_Depth, ...]  # in CAPS order


def _cell(rows, tiers):
    n = len(rows)
    ref = [row for row in rows if row['gate']['unresolved']]
    depths = []
    for cap in CAPS:
        spec = [r['specialist'][str(cap)] for r in rows]
        spec_u = [r['specialist'][str(cap)] for r in ref]
        zz = sum(r['gate']['tokens'] * o['tokens'] for r, o in zip(ref, spec_u)) / n
        depths.append(_Depth(_visit(spec, n, tiers[1]), _visit(spec_u, n, tiers[1]), zz))
    return _Cell(_visit([r['gate'] for r in rows], n, tiers[0]),
                 _visit([r['gate'] for r in ref], n, tiers[0]), tuple(depths))


def _values(cell, tiers, rates, waits, prices, constant, cost):
    g, gu = cell.gate, cell.gate_u
    rg, rs = rates
    # Forecast both visits at dispatch, including a new cold start on referral.
    a, b = (w + t.setup for w, t in zip(waits, tiers))
    gate_cost = cost * g.delay2(a, rg) + prices[0] * g.volume(tiers[0], rg, constant)
    values = {('G', 0): g.quality - gate_cost}
    for cap, depth in zip(CAPS, cell.depths):
        s, u = depth.all, depth.unresolved
        values['S', cap] = (s.quality - cost * s.delay2(b, rs)
                            - prices[1] * s.volume(tiers[1], rs, constant))
        cross = gu.prob * a * b + a * u.z / rs + b * gu.z / rg + depth.zz / (rg * rs)
        values['R', cap] = (g.quality - gu.quality + u.quality - gate_cost
                            - cost * (u.delay2(b, rs) + 2 * cross)
                            - prices[1] * u.volume(tiers[1], rs, constant))
    return values


def _check_state(tiers, state):
    if len(state) != 2:
        raise ValueError('two tier snapshots required')
    for tier, (running, waiting, usage) in zip(tiers, state):
        if _count(running, 'running') > tier.max_num_seqs:
            raise ValueError('running exceeds max_num_seqs')
        _count(waiting, 'waiting')
        if _number(usage, 'kv_fraction') > 1:
            raise ValueError('kv_fraction must be in [0,1]')


@dataclass(frozen=True)
class Model:
    tiers: tuple[Tier, Tier]
    line: _Line
    cuts: tuple[float, ...]
    cells: tuple[_Cell, ...]
    pooled: _Cell
    cascade_cap: int
    reference_seconds: tuple[float, float]  # singleton, unconditional gate and full expert
    reference_mu: tuple[float, float]  # matched best measured throughput in visits/s
    delay_coefficient: float  # points/s^2

    def score(self, domain, question):
        return self.line.score(domain, question)

    def snapshot(self, state):
        """Return forecast per-stream rates, waits [s], and prices [points/(MiB s)].

        Forecast the offered visit at running+1 (up to the sequence limit). Free
        places are bounded by sequence headroom and free pool MiB divided by the
        calibration mean initial allocation. Count jobs ahead plus the arrival
        that cannot start in these places; divide by full-depth nominal visits/s.
        This fluid FCFS proxy omits residual lengths, fragmentation, head-of-line
        size effects, preemption and the future state at referral. It may over- or
        under-price a tier; it is not a measurement of a particular job's wait.
        """
        _check_state(self.tiers, state)
        prompts = self.pooled.gate.m0, self.pooled.depths[-1].all.m0
        rates, waits, prices = [], [], []
        for tier, (running, waiting, u), m0, mu, ref in zip(
                self.tiers, state, prompts, self.reference_mu, self.reference_seconds):
            rates.append(tier.rate(min(tier.max_num_seqs, running + 1)))
            free = tier.max_num_seqs - running
            if m0:
                free = min(free, floor((1 - u) * tier.capacity / m0))
            wait = max(0, waiting + 1 - free) / mu
            waits.append(wait)
            prices.append(2 * self.delay_coefficient * (wait + u * ref) / tier.capacity)
        return tuple(rates), tuple(waits), tuple(prices)

    def values_at(self, x, state, constant_footprint=False):
        """Nine action values [points] at the same complexity and visible snapshot."""
        if not isfinite(x) or not 0 <= x <= 1:
            raise ValueError('score must be finite and in [0,1]')
        cell = self.cells[bisect_right(self.cuts, x)]
        return _values(cell, self.tiers, *self.snapshot(state), constant_footprint, self.delay_coefficient)

    def choose(self, policy, domain, question, state):
        if policy not in POLICIES:
            raise ValueError(f'unknown policy: {policy!r}')
        if policy == 'static-cascade':
            return 'R', self.cascade_cap
        if policy == 'least-kv':
            _check_state(self.tiers, state)
            return ('G', 0) if state[0][2] <= state[1][2] else ('S', CAPS[-1])
        x = self.score(domain, question)
        if policy == 'mean-cmu':
            rates, _, _ = self.snapshot(state)
            g, s = self.tiers
            cell = self.cells[bisect_right(self.cuts, x)]
            values = {('G', 0): cell.gate.quality / (g.setup + cell.gate.z / rates[0])}
            for c, d in zip(CAPS, cell.depths):
                values['S', c] = d.all.quality / (s.setup + d.all.z / rates[1])
        elif policy == 'static-triage':
            values = {a: v for a, v in self.values_at(x, _IDLE).items() if a[0] != 'R'}
        else:
            values = self.values_at(x, state, constant_footprint=policy == 'constant-footprint')
        return max(values, key=values.__getitem__)

    def loads(self):
        """Calibration-only manifest inputs in requests/s. Persist/hash before opening test.

        Nominal rates assume a batch stays full at an observed per-stream rate.
        They do not guarantee that this mix of long calibration prompts fits at
        that concurrency, or that either tier saturates on a finite test trace.
        """
        g, s = self.tiers
        mu_g, mu_high = self.reference_mu
        mu_s = {str(c): s.throughput(d.all.z) for c, d in zip(CAPS, self.pooled.depths)}
        u = self.pooled.depths[-1].unresolved
        expert_ref = s.throughput(u.z / u.prob) / u.prob if u.prob else mu_high
        lambda0 = min(mu_g, expert_ref)
        light, expert = .25 * lambda0, 1.5 * expert_ref
        dual = max(2 * expert, 1.5 * (mu_g + max(mu_s.values())))
        return {'live_rates': {'light': light, 'expert': expert, 'dual': dual},
                'sim_rates': sorted({light, .75 * lambda0, 1.25 * lambda0, expert, (expert + dual) / 2, dual}),
                'lambda0': lambda0, 'q': u.prob, 'mu_gate': mu_g, 'mu_specialist': mu_s,
                'expert_arrival_reference': expert_ref,
                'expert_reference_kind': 'full depth conditional / q' if u.prob else 'full depth direct (q=0)',
                'measured_rate_by_batch': {k: {str(b): r for b, r in t.knots}
                                           for k, t in (('gate', g), ('specialist', s))},
                'dispatch_rate_rule': 'linear between measured knots; nearest terminal knot outside'}


def _check_splits(train, calibration):
    # Check the entire panel before accessing any outcomes. External source
    # aliases and official held-out identities are excluded by the panel builder.
    if not train or not calibration:
        raise ValueError('fit requires nonempty training and calibration panels')
    ids, questions = set(), set()
    for split, rows in (('train', train), ('calibration', calibration)):
        for row in rows:
            if row.get('split') != split:
                raise ValueError(f'fit requires {split} rows here')
            if row.get('domain') not in ('math', 'code') or not isinstance(row.get('question'), str):
                raise ValueError('invalid domain or question')
            key = question_id(row['question'])
            if not isinstance(row.get('id'), str) or not row['id'].strip():
                raise ValueError('nonempty question ID required')
            if key in questions or row['id'] in ids:
                raise ValueError('duplicate question or ID in fit')
            ids.add(row['id'])
            questions.add(key)


def _check_observations(train, calibration):
    for row in (*train, *calibration):
        if type(row['gate']['unresolved']) is not bool:
            raise ValueError('unresolved must be boolean')
    for row in calibration:
        expert = row.get('specialist')
        if not isinstance(expert, dict) or expert.keys() != {str(c) for c in CAPS}:
            raise ValueError('calibration requires paired observations for exactly the four specialist caps')
        for obs in (row['gate'], *expert.values()):
            if type(obs['correct']) is not bool:
                raise ValueError('correct must be boolean')
            for field in ('tokens', 'prompt_tokens'):
                _count(obs[field], field)


def fit(train, calibration, physics: dict, *, delay_coefficient=DELAY_COEFFICIENT) -> Model:
    """Fit the train-only gate score, then up to four nonempty calibration quartiles.

    Labels, total generated tokens (including finals), and prompt tokens must be
    paired across all caps on calibration. No shape restriction is imposed on
    quality. Cut ties go to the upper cell. Sparse conditional means are noisy;
    selecting depth on these same calibration cases can overstate in-sample net
    value. The calibration domain mix need not match the referred population.
    """
    train, calibration = list(train), list(calibration)
    _check_splits(train, calibration)
    return estimate(train, calibration, physics, delay_coefficient)


def estimate(train, calibration, physics, delay_coefficient):
    """Fit without the split checks, for exploration that reuses rows in both roles."""
    _number(delay_coefficient, 'delay coefficient', positive=True)
    _check_observations(train, calibration)
    if physics.get('compatible') is not True:
        raise ValueError('a compatible measured physics probe is required')
    tiers = (Tier.from_probe(physics['tiers']['gate']), Tier.from_probe(physics['tiers']['specialist']))
    line = _line(train)
    scores = [line.score(r['domain'], r['question']) for r in calibration]
    ordered = sorted(scores)
    cuts = tuple(sorted({ordered[i * len(ordered) // 4] for i in (1, 2, 3)} - {ordered[0]}))
    groups = [[] for _ in range(len(cuts) + 1)]
    for x, row in zip(scores, calibration):
        groups[bisect_right(cuts, x)].append(row)
    cells = tuple(_cell(group, tiers) for group in groups)
    for cell in cells:
        if ((tiers[0].setup == 0 and cell.gate.z == 0)
                or (tiers[1].setup == 0 and any(d.all.z == 0 for d in cell.depths))):
            raise ValueError('zero mean cold service time in a calibration cell')
    pooled = _cell(calibration, tiers)
    singleton = (tiers[0].rate(1), tiers[1].rate(1))
    idle = _values(pooled, tiers, singleton, (0., 0.), (0., 0.), False, delay_coefficient)
    cap = max(CAPS, key=lambda c: idle['R', c])
    zg, zs = pooled.gate.z, pooled.depths[-1].all.z
    reference = (tiers[0].setup + zg / singleton[0], tiers[1].setup + zs / singleton[1])
    mu = (tiers[0].throughput(zg), tiers[1].throughput(zs))
    return Model(tiers, line, cuts, cells, pooled, cap, reference, mu, delay_coefficient)
