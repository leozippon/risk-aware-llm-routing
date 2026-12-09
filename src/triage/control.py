"""Arrival-time controls for the fixed three-depth menu. No test records are needed.

`seconds` in the input contract means isolated, cold service seconds, including all
answer tokens and any delimiters. Tag bulk observations with timing_mode='batch'
(on the observation, or on its question row); they inform outcomes and lengths,
never individual service rates. Both tiers require isolated calibration timings.
The service law is an affine approximation, not a continuous-batch throughput law.
"""
from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite, log1p
from statistics import fmean

from .data import question_id

CAPS = (64, 256, 768)
POLICIES = ('space-time', 'gate', 'specialist', 'jsq', 'least-kv',
            'static-triage', 'static-cascade', 'mean-cmu')
GATE_CAP = 128
DELAY_COEFFICIENT = 0.01  # points/s²
# Dense BF16 KV: K and V * 2 bytes * layers (28,36) * 8 KV heads * 128.
DEFAULT_GAMMA = (0.109375, 0.140625)  # MiB/token; excludes weights and allocator overhead
DEFAULT_CAPACITY = (8192., 8192.)  # MiB per tier, stated experimental budget, not a measurement


def delay_cost(seconds):
    """Realized cost in accuracy points, with coefficient 0.01 points/s²."""
    return DELAY_COEFFICIENT * seconds ** 2


def expected_k(m0, setup, rate, mean_tokens, second_tokens, gamma, *, m0_tokens=None):
    """Expected KV volume [MiB s]. m0 [MiB], setup [s], rate [tokens/s].

    second_tokens is E[Z²], not E[Z]². For varying prompts pass E[m0 Z]
    as m0_tokens and E[m0] as m0. The default treats m0 as fixed.
    """
    prompt_decode = m0 * mean_tokens if m0_tokens is None else m0_tokens
    return m0 * setup + (prompt_decode + 0.5 * gamma * second_tokens) / rate


def _feature(question):
    return log1p(len(question.split()))


def _score(line, question):
    a, b = line
    return min(1., max(0., a + b * _feature(question)))


def _regression(xs, ys):
    xb, yb = fmean(xs), fmean(ys)
    ss = sum((x - xb) ** 2 for x in xs)
    slope = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / ss if ss else 0.
    return yb - slope * xb, slope


def _timing(rows, tier):
    zs, ts = [], []
    for row in rows:
        observations = [row['gate']] if tier == 0 else [row['specialist'][str(c)] for c in CAPS]
        for obs in observations:
            mode = obs.get('timing_mode', row.get('timing_mode', 'isolated'))
            if mode == 'batch':
                continue
            if mode != 'isolated':
                raise ValueError(f'unknown timing_mode: {mode!r}')
            t = obs['seconds']
            if not isfinite(t) or t <= 0:
                raise ValueError('isolated seconds must be positive and finite')
            zs.append(obs['tokens'])
            ts.append(t)
    if not ts:
        raise ValueError(f'tier {tier} requires isolated calibration timings')
    setup, slope = _regression(zs, ts)
    if setup > 0 and slope > 0:
        return setup, 1. / slope, 'isolated affine fit'
    # Totals alone may not identify two positive components (e.g. all at cap).
    # In that case charge one decode-token equivalent for cold setup. Match the
    # observed mean exactly and record the assumption; setup is not measured TTFT.
    unit = fmean(ts) / (1 + fmean(zs))
    return unit, 1. / unit, 'one-token cold setup assumption'


def _service_rows(rows, setup, rate):
    """Use actual paired service seconds where isolated, fitted cold visits elsewhere."""
    def timed(row, obs, tier):
        if obs.get('timing_mode', row.get('timing_mode', 'isolated')) == 'batch':
            return {**obs, 'seconds': setup[tier] + obs['tokens'] / rate[tier]}
        return obs

    return [{'gate': timed(row, row['gate'], 0),
             'specialist': {str(c): timed(row, row['specialist'][str(c)], 1) for c in CAPS}}
            for row in rows]


@dataclass(frozen=True)
class _Visit:
    # E[I * observation] over ALL cases in the bin; I is the visit indicator.
    prob: float
    quality: float
    z: float
    z2: float
    p: float
    pz: float
    t: float
    t2: float

    def delay2(self, wait):
        return self.prob * wait ** 2 + 2 * wait * self.t + self.t2

    def kv(self, s, r, gamma, constant):
        return expected_k(self.p * gamma, s, r, self.z, self.z2,
                          0. if constant else gamma, m0_tokens=gamma * self.pz)


def _visit(obs, n):
    return _Visit(len(obs) / n, 100 * sum(v['correct'] for v in obs) / n,
                  sum(v['tokens'] for v in obs) / n, sum(v['tokens'] ** 2 for v in obs) / n,
                  sum(v['prompt_tokens'] for v in obs) / n,
                  sum(v['prompt_tokens'] * v['tokens'] for v in obs) / n,
                  sum(v['seconds'] for v in obs) / n, sum(v['seconds'] ** 2 for v in obs) / n)


@dataclass(frozen=True)
class _Cell:
    gate: _Visit
    gate_u: _Visit
    spec: dict
    spec_u: dict
    tt_u: dict  # E[I(unresolved) T_gate T_specialist], paired cold service seconds


def _cell(rows):
    n = len(rows)
    referred = [row for row in rows if row['gate']['unresolved']]
    spec, spec_u, tt_u = {}, {}, {}
    for cap in CAPS:
        key = str(cap)
        spec[cap] = _visit([row['specialist'][key] for row in rows], n)
        spec_u[cap] = _visit([row['specialist'][key] for row in referred], n)
        tt_u[cap] = sum(row['gate']['seconds'] * row['specialist'][key]['seconds'] for row in referred) / n
    return _Cell(_visit([row['gate'] for row in rows], n),
                 _visit([row['gate'] for row in referred], n), spec, spec_u, tt_u)


@dataclass
class Model:
    line: tuple
    cuts: tuple
    cells: tuple
    setup: tuple  # cold setup in seconds
    rate: tuple  # output tokens/second
    timing_fit: tuple
    gamma: tuple  # MiB per KV token (prompt and generated)
    capacity: tuple  # usable KV budgets in MiB
    reference_seconds: tuple  # calibration mean service at the tier's full cap
    cascade_cap: int

    def score(self, question):
        """Train-only clipped least-squares estimate of the gate unresolved indicator."""
        return _score(self.line, question)

    def duration(self, tier, tokens):
        """One cold service visit, in seconds. Count actual output, not reasoning cap."""
        return self.setup[tier] + tokens / self.rate[tier]

    def expected_seconds(self, tier, question, cap):
        cell = self.cells[bisect_right(self.cuts, self.score(question))]
        visit = cell.gate if tier == 0 else cell.spec[cap]
        return visit.t

    def prices(self, waits, loads):
        """Posted KV prices [points/(MiB s)]; not a second realized delay penalty.

        A MiB s consumes 1/M seconds of normalized capacity. Price that time at
        C'(W + u*tau) = 0.02*(W + u*tau) points/s, using visible backlog W [s],
        current KV fraction u and frozen reference service tau [s]. This is a
        marginal congestion proxy, not an estimated optimal dynamic shadow price.
        """
        return tuple(2 * DELAY_COEFFICIENT * (waits[j] + loads[j] * self.reference_seconds[j]) / self.capacity[j]
                     for j in (0, 1))

    def _values(self, cell, waits, prices, constant):
        wg, ws = waits
        sg, ss = self.setup
        rg, rs = self.rate
        pg, ps = prices
        g, gu = cell.gate, cell.gate_u
        kg = g.kv(sg, rg, self.gamma[0], constant)
        dg2 = g.delay2(wg)
        base = DELAY_COEFFICIENT * dg2 + pg * kg
        values = {('G', GATE_CAP): g.quality - base}
        for cap in CAPS:
            d, u = cell.spec[cap], cell.spec_u[cap]
            values['S', cap] = (d.quality - DELAY_COEFFICIENT * d.delay2(ws)
                                - ps * d.kv(ss, rs, self.gamma[1], constant))
            # E[I Dg Ds], with both cold setups and the paired, not factored, time product.
            cross = gu.prob * wg * ws + wg * u.t + ws * gu.t + cell.tt_u[cap]
            values['R', cap] = (g.quality - gu.quality + u.quality - base
                                - DELAY_COEFFICIENT * (u.delay2(ws) + 2 * cross)
                                - ps * u.kv(ss, rs, self.gamma[1], constant))
        return values

    def values_at(self, x, waits, loads, *, constant_footprint=False):
        """Seven arrival-time action values [points] at fixed x and visible state.

        Referral uses today's specialist wait as a forecast, not the queue seen
        after gate service. Setting constant_footprint suppresses ONLY generated
        KV growth; prompt footprints, prices, durations and outcomes stay fixed.
        """
        return self._values(self.cells[bisect_right(self.cuts, x)], waits,
                            self.prices(waits, loads), constant_footprint)

    def choose_at(self, policy, x, waits, counts, loads, *, constant_footprint=False):
        """Fixed-score decision. The constant-footprint comparison is not a ninth policy."""
        gate, spec = ('G', GATE_CAP), ('S', CAPS[-1])
        if constant_footprint and policy != 'space-time':
            raise ValueError('constant_footprint is a space-time mechanism comparison')
        if policy == 'gate':
            return gate
        if policy == 'specialist':
            return spec
        if policy == 'jsq':
            return gate if counts[0] <= counts[1] else spec
        if policy == 'least-kv':
            return gate if loads[0] <= loads[1] else spec
        if policy == 'static-cascade':
            return 'R', self.cascade_cap
        if policy == 'mean-cmu':
            # Routing analogue of c*mu, direct visits only. Take the linear
            # holding-rate weight c_j = E[quality_j]/(1 second), and service
            # rate mu_j = 1/E[T_j]. Rank products, not E[quality_j/T_j].
            cell = self.cells[bisect_right(self.cuts, x)]
            index = {gate: cell.gate.quality / cell.gate.t}
            for cap, d in cell.spec.items():
                index['S', cap] = d.quality / d.t
            return max(index, key=index.__getitem__)
        if policy == 'static-triage':
            values = self.values_at(x, (0., 0.), (0., 0.))
            return max((a for a in values if a[0] != 'R'), key=values.__getitem__)
        if policy == 'space-time':
            values = self.values_at(x, waits, loads, constant_footprint=constant_footprint)
            return max(values, key=values.__getitem__)
        raise ValueError(f'unknown policy: {policy!r}')

    def choose(self, policy, question, waits, counts, loads, *, constant_footprint=False):
        x = self.score(question) if policy in ('space-time', 'static-triage', 'mean-cmu') else None
        return self.choose_at(policy, x, waits, counts, loads, constant_footprint=constant_footprint)


def fit(train, calibration, *, gamma=DEFAULT_GAMMA, capacity=DEFAULT_CAPACITY):
    """Fit x on train; fit up to four score bins, physics and fixed caps on calibration.

    No response rows, IDs or question strings are needed after fitting. Supply
    measured KV parameters explicitly when available. The static cascade uses
    the cap with highest pooled idle value. Specialist-only, JSQ and least-KV
    always use the full specialist cap when they send a request to tier 2.
    """
    train, calibration = list(train), list(calibration)
    if not train or not calibration:
        raise ValueError('train and calibration must both be nonempty')
    if (len(gamma) != 2 or len(capacity) != 2 or any(not isfinite(v) or v <= 0 for v in (*gamma, *capacity))):
        raise ValueError('two positive finite KV coefficients and capacities are required')
    ids, questions = set(), set()
    for split, rows in [('train', train), ('calibration', calibration)]:
        for row in rows:
            if row['split'] != split:
                raise ValueError(f'fit requires {split} rows here, not {row["split"]!r}')
            key = question_id(row['question'])
            if key in questions or row['id'] in ids:
                raise ValueError('duplicate question/ID in fit')
            ids.add(row['id'])
            questions.add(key)
            if not isinstance(row['gate']['unresolved'], bool):
                raise ValueError('unresolved must be boolean')
            if split == 'calibration':
                for obs in [row['gate'], *(row['specialist'][str(c)] for c in CAPS)]:
                    if (not isinstance(obs['correct'], bool)
                            or any(type(obs[k]) is not int or obs[k] < 0 for k in ('tokens', 'prompt_tokens'))):
                        raise ValueError('expected boolean correctness and nonnegative integer token counts')
    line = _regression([_feature(row['question']) for row in train],
                       [row['gate']['unresolved'] for row in train])
    scores = [_score(line, row['question']) for row in calibration]
    ordered = sorted(scores)
    cuts = tuple(sorted({ordered[i * len(scores) // 4] for i in (1, 2, 3)} - {ordered[0]}))
    groups = [[] for _ in range(len(cuts) + 1)]
    setup, rate, methods = zip(*(_timing(calibration, tier) for tier in (0, 1)))
    service_rows = _service_rows(calibration, setup, rate)
    for x, row in zip(scores, service_rows):
        groups[bisect_right(cuts, x)].append(row)
    cells = tuple(_cell(group) for group in groups)
    pooled = _cell(service_rows)
    ref = (pooled.gate.t, pooled.spec[CAPS[-1]].t)
    model = Model(line, cuts, cells, setup, rate, methods, tuple(gamma), tuple(capacity), ref, CAPS[-1])
    idle = model._values(pooled, (0., 0.), (0., 0.), False)
    model.cascade_cap = max(CAPS, key=lambda c: idle['R', c])
    return model
