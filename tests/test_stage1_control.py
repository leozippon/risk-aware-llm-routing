import json
import math
from copy import deepcopy
from statistics import fmean

import pytest

from triage.stage1.control import CAPS, POLICIES, fit


IDLE = ((0, 0, 0.), (0, 0, 0.))
BUSY = ((2, 9, .75), (6, 8, .95))


@pytest.fixture
def physics():
    return {'compatible': True, 'tiers': {
        'gate': dict(gamma_mib_per_token=.25, capacity_mib=100., setup_seconds=1.,
                     rate_by_batch={'1': 10., '5': 6., '7': 2.},
                     fixed_mib_per_sequence=2., block_tokens=4, max_num_seqs=8),
        'specialist': dict(gamma_mib_per_token=.5, capacity_mib=200., setup_seconds=.5,
                           rate_by_batch={'1': 8., '4': 5., '8': 1.},
                           fixed_mib_per_sequence=3., block_tokens=8, max_num_seqs=8)}}


def visit(z, p, correct):
    return {'tokens': z, 'prompt_tokens': p, 'correct': correct}


@pytest.fixture
def panel():
    # Training requires no labels other than the predeclared referral signal.
    train = [dict(id=str(i), split='train', domain=d, question=q, gate={'unresolved': u})
             for i, (d, q, u) in enumerate([('math', 'short', False), ('math', 'longer math expression', True),
                                           ('code', 'program', True), ('code', 'three coding words', True)])]
    cal = []
    for i, (g, ok, u, counts) in enumerate([(2, True, False, (4, 10, 20, 110)),
                                             (8, False, True, (3, 5, 10, 60)),
                                             (19, True, True, (7, 17, 100, 160))]):
        cal.append(dict(id=f'c{i}', split='calibration', domain='math', question=f'measure {i}',
                        gate=dict(visit(g, 4 + i * 15, ok), unresolved=u),
                        specialist={str(c): visit(n, 3 + 12*i + j, j == 1 or (j == 2 and u))
                                    for j, (c, n) in enumerate(zip(CAPS, counts))}))
    return train, cal


def test_measured_knots_pages_and_terminal_forecast(panel, physics):
    # A native probe may also supply a filled lookup table. Interpolation is
    # for forecasting, never an experimentally observed throughput candidate.
    probe = physics['tiers']['gate']
    probe['measured_rates'] = {'2': 10., '5': 4.}
    probe['rate_by_batch'] = {'1': 10., '2': 10., '3': 8., '4': 6., '5': 4., '8': 4.}
    train, rows = panel
    model = fit(train, rows, physics)
    g, _ = model.tiers
    assert [g.rate(b) for b in (1, 2, 3, 4, 5, 6, 8)] == [10, 10, 8, 6, 4, 4, 4]
    assert [g.reserved(p, z) for p, z in [(0, 0), (1, 0), (3, 1), (4, 1), (4, 4)]] == [2, 3, 3, 4, 4]
    z = fmean(r['gate']['tokens'] for r in panel[1])
    loads = model.loads()
    assert loads['mu_gate'] == pytest.approx(max(2/(1 + z/10), 5/(1 + z/4)))
    assert loads['measured_rate_by_batch']['gate'] == probe['measured_rates']
    for invalid in (0, -1, True):
        with pytest.raises(ValueError):
            g.rate(invalid)
    with pytest.raises(ValueError):
        g.reserved(1, -1)


def _nominal(probe, zs):
    return max(int(b)/fmean(probe['setup_seconds'] + z/r for z in zs)
               for b, r in probe['rate_by_batch'].items())


@pytest.mark.parametrize('q_zero', [False, True])
def test_calibration_only_manifest_and_bottlenecks(panel, physics, q_zero):
    train, rows = panel
    if q_zero:
        for row in rows:
            row['gate']['unresolved'] = False
    model = fit(train, rows, physics)
    loads = model.loads()
    g, s = (physics['tiers'][k] for k in ('gate', 'specialist'))
    mu_g = _nominal(g, [r['gate']['tokens'] for r in rows])
    mu_s = {str(c): _nominal(s, [r['specialist'][str(c)]['tokens'] for r in rows]) for c in CAPS}
    ref = [r for r in rows if r['gate']['unresolved']]
    expected = (_nominal(s, [r['specialist']['4096']['tokens'] for r in ref]) * len(rows)/len(ref)
                if ref else mu_s['4096'])
    base = min(mu_g, expected)
    assert loads['q'] == pytest.approx(len(ref)/len(rows))
    assert loads['mu_specialist'] == pytest.approx(mu_s)
    assert loads['live_rates'] == pytest.approx({'light': .25*base, 'expert': 1.5*expected,
                                                 'dual': max(3*expected, 1.5*(mu_g + max(mu_s.values())))})
    assert set(loads['live_rates'].values()) <= set(loads['sim_rates'])
    for v in [base*.75, base*1.25]:
        assert any(math.isclose(v, r) for r in loads['sim_rates'])
    # Source objects and the returned JSON are detached. A changed held-out
    # panel or a later edit to calibration cannot change this frozen manifest.
    frozen = json.dumps(loads, sort_keys=True, allow_nan=False)
    loads['live_rates']['dual'] = -1
    rows[0]['specialist']['4096']['tokens'] = 90000
    physics['tiers']['gate']['setup_seconds'] = 90
    assert json.dumps(model.loads(), sort_keys=True) == frozen


def test_light_rate_uses_gate_when_gate_is_bottleneck(panel, physics):
    train, rows = panel
    physics['tiers']['gate']['setup_seconds'] = 1000.
    loads = fit(train, rows, physics).loads()
    assert loads['mu_gate'] < loads['expert_arrival_reference']
    assert loads['live_rates']['light'] == pytest.approx(.25 * loads['mu_gate'])


@pytest.mark.parametrize('state,rates', [(IDLE, (10., 8.)), (BUSY, (8., 2.)),
                                         (((8, 0, .9), (2, 0, .1)), (2., 6.))])
@pytest.mark.parametrize('constant', [False, True])
def test_expected_net_equals_directly_enumerated_paths(panel, physics, state, rates, constant):
    train, rows = panel
    model = fit(train, rows, physics)
    assert model.cuts == ()
    tiers = [physics['tiers'][name] for name in ('gate', 'specialist')]
    waits, prices = [], []
    for j, (tier, (n, w, u)) in enumerate(zip(tiers, state)):
        obs = [r['gate'] if j == 0 else r['specialist']['4096'] for r in rows]
        zs = [v['tokens'] for v in obs]
        m = fmean(tier['fixed_mib_per_sequence'] + tier['gamma_mib_per_token']*tier['block_tokens']
                  *math.ceil(v['prompt_tokens']/tier['block_tokens']) for v in obs)
        free = min(8-n, math.floor((1-u)*tier['capacity_mib']/m))
        waits.append(max(0, 1 + w-free)/_nominal(tier, zs))
        ref = tier['setup_seconds'] + fmean(zs)/tier['rate_by_batch']['1']
        prices.append(.02*(waits[-1]+u*ref)/tier['capacity_mib'])
    forecast = model.snapshot(state)
    for actual, expected in zip(forecast, [rates, waits, prices]):
        assert actual == pytest.approx(expected)
    actions = model.values_at(.5, state, constant_footprint=constant)
    assert set(actions) == {('G', 0), *((m, c) for m in ('R', 'S') for c in CAPS)}
    for (m, c), net in actions.items():
        payoffs = []
        for row in rows:
            path = [] if m == 'S' else [(0, row['gate'])]
            if m == 'S' or (m == 'R' and row['gate']['unresolved']):
                path.append((1, row['specialist'][str(c)]))
            delay = charge = 0.
            for j, v in path:
                tier = tiers[j]
                z, p = v['tokens'], v['prompt_tokens']
                t = tier['setup_seconds'] + z/rates[j]
                m0 = (tier['fixed_mib_per_sequence'] + tier['gamma_mib_per_token']
                      * tier['block_tokens']*math.ceil(p/tier['block_tokens']))
                k = m0*t + (0 if constant else .5*tier['gamma_mib_per_token']*z*z/rates[j])
                charge += prices[j]*k
                delay += waits[j]+t
            payoffs.append(100*path[-1][1]['correct'] - .01*delay**2 - charge)
        assert net == pytest.approx(fmean(payoffs))
    policy = 'constant-footprint' if constant else 'space-time'
    assert model.choose(policy, 'math', 'measure x', state) == max(actions, key=actions.__getitem__)


def test_fixed_question_switch_is_only_generated_kv(panel, physics):
    train, rows = panel
    rows = rows[:2]
    s = physics['tiers']['specialist']
    s.update(gamma_mib_per_token=.1, fixed_mib_per_sequence=1, capacity_mib=24,
             setup_seconds=1., max_num_seqs=1, rate_by_batch={'1': 20.})
    for i, row in enumerate(rows):
        row['gate'].update(correct=False, unresolved=False)
        row['specialist'] = {str(c): visit(z, 8, c in (512, 2048))
                             for c, z in zip(CAPS, (1, 52, 100*i, 100))}
    model = fit(train, rows, physics)
    state = (IDLE[0], (1, 7, .9))
    for policy, constant, optimal in [('constant-footprint', True, 2048), ('space-time', False, 512)]:
        v = model.values_at(.5, state, constant)
        assert max(CAPS, key=lambda c: v['S', c]) == optimal
        assert model.choose(policy, 'math', 'fixed question', state) == ('S', optimal)
    # The priced growth term is absent at idle, but physical pages still grow.
    assert model.values_at(.5, IDLE, True) == model.values_at(.5, IDLE, False)
    assert model.tiers[1].reserved(8, 100) > model.tiers[1].reserved(8, 0)


def test_calibration_isolation_and_common_draws(panel, physics):
    train, rows = panel
    for mutation in [{'split': 'test'}, {'split': 'train'}, {'id': train[0]['id']},
                     {'question': '  ＳＨＯＲＴ '}, {'question': rows[1]['question']}, {'domain': 'other'}]:
        with pytest.raises(ValueError):
            fit(train, [{**rows[0], **mutation}, *rows[1:]], physics)
    with pytest.raises(ValueError, match='train'):
        fit([{'split': 'test'}], rows, physics)
    model = fit(train, rows, physics)
    other = deepcopy(rows)
    for row in other:
        row['gate'].update(tokens=700, correct=False, unresolved=False)
    assert fit(train, other, physics).line == model.line
    assert model.score('math', 'short') < model.score('math', 'three fresh words')
    assert model.score('code', 'short') > model.score('math', 'short')
    draws = [dict(id='same', question='two words', domain='math', gold=gold,
                  gate={'correct': correct, 'tokens': length})
             for gold, correct, length in [('x', True, 1), ('y', False, 512)]]
    for policy in POLICIES:
        actions = [model.choose(policy, r['domain'], r['question'], BUSY) for r in draws]
        assert actions[0] == actions[1]


def test_cuts_and_baseline_information(panel, physics):
    train, rows = panel
    model = fit(train, rows, physics)
    assert POLICIES == ('space-time', 'constant-footprint', 'static-cascade', 'static-triage', 'mean-cmu', 'least-kv')
    # A nonmonotone observed quality curve remains nonmonotone. Cascade cap
    # comes from unresolved rows pooled across calibration, not depth as a label.
    for state in (IDLE, BUSY):
        assert model.choose('static-cascade', None, None, state) == ('R', 512)
        assert model.choose('static-triage', 'math', 'fresh x', state) == ('S', 512)
        rg, rs = model.snapshot(state)[0]
        g, s = model.tiers
        def index(obs, setup, rate):
            return fmean(o['correct'] for o in obs)/(setup + fmean(o['tokens'] for o in obs)/rate)
        indices = {('G', 0): index([r['gate'] for r in rows], g.setup, rg)}
        indices.update({('S', c): index([r['specialist'][str(c)] for r in rows], s.setup, rs) for c in CAPS})
        assert model.choose('mean-cmu', 'math', 'fresh x', state) == max(indices, key=indices.__getitem__)
    assert model.choose('least-kv', None, None, BUSY) == ('G', 0)
    assert model.choose('least-kv', None, None, BUSY[::-1]) == ('S', CAPS[-1])
    # Multiple regions, including tied/clipped scores; none are empty. The
    # score at a cut uses the group to its right (upper group high quality).
    rows[0]['question'] = 'one'
    rows[-1]['question'] = 'now three words'
    for i, r in enumerate(rows):
        r['gate']['correct'] = i == 2
    model = fit(train, rows, physics)
    assert len(model.cells) == len(model.cuts) + 1 == 3
    assert model.values_at(model.cuts[-1], IDLE)['G', 0] > 90
    assert model.values_at(0., IDLE)['G', 0] < 0


def test_delay_coefficient_moves_the_static_choice_and_defaults_to_the_registered_value(panel, physics):
    train, rows = panel
    for row in rows:
        for cap, obs in row['specialist'].items():
            obs['correct'] = cap == '4096'
    default = fit(train, rows, physics)
    assert default == fit(train, rows, physics, delay_coefficient=.01)
    cheap, dear = (fit(train, rows, physics, delay_coefficient=c) for c in (1e-6, 10.))
    assert cheap.choose('static-triage', 'math', 'fresh x', IDLE) == ('S', 4096)
    assert dear.choose('static-triage', 'math', 'fresh x', IDLE)[1] < 4096
    for bad in (0, -1., float('nan')):
        with pytest.raises(ValueError, match='delay coefficient'):
            fit(train, rows, physics, delay_coefficient=bad)


def test_reject_invalid_physics_outcomes_and_telemetry(panel, physics):
    train, rows = panel
    with pytest.raises(ValueError, match='compatible'):
        fit(train, rows, {**physics, 'compatible': 1})
    for field, value in [('rate_by_batch', {}), ('rate_by_batch', {'9': 12}),
                         ('rate_by_batch', {'1': float('nan')}), ('block_tokens', True),
                         ('fixed_mib_per_sequence', -1), ('capacity_mib', 0)]:
        bad = deepcopy(physics)
        bad['tiers']['gate'][field] = value
        with pytest.raises(ValueError):
            fit(train, rows, bad)
    bad_rows = deepcopy(rows)
    del bad_rows[0]['specialist']['0']
    with pytest.raises(ValueError, match='four specialist caps'):
        fit(train, bad_rows, physics)
    model = fit(train, rows, physics)
    for state in [((9, 0, 1), IDLE[1]), ((0, -1, 0), IDLE[1]), ((0, 0, 1.01), IDLE[1]),
                  ((0, 0, float('nan')), IDLE[1])]:
        with pytest.raises(ValueError):
            model.values_at(.5, state)
    for field, v in [('tokens', 3.5), ('tokens', -1), ('correct', 1), ('prompt_tokens', True)]:
        bad = deepcopy(rows)
        bad[0]['specialist']['4096'][field] = v
        with pytest.raises(ValueError):
            fit(train, bad, physics)
