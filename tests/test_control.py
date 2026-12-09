import pickle
from copy import deepcopy
from statistics import fmean

import pytest

from triage.control import CAPS, POLICIES, delay_cost, expected_k, fit


def row(name, split, question, z, ok, unresolved, specialist_lengths, specialist_correct) -> dict:
    def obs(tokens, correct, setup, rate):
        # Correlate prompt and output lengths so E[P Z] cannot be factored.
        return dict(tokens=tokens, seconds=setup + tokens / rate,
                    prompt_tokens=11 + z, correct=correct)

    return dict(id=name, split=split, question=question, gold='0',
                gate=dict(obs(z, ok, 1, 10), unresolved=unresolved),
                specialist={str(c): obs(n, v, 2, 4) for c, n, v in
                            zip(CAPS, specialist_lengths, specialist_correct)})


@pytest.fixture
def data():
    train = [row('t0', 'train', 'short', 2, True, False, (2, 3, 5), (False, True, True)),
             row('t1', 'train', 'another training question with many more words', 7, False, True,
                 (3, 4, 6), (True, True, True))]
    # Same word count -> one calibration cell. Quality is deliberately nonmonotone.
    cal = [row('c0', 'calibration', 'calibration A', 2, True, False, (8, 20, 100), (False, True, False)),
           row('c1', 'calibration', 'calibration B', 5, False, True, (12, 30, 110), (False, True, False)),
           row('c2', 'calibration', 'calibration C', 8, False, True, (20, 50, 160), (False, True, False))]
    return train, cal


def test_fit_isolation_and_pickle(data):
    train, cal = data
    model = fit(train, cal)
    assert model.score('a') < model.score('a much longer question with many extra words')
    for field, val in [('split', 'test'), ('split', 'train'), ('id', train[0]['id']),
                       ('question', '  ＳＨＯＲＴ '), ('question', cal[1]['question'])]:
        bad = [{**cal[0], field: val}, *cal[1:]]
        with pytest.raises(ValueError, match='fit|duplicate'):
            fit(train, bad)
    with pytest.raises(ValueError, match='train'):
        fit([{**train[0], 'split': 'test'}], cal)
    # Calibration outcomes and lengths may change cells, never the score map.
    other = deepcopy(cal)
    for r in other:
        r['gate']['unresolved'] = not r['gate']['unresolved']
        r['gate']['tokens'] *= 2
    assert fit(train, other).line == model.line
    assert pickle.loads(pickle.dumps(model)) == model


def test_isolated_rate_fit_and_bins(data):
    train, cal = data
    cal[0]['question'] = 'unique'
    cal[2]['question'] = 'one fairly long calibration question at the upper end'
    model = fit(train, cal)
    assert model.setup == pytest.approx((1, 2))
    assert model.rate == pytest.approx((10, 4))
    assert model.duration(1, 0) == pytest.approx(2)
    for r in cal:
        assert model.expected_seconds(0, r['question'], 128) == pytest.approx(r['gate']['seconds'])
        for cap in CAPS:
            assert model.expected_seconds(1, r['question'], cap) == pytest.approx(r['specialist'][str(cap)]['seconds'])
    # Aggregate batch wall time is unusable for both the rate fit and delay moments.
    cal[1]['timing_mode'] = 'batch'
    for v in [cal[1]['gate'], *cal[1]['specialist'].values()]:
        v['seconds'] = 90000.
    mixed = fit(train, cal)
    assert mixed.rate == pytest.approx(model.rate)
    x = model.score(cal[1]['question'])
    assert mixed.values_at(x, (2, 3), (.1, .9)) == pytest.approx(model.values_at(x, (2, 3), (.1, .9)))
    for r in cal:
        r['timing_mode'] = 'batch'
    with pytest.raises(ValueError, match='isolated'):
        fit(train, cal)


def test_closed_footprint_and_delay():
    # Z in {0,10} with equal probability; E[Z²]=50. Fixed initial footprint 2 MiB.
    assert expected_k(2, 3, 5, 5, 50, .4) == 10
    assert expected_k(2, 3, 5, 5, 50, 0) == 8
    assert delay_cost(12) == pytest.approx(1.44)


@pytest.mark.parametrize('constant', [False, True])
def test_all_values_match_paired_calibration_paths(data, constant):
    train, cal = data
    # Add timing residuals: E[Tg Ts | unresolved] must use the observed paired
    # cold times, not the fitted affine times, or products of marginal means.
    cal[1]['gate']['seconds'] += .35
    cal[1]['specialist']['256']['seconds'] += 2
    model = fit(train, cal, capacity=(200, 250))
    waits, loads = (3, 6), (.3, .7)
    prices = model.prices(waits, loads)
    x = model.score(cal[0]['question'])
    values = model.values_at(x, waits, loads, constant_footprint=constant)
    assert set(values) == {('G', 128), *((m, c) for m in ('S', 'R') for c in CAPS)}
    for (mode, cap), value in values.items():
        realized = []
        for r in cal:
            visits = []
            if mode != 'S':
                visits.append((0, r['gate']))
            if mode == 'S' or (mode == 'R' and r['gate']['unresolved']):
                visits.append((1, r['specialist'][str(cap)]))
            d, charge = 0., 0.
            for tier, v in visits:
                n, p = v['tokens'], v['prompt_tokens']
                g = model.gamma[tier]
                k = p * g * model.duration(tier, n)
                if not constant:
                    k += .5 * g * n ** 2 / model.rate[tier]
                d += waits[tier] + v['seconds']
                charge += k * prices[tier]
            realized.append(100 * visits[-1][1]['correct'] - delay_cost(d) - charge)
        assert value == pytest.approx(fmean(realized))
    action = model.choose_at('space-time', x, waits, (1, 2), loads, constant_footprint=constant)
    assert action == max(values, key=values.__getitem__)


def test_fixed_state_growth_comparison(data):
    train, _ = data
    # Controlled comparison, not a hardware trace. Keep quality, delay and
    # prompt identical at two depths; only their length distributions differ.
    cal = [row(str(i), 'calibration', f'pair {i}', 2, False, False,
               (n, 49, 200), (True, True, False)) for i, n in enumerate((1, 95))]
    for r in cal:
        for cap in (64, 256):
            r['specialist'][str(cap)]['seconds'] = 5.
    model = fit(train, cal)
    state = (.5, (0, 0), (0, 1), (0, .5))
    assert model.choose_at('mean-cmu', *state) == ('S', 64)  # first cap wins a mean-rate tie
    assert model.choose_at('space-time', *state, constant_footprint=True) == ('S', 64)
    assert model.choose_at('space-time', *state) == ('S', 256)


def test_baselines_observe_only_their_inputs(data):
    model = fit(*data)
    empty, busy = ((0, 0), (0, 0), (0, 0)), ((6, 200), (1, 2), (.7, .2))
    q = 'which answer'
    assert len(POLICIES) == 8
    assert model.choose('gate', q, *busy) == ('G', 128)
    assert model.choose('specialist', q, *busy) == ('S', 768)  # full even though always wrong here
    assert model.choose('jsq', q, *busy) == ('G', 128)
    assert model.choose('jsq', q, (100, 0), (2, 1), (0, 1)) == ('S', 768)
    assert model.choose('least-kv', q, *busy) == ('S', 768)
    assert model.choose('least-kv', q, *empty) == ('G', 128)
    for state in (empty, busy):
        assert model.choose('static-cascade', q, *state) == ('R', 256)
        assert model.choose('static-triage', q, *state) == ('S', 256)
        # Gate has the greater c*mu, despite the higher quality of S at 256.
        assert model.choose('mean-cmu', q, *state) == ('G', 128)
    with pytest.raises(ValueError, match='unknown policy'):
        model.choose('other', q, *busy)
