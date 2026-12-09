#!/usr/bin/env python3
"""Write development-only calibration summaries; no inference or GPU required.

Example: python scripts/calibration_report.py /private/run/development.jsonl --out calibration-report.json
The input may instead be responses.jsonl; test rows are excluded before fitting
or computing any statistic. Output contains aggregates only.
"""

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from triage.control import CAPS, fit  # noqa: E402


def read_development(path):
    train, calibration = [], []
    with path.open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            split = row['split']
            if split == 'test':
                continue
            if split == 'train':
                train.append(row)
            elif split == 'calibration':
                calibration.append(row)
            else:
                raise ValueError('unknown split')
    return train, calibration


def token_moments(values):
    mean = statistics.fmean(values)
    return {
        'mean': mean,
        'second_moment': statistics.fmean(z * z for z in values),
        'variance': statistics.pvariance(values),
        'p95_nearest_rank': sorted(values)[math.ceil(.95 * len(values)) - 1],
    }


def observation_summary(rows, observations, tier, model, cap=None):
    tokens = [obs['tokens'] for obs in observations]
    prompt = [obs['prompt_tokens'] for obs in observations]
    moments = token_moments(tokens)
    setup, rate, gamma = model.setup[tier], model.rate[tier], model.gamma[tier]
    p, pz = statistics.fmean(prompt), statistics.fmean(a * b for a, b in zip(prompt, tokens))
    variance_charge = gamma * moments['variance'] / (2 * rate)
    # p is prompt tokens, so m0 = gamma*p in the dense-KV approximation.
    actual_k = gamma * (p * setup + pz / rate + moments['second_moment'] / (2 * rate))
    fixed_k = gamma * (p * setup + p * moments['mean'] / rate + moments['second_moment'] / (2 * rate))
    cold = [obs['seconds'] for row, obs in zip(rows, observations)
            if obs.get('timing_mode', row.get('timing_mode', 'isolated')) == 'isolated']
    result = {
        'accuracy_points': 100 * statistics.fmean(obs['correct'] for obs in observations),
        'output_tokens': moments,
        'isolated_cold_elapsed_seconds': {'n': len(cold), 'mean': statistics.fmean(cold) if cold else None},
        'kv_mib_seconds': {
            'mean_prompt_tokens': p,
            'mean_prompt_times_output_tokens': pz,
            'expected_random_prompt': actual_k,
            'fixed_prompt_at_mean_expected': fixed_k,
            'fixed_prompt_at_mean_mean_only': fixed_k - variance_charge,
            'variance_increment': variance_charge,
        },
    }
    if cap is not None:
        for field, bound in [('reasoning_tokens', cap), ('final_tokens', 32)]:
            values = [obs[field] for obs in observations if field in obs and obs[field] is not None]
            if any(type(v) is not int or not 0 <= v <= bound for v in values):
                raise ValueError(f'invalid {field} for specialist cap')
            result[field] = {'n': len(values), 'missing': len(observations) - len(values),
                             'mean': statistics.fmean(values) if values else None, 'limit': bound}
    return result


def group_summary(rows, model):
    gate = [row['gate'] for row in rows]
    specialists = {str(cap): [row['specialist'][str(cap)] for row in rows] for cap in CAPS}
    paired = {}
    for i, low in enumerate(CAPS):
        for high in CAPS[i + 1:]:
            pairs = zip(specialists[str(low)], specialists[str(high)])
            changes = [(a['correct'], b['correct']) for a, b in pairs]
            paired[f'{low}_to_{high}'] = {
                'improved': sum(not a and b for a, b in changes),
                'declined': sum(a and not b for a, b in changes),
                'unchanged': sum(a == b for a, b in changes),
            }
    return {
        'n': len(rows),
        'gate_unresolved_fraction': statistics.fmean(obs['unresolved'] for obs in gate),
        'gate': observation_summary(rows, gate, 0, model),
        'specialist': {str(cap): observation_summary(rows, specialists[str(cap)], 1, model, cap) for cap in CAPS},
        'paired_specialist_accuracy_changes': paired,
    }


def make_report(train, calibration):
    model = fit(train, calibration)
    groups = [[] for _ in range(len(model.cuts) + 1)]
    for row in calibration:
        groups[bisect_right(model.cuts, model.score(row['question']))].append(row)
    return {
        'description': 'Calibration outcomes only; scores are fitted on train. No held-out outcomes are used.',
        'timing_note': 'Elapsed means use isolated observations only; batch timings are excluded. KV estimates use the fitted cold affine service law, not independent tail-delay observations.',
        'kv_note': 'p is prompt tokens, Z is total output tokens; m0=gamma*p. Random prompt E[K]=gamma*(E[p]*s+E[pZ]/r+E[Z²]/(2r)). Fixed-p variance increment is gamma*Var(Z)/(2r); the fixed-p comparison uses p=E[p].',
        'fit': {'setup_seconds': list(model.setup), 'output_tokens_per_second': list(model.rate),
                'timing_method': list(model.timing_fit), 'gamma_mib_per_token': list(model.gamma),
                'score_cuts': list(model.cuts)},
        'bins': [{'lower_inclusive': model.cuts[i - 1] if i else None,
                  'upper_exclusive': model.cuts[i] if i < len(model.cuts) else None,
                  **group_summary(group, model)} for i, group in enumerate(groups)],
        'pooled': group_summary(calibration, model),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='development.jsonl or responses.jsonl')
    parser.add_argument('--out', type=Path, required=True, help='aggregate JSON output')
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve():
        parser.error('output must differ from input')
    try:
        train, calibration = read_development(args.input)
        report = make_report(train, calibration)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    except (OSError, ValueError, KeyError, TypeError) as err:
        parser.exit(1, f'calibration report: {err}\n')


if __name__ == '__main__':
    main()
