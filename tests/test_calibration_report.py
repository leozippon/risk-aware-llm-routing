"""CPU-only integration test for the public calibration report."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'calibration_report.py'


def row(split, i, unresolved, correct):
    def obs(tokens, prompt, value, **extra):
        return {'tokens': tokens, 'prompt_tokens': prompt, 'seconds': 1 + tokens / 10,
                'correct': value, 'answer': 'PRIVATE ANSWER', **extra}
    return {
        'split': split, 'id': f'PRIVATE-ID-{split}-{i}',
        'question': f'PRIVATE QUESTION {split} {i} ' + 'word ' * i,
        'gold': 'PRIVATE GOLD',
        'gate': obs(10 + i, 20 + i, correct[0], unresolved=unresolved),
        'specialist': {
            str(cap): obs(20 + 10 * j + i, 30 + i, correct[j + 1],
                          **({'reasoning_tokens': 10 + j, 'final_tokens': 5} if i != 1 else {}))
            for j, cap in enumerate((64, 256, 768))
        },
    }


class CalibrationReportTest(unittest.TestCase):
    def test_cli_excludes_test_and_reports_paired_moments(self):
        rows = [row('train', 1, False, [True] * 4), row('train', 2, True, [False] * 4),
                row('calibration', 1, False, [True, False, True, False]),
                row('calibration', 2, True, [False, True, False, True])]
        rows[2]['timing_mode'] = 'batch'
        # Poisoned held-out outcomes must not be inspected even for validation.
        heldout = {'split': 'test', 'gate': None, 'specialist': 'PRIVATE HELDOUT'}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            outputs = []
            for name, data in [('development', rows), ('responses', rows + [heldout])]:
                source, output = tmp / (name + '.jsonl'), tmp / (name + '.json')
                source.write_text(''.join(json.dumps(r) + '\n' for r in data), encoding='utf-8')
                subprocess.run([sys.executable, str(SCRIPT), str(source), '--out', str(output)],
                               check=True, capture_output=True, text=True)
                text = output.read_text(encoding='utf-8')
                self.assertNotIn('PRIVATE', text)
                self.assertNotIn(str(tmp), text)
                outputs.append(json.loads(text))
        self.assertEqual(outputs[0], outputs[1])
        report = outputs[0]
        pooled = report['pooled']
        self.assertEqual(sum(b['n'] for b in report['bins']), 2)
        self.assertEqual(pooled['gate_unresolved_fraction'], .5)
        self.assertEqual(pooled['gate']['accuracy_points'], 50)
        spec = pooled['specialist']['64']
        self.assertEqual(spec['output_tokens']['mean'], 21.5)
        self.assertEqual(spec['output_tokens']['second_moment'], (21**2 + 22**2) / 2)
        self.assertEqual(spec['output_tokens']['p95_nearest_rank'], 22)
        self.assertEqual(spec['reasoning_tokens']['missing'], 1)
        self.assertEqual(spec['isolated_cold_elapsed_seconds'], {'n': 1, 'mean': 3.2})
        self.assertEqual(pooled['paired_specialist_accuracy_changes']['64_to_256'],
                         {'improved': 1, 'declined': 1, 'unchanged': 0})
        kv = spec['kv_mib_seconds']
        gamma, rate, setup = report['fit']['gamma_mib_per_token'][1], report['fit']['output_tokens_per_second'][1], report['fit']['setup_seconds'][1]
        self.assertTrue(math.isclose(kv['variance_increment'], gamma * .25 / (2 * rate)))
        self.assertTrue(math.isclose(kv['fixed_prompt_at_mean_expected'] - kv['fixed_prompt_at_mean_mean_only'], kv['variance_increment']))
        self.assertTrue(math.isclose(kv['expected_random_prompt'], gamma * (kv['mean_prompt_tokens'] * setup + kv['mean_prompt_times_output_tokens'] / rate + spec['output_tokens']['second_moment'] / (2 * rate))))
        self.assertNotEqual(kv['mean_prompt_times_output_tokens'], kv['mean_prompt_tokens'] * spec['output_tokens']['mean'])


if __name__ == '__main__':
    unittest.main()
