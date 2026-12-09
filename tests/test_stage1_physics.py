"""CPU-only checks for the allocator evidence and cold concurrent probe."""

import asyncio
import json
import math
from pathlib import Path
import runpy
from statistics import mean
import unittest

from triage.stage1 import physics as p


def allocator(hybrid, page=16, context=240):
    groups = [dict(kind='full_attention', block_tokens=page)]
    if hybrid:
        groups += [dict(kind='mamba', block_tokens=context)] * 3
    pool = p.pool_geometry(100, 99, [100*2**20, 100*2**19], groups)
    waves = []
    for _rep in range(p.REPEATS):
        for prompt in p.lengths(page, context):
            rows = []
            for i in range(32):
                x = prompt+i
                counts = [math.ceil(x/page)]+([1]*3 if hybrid else [])
                rows.append(dict(t=i/20, running=1, waiting=0, used=sum(counts), denials=0, preemptions=0,
                                 seq=[(x, 1 if i else prompt, counts)]))
            waves.append((prompt, rows))
    return pool, waves


class PhysicsTests(unittest.TestCase):
    def test_measured_slope_fixed_state_and_reproducible_budget(self):
        for hybrid, page, context in [(False, 16, 240), (True, 544, 8192)]:
            with self.subTest(hybrid=hybrid):
                pool, waves = allocator(hybrid, page, context)
                fit = p.fit_growth(pool, waves, hybrid, context)
                self.assertAlmostEqual(fit['gamma_mib_per_token'], 1.5/page)
                self.assertEqual(fit['fixed_mib_per_sequence'], 4.5 if hybrid else 0)
                self.assertEqual(fit['capacity_mib'], 99*1.5)
                self.assertAlmostEqual(fit['growth_fit']['max_rounded_residual_blocks'], 0)
                self.assertGreaterEqual(len(fit['growth_fit']['allocated_decode_boundaries']), 2)
                peak = max(r['used'] for _, rows in waves for r in rows)
                self.assertEqual(p.constrained_bytes(pool, [peak, peak]), (2*peak+1)*1.5*2**20)
                with self.assertRaisesRegex(p.Incompatible, 'did not repeat'):
                    p.constrained_bytes(pool, [peak-1, peak])

    def test_no_proxy_or_extrapolation_on_bad_evidence(self):
        for failure in ['no_growth', 'varying_recurrence', 'pool_disagreement', 'missing_repeat', 'unmapped']:
            with self.subTest(failure=failure):
                pool, waves = allocator(True)
                if failure == 'missing_repeat':
                    waves.pop()
                elif failure == 'unmapped':
                    pool['groups'][1]['kind'] = 'unknown'
                else:
                    row = waves[-1][1][-1]
                    counts = row['seq'][0][2]
                    if failure == 'varying_recurrence':
                        counts[1] += 1
                        row['used'] += 1
                    elif failure == 'no_growth':
                        counts[0] = 1
                        row['used'] = sum(counts)
                    else:
                        row['used'] += 1
                with self.assertRaises(p.Incompatible):
                    p.fit_growth(pool, waves, True, 240)
        with self.assertRaises(p.Incompatible):
            p.pool_geometry(10, 10, [119], [])

    def test_decode_requires_actual_overlap_and_interpolates_only_in_range(self):
        def step(i, b, dt, prefill=False):
            return dict(t=i*dt, running=b, waiting=0, preemptions=0,
                        seq=[(32 if prefill else 32+i, 32 if prefill else 1, [2])]*b)
        windows = {}
        for b in p.BATCHES:
            actual = 3 if b == 4 else b
            rows = [step(i, actual, .05*b, prefill=i==0) for i in range(24)]
            windows[b] = [p.decode_window(rows, b)] * p.REPEATS
        rates, measured = p.rates(windows)
        self.assertEqual(set(measured), {1, 2, 8})
        self.assertAlmostEqual(rates['1'], 20)
        self.assertAlmostEqual(rates['8'], 2.5)
        self.assertAlmostEqual(rates['5'], mean([rates['2'], rates['8']]))
        self.assertEqual(windows[4][0], {'intervals': 0, 'seconds': 0, 'max_running': 3})
        windows[8] = windows[4]
        with self.assertRaisesRegex(p.Incompatible, 'no extrapolation'):
            p.rates(windows)

    def test_waiting_does_not_imply_preemption_or_even_allocator_denial(self):
        rows = [dict(t=0, running=4, waiting=4, preemptions=0, denials=0, used=95),
                dict(t=2.5, running=0, waiting=0, preemptions=0, denials=0, used=0)]
        stats = p.pressure(rows, {'allocatable_blocks': 100})
        self.assertEqual(stats['seconds_near_exhaustion'], 2.5)
        self.assertFalse(stats['observed_allocator_contention'])
        rows[0]['denials'] = 2
        stats = p.pressure(rows, {'allocatable_blocks': 100})
        self.assertTrue(stats['observed_allocator_contention'])
        self.assertEqual((stats['max_waiting'], stats['preemptions']), (4, 0))

    def test_synchronized_loopback_streams_validate_both_counts(self):
        try:
            import aiohttp
            from aiohttp import web
        except ImportError:
            self.skipTest('aiohttp is supplied by the serving image')
        cli = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts'/'stage1-physics.py'))

        async def trial():
            both = asyncio.Event()
            arrived = set()

            async def respond(req):
                body = await req.json()
                self.assertTrue(body['ignore_eos'] and not body['add_special_tokens'])
                self.assertEqual(len(set(body['prompt'])), 1)
                arrived.add(body['prompt'][0])
                if len(arrived) == 2:
                    both.set()
                await asyncio.wait_for(both.wait(), 2)
                usage = dict(prompt_tokens=len(body['prompt']), completion_tokens=3)
                events = [dict(choices=[{'token_ids': [5, 6]}]), dict(choices=[{'token_ids': [7], 'finish_reason': 'length'}]),
                          dict(choices=[], usage=usage)]
                return web.Response(body=(''.join('data: '+json.dumps(e)+'\n\n' for e in events)+'data: [DONE]\n\n').encode())

            app = web.Application()
            app.router.add_post('/v1/completions', respond)
            runner = web.AppRunner(app)
            await runner.setup()
            try:
                site = web.TCPSite(runner, '127.0.0.1', 0)
                await site.start()
                cli['completion'].__globals__['URL'] = f'http://127.0.0.1:{runner.addresses[0][1]}'
                async with aiohttp.ClientSession() as session:
                    start = asyncio.Event()
                    clients = [asyncio.create_task(cli['completion'](session, 'synthetic', 4, 3, i, start)) for i in range(2)]
                    await asyncio.sleep(0)
                    start.set()
                    result = await asyncio.gather(*clients)
                    self.assertEqual(arrived, {100, 101})
                    self.assertTrue(all(r['tokens'] == 3 and r['ttft'] > 0 for r in result))
                    with self.assertRaisesRegex(p.Incompatible, 'count/stop/usage mismatch'):
                        await cli['completion'](session, 'synthetic', 4, 4, 0, start)
            finally:
                await runner.cleanup()

        asyncio.run(trial())
