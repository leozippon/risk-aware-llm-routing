#!/usr/bin/env python3
"""Measure the Stage 1 single-A100 service laws in the pinned offline Zenith image."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import socket
from statistics import median
import subprocess
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from triage.stage1 import physics as ph  # noqa: E402


HOST = '127.0.0.1'
PORT = 8013
URL = f'http://{HOST}:{PORT}'
MODELS = {'hybrid': (('Qwen3.5-2B', 2048, 24), ('Qwen3.5-9B', 4096, 32)),
          'dense': (('Qwen3-1.7B', 2048, 28), ('Qwen3-8B', 4096, 36))}


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def decode(raw, source):
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f'{source}: invalid JSON, line {exc.lineno}') from None


def model_info(weights, family, index):
    bits = (weights / 'config.json').read_bytes()
    config = decode(bits, weights/'config.json')
    text = config.get('text_config', config)
    name, hidden, layers = MODELS[family][index]
    expected = 'qwen3_5' if family == 'hybrid' else 'qwen3'
    if ((config['model_type'], text['hidden_size'], text['num_hidden_layers']) != (expected, hidden, layers)
            or text.get('dtype', text.get('torch_dtype')) != 'bfloat16' or config.get('quantization_config')
            or not any(weights.glob('*.safetensors'))):
        raise ValueError(f'expected staged native BF16 {name} in {weights}')
    return dict(model=name, weights=str(weights.resolve()), config_sha256=hashlib.sha256(bits).hexdigest())


@asynccontextmanager
async def server(session, dest, weights, name, args):
    import aiohttp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, PORT))
    dest.mkdir()
    trace = dest/'allocator.jsonl'
    cmd = [sys.executable, '-m', 'vllm.entrypoints.cli.main', 'serve', str(weights), '--served-model-name', name,
           '--host', HOST, '--port', str(PORT), *args, '--scheduler-cls', 'triage.stage1.physics.ObservedScheduler']
    env = {**os.environ, 'STAGE1_ALLOCATOR_TRACE': str(trace), 'VLLM_USE_V2_MODEL_RUNNER': '0',
           'VLLM_HOST_IP': HOST, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'PYTHONPATH': str(ROOT/'src')}
    save(dest/'command.json', cmd)
    with (dest/'server.log').open('x') as log:
        child = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = monotonic()+480
        while True:
            if os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                raise ph.Incompatible(f'{name} vLLM startup exited; see {dest.name}/server.log')
            try:
                async with session.get(URL+'/health', timeout=aiohttp.ClientTimeout(total=2)) as resp:
                    if resp.status == 200:
                        break
            except (aiohttp.ClientError, TimeoutError):
                pass
            if monotonic() >= deadline:
                raise TimeoutError(f'{name} readiness deadline; see private server log')
            await asyncio.sleep(.4)
        async with session.get(URL+'/v1/models') as resp:
            resp.raise_for_status()
            if [m['id'] for m in (await resp.json())['data']] != [name]:
                raise RuntimeError('loopback server identity mismatch')
        if not trace.exists():
            raise ph.Incompatible('pinned V1 scheduler did not expose allocator descriptors')
        with trace.open() as reader, (dest/'waves.jsonl').open('x', buffering=1) as events:
            pool = decode(reader.readline(), trace)
            try:
                yield Probe(session, name, reader, events, pool)
            except aiohttp.ClientConnectionError as exc:
                # Native kernel failures can terminate the engine mid-stream.
                if os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                    raise ph.Incompatible(f'{name} engine exited during synthetic inference; see {dest.name}/server.log') from exc
                raise
    finally:
        # Keep the leader unreaped until both group signals have been sent.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                break
            if sig == signal.SIGTERM:
                sleep(3)
        child.wait(timeout=10)


async def completion(session, name, prompt, n, slot, start):
    import aiohttp

    # Integer IDs bypass text tokenization and multimodal processing. Vary only
    # by stream index; with prefix caching disabled repeat runs are cold.
    body = dict(model=name, prompt=[100+slot]*prompt, add_special_tokens=False, temperature=0, ignore_eos=True,
                max_tokens=n, stream=True, stream_options={'include_usage': True}, return_token_ids=True)
    await start.wait()
    sent = monotonic()
    first = None
    count = 0
    usage = reason = None
    done = False
    async with session.post(URL+'/v1/completions', json=body, timeout=aiohttp.ClientTimeout(total=150)) as resp:
        if resp.status != 200:
            raise ph.Incompatible(f'{name} synthetic generation failed: HTTP {resp.status}: {(await resp.text())[:500]}')
        async for line in resp.content:
            line = line.strip()
            if not line:
                continue
            if line == b'data: [DONE]':
                done = True
                break
            if not line.startswith(b'data: '):
                raise ph.Incompatible('malformed completion stream')
            event = decode(line[6:], 'completion stream')
            if 'error' in event:
                raise ph.Incompatible(f'{name} stream error: {str(event["error"])[:500]}')
            for choice in event['choices']:
                ids = choice.get('token_ids') or []
                if ids and first is None:
                    first = monotonic()
                count += len(ids)
                reason = choice.get('finish_reason') or reason
            usage = event.get('usage') or usage
    if (not done or first is None or reason != 'length' or count != n or usage is None
            or (usage['prompt_tokens'], usage['completion_tokens']) != (prompt, n)):
        raise ph.Incompatible('fixed-token completion count/stop/usage mismatch')
    return dict(slot=slot, sent=sent, ttft=first-sent, finished=monotonic(), tokens=count)


class Probe:
    def __init__(self, session, name, reader, events, pool):
        self.session, self.name = session, name
        self.reader, self.events, self.pool = reader, events, pool

    async def wave(self, label, b, prompt, n):
        start = asyncio.Event()
        begin = monotonic()
        self.events.write(json.dumps(dict(label=label, begin=begin, trace_offset=self.reader.tell(),
                                          submitted=b, prompt=prompt, output=n))+'\n')
        tasks = [asyncio.create_task(completion(self.session, self.name, prompt, n, i, start)) for i in range(b)]
        try:
            await asyncio.sleep(0)  # all b clients are waiting on the same start event
            start.set()
            client = await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        rows = [r for line in self.reader.readlines() if (r := decode(line, 'allocator trace'))['t'] >= begin]
        if (not rows or rows[-1]['used'] != 0 or rows[-1]['running'] or rows[-1]['waiting']
                or not any(r['running'] for r in rows)
                or any(not 0 <= r['used'] <= self.pool['allocatable_blocks'] for r in rows)
                or any(sum(sum(counts) for _, _, counts in r['seq']) != r['used'] for r in rows)):
            raise ph.Incompatible('active page counts do not reconcile with the pool or the wave did not drain')
        stats = ph.pressure(rows, self.pool)
        self.events.write(json.dumps(dict(label=label, end=monotonic(), end_offset=self.reader.tell(),
                                          streams=client, **stats))+'\n')
        return rows, client


async def measure(session, dest, weights, family, info, context):
    hybrid = family == 'hybrid'
    name = info['model']
    dest.mkdir()
    args = ph.engine_args(context, ph.DISCOVERY_BYTES, hybrid)
    async with server(session, dest/'discovery', weights, name, args) as p:
        discovery = p.pool
        before = []
        for rep in range(ph.REPEATS):
            rows, _ = await p.wave(f'singleton-{rep}', 1, context-32, 32)
            before.append(max(r['used'] for r in rows))
        budget = ph.constrained_bytes(discovery, before)
        if budget > ph.DISCOVERY_BYTES:
            raise ph.Incompatible('two full contexts exceed the bounded discovery budget')
    args = ph.engine_args(context, budget, hybrid)
    async with server(session, dest/'calibration', weights, name, args) as p:
        pool = p.pool
        if (pool['bytes_per_block'] != discovery['bytes_per_block'] or pool['groups'] != discovery['groups']
                or pool['allocatable_blocks'] != 2*before[0]):
            raise ph.Incompatible('configured byte budget did not reproduce the measured target pool')
        page = ph.attention_page(pool, hybrid)
        waves = []
        for rep in range(ph.REPEATS):
            for prompt in ph.lengths(page, context):
                rows, _ = await p.wave(f'growth-{rep}-{prompt}', 1, prompt, 32)
                if prompt == context-32 and max(r['used'] for r in rows) != before[0]:
                    raise ph.Incompatible('full-length singleton did not reproduce the unconstrained high-water mark')
                waves.append((prompt, rows))
        fit = ph.fit_growth(pool, waves, hybrid, context)
        windows = {b: [] for b in ph.BATCHES}
        setups = []
        for rep in range(ph.REPEATS):
            for b in ph.BATCHES:
                rows, client = await p.wave(f'rate-{rep}-{b}', b, 32, 128)
                windows[b].append(ph.decode_window(rows, b))
                if b == 1:
                    setups.append(client[0]['ttft'])
        save(dest/'rate-windows.json', windows)  # retain missing anchors even on rejection
        rate, measured = ph.rates(windows)
        # Bounded overload trial: no retries or escalating pressure when zero
        # preemptions are observed. 8 half-context requests; 128 decode tokens.
        stress, _ = await p.wave('pressure', ph.MAX_SEQS, context//2, 128)
        return dict(**info, **fit, setup_seconds=median(setups), setup_ttft_32_prompt_seconds=setups,
                    rate_by_batch=rate, measured_rates=measured, rate_windows=windows,
                    # Logical payload from runtime group descriptors, for comparison only.
                    # gamma and fixed_mib_per_sequence above instead use occupied pool blocks.
                    logical_attention_bytes_per_token=sum(g['layers']*g['logical_bytes_per_layer_page']/g['block_tokens']
                                                          for g in pool['groups'] if g['kind'] == 'full_attention'),
                    pressure=ph.pressure(stress, pool), pool=pool, max_num_seqs=ph.MAX_SEQS,
                    max_model_len=context, kv_cache_memory_bytes=budget, engine_args=args,
                    engine_env={'VLLM_USE_V2_MODEL_RUNNER': '0'}, singleton_high_water_blocks=before,
                    singleton_probe={'prompt_tokens': context-32, 'output_tokens': 32})


def artifact_dir():
    # Restrict the executable probe itself, not merely its convenience shell wrapper.
    dest = Path(os.environ['ROUTING_RUN_DIR']).resolve(strict=True)
    runs = Path('/personal_fast_storage/routing-stage1/runs').resolve(strict=True)
    if (dest.parent.parent != runs or dest.name != 'artifacts' or dest.parent/'checkout' != ROOT
            or dest.stat().st_mode & 0o777 != 0o700 or dest.stat().st_uid != os.getuid()):
        raise ValueError('Zenith private custom-entry checkout and artifact directory required')
    if (dest/'physics.json').exists() or (dest/'physics-raw').exists():
        raise ValueError('refusing to replace an earlier physics run')
    return dest


async def run(args):
    import aiohttp

    dest = artifact_dir()
    raw = dest/'physics-raw'
    raw.mkdir()
    v = version('vllm')
    if v.split('+')[0] != '0.22.0':
        raise ValueError('requires the zone 5 preset vllm:v0.22.0-cu129')
    # Exit the check process to release its CUDA context before launching vLLM.
    gpu = subprocess.check_output([sys.executable, '-c',
        "import sys, torch\nif torch.cuda.device_count() != 1: sys.exit('expected one visible GPU')\n"
        "d=torch.cuda.get_device_properties(0)\n"
        "if 'A100' not in d.name or d.total_memory < 75*2**30 or not torch.cuda.is_bf16_supported(): "
        "sys.exit('expected A100-80GB with native BF16')\nprint(d.name)"],
        text=True, timeout=30).strip()
    context = args.max_prompt_tokens + ph.FULL_OUTPUT
    attempts = []
    report: dict = dict(compatible=False, tiers={}, attempts=attempts, vllm_version=v, hardware=gpu,
                  max_prompt_tokens=args.max_prompt_tokens, max_model_len=context,
                  rate_interpolation='piecewise linear per active stream between sustained measured anchors; no extrapolation',
                  raw='physics-raw/{family}-{tier}/{discovery,calibration}/{allocator.jsonl,waves.jsonl,server.log}')
    save(dest/'physics.json', report)
    async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=10)) as session:
        for family, paths in (('hybrid', (args.gate_weights, args.specialist_weights)),
                              ('dense', (args.fallback_gate_weights, args.fallback_specialist_weights))):
            if family == 'hybrid' and args.unavailable_hybrid:
                attempts.append(dict(family=family, status='not_run', reason=args.unavailable_hybrid))
                save(dest/'physics.json', report)
                continue
            tiers = {}
            for index, (tier, weights) in enumerate(zip(('gate', 'specialist'), paths, strict=True)):
                info = model_info(weights, family, index)
                attempt: dict = dict(family=family, tier=tier, **info)
                attempts.append(attempt)
                save(dest/'physics.json', report)
                root = raw/f'{family}-{tier}'
                try:
                    result = await measure(session, root, weights, family, info, context)
                except ph.Incompatible as exc:
                    attempt.update(compatible=False, reason=str(exc))
                else:
                    save(root/'tier.json', result)
                    tiers[tier] = result
                    attempt.update(compatible=True)
                save(dest/'physics.json', report)
            if len(tiers) == 2:
                report.update(compatible=True, family=family, tiers=tiers)
                save(dest/'physics.json', report)
                return
    raise RuntimeError('neither whole pair passed the hardware probes; see attempts in private physics.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('gate-weights', 'specialist-weights', 'fallback-gate-weights', 'fallback-specialist-weights'):
        parser.add_argument('--'+key, type=Path, required=True, help='explicit offline weight directory on personal GPFS')
    parser.add_argument('--unavailable-hybrid', choices=('unverified-weight-transfer', 'volume-quota'),
                        help='skip the hybrid pair only after recording the corresponding preflight failure')
    parser.add_argument('--max-prompt-tokens', type=int, required=True,
                        help='frozen bound including template; add 4096 reasoning + 1024 final + 32 delimiter tokens')
    args = parser.parse_args()
    if not 1 <= args.max_prompt_tokens <= 16384:
        parser.error('max prompt tokens must be 1..16384 (bounded synthetic workload)')
    os.umask(0o077)
    def interrupt(signum, _frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
