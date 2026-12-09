"""Single-device vLLM V1 allocator measurements. Units: MiB, seconds, tokens.

The scheduler observer is imported only in the pinned serving process. It calls
vLLM's own methods, never changes their results, and logs after allocations.
"""

import json
import math
import os
from pathlib import Path
from statistics import mean, median
from time import monotonic


MIB = 2**20
BATCHES = (1, 2, 4, 8)
MAX_SEQS = 8
FULL_OUTPUT = 4096 + 1024 + 32  # code final window and delimiter allowance
DISCOVERY_BYTES = 8 * 2**30
REPEATS = 2


class Incompatible(RuntimeError):
    """The pinned model/engine did not supply the required physical evidence."""


def pool_geometry(total, idle_free, tensors, groups) -> dict:
    """On one device each block ID addresses a slice of every shared backing tensor."""
    if total < 2 or idle_free != total - 1 or not tensors or any(n <= 0 or n % total for n in tensors):
        raise Incompatible("cannot map allocator block IDs to uniform physical tensor slices")
    if not groups or any(g['block_tokens'] < 1 for g in groups):
        raise Incompatible("missing allocator group geometry")
    return dict(total_blocks=total, allocatable_blocks=idle_free, tensor_bytes=tensors,
                bytes_per_block=sum(tensors) // total, groups=groups)


def describe_group(group, kind):
    spec = group.kv_cache_spec
    desc = dict(kind=kind, block_tokens=spec.block_size, layers=len(group.layer_names),
                padded_bytes_per_layer_page=spec.page_size_bytes)
    if kind == 'full_attention':
        desc['logical_bytes_per_layer_page'] = spec.real_page_size_bytes
    elif kind == 'mamba':
        desc['logical_bytes_per_layer_page'] = sum(math.prod(shape)*dtype.itemsize
                                                   for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True))
    return desc


def attention_page(pool, hybrid):
    groups = pool['groups']
    kinds = {g['kind'] for g in groups}
    if kinds != ({'full_attention', 'mamba'} if hybrid else {'full_attention'}):
        raise Incompatible(f"unexplained allocator group kinds: {sorted(kinds)}")
    sizes = {g['block_tokens'] for g in groups if g['kind'] == 'full_attention'}
    if len(sizes) != 1:
        raise Incompatible('no single attention page length for this serving layout')
    return sizes.pop()


def lengths(page, context):
    # At least two different prompt lengths cross a shared block boundary in decode.
    return sorted({n for n in (32, page - 1, page, page + 1, 2*page - 1, 2*page, 4*page,
                                context//4, context//2, context-32) if 1 <= n <= context-32})


def constrained_bytes(pool, singleton_peaks):
    if len(singleton_peaks) != REPEATS or len(set(singleton_peaks)) != 1 or min(singleton_peaks) <= 0:
        raise Incompatible('full-context singleton high-water mark did not repeat')
    # The null block never holds a request. Target two long resident sequences,
    # before measuring any contention, rate, or benchmark outcome.
    return (1 + 2 * singleton_peaks[0]) * pool['bytes_per_block']


def fit_growth(pool, waves, hybrid, context) -> dict:
    """Equal weight per independent length/replicate, then audit every decode step.

    Fit measured pool occupancy against token lengths rounded to the observed
    attention page. Test the separate group counts, boundary jumps and residuals;
    a positive regression alone does not identify fixed recurrent state.
    """
    page = attention_page(pool, hybrid)
    groups = pool['groups']
    points = []
    firsts = []
    crosses = set()
    replicates = {}
    fixed = set()
    for prompt, rows in waves:
        seq = []
        for row in rows:
            if not row['running']:
                continue
            if row['running'] != 1 or row['waiting'] or row['denials'] or row['preemptions']:
                raise Incompatible('singleton allocation was not isolated')
            x, _, counts = row['seq'][0]
            if len(counts) != len(groups) or sum(counts) != row['used']:
                raise Incompatible('per-sequence pages do not reconcile to occupied pool blocks')
            if any(n != math.ceil(x/page) for n, g in zip(counts, groups) if g['kind'] == 'full_attention'):
                raise Incompatible('attention pages disagree with observed token boundaries')
            recurrent = tuple(n for n, g in zip(counts, groups) if g['kind'] == 'mamba')
            if any(n <= 0 for n in recurrent):
                raise Incompatible('missing active recurrent state')
            fixed.add(recurrent)
            seq.append((x, row['used']))
        if not seq or not any(x == prompt for x, _ in seq):
            raise Incompatible('no aligned end-of-prefill observation')
        at_prompt = next(p for p in seq if p[0] == prompt)
        firsts.append(at_prompt)
        replicates.setdefault(prompt, []).append(at_prompt[1])
        crosses.update(x for (x, y), (xx, yy) in zip(seq, seq[1:])
                       if x >= prompt and xx == x + 1 and yy > y and x % page == 0)
        points.extend(seq)
    if (len(fixed) != 1 or len(crosses) < 2 or set(replicates) != set(lengths(page, context))
            or any(len(v) != REPEATS or len(set(v)) != 1 for v in replicates.values())
            or max((x for x, _ in points), default=0) < context-1):
        raise Incompatible('unidentified fixed state, nonrepeated lengths, or insufficient measured decode boundaries/range')
    xs = [math.ceil(x/page)*page for x, _ in firsts]
    ys = [y for _, y in firsts]
    if len(set(xs)) < 4 or max(ys) - min(ys) < 3:
        raise Incompatible('cannot resolve growing occupancy above page quantization')
    mx, my = mean(xs), mean(ys)
    slope = sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / sum((x-mx)**2 for x in xs)
    intercept = my - slope*mx
    residual = max(abs(y-intercept-slope*(math.ceil(x/page)*page)) for x, y in points)
    fixed_blocks = sum(fixed.pop())
    if slope <= 0 or residual > 1e-6 or abs(intercept-fixed_blocks) > 1e-6:
        raise Incompatible('rounded-token residuals or fitted intercept cannot be explained by the observed groups')
    scale = pool['bytes_per_block'] / MIB
    return dict(gamma_mib_per_token=slope*scale, fixed_mib_per_sequence=fixed_blocks*scale,
                capacity_mib=pool['allocatable_blocks']*scale, block_tokens=page,
                growth_fit=dict(method='OLS on repeated, independent end-of-prefill points vs page-rounded tokens',
                                measured_prompts=replicates, allocated_decode_boundaries=sorted(crosses),
                                resident_range=[min(x for x, _ in points), max(x for x, _ in points)],
                                observations=len(points), fixed_blocks=fixed_blocks,
                                max_rounded_residual_blocks=residual,
                                max_unrounded_residual_mib=max(abs(y-intercept-slope*x) for x, y in points)*scale))


def decode_window(rows, batch):
    """Time only adjacent synchronous steps with exactly b decoding streams."""
    def decoding(r):
        return (r['running'] == batch and len(r['seq']) == batch and not r['waiting']
                and not r['preemptions'] and all(scheduled == 1 and x > 32 for x, scheduled, _ in r['seq']))

    intervals = [s['t'] - r['t'] for r, s in zip(rows, rows[1:]) if decoding(r) and decoding(s)]
    if any(dt <= 0 for dt in intervals):
        raise Incompatible('nonpositive scheduler time interval')
    return dict(intervals=len(intervals), seconds=sum(intervals), max_running=max(r['running'] for r in rows))


def rates(windows):
    measured = {}
    for b in BATCHES:
        samples = windows[b]
        if len(samples) == REPEATS and all(s['intervals'] >= 16 and s['seconds'] > 0 for s in samples):
            measured[b] = median(s['intervals']/s['seconds'] for s in samples)
    if 1 not in measured or MAX_SEQS not in measured:
        raise Incompatible('batch 1 or 8 lacks repeated, sustained per-active-stream decode samples; no extrapolation')
    values = {}
    for b in range(1, MAX_SEQS+1):
        lo = max(k for k in measured if k <= b)
        hi = min(k for k in measured if k >= b)
        values[str(b)] = measured[lo] if lo == hi else measured[lo] + (measured[hi]-measured[lo])*(b-lo)/(hi-lo)
    return values, measured


def pressure(rows, pool):
    denom = pool['allocatable_blocks']
    preemptions = sum(r['preemptions'] for r in rows)
    denials = sum(r['denials'] for r in rows)
    return dict(max_running=max(r['running'] for r in rows), max_waiting=max(r['waiting'] for r in rows),
                peak_kv_fraction=max(r['used'] for r in rows)/denom,
                seconds_near_exhaustion=sum(s['t']-r['t'] for r, s in zip(rows, rows[1:]) if r['used']/denom >= .9),
                preemptions=preemptions, allocation_denials=denials,
                observed_allocator_contention=bool(denials or preemptions))


def engine_args(context, budget, hybrid):
    args = ['--dtype', 'bfloat16', '--kv-cache-dtype', 'auto', '--no-enable-prefix-caching',
            '--tensor-parallel-size', '1', '--max-num-seqs', str(MAX_SEQS), '--max-model-len', str(context),
            '--kv-cache-memory-bytes', str(budget), '--no-async-scheduling', '--enforce-eager',
            '--generation-config', 'vllm', '--no-enable-log-requests']
    if hybrid:
        args += ['--language-model-only', '--mamba-cache-mode', 'none', '--gdn-prefill-backend', 'triton']
    return args


if os.environ.get('STAGE1_ALLOCATOR_TRACE'):
    from vllm.v1.core.sched.scheduler import Scheduler  # type: ignore[import-not-found]
    from vllm.v1.kv_cache_interface import get_kv_cache_spec_kind  # type: ignore[import-not-found]

    class ObservedScheduler(Scheduler):
        """v0.22.0, synchronous. No decisions or request/block contents are changed."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            mgr = self.kv_cache_manager
            cfg = mgr.kv_cache_config
            pool = mgr.block_pool
            self._trace = Path(os.environ['STAGE1_ALLOCATOR_TRACE']).open('x', buffering=256*1024)
            self._budget = pool.get_num_free_blocks()
            geometry = pool_geometry(cfg.num_blocks, self._budget, [t.size for t in cfg.kv_cache_tensors],
                                     [describe_group(g, get_kv_cache_spec_kind(g.kv_cache_spec).value)
                                      for g in cfg.kv_cache_groups])
            self._trace.write(json.dumps(geometry)+'\n')
            self._trace.flush()
            self._denials = 0
            self._native_allocate = mgr.allocate_slots
            mgr.allocate_slots = self._observe_allocation

        def _observe_allocation(self, *args, **kwargs):
            result = self._native_allocate(*args, **kwargs)
            self._denials += int(result is None)
            return result

        def schedule(self):
            self._denials = 0
            out = super().schedule()
            mgr = self.kv_cache_manager
            seq = [(r.num_computed_tokens, out.num_scheduled_tokens.get(r.request_id, 0),
                    [sum(not b.is_null for b in grp) for grp in mgr.get_blocks(r.request_id).blocks])
                   for r in self.running]
            if seq or self.waiting or self.skipped_waiting or out.preempted_req_ids:
                self._trace.write(json.dumps(dict(t=monotonic(), running=len(seq),
                    waiting=len(self.waiting)+len(self.skipped_waiting), preemptions=len(out.preempted_req_ids or ()),
                    denials=self._denials, used=self._budget-mgr.block_pool.get_num_free_blocks(), seq=seq))+'\n')
            return out

        def update_from_output(self, *args, **kwargs):
            out = super().update_from_output(*args, **kwargs)
            if not self.get_num_unfinished_requests():
                self._trace.write(json.dumps(dict(t=monotonic(), running=0, waiting=0, preemptions=0, denials=0,
                    used=self._budget-self.kv_cache_manager.block_pool.get_num_free_blocks(), seq=[]))+'\n')
                self._trace.flush()
            return out
