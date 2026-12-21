#!/usr/bin/env python3
"""Compute the phase map of the fluid program from a Stage 2 dev run, as JSON on stdout.

    python3 scripts/phase-map.py RUN_DIR PHYSICS_JSON CAPACITY_JSON [--domain code ...]
        [--setting SLOTS POOL_FRACTION ...] [--memory-factor U | --bound] [--delay-cost C]
        [--loads RHO ...] [--provisional] > phase-map.json

RUN_DIR holds a Stage 2 run's plan.json and analysis.json, and the run must be on the
dev split. Cascade actions are built when analysis.json holds the paired cascade
fields, and "cascades" in the output says whether it did. PHYSICS_JSON is the Stage 1
physics probe, which sets each tier's KV slope, pool and setup and the gate's decode
rate by running count. CAPACITY_JSON is the aggregate.json of the Stage 1 capacity
test, which sets the specialist's decode rate by running count and the effective
memory factor u. Each --setting gives the specialist's slots and its pool as a
fraction of the probed pool. The default settings are those of the capacity test, and
the gate runs as probed. By default the map is a prediction with the measured u on
both pools, and --memory-factor replaces u. --bound gives the T1 upper bound instead,
with full pools and single-visit rates in the memory rows and the delay. Loads are
arrivals per second per replica. By default they are 33 geometric points from half the
smallest rho_1 to twice the largest rho_hat over the settings. A panel that failed its
registered gate needs --provisional, and the output then says so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triage import fluid  # noqa: E402
from triage.stage1.capacity import SETTINGS  # noqa: E402

GRID_POINTS = 33


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("physics", type=Path)
    parser.add_argument("capacity", type=Path)
    parser.add_argument("--domain", action="append", help="class to include; default every panel domain")
    parser.add_argument("--setting", action="append", nargs=2, metavar=("SLOTS", "POOL_FRACTION"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--memory-factor", type=float, help="effective memory factor u; default the capacity test's")
    mode.add_argument("--bound", action="store_true", help="the T1 upper bound instead of a prediction")
    parser.add_argument("--delay-cost", type=float, default=0., help="accuracy per second in the system")
    parser.add_argument("--loads", type=float, nargs="+")
    parser.add_argument("--provisional", action="store_true", help="accept a panel that failed its gate")
    args = parser.parse_args(argv)

    raw = {name: (args.run / name).read_bytes() for name in ("plan.json", "analysis.json")}
    raw["physics"], raw["capacity"] = args.physics.read_bytes(), args.capacity.read_bytes()
    plan, analysis, physics, capacity = (json.loads(data) for data in raw.values())
    fluid.check_run(plan)
    passed = analysis["gate_check"]["passed"]
    if passed is not True and not args.provisional:
        sys.exit("phase-map: the panel failed its registered gate; pass --provisional to compute anyway")
    tiers = fluid.physics_tiers(physics)
    law, measured = fluid.capacity_physics(capacity)
    rates = (fluid.probe_rate(tiers[fluid.GATE]), law)
    memory_factor = None if args.bound else measured if args.memory_factor is None else args.memory_factor
    domains = args.domain or list(plan["questions_per_domain"])
    settings = [(int(s), float(p)) for s, p in args.setting] if args.setting else list(SETTINGS)
    instances = [fluid.build(analysis, plan, tiers, rates, domains, specialist_slots=slots, pool_fraction=fraction,
                             memory_factor=memory_factor, delay_cost=args.delay_cost)
                 for slots, fraction in settings]
    loads = args.loads
    if loads is None:
        bounds = [fluid.boundaries(instance) for instance in instances]
        low, high = min(b.rho_1 for b in bounds) / 2, 2 * max(b.rho_hat for b in bounds)
        loads = [low * (high / low) ** (i / (GRID_POINTS - 1)) for i in range(GRID_POINTS)]
    report = {
        "inputs_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()},
        "split": plan["split"], "panel_gate_passed": passed, "provisional": passed is not True,
        "cascades": "cascades" in analysis,  # An older analysis gives direct service only.
        "scipy": scipy.__version__, "domains": domains, "mix": instances[0].mix,
        "mode": "bound" if args.bound else "prediction", "memory_factor": 1. if args.bound else memory_factor,
        "memory_factor_measured": measured, "specialist_rate_law": {"step": law.step, "slope": law.slope},
        "delay_cost": args.delay_cost,
        "tiers": {name: {"gamma_mib_per_token": tier.gamma, "pool_mib": tier.capacity, "setup_seconds": tier.setup,
                         "slots_probed": tier.max_num_seqs} for name, tier in zip(fluid.TIERS, tiers)},
        "settings": [{"specialist_slots": slots, "pool_fraction": fraction,
                      "slots": list(instance.slots), "memory_mib": list(instance.memory),
                      "rate_at_slots": [rate(b) for rate, b in zip(rates, instance.slots)],
                      "rate_single_visit": [rate(1) for rate in rates],
                      **fluid.phase_map(instance, loads)}
                     for (slots, fraction), instance in zip(settings, instances)],
    }
    json.dump(report, sys.stdout, indent=1, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
