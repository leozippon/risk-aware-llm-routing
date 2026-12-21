"""Dispatch on tracked work when a tier has both sequence slots and KV memory to run out of.

Units are seconds, MiB and accuracy points. Tier j has B sequence slots and M MiB
of KV. A visit with Z output tokens and prompt allocation m0 takes s = setup + Z/r
slot-seconds and k = m0 setup + (m0 Z + gamma Z^2/2)/r MiB-seconds. Their means come
from the calibration moments of the score cell and cap, at the full-batch rate r.

Wait. Work leaves a saturated tier at B slot-seconds and M MiB-seconds per second.
Admission is FCFS, so a queued arrival starts when the work queued ahead has been
served and one resident has left, not when the tier is empty. If the residents it
then joins resemble the present n residents with remaining work R, the work served
before it starts is Q + R - R(n-1)/n, where Q is the queued work. Hence

    W = max((Q_s + R_s/n)/B, (Q_k + R_k/n)/M),    and W = 0 if it can start now.

For large queues W tends to max(S/B, K/M) with S, K the total outstanding work.

Externality. A visit that must queue raises the wait met by later arrivals by
d = s/B if slots bind and k/M if memory binds, until the queue next empties. Let
arrivals join the tier at rate a, take T seconds of service themselves and bring
rho drain-seconds per second. On the fluid path the wait t seconds from now is
w(t) = W - (1 - rho) t, so a backlog W costs those arrivals

    C(W) = c a int_0^H [(w(t) + T)^2 - T^2] dt,   H = min(W/(1 - rho), now),

with H = now if rho >= 1. A visit pays C(W after it joins) - C(W). To first order in
d that is d x [a W/(1 - rho) arrivals behind] x [2c (W/2 + T), their mean marginal
delay cost]. The finite difference keeps the convexity in d, which is not small for
one long visit. a, T and rho average all earlier dispatches to the tier, so the path
is followed no further ahead than the elapsed time that supports them.

Regimes. Ignoring setup, k/M > s/B exactly when E[Z^2]/E[Z] > 2 (M/B - m0)/gamma.
"""
from bisect import bisect_right
from math import sqrt

from .control import CAPS, _values

POLICIES = ('two-resource', 'slot-only', 'memory-only', 'no-growth', 'own-delay', 'shortest-delay')


def expected_work(visit, tier, growth=True):
    """Expected (slot-seconds, MiB-seconds) of a visit, weighted by its probability."""
    rate = tier.rate(tier.max_num_seqs)
    return visit.prob * tier.setup + visit.z / rate, visit.volume(tier, rate, not growth)


def remaining_work(visit, tier, generated, decoded):
    """Expected remaining (slot-seconds, MiB-seconds) of a visit known to take place.

    Length follows the symmetric two-point law with the calibration mean and
    variance, mean - sd or mean + sd. The estimate is therefore the mean until
    output passes mean - sd, then mean + sd, and no further tokens beyond that.
    ``generated`` informs the length and is never decoded again. A visit owes
    setup until it has decoded output, so an evicted visit owes setup while
    holding KV for its prompt and generated prefix, as the replay rebuilds it.
    """
    rate = tier.rate(tier.max_num_seqs)
    length, square = visit.z / visit.prob, visit.z2 / visit.prob
    spread = sqrt(max(0., square - length**2))
    if generated > max(0., length - spread):
        length = max(length + spread, generated)
        square = length**2
    left = length - generated
    setup = 0. if decoded else tier.setup
    prompt = visit.m0z / visit.z if visit.z else 0.
    return (setup + left / rate,
            (visit.m0 / visit.prob + tier.gamma * generated) * setup
            + (prompt * left + .5 * tier.gamma * (square - generated**2)) / rate)


class Dispatcher:
    """One policy over one trace; create a new instance for each replay.

    All policies share the wait forecast, the nine-action menu and the delay cost of
    the arrival itself. 'two-resource' charges d on whichever resource binds after
    the visit joins, 'slot-only' and 'memory-only' always use that resource,
    'no-growth' drops gamma Z^2/2 from the charged footprint only, and 'own-delay'
    charges nothing. 'shortest-delay' ignores quality: it compares the expected delay
    of the gate with that of the specialist at ``fixed_cap``.
    """

    def __init__(self, model, policy, fixed_cap=None):
        if policy not in POLICIES:
            raise ValueError(f'unknown policy: {policy!r}')
        if (fixed_cap in CAPS) != (policy == 'shortest-delay'):
            raise ValueError('fixed_cap is required by shortest-delay and by no other policy')
        self.model, self.policy, self.fixed_cap = model, policy, fixed_cap
        self.assigned = []  # (cell, mode, cap) by arrival index
        self.dispatched = [[0., 0., 0.], [0., 0., 0.]]  # expected visits, slot-seconds, MiB-seconds

    def __call__(self, arrival):
        model, tiers = self.model, self.model.tiers
        cell = model.cells[bisect_right(model.cuts, model.score(arrival.domain, arrival.question))]
        gate, direct, referral = self.ahead(cell, arrival)
        rates = [t.rate(min(t.max_num_seqs, s[0] + 1)) for t, s in zip(tiers, arrival.state)]
        if self.policy == 'shortest-delay':
            visit = cell.depths[CAPS.index(self.fixed_cap)].all
            delays = {('G', 0): max(gate) + tiers[0].setup + cell.gate.z / rates[0],
                      ('S', self.fixed_cap): max(direct) + tiers[1].setup + visit.z / rates[1]}
            choice = min(delays, key=delays.__getitem__)
        else:
            def values(specialist):
                return _values(cell, tiers, rates, (max(gate), max(specialist)), (0., 0.), False,
                               model.delay_coefficient)
            net, referred = values(direct), values(referral)
            on_gate = self.charge(0, cell.gate, gate, arrival.time)
            net['G', 0] -= on_gate
            for cap, depth in zip(CAPS, cell.depths):
                net['S', cap] -= self.charge(1, depth.all, direct, arrival.time)
                net['R', cap] = (referred['R', cap] - on_gate
                                 - self.charge(1, depth.unresolved, referral, arrival.time))
            choice = max(net, key=net.__getitem__)
        self._record(cell, *choice)
        return choice

    def _record(self, cell, mode, cap):
        self.assigned.append((cell, mode, cap))
        visits = [] if mode == 'S' else [(0, cell.gate)]
        if mode != 'G':
            depth = cell.depths[CAPS.index(cap)]
            visits.append((1, depth.all if mode == 'S' else depth.unresolved))
        for j, visit in visits:
            for i, amount in enumerate((visit.prob, *expected_work(visit, self.model.tiers[j]))):
                self.dispatched[j][i] += amount

    def ahead(self, cell, arrival):
        """(slot, memory) drain times before a gate, direct or referred visit can start.

        A gate visit that may still be referred counts its probability-weighted
        specialist work ahead of a new referral only. It has not joined the FCFS
        specialist queue, so a direct visit dispatched now starts before it.
        """
        tiers = self.model.tiers
        queued, running = ([[0., 0.], [0., 0.]] for _ in range(2))
        unresolved = [0., 0.]
        for j, visits in enumerate(arrival.visits):
            for visit in visits:
                owner, mode, cap = self.assigned[visit.request]
                depth = None if mode == 'G' else owner.depths[CAPS.index(cap)]
                moments = owner.gate if j == 0 else depth.all if mode == 'S' else depth.unresolved
                total = (running if visit.running else queued)[j]
                for i, work in enumerate(remaining_work(moments, tiers[j], visit.generated, visit.decoded)):
                    total[i] += work
                if j == 0 and mode == 'R':
                    for i, work in enumerate(expected_work(depth.unresolved, tiers[1])):
                        unresolved[i] += work

        def drain(j, prompt, extra=(0., 0.)):
            tier, (n, waiting, usage) = tiers[j], arrival.state[j]
            if not waiting and n < tier.max_num_seqs and usage * tier.capacity + prompt <= tier.capacity:
                return 0., 0.
            return tuple((q + e + r / n) / size for q, e, r, size in
                         zip(queued[j], extra, running[j], (tier.max_num_seqs, tier.capacity)))

        prompt = cell.depths[0].all.m0
        return drain(0, cell.gate.m0), drain(1, prompt), drain(1, prompt, unresolved)

    def charge(self, j, visit, ahead, now):
        """Expected externality [points] of a visit that joins behind ``ahead``."""
        wait, tier = max(ahead), self.model.tiers[j]
        if self.policy == 'own-delay' or not wait or not visit.prob:
            return 0.
        slots, memory = expected_work(visit, tier, self.policy != 'no-growth')
        slots, memory = slots / visit.prob / tier.max_num_seqs, memory / visit.prob / tier.capacity
        if self.policy == 'slot-only':
            after = wait + slots
        elif self.policy == 'memory-only':
            after = wait + memory
        else:
            after = max(ahead[0] + slots, ahead[1] + memory)
        return visit.prob * (self.backlog_cost(j, after, now) - self.backlog_cost(j, wait, now))

    def backlog_cost(self, j, wait, now):
        """C(wait) above, from the dispatches to tier j before ``now``."""
        if not now:
            return 0.  # no elapsed time, so no arrival rate yet
        visits, slots, memory = self.dispatched[j]
        tier, own = self.model.tiers[j], slots / visits
        drift = 1 - max(slots / tier.max_num_seqs, memory / tier.capacity) / now
        end = min(now, wait / drift) if drift > 0 else now
        first = wait + own
        area = end * (first**2 - own**2) - first * drift * end**2 + drift**2 * end**3 / 3
        return self.model.delay_coefficient * visits / now * area
