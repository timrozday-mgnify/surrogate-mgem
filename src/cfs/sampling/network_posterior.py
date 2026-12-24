"""Posterior over a network's reaction set given growth evidence (research plan D1).

Target: P(z | evidence) ∝ prod_j p_j^z_j (1 - p_j)^(1 - z_j) · 1[the network z grows to at
least `threshold[t]` on every observed medium t]. Random-scan Gibbs over the reactions
with 0 < p_j < 1, using two exact facts so most steps need no LP:

- Re-adding a reaction can only raise growth (monotonicity), so it never breaks the
  evidence.
- Removing a reaction that carries no flux in a stored growing flux vector on every
  medium keeps that vector feasible, so the evidence still holds.

Only a removal of a flux-carrying reaction costs LPs (one per medium). If it passes, the
new optimal vectors are stored. The feasible set is up-closed (adding reactions keeps it
feasible), so every feasible state connects to the full network through feasible states
and the chain is irreducible without D1's cut-set move, which was for no-growth evidence.

The heat-bath step is exact: draw z_j ~ Bernoulli(p_j); a removal that would break the
evidence leaves z_j = 1. That gives P(z_j = 1 | rest) = p_j + (1 - p_j)·1[removal
infeasible], the true conditional.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def gibbs_networks(models: Sequence, thresholds: Sequence[float], reactions: Sequence[str], p, n_samples: int,
                   rng: np.random.Generator, start=None, burn: int = 2, thin: int = 1, flux_tol: float = 1e-7,
                   groups=None):
    """Sample network states.

    models: one cobra model per observed medium, medium already applied. Bounds are
      edited in place and restored on return.
    reactions, p: the uncertain reactions and P(present) for each (1 = pinned present,
      0 = pinned absent).
    start: boolean presence vector (default all present); must satisfy the evidence.
    groups: optional group id per reaction, < 0 for "on its own". Reactions sharing an id are
      drawn as ONE unit at the mean of their p, i.e. the prior becomes "this enzyme is present"
      rather than one draw per reaction it catalyses. Off by default: it changes the prior, not
      just the sampler. A pinned member (p = 0 or 1) keeps its state and is not part of its
      group's draw. With every reaction on its own the result is bit-identical to groups=None.
    Returns (samples as a bool array (n_samples, len(reactions)), dict of counters).
    """
    R, p = list(reactions), np.asarray(p, float)
    orig = [{r: m.reactions.get_by_id(r).bounds for r in R} for m in models]
    rx = [[m.reactions.get_by_id(r) for r in R] for m in models]
    present = np.ones(len(R), bool) if start is None else np.asarray(start, bool).copy()
    present[p == 0] = False
    present[p == 1] = True

    def set_(j, on):
        for k in range(len(models)):
            rx[k][j].bounds = orig[k][R[j]] if on else (0.0, 0.0)

    def solve():
        out = []
        for m, t in zip(models, thresholds):
            sol = m.optimize()
            if sol.status != "optimal" or not sol.objective_value >= t:
                return None
            out.append(sol.fluxes)
        return out

    try:
        for j in np.nonzero(~present)[0]:
            set_(j, False)
        V = solve()
        if V is None:
            raise ValueError("start state does not satisfy the growth evidence")
        sites = np.nonzero((p > 0) & (p < 1))[0]
        if groups is None:
            blocks = [(np.array([j]), p[j]) for j in sites]
        else:
            gid, by_id = np.asarray(groups), {}
            blocks = []
            for j in sites:                      # keeps the free sites in order, so one block per
                k = int(gid[j])                  # singleton and the group's block where its first
                if k < 0:                        # member stood: with all singletons the visiting
                    blocks.append((np.array([j]), p[j]))   # order, and so the sample, is unchanged
                elif k in by_id:
                    by_id[k].append(j)
                else:
                    by_id[k] = [j]
                    blocks.append(k)
            blocks = [(np.array(by_id[b]), float(p[by_id[b]].mean())) if isinstance(b, int) else b
                      for b in blocks]
        stats = {"lp_solves": 0, "free_removals": 0, "lp_removals": 0, "rejected_removals": 0, "additions": 0}
        samples = []
        for sweep in range(burn + n_samples * thin):
            for b in rng.permutation(len(blocks)):
                js, pj = blocks[b]
                want = rng.random() < pj
                if want:
                    off = js[~present[js]]
                    if not off.size:
                        continue
                    for j in off:
                        set_(j, True)
                    present[off] = True
                    stats["additions"] += len(off)
                    continue
                on = js[present[js]]
                if not on.size:
                    continue
                for j in on:
                    set_(j, False)
                present[on] = False
                if not any(any(abs(v[R[j]]) > flux_tol for j in on) for v in V):
                    stats["free_removals"] += len(on)
                    continue
                stats["lp_solves"] += len(models)
                Vn = solve()
                if Vn is None:
                    for j in on:
                        set_(j, True)
                    present[on] = True
                    stats["rejected_removals"] += len(on)
                else:
                    V = Vn
                    stats["lp_removals"] += len(on)
            if sweep >= burn and (sweep - burn) % thin == thin - 1:
                samples.append(present.copy())
        return np.array(samples), stats
    finally:
        for k, m in enumerate(models):
            for j, r in enumerate(R):
                rx[k][j].bounds = orig[k][r]
