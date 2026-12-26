"""Exact, unlearned network structure for reaction-set uncertainty (research plan D1).

Three tools, each validated against brute force in the run directory
(`20hm_masks/{mcs_check,mcs3_val,run_option_c}.py`):

- `reachable` / `precursors_reachable`: LP-free network expansion. A network whose
  biomass precursors are not all reachable cannot grow (precision 0.9995 as a
  lethality gate on CP009913.1).
- `minimal_cut_sets`: every minimal set of up to `k` pool reactions whose removal stops
  growth, by support branching. A cut must hit the support of every growing flux vector,
  so only reactions carrying flux in the current solution are branched on. Exact against
  brute force for pairs and triples (21/21 on a 200-reaction pool, 68x fewer LPs).
- `gene_prior`: P(present) per reaction from gene evidence.

All take a cobra model whose medium the caller has already applied, and run in one
process: parallelism belongs to the caller (see CLAUDE.md on cobra worker pools).
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

DEAD, FLUX_TOL = 1e-9, 1e-7

CURRENCY = (
    "h2o_c", "h_c", "pi_c", "ppi_c", "co2_c", "atp_c", "adp_c", "amp_c", "nad_c",
    "nadh_c", "nadp_c", "nadph_c", "coa_c", "q8_c", "q8h2_c", "fad_c", "fadh2_c",
    # Ribonucleotide reductase draws on these; without them every dNTP reads unreachable.
    "trdrd_c", "trdox_c", "grxrd_c", "grxox_c", "flxr_c", "flxso_c",
)


def reachable(model, skip: Iterable[str] = (), exchanges=None) -> set[str]:
    """Metabolites producible by network expansion under the model's current bounds.

    A reaction fires in a direction its bounds allow once all of its substrates for that
    direction are reachable; reactions in `skip` or with bounds (0, 0) never fire.
    """
    skip = set(skip)
    exchanges = set(model.exchanges) if exchanges is None else exchanges
    have = {m for m in CURRENCY if m in model.metabolites}
    for ex in exchanges:
        if ex.lower_bound < 0:
            have |= {m.id for m in ex.metabolites}
    # counter-based expansion, linear in network size
    missing, products, waiting = [], [], {}
    for r in model.reactions:
        if r.id in skip or (r.lower_bound == 0 and r.upper_bound == 0) or r in exchanges:
            continue
        sub = [m.id for m, c in r.metabolites.items() if c < 0]
        prod = [m.id for m, c in r.metabolites.items() if c > 0]
        for a, b, ok in ((sub, prod, r.upper_bound > 0), (prod, sub, r.lower_bound < 0)):
            if ok:
                k = len(missing)
                need = [m for m in a if m not in have]
                missing.append(len(need))
                products.append(b)
                for m in need:
                    waiting.setdefault(m, []).append(k)
    queue = [k for k, n in enumerate(missing) if n == 0]
    while queue:
        for m in products[queue.pop()]:
            if m not in have:
                have.add(m)
                for k in waiting.get(m, ()):
                    missing[k] -= 1
                    if missing[k] == 0:
                        queue.append(k)
    return have


def biomass_precursors(model) -> list[str]:
    """Reactants of the objective reaction."""
    bio = next(r for r in model.reactions if r.objective_coefficient)
    return [m.id for m, s in bio.metabolites.items() if s < 0]


def precursors_reachable(model, skip: Iterable[str] = (), exchanges=None) -> bool:
    """False means the network provably cannot grow (no LP needed)."""
    have = reachable(model, skip, exchanges)
    return all(m in have for m in biomass_precursors(model))


def _solve(model, cut: Sequence[str], pool: Sequence[str], support: bool):
    """-> (growth with `cut` removed, pool reactions carrying flux if it grows)."""
    from cobra.flux_analysis import pfba

    with model:
        for r in cut:
            model.reactions.get_by_id(r).bounds = (0.0, 0.0)
        mu = model.slim_optimize(error_value=np.nan)
        if not support or not mu > DEAD:
            return mu, ()
        # an L1-shrunk growing vector has a small support, which keeps branching narrow
        f = pfba(model, fraction_of_optimum=0.5).fluxes
        return mu, tuple(r for r in pool if abs(f[r]) > FLUX_TOL)


def minimal_cut_sets(model, pool: Sequence[str], k: int = 3, max_nodes: int = 3_000_000):
    """Every minimal cut set of size <= k within `pool`, by support branching.

    Level-synchronous: a node containing an already-found cut is pruned, so every set
    returned is minimal. Returns (cut sets as frozensets, LPs used, nodes per level).
    Raises if a level would exceed `max_nodes` (the result would be incomplete).
    """
    found: list[frozenset[str]] = []
    level, n_lp, per_level = [()], 0, []
    for size in range(k + 1):
        jobs = [C for C in level if not any(f <= set(C) for f in found)]
        nxt: set[tuple[str, ...]] = set()
        for C in jobs:
            mu, sup = _solve(model, C, pool, support=size < k)
            n_lp += 1 + (size < k and mu > DEAD)
            if not mu > DEAD:
                if C:
                    found.append(frozenset(C))
            elif size < k:
                nxt |= {tuple(sorted({*C, j})) for j in sup if j not in C}
        per_level.append(len(jobs))
        level = sorted(nxt)
        if len(level) > max_nodes:
            raise RuntimeError(f"level {size + 1} has {len(level)} nodes > max_nodes; result would be incomplete")
    return found, n_lp, per_level


def gene_prior(model, reactions: Sequence[str], p_gene: float = 0.99, p_nogene: float = 0.85,
               p_absent: float = 0.03) -> np.ndarray:
    """P(present) per reaction: draft reactions with a GPR rule, without one, and
    reactions absent from the model (universe addition candidates)."""
    return np.array([p_absent if r not in model.reactions
                     else p_gene if model.reactions.get_by_id(r).gene_reaction_rule else p_nogene
                     for r in reactions])
