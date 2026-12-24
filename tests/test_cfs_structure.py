"""Exact structure tools: support-branching cut sets match brute force on a toy network."""
import itertools

import pytest

cobra = pytest.importorskip("cobra")

from cfs.sampling.structure import gene_prior, minimal_cut_sets, precursors_reachable  # noqa: E402


def _toy():
    """a_e -> a; two parallel routes a -> b (R1, R2); a third a -> b route through c (R4, R5);
    b -> e via R3 (essential), e -> biomass; a dead-end side reaction R6."""
    m = cobra.Model("toy")
    mets = {k: cobra.Metabolite(k, compartment="c") for k in ("a_c", "b_c", "c_c", "d_c", "e_c")}
    a_e = cobra.Metabolite("a_e", compartment="e")
    m.add_metabolites([*mets.values(), a_e])

    def rx(rid, stoich, lb=0.0, ub=1000.0, gpr=""):
        r = cobra.Reaction(rid, lower_bound=lb, upper_bound=ub)
        m.add_reactions([r])
        r.add_metabolites(stoich)
        r.gene_reaction_rule = gpr
        return r

    rx("EX_a_e", {a_e: -1}, lb=-10)
    rx("Ta", {a_e: -1, mets["a_c"]: 1})
    rx("R1", {mets["a_c"]: -1, mets["b_c"]: 1}, gpr="g1")
    rx("R2", {mets["a_c"]: -1, mets["b_c"]: 1})
    rx("R4", {mets["a_c"]: -1, mets["c_c"]: 1})
    rx("R5", {mets["c_c"]: -1, mets["b_c"]: 1})
    rx("R6", {mets["a_c"]: -1, mets["d_c"]: 1})
    rx("DM_d", {mets["d_c"]: -1})
    rx("R3", {mets["b_c"]: -1, mets["e_c"]: 1})
    rx("BIO", {mets["e_c"]: -1})
    m.objective = "BIO"
    return m


def test_cut_sets_match_brute_force():
    m = _toy()
    pool = ["Ta", "R1", "R2", "R3", "R4", "R5", "R6"]
    found, _, _ = minimal_cut_sets(m, pool, k=3)

    def dead(cut):
        with m:
            for r in cut:
                m.reactions.get_by_id(r).bounds = (0, 0)
            return not m.slim_optimize(error_value=0) > 1e-9

    truth = set()
    for size in (1, 2, 3):
        for c in itertools.combinations(pool, size):
            if dead(c) and not any(t <= set(c) for t in truth):
                truth.add(frozenset(c))
    assert set(found) == truth
    assert frozenset({"R3"}) in truth and frozenset({"R1", "R2", "R4"}) in truth


def test_gate_and_prior():
    m = _toy()
    assert precursors_reachable(m)
    assert not precursors_reachable(m, skip={"Ta"})
    assert precursors_reachable(m, skip={"R1", "R2"})  # R4 -> R5 still makes b
    p = gene_prior(m, ["R1", "R2", "NOT_IN_MODEL"])
    assert p.tolist() == [0.99, 0.85, 0.03]


def test_gibbs_matches_exact_posterior_on_toy():
    """Exact posterior by enumeration over the 6 uncertain reactions vs the Gibbs sampler."""
    import numpy as np

    from cfs.sampling.network_posterior import gibbs_networks

    m = _toy()
    R = ["R1", "R2", "R4", "R5", "R6", "Ta"]
    p = np.array([0.5, 0.3, 0.6, 0.7, 0.2, 0.9])
    thr = 0.5 * m.slim_optimize()
    states, w = [], []
    for bits in itertools.product([0, 1], repeat=len(R)):
        with m:
            for r, b in zip(R, bits):
                if not b:
                    m.reactions.get_by_id(r).bounds = (0, 0)
            ok = m.slim_optimize(error_value=0) >= thr
        if ok:
            states.append(bits)
            w.append(np.prod([pj if b else 1 - pj for pj, b in zip(p, bits)]))
    exact = np.average(np.array(states), axis=0, weights=w)
    S, stats = gibbs_networks([m], [thr], R, p, n_samples=4000, rng=np.random.default_rng(0))
    assert np.abs(S.mean(0) - exact).max() < 0.03, (S.mean(0), exact)
    assert stats["free_removals"] > 0
    assert all(m.reactions.get_by_id(r).bounds == (0.0, 1000.0) for r in R)  # restored

    # every reaction on its own must reproduce the ungrouped chain exactly, or no grouped
    # number is comparable with anything already measured
    Sa, _ = gibbs_networks([m], [thr], R, p, n_samples=200, rng=np.random.default_rng(1))
    Sb, _ = gibbs_networks([m], [thr], R, p, n_samples=200, rng=np.random.default_rng(1),
                           groups=[-1] * len(R))
    assert np.array_equal(Sa, Sb)

    # grouped members move together, and the group is drawn at the mean of its p
    g = [0, 0, -1, -1, -1, -1]
    Sg, _ = gibbs_networks([m], [thr], R, p, n_samples=1500, rng=np.random.default_rng(2), groups=g)
    assert (Sg[:, 0] == Sg[:, 1]).all()                # R1 and R2 are never split
    assert abs(Sg[:, 0].mean() - Sa[:, :2].all(axis=1).mean()) > 0.05  # and it is not the old chain
