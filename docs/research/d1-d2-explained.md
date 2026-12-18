# Reaction-set uncertainty in GEMs: how D1 and D2 work, and what they are for

A companion to the research plan
[`reaction-parameterised-model.md`](reaction-parameterised-model.md). The plan is the
dated record of what was tried; this document explains the two methods that came out
of it, **D1** (an exact-structure sampler over networks) and **D2** (certified bounds
from a concave relaxation), where their value sits against the project's aims, and what
further development could be worth. Numbers are from the plan's log as of 2026-12-18;
when they move, the log is authoritative.

---

## 1. The aim, and why the reaction set matters

The end goal is **more robust and useful genome-scale community metabolic model (GCMM)
construction and analysis**, in three parts:

| Pillar | What it needs |
| --- | --- |
| **A. Construction under annotation uncertainty** | Treat each organism's network as uncertain: a distribution over which reactions are present, given genome evidence and phenotype data, instead of one gap-filled draft. Know which uncertain reactions a prediction depends on, and which experiment would settle them |
| **B. Interaction potential across media** | Detect which metabolic interactions (cross-feeding, competition, inhibition) a community could show, over many culture media, and how robust each call is to A |
| **C. Simulation across conditions** | Simulate growth and interaction (batch, chemostat, steady state) over many conditions, cheaply enough to sweep them, with A's uncertainty carried through |

A draft GEM such as a CarveMe model is one guess at the reaction set. Many reactions rest
on weak annotation, and gap-filling adds reactions with no genomic support at all. Every
downstream prediction (growth on a medium, essentiality, which metabolites an organism
secretes) inherits that guess. The A x B experiment below shows the guess matters a lot:
for one community, a handful of plausible annotation changes overturns most of the draft
network's interaction calls.

So the object of interest is growth (and exchange flux) **as a function of the reaction
set as well as the medium**:

```
mu(u, z)     u = medium (exchange saturations),   z = which reactions are present
```

where `z` covers removals of the organism's own reactions and additions from the
reaction universe (gap-filling candidates), several at a time.

## 2. Facts both methods stand on

Everything below is exact LP theory or a measured property of these models. Nothing is
learned.

1. **Growth is the optimum of a linear program** (FBA): maximise biomass flux subject to
   mass balance `S v = 0` and bounds `lb <= v <= ub`. The medium enters only through the
   exchange bounds (Michaelis-Menten uptake, §3.3 of the design spec). A reaction edit
   enters only through that reaction's bounds: removal sets them to `(0, 0)`, an
   addition opens them from `(0, 0)` to the reaction's real bounds.
2. **Monotonicity.** Removing reactions can only lower or keep `mu`; adding can only
   raise or keep it. Tightening any bound can never raise the optimum.
3. **Concavity in the bounds.** An LP's optimal value is a concave function of its bound
   vector. Any dual-feasible solution therefore gives a supporting hyperplane, a
   **tangent**, that lies above the true value everywhere, not just near where it was
   taken.
4. **The dual is free.** Every solve returns reduced costs: the marginal value of
   relaxing each reaction's bound. For an absent reaction this is the marginal value of
   adding it. Careful: cobra/GLPK reduced costs are exactly 2x the true duals, and
   O(1e-14) values are solver dust.
5. **Zero-flux removals are no-ops.** If a reaction carries no flux at the optimum (or
   can be set to zero without loss, by FVA), removing it cannot change `mu`.
6. **Measured structure of edit effects.** Single edits: ~5-10% of reactions essential,
   ~80% no-op on their own. Pairs that are lethal while each member is not (synthetic
   lethality): 0.07% of random pairs on CP009913.1 and none of 18,336 on AAXE02, mostly
   explained by topology. Predicting a pair as the weaker of its two single knockouts
   gives R² ≥ 0.999. **So multi-edit effects are, to a very good approximation, single
   edits plus a sparse, enumerable set of combinations.**

That last fact is what made a learned `mu(u, z)` unnecessary for most purposes: the
structure is simple enough to compute exactly.

---

## 3. D1: an exact-structure sampler over networks

### What it computes

A posterior distribution over which uncertain reactions are present:

```
P(z | evidence)  ∝  P(evidence | z) · P(z)
```

- `P(z)`: a prior per uncertain reaction (from annotation evidence, ideally; constants
  so far).
- `P(evidence | z)`: from phenotype data (grows / does not grow on given media), checked
  by the exact LP for the network `z`.

The posterior answers the pillar-A questions directly. Which reactions are well
supported, which are not? Which alternative networks explain the data equally well? Which
reactions does a given prediction depend on?

### How it works

It is Markov chain Monte Carlo over the binary vector `z`, with moves built from exact
structure rather than learned:

- **`r1`, a locally balanced proposal.** Instead of flipping a uniformly random
  reaction, it weights flips by how likely each is to matter, using facts 4 and 5:
  - removals of zero-flux reactions are known no-ops, so they are cheap moves that never
    change the likelihood;
  - additions are ranked by their reduced cost (the marginal value of opening them).

  One LP per step, at 1.1-1.4x uniform's cost per LP.
- **Cut-set move.** Evidence of no growth from a growing network needs a whole minimal
  cut set removed at once (deleting any single member is a no-op). A precomputed family
  of minimal cut sets is proposed as a single move. It is valid MCMC for any fixed
  family; the family only decides how useful the move is.
- **Enumerators**, both exact and cheap (useful in their own right, see §5):
  - *Minimal cut sets by support branching.* A set that stops growth must hit the
    support of every growing flux vector, so branch only on the reactions carrying flux
    in the current solution (after an L1 shrink). This reaches every minimal cut set up
    to the chosen size and nothing else, without FVA.
  - *Minimal completion sets by the dual branching rule.* This finds every minimal
    gap-fill set (up to size 3) that restores growth.
- **Reachability gate.** Network expansion from the medium says, with no LP, whether
  every biomass precursor can be made at all. Precision 0.9995; it catches most lethal
  combinations (8 of 11 lethal pairs in the random screen).

### Evidence

- Benchmark V13 (one organism, planted gaps, exact reference by decision tree):
  - `r1` reaches marginal error 0.03 about 3x faster than uniform at 24 and 100
    uncertain reactions;
  - at 400 it converges where uniform does not within 20k LPs.
- The cut-set move gives its first consistent state 2-5x sooner for no-growth evidence.
- The cut-set enumerator is validated exactly against brute force:
  - every lethal pair and triple of 200 random reactions, 21 of 21 recovered, 68x fewer
    LPs;
  - the full 853-reaction model to size 3 in 7.8 minutes, 132x fewer LPs than brute
    force (60 essential reactions, 218 lethal pairs, 619 lethal triples at one medium);
  - pairs reproduced on a second organism.

### Limits

- **No safe convergence diagnostic yet.** Chains from different starts can agree and be
  wrong together, so agreement does not certify a chain. Uncertified marginals at 400
  reactions should not be quoted.
- Priors are constants, and the benchmarks use planted gaps, which are easier than real
  annotation gaps.
- One LP per step. It is exact, but every posterior sample costs real solves.
- Lives in the run directory's scripts, not yet in `src/cfs/`.

---

## 4. D2: certified bounds from a concave relaxation

### The idea

Relax "present or absent" to a continuous bound scaling, `v_r ∈ [z_r·lb_r, z_r·ub_r]`
with `z_r ∈ [0, 1]`. Bounds are then linear in `z`, so by fact 3 **`mu(u, z)` is jointly
concave and non-decreasing in `(u, z)`**, and it equals the true model at every binary
`z`.

Every LP already solved, at any medium and any edit, gives a tangent: its value plus the
reduced costs times the change in bounds. The **cut model** is the minimum over the
tangents collected:

```
mu(query)  <=  min_j [ mu_j + y_ub,j · (ub_q - ub_j) - y_lb,j · (lb_q - lb_j) ]
```

Each term is a valid upper bound everywhere (weak duality), so the minimum is too. It is
a **certified upper bound**: it can be loose, but it never reads below the truth. Across
every test so far (two organisms; in-distribution, nutrient-deficient, drawn-down and
true community media) the largest violation is about 3e-6, i.e. solver tolerance.

It never under-predicts growth, and that is the safe direction for screening. An edit it
says "cannot help more than X" really cannot. An edit it calls lethal really is.

### How it is used

The useful form turned out to be an **edit-screen amortiser across media**. Predict the
effect of every candidate edit at a new medium, without solving each one.

1. **Tangents from a few solved media.** At a handful of training media, solve the
   unedited network and every candidate edit (plus addition-on and knockout-on tangents,
   which sit on the far side of each edit's kink).
2. **One LP at the new medium:** the unedited network's tangent there.
3. **Bound each edit** at the new medium by the cut model.
4. **Optionally clip a cheap estimate by the bound.** The ratio estimate (the edit's
   typical relative effect, times the new medium's unedited growth) is tight where D2 is
   loose, but it is not a bound. `min(ratio, D2)` keeps the better of the two.
5. **For additions, screen then solve.** Discard additions whose certified bound shows
   they cannot gain more than a threshold; solve the rest exactly (≤ 1 LP each).

Two practical rules came out of the experiments:

- **Train in the regime you query.** Tangents only "know" the limitations present where
  they were taken. Adding training states from the same regime (other community
  trajectories for community work, other drawdowns for depleted media) closes most of
  the looseness and keeps the certificate. For example, AAXE02 drawdown helpful-addition
  error fell from 29% to 0%.
- **Removals are D2's strength, helpful additions its weakness.** D2 extrapolates an
  addition's marginal value at zero flux linearly, while in truth the gain saturates
  (e.g. importing an amino acid only saves the cost of making it, up to the biomass
  demand). There is no cheap tight certificate for an addition in a regime the training
  states don't cover; the answer there is the LP, with D2 as the screen in front.

### Evidence

R² over all single edits at held-out media; D2 + 1 LP at the query, 40 training media.

| organism | in-distribution | deficient | drawn-down | community media |
| --- | --- | --- | --- | --- |
| CP009913.1 | 1.000 | 0.988 (0.996 clipped) | 0.957 (0.992 clipped) | 1.000 with matched training states |
| AAXE02 | 0.9999 | 0.9997 | 0.969 (0.997 clipped) | 0.96 (removals 0.85; additions solved) |

- Cost: 1 LP at a new medium instead of 83-94 (one per edit).
- Training media needed: ~5 on AAXE02, ~20 on CP009913.1, so it depends on the organism.
- Screen-then-solve for additions at a 1% threshold saves 100%, 73% or 38% of solves
  depending on the regime, and never skipped an addition that truly mattered.

### Limits

- It does not compose beyond the min of single edits. That is fine given fact 6;
  multi-edit questions go to the enumerators.
- Additions in uncovered regimes need the LP.
- It amortises `mu` only, not the exchange fluxes `z`, which is what interaction
  detection needs.
- Lives in run-directory scripts.

---

## 5. Where the value is, by pillar

Most of the usable value came out as **by-products**, not the learned surrogate the
thread set out to build. The project's ledger (in the plan) tracks this; the summary:

| Capability | Pillar | Status | Why it matters |
| --- | --- | --- | --- |
| D1 sampler (`r1` + cut-set move) | A | usable on benchmarks | A posterior over networks from phenotype data, with no learned model. The core of construction under uncertainty |
| Cut-set enumerator (to size 3) | A, C | **usable** | Exact essential reactions and synthetic-lethal sets for the full model in minutes. Says which *combinations* of uncertain annotations matter, and how robust a simulated phenotype is |
| Completion-set enumerator | A | usable | Every minimal gap-fill alternative: the candidate list for experiment design |
| Reachability gate | A, C | usable | A free pre-filter that removes most lethal networks before any LP |
| D2 certified bound | A, B, C | promising / usable for removals | Never over-states what an edit can do. Safe screening of edits across many media |
| Edit-screen amortiser | A x C, B | promising | Single-edit screens at new media for 1 LP; makes "network uncertainty across many media" affordable |
| "Multi-edit = singles + reachability + enumeration" | A, C | promising | Network posteriors over many uncertain reactions become tractable without a learned `mu(u, z)` |
| A x B join (P(interaction) + driver reactions) | A, B | promising | Interaction calls with error bars from annotation uncertainty, and the reactions each call depends on |

### The A x B result in one paragraph

Setup: community CP009913.1 + AAXE02, 30 sampled networks per organism conditioned on
growth evidence, the exact solve at 30 community media.

- **Fragile calls.** Under a tight prior (about 5 reactions per organism differing from
  the draft, growth unchanged), **no** interaction link from the draft networks held in
  90% of plausible networks.
- **Robust count, fragile identity.** The number of links per network was robust (about
  2); which metabolites were exchanged was not.
- **Removals break, additions create.** Removal uncertainty breaks existing links;
  addition uncertainty creates new ones.
- **Readable drivers.** The method named them. Thymidine cross-feeding appears exactly
  when CP009913.1 lacks thymidylate synthase (correlation -1.0), an auxotrophy-driven
  interaction. Each driver is an annotation an experiment could check.

Caveats: constant priors, a removal pool biased toward reactions with growth effects,
per-member FBA, one community. It is the first result that serves the end goal directly
rather than as a by-product.

### The A x C result in one paragraph

Same posterior networks, now grown in a shared batch culture from 10 media with the exact
solve at every step:
- **Total yield is robust** (spread ≤ 0.05 log units).
- **Who dominates the culture flips in 17-30% of networks.** The switch is all-or-nothing,
  driven mainly by AAXE02 lacking glycolytic GAPD.
- **Which nutrient runs out first agrees only 57-87% of the time.**

GAPD has two supporting genes, so those flips are likely an artefact of the constant
prior. TMDS3 (the thymidine driver above) has no gene, so that fragility is real. Hence
the gene-evidence prior is the next step (§6, item 1).

**With a gene-evidence prior (run 2026-12-18):**
- The GAPD flips vanish (same dominant member in 100% of networks).
- 16 of 20 draft links hold in at least half the networks (was 2).
- At scale, robustness is community-dependent: AAXE02 + ABCC02's handovers hold in ≥ 90%
  of networks, CP009913.1 + AAXE02's do not.
- The parameter results now turn on is how uncertain reactions without a gene are. That
  calibration is the next step.

**Calibrated prior (2026-12-18):**
- *Source:* 108 conspecific strains.
- *Finding:* gene evidence for a gap-filled enzyme turns up in a sibling strain only
  5-28% of the time, rising with support from other species.
- *One unmeasured parameter, Q:* how often an unsupported gap-fill is real anyway.
- *Calls graded across Q = 0.3-0.8:*
  - some survive every prior (AAXE02 + ABCC02's phosphate and nitrite);
  - one hinges on a single annotation (arginine export via the gene-less ARGt5r).
- *Lab-facing output:* an FDR-controlled ranking leaves 1-4 Q-robust reactions to test
  per community.

**Measured against iML1515 (2026-12-18).** A CarveMe draft of E. coli MG1655:
- 90% of its gene-supported reactions and 49% of its gene-less ones are in the curated
  model, so the flat 0.99 prior was too confident.
- At those values only one tracked interaction (AAXE02 + ABCC02 phosphate) survives.
- Rejection sampling stops working, which makes D1's MCMC the next requirement rather
  than an engineering nicety. **Done the same day:** `cfs.sampling.network_posterior` (a
Gibbs sampler where removing a reaction that carries no flux and re-adding any reaction
both cost no LP) gives full posteriors at the measured priors in about 5 minutes per
community.

---

## 6. Anticipated value of future developments

Ranked by expected value to the end goal, with the honest confidence of each. Research
note: the ranking is a forecast. The ledger exists because the most useful outcome so far
was not the one being pursued. Re-rank when results move.

### High expected value

1. **Real annotation-evidence priors** (A; high confidence it matters). Replace the
   constant priors with scores from the genome:
   - CarveMe reaction scores, or homology scores (gene-protein-reaction evidence);
   - gap-fill provenance (a gap-filled reaction with no gene gets a low prior).

   Every posterior quantity depends on this, and it also fixes the A x B experiment's
   biggest caveat. Cheap to try: the machinery exists and only the prior changes.
2. **A x B at scale** (A, B; high value, medium cost).
   - Run more communities, more media and more samples, and report P(interaction) per
     metabolite, direction and medium, with driver reactions.
   - Output: interaction maps with uncertainty, plus a ranked list of annotations whose
     confirmation would most change the predicted interactions.
   - Cost driver: exchange fluxes need the QP per (network, medium), so the next item
     matters.
3. **Experiment design from drivers** (A; high value).
   - Drivers (reactions whose presence decides a prediction) and completion sets
     (alternative gap-fills) already identify what to measure.
   - Choosing the measurement that best splits the posterior (growth on a specific
     medium, a knockout, a metabolite assay) is a direct, lab-facing output.
   - D1 provides the posterior; the ranking needs many posterior evaluations, which the
     D2 amortiser and the enumerators make affordable.
4. **D1 on real phenotype data and in `src/cfs/`** (A; high value, mostly engineering).
   - Productise the sampler, enumerators and gate.
   - Run on the 20HM collection with real growth phenotypes.
   - Needs a working convergence diagnostic first (tempering / swap chains, or certified
     references on more tasks).

### Medium expected value

5. **Amortising exchange fluxes, not just growth** (B, C).
   - Interaction detection needs `z` (which metabolites are secreted and taken up), and
     D2 bounds only `mu`. Measured so far: `z` has low rank (~25 dimensions), and its
     derivative is mostly a proportional rescale of growth.
   - So an amortiser for `z` across networks may be feasible.
   - This is the main technical enabler for item 2 at roster scale.
6. **A x C: simulation with sampled networks** (C).
   - Push posterior networks through batch, chemostat and steady-state simulation.
     Per-member LPs are affordable for single conditions; the existing surrogate heads
     are trained on one network each, so they would need the D2/D3-style extension to
     `mu(u, z)` (D4 in the plan).
   - Output: growth and coexistence predictions with network-uncertainty error bars.
7. **D2 inside the sampler** (A; plausible, untested).
   - Use the certified bound to reject or skip proposals that provably cannot match the
     evidence (e.g. a network whose bound is below an observed growth rate), and the
     enumerators as moves.
   - Could cut LPs per effective sample, but the size of the gain is unknown.
8. **Universe-scale additions** (A).
   - With the whole reaction universe as candidates (thousands of additions), D2's
     screen-then-solve saving should grow, because most additions provably cannot matter
     in a given medium.
   - That is the regime where D2 would pay for itself on additions.

### Speculative

9. **Gradient-based network search.** The relaxation is differentiable in `z`, so
   continuous optimisation over networks becomes possible (e.g. the smallest edit
   explaining a phenotype). Untested; integrality gaps may make it weak.
10. **Size-4 cut sets** need a sharper branching rule (the node count grows at level
    3). Valuable only if higher-order synthetic lethality turns out to matter for real
    phenotypes, which the measured rarity at size 2 does not suggest.
11. **Learned proposals (GNN, GFlowNet)**, parked until real data shows where exact
    structure falls short.
12. **Community-context edits as a surrogate's home ground.** Composed community solves
    are where a surrogate beats the LP outright. If network-uncertain community
    simulation (item 6) becomes routine, a learned `mu(u, z)` per member may earn its
    keep after all, but only then.

**Pinned:** Pfam domains as a surrogate functional annotation, giving per-reaction
evidence scores that also catch divergent sequences. Waiting on a choice: score
gene-supported reactions only, or gene-less ones too. It also needs the 20HM proteomes or
Pfam annotations. See the plan's 2026-12-18 sampler entry.

### What would change this ranking

- **Real priors leave interaction calls robust:** then item 2's value drops, and
  construction (items 1, 3, 4) dominates.
- **Interaction calls stay fragile:** then the A x B join becomes a central output, and
  item 5 its bottleneck.
- **D1's convergence cannot be certified at realistic sizes:** then the enumerators and
  D2's certified screens (exact, no MCMC) carry more of pillar A than the sampler does.

---

## 7. Where things live

Scripts are in `~/Documents/surrogate-mgems_runs/20hm_masks/`. They are research code,
not yet in `src/cfs/`.

| What | Script |
| --- | --- |
| D1 sampler, cut-set / completion enumerators, V13 benchmark | `v13b_sampler.py`, `v13c_cutset.py`, `v13g_converge.py` |
| Cut-set enumerator, standalone (pairs, triples, validation) | `mcs_check.py`, `mcs3.py`, `mcs3_val.py` |
| Reachability gate, cut-set enumerator, gene prior (package) | `src/cfs/sampling/structure.py` |
| Network posterior sampler (package) | `src/cfs/sampling/network_posterior.py` |
| Reachability gate (original) | `run_option_c.py` (`_reachable`) |
| D2 cut model, tangents, clip | `d2_relaxation.py`, `d2_addon.py`, `d2_clip.py` |
| D2 across media / regimes / organisms | `edit_medium.py`, `edit_ood.py`, `d2_regime.py`, `org_env.py` (`ORG=` switch) |
| Synthetic-lethality screens | `syn_pairs.py`, `syn_random.py` |
| A x B join | `join_axb.py`, `join_axb_epsctl.py` |
