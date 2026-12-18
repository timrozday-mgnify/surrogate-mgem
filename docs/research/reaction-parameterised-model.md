# Research plan: growth as a function of the reaction set

A living document. It records **why** we are doing things, **what** we tried, **what
came out**, and **what we decided**. It does not hold milestones or pass/fail gates.
When an experiment needs a yardstick, state it in the log entry *before* running
(what result would change the plan), then record what happened. A missed yardstick is
information, not a blocker.

The design spec's §14–§17
([`../design/community-fba-surrogates-plan-v2.md`](../design/community-fba-surrogates-plan-v2.md))
is the archive for this thread up to 2026-11-02. Don't extend it; new work goes here.

**Explainer:** [`d1-d2-explained.md`](d1-d2-explained.md) describes how D1 and D2 work, where
their value sits against the end goal, and the anticipated value of future work. Update it
when a log entry changes a number or a ranking there.

**How to use this file**

- *Question*, *Motivation* and *What we know* change rarely. Edit them when a result
  changes them, and say so in the log.
- *Directions* are open lines of work, each with its motivation and current state.
  Add, park or drop them freely, giving the reason in one line.
- *Log* is append-only and dated. One entry per experiment or decision: what was asked,
  what was done (script/run path), what came out, what follows. Retractions are new
  entries that point back.
- *End goal and usefulness ledger* (below) is the compass. **This is research: what turns
  out to be useful may not be what an experiment set out to find.** Every log entry ends
  with a **Usefulness** line: what the result gives the end goal, *whatever its original
  aim was* — including by-products, and including "nothing yet". Anything usable or
  promising goes into the ledger. When a direction is parked or dropped, check the ledger
  first: a failed aim can still leave a useful tool, and that tool is kept and logged
  even though the direction it came from is abandoned.

---

## End goal (read before choosing what to do next)

The point of this thread is **more robust and useful genome-scale community metabolic
model (GCMM) construction and analysis**. The reaction-parameterised model `mu(u, z)` is
a means, not the goal: it is worth pursuing only so far as it serves one of these.

| Pillar | What "useful" means |
| --- | --- |
| **A. Construction under annotation uncertainty** | Treat uncertain functional annotations as uncertain reactions: a posterior over each organism's network given the genome evidence and any phenotype data, rather than one gap-filled draft. Find which reactions the predictions actually depend on, and which experiment would settle them |
| **B. Interaction potential across media** | Detect which metabolic interactions (cross-feeding, competition, inhibition) a community *could* show, over a variety of culture media rather than one, and how robust that is to annotation uncertainty (A) |
| **C. Simulation across conditions** | Simulate growth and interaction (batch, chemostat, steady state) over many media and conditions, cheaply enough to sweep them, and with the network uncertainty from A propagated into the predictions |

Two checks for any piece of work:

1. **Which pillar does it serve, and how directly?** "It improves a held-out R²" is not
   an answer on its own; "it makes a network posterior affordable across 40 media" is.
2. **What else did it produce?** A by-product (an exact enumerator, a certified bound, a
   cheap screen, a measured rarity) can be more useful than the result that was sought.
   Record it in the ledger whether or not the aim succeeded.

### Usefulness ledger

Things this thread has produced that serve the end goal, whatever they were built for.
Status: **usable** (validated, could be used now), **promising** (works on what was
tested; named gap before relying on it), **speculative** (an idea the results suggest).
Update an entry when a result moves it; never delete one, retract it.

| Item | Built for | Serves | Status | Evidence / gap |
| --- | --- | --- | --- | --- |
| Exact-structure sampler `r1` + cut-set move (D1) | network posterior | A | usable (1 organism) | §17.13-17.17: 3x faster than uniform to marginal error 0.03; certified reference. Gap: real annotation priors, second organism |
| Support-branching cut-set enumerator (size ≤ 3) | an MCMC move | A, C | **usable** | 2026-12-18: every pair and triple recovered exactly against brute force (21/21 on 200 reactions, 68x fewer LPs); full 853-reaction model to size 3 in 7.8 min (132x fewer); 2 organisms for pairs. Also an essentiality / synthetic-lethality tool in its own right. Gap: size 4 needs a sharper branching rule |
| Completion-set enumerator (dual branching) | an MCMC move (no gain) | A | usable | §17.18: every minimal gap-fill set ≤ 3, 10-129 LPs. Exact gap-fill alternatives for experiment design |
| Reachability (network expansion) gate | option C | A, C | usable | Precision 0.9995; catches 8/11 (CP009913.1) of synthetic-lethal pairs with no LP. A free pre-filter for any edit screen |
| D2 certified upper bound on `mu` per edit | a concave `mu(u, z)` | A, B, C | promising | Valid to solver dust on every row, 2 organisms, 3 media regimes. Tight on removals, loose on helpful additions |
| Edit-screen amortiser `min(ratio, D2 + tangents + 1 LP)` | D2 transfer test | A x C (edits across media), B | promising (removals: usable incl. community media; additions: certified screen in front of ≤ 1 LP each) | R² ≥ 0.992 at 40 training media, 2 organisms, in-distribution / deficient / drawdown media, 1 LP per new medium instead of 83. Gaps: community media; ratio half uncertified; how many media an organism needs varies (5 on AAXE02, ~20 on CP009913.1) |
| Option C (subgraph capacities, paired) | `mu` surrogate | A (between-network ranking) | promising | First positive transfer to unseen edits (0.61); near chance *within* a state (§17.10-17.12) |
| Measured structure of edit effects | many tests | A, C (sets priorities) | usable as knowledge | Single edits: ~5-10% essential, ~80% no-op; synthetic-lethal pairs 0-0.07%, mostly topological; min of singles R² ≥ 0.999. So multi-edit uncertainty ≈ independent single edits + a sparse enumerable set |
| "Multi-edit = singles + reachability + enumeration" decomposition | M19-M21 | A, C | promising | Makes a network posterior over many uncertain reactions tractable without a learned `mu(u, z)`. Gap: not yet used inside the sampler or a community simulation |
| Interaction tools outside this thread (§13.5, M16) | interaction design | B | usable (spec) | `cfs interactions`, spent-medium assay, inhibition. Not yet combined with network uncertainty (A x B) |
| Surrogate composition / simulation (Head A/B, `cfs simulate`, steady state) | M3-M12 | C | usable (spec) | M5/M12 numbers in CLAUDE.md. Not yet driven by sampled networks (A x C) |
| **A x B join: P(interaction) over a network posterior, plus driver reactions** (`join_axb.py`) | this ledger's "joins" | A, B | **promising** | 2026-12-18, one community: draft-network links are fragile (none at P ≥ 0.9 even with ~5 flips), drivers are interpretable (TMDS3 → thymidine cross-feeding). Gaps: real annotation-score priors, removal pool biased to impactful reactions, per-member FBA, one community |
| **A x C join: batch simulation over a network posterior** (`join_axc.py`) | joins | A, C | **promising** | 2026-12-18, one community: yield robust (IQR ≤ 0.05 log units); composition flips bimodally in 17-30% of networks (driver: AAXE02 GAPD, which has 2 genes, so likely a prior artefact); first-exhausted nutrient agreement 0.57-0.87. Gap: gene-evidence prior |
| **Gene-evidence prior + pinned essentials** (`join_axb.py PRIOR=gene`, `cfs.sampling.structure.gene_prior`) | prior | A | **usable** | 2026-12-18: removes the GAPD artefact; robust calls 2/20 → 16/20; pinning makes rejection work on a 39%-gene-less genome. Gap: P for gene-less reactions uncalibrated (results turn on it) |
| **Calibrated gene-less prior** (`calib_prior.py`: class x cross-species support, from 108 conspecific strains) | prior | A | **promising** | P(sibling gene evidence) 0.05-0.28 for gap-filled enzymes, monotone in support, same in both species; one unmeasured parameter Q (P an unsupported gap-fill is real) |
| **FDR-controlled annotation-test ranking** (`rank_tests.py`) | by-product | A, B | **promising** | 6-15 reactions per community pass BH 0.1; 1-4 robust to Q (e.g. 3CMPt6/3UMPt6, FALDM, TARTRt7); interaction calls graded robust / evidence-dependent / single-annotation |
| **Draft reliability vs a curated model** (`calib_q.py`, MG1655 CarveMe draft vs iML1515) | measurement | A | **usable** | gene-supported 0.905, gene-less 0.49 (Q ≈ 0.25), both lower bounds; P_GENE 0.99 was too high. At measured priors rejection fails (acceptance 0.001); D1 MCMC needed |
| **Gibbs network sampler** (`cfs.sampling.network_posterior.gibbs_networks`, `join_axb.py SAMPLER=gibbs`) | engineering | A | **usable** | exact vs toy enumeration; matches rejection where it works; full 120-network posteriors at measured priors in ~5 min where rejection got 22-39 |
| **Genome support flag: gene-less share and essential gene-less reactions** | by-product | A | promising | 13-39% of draft reactions gene-less; GCA_000151225.1 has 42 essential gene-less reactions |
| **Exact structure tools in `src/cfs/sampling/structure.py`** | engineering | A, C | **usable** | gate, cut-set enumerator, gene prior; tested against brute force |

**Joins that would matter most** (A x B and A x C first tried 2026-12-18, see log): network posterior samples (A)
pushed through interaction detection over many media (B) and through community
simulation (C), i.e. interaction predictions *with error bars from annotation
uncertainty*. The edit amortiser and the singles+enumeration decomposition are the
pieces that could make that affordable.

## Question

A model of an organism's growth (and exchange fluxes) in which **the reaction set is a
parameter**, alongside the medium:

```
mu(u, z)    u = medium (exchange saturations),  z = which internal reactions are present
```

`z` should range over **removals and additions** (indexed over the CarveMe/BiGG
universe, not just the organism's own reactions) and over **several edits at once**.

## Motivation

What the model is for, and where an exact LP already answers the question:

| Use | Does exact FBA already cover it? |
| --- | --- |
| Single-edit screening in one organism | **Yes.** About 3.5 ms warm per solve (0.2 ms in HiGHS), so it is fully parallel and exact. Not a reason to build a model |
| Posterior over networks given phenotype data (gap-filling with uncertainty) | Partly. An exact-structure MCMC sampler works (D1), but it pays one LP per step |
| Experiment design: which measurement best splits that posterior | Needs many posterior evaluations, so amortisation could pay |
| **Quantitative** phenotypes (growth rates, not grows/doesn't) | Open. The likelihood then needs `mu` values, not feasibility |
| Edits in a **community** context | Each candidate needs a composed solve. This is where a surrogate beats the LP outright |
| Gradient-based search over `z` (continuous relaxation) | Needs a model that is differentiable in `z` |
| Amortising across the 20+ genomes and large universes | Open |

## What we know (from §14–§17, 2026-10-29 to 11-02)

1. **Learning `mu` from a one-hot mask cannot transfer to an unseen reaction.** Under
   leave-reaction-out, a held-out bit never varies in training. A forest's R² is flat
   in label count (§17.1), and the masked Head A sits near the "edit does nothing"
   baseline (M20: −0.21 against −0.62).
2. **Model-side levers did not help the masked head.** Repair was catastrophic, because
   lifting the head above every label is the wrong direction for screening. Sobolev
   weighting, label-tangent init and width/depth all failed. Only more labels moved it
   (M20 eight-run table).
3. **Local structure ranks lethality but cannot tell a no-op from a partial loss.**
   Orphaned-metabolite features rank lethality at AUROC 0.997. Separating no-op from
   partial loss sits at AUROC 0.43–0.56, because it depends on whether an alternative
   route exists (§17.2).
4. **Growth ≈ min over biomass-precursor capacities.** With no learning, R² is 0.866 and
   it is a true upper bound once the demand cap is removed and ATP is modelled as
   hydrolysis (§17.3, §17.9). Learned paired capacities with a computed reachability
   gate reach **R² 0.61 on pure unseen edits** (§17.9), the only positive transfer
   anywhere in §14–§17.
5. **Within one state, which is what a sampler needs, exact structure beats learning.**
   Zero flux through a reaction means its removal is a no-op; this is a theorem, and
   held 368/368. The state's own LP ranks removals at AUROC 0.92. Reduced cost plus
   reachability finds single-addition rescues 45–53x faster than random. Learned C is
   near chance within a state (0.54–0.57); its pooled skill was between-state
   (§17.10–§17.11).
6. **Multi-edit gaps defeat first-order signals.** No single addition changes the
   optimum, so only structure helps there: reachability, or C's gate (§17.11).
7. **The exact-structure sampler works** (V13, §17.13–§17.18). The r1 proposal
   (locally balanced, built from the state's own LP plus a uniform floor) is about 3x
   faster than uniform to a given accuracy at n = 24 and 100, and converges at n = 400
   where uniform does not. A cut-set move (support-branching minimal cut sets, size
   ≤ 3) gives 2–5x on top-down no-growth k = 2. A completion-set move is exact and cheap
   to enumerate but gives no sampling gain, so it was dropped as a move and kept as an
   enumerator.
8. **Engineering:** cobra/optlang wrappers were the overhead. HiGHS plus scipy-sparse
   reachability run a guide step at about 1x an LP.
9. **The bound-scaling relaxation (D2) is a certified upper bound with no learning,
   and is good on seen edits** (by-medium R² 0.67). Its duals say almost nothing about
   unseen removals: 3.6% of removal directions have a non-zero slope (2026-12-18).
   **cobra/GLPK reduced costs are 2× the true bound dual**; derive them from the
   metabolite duals or halve them.
   **`min(C, D2 + addition + knockout tangents)` is the best predictor so far**:
   by-medium 0.996, leave-reaction-out 0.997, pure unseen 0.9999, for one LP per
   candidate reaction. It works by **composing per-reaction LPs, not by transfer**:
   with no LP on a held reaction the gain is nil. The pure-unseen lethal rows it fixed
   are three individually essential reactions.
11. **Synthetic lethality is almost absent and topological here** (2026-12-18). 8 of
   2487 lethal label rows lack an essential reaction. Over all pairs of the 51
   never-essential candidates, 2 of 1275 are lethal, both thymidylate supply, and both
   are caught by reachability. D2 catches neither, and its k = 2 composition equals the
   min of single knockouts. **M19's "all lethal rows are synthetic lethality" is
   retracted.** The multi-edit task decomposes into exact single-edit LPs plus
   reachability. D2's remaining value is transfer across media.
   **Confirmed on a random 200 of the 853 reactions:** 0.068% of pairs are synthetic
   lethal, 8/11 topological, and min of singles gives R² 0.9993. k > 1 is a sparse
   enumeration problem (MCS, D1), not a regression.
12. **D2 amortises edit screens across media** (2026-12-18). With the unedited LP at a
   new medium plus tangents from solved media, it predicts all 83 single edits there,
   valid as an upper bound on every row. Clipped with ratio transfer: R² ≥ 0.992 at 40
   media on 2 organisms and on in-distribution, deficient and drawdown media. The media
   needed vary by organism (median 0.997 at 5 on AAXE02, 0.87 on CP009913.1; the first
   "5 media suffice" was a lucky draw, retracted). Weak spot: helpful additions on
   drawn-down media, where only the uncertified ratio is tight.
10. **Limits that apply everywhere above:** mostly one organism (`CP009913.1`); planted
   gaps are easier than real annotation gaps; priors are benchmark constants, not
   calibrated.

## Directions

### D1. Exact-structure sampler (r1 + cut-set move + enumerators)

*Motivation:* the best tool measured for posteriors over networks from binary evidence;
no learning, transfers to any organism by construction.
*State:* benchmarked (V13), lives in `~/Documents/surrogate-mgems_runs/20hm_masks/`
scripts, not in `src/`. Multi-organism runs (v13g) exist; see the 2026-12-18 log entry.
*Open:* productise into `src/cfs/sampling/`; calibrated priors and real 20HM phenotype
data (`20hm-genome-collection/gem/uncertainty-aware-reconstruction.md` §5, §7); a
convergence diagnostic that actually works at scale (2026-12-18 entry).

### D2. Concave relaxation in `z`: reactions as continuous bound scalings (new)

*Motivation:* this is the most literal "reactions as parameters" model, and it reuses
Head A's machinery. Relax presence to bound scaling, `v_r ∈ [z_r lb_r, z_r ub_r]` with
`z_r ∈ [0, 1]`. The bounds are then linear in `z`. An LP's optimal value is concave in
its right-hand side, so **`mu(u, z)` is jointly concave and non-decreasing in
`(u, z)`, and equals the true knockout/addition model at every binary `z`.** The P19
remark ("no smoothness in z") is about the binary restriction; the relaxation is smooth
in the same sense `mu(u)` is.

Consequences, if it holds up:

- Every LP already solved gives the slope in **every** reaction direction (reduced cost
  times bound), including reactions never edited in training. That is the information
  one-hot learning could not get (Known 1).
- A max-affine head over `(w, z)` seeded from label tangents is a **certified upper
  bound**, as Head A is off-distribution.
- Additions fit naturally: an absent reaction sits at `z = 0` with bounds (0, 0), and
  its reduced cost is the marginal value of opening it. That is the signal that found
  single-addition rescues at about 15x.
- It is differentiable in `z`, so gradient-based search over networks becomes possible
  (Motivation table).

*State (2026-12-18):* first check run (log). The bound is valid on every test row and
by-medium R² is 0.67. On unseen edits it reduces to reachability plus "no change" for
removals, and additions overshoot from the ±1000 scale. Kept as the certified upper
envelope. (a), (b), knockout tangents and (c) are run (log). The
reference is `min(C, D2 + addition + knockout tangents)`; (c) is not adopted (it loses
the certificate for no gain after the clip). The synthetic-lethal test found D2 does
not compose beyond min-of-singles, and synthetic lethality is rare and topological
(log). The open use of D2 is transfer across media.

*The hazard, known before starting:* a present reaction carrying flux strictly inside
its bounds has zero reduced cost and can still be essential (attempt-4 note). With
default bounds of ±1000, almost every internal reaction is interior. So the
relaxation's kink sits near `z_r ≈ |v_r|/1000`, a near-step close to 0. That is the
`u*` ramp problem again, and `W_CAP` says a clip/rescale is a modelling choice. Likely
remedies to test: a per-reaction capacity scale (as `_kink_scale` is per metabolite),
and tangents taken at interior `z` (the thin-shell labels already give those).

### D3. Subgraph factorisation (option C)

*Motivation:* the one learned representation that transfers (Known 4). It is
mechanistic (precursor capacities), and it is a min, which is the same structure as
Head A.
*State:* paired capacities, computed gate (recall 0.775: 22% of lethal rows are
stoichiometric, not reachability). Within-state ranking near chance, so it has no role
in D1's proposal with binary data.
*Where it might come back:* quantitative phenotype likelihoods, and multi-edit ranking
among topologically valid completions (thin evidence, 5 states).

### D4. Community-context edits

*Motivation:* the one setting where a surrogate beats exact FBA outright, and the
original project's composition machinery (§8) is built for it.
*State:* nothing done. Needs D2 or D3 to give `mu(u, z)` per member; `z` is constant
along a trajectory, so §8.1 composition is unchanged.

### D5. Learned / amortised proposals (GNN, GFlowNet, adaptive MCMC)

*Parked* until D1 on real data shows where exact structure falls short. Training on the
states the chain actually visits addresses the distribution-shift concern in §17.8.

### Dropped (reason, pointer)

- One-hot masked Head A as a predictor: cannot transfer (Known 1–2; M20).
- A' structural descriptors in the max-affine head: these extrapolate without bound
  off-manifold (§17.5).
- Reach arm in the proposal: equal per LP to r1, 10–30x the cost (§17.15).
- Swap move and completion-set move: no gain (§17.17, §17.18).
- Learned per-reaction dual constraints (option B as first written): a learned
  constraint has one-hot's transfer problem. D2 is the computed version.

---

## Log

Condensed history first; full detail in the design spec.

**2026-10-29 — masked Head A (§14 option A) built and trained (M18–M20).** Invariants
hold; held-out edit accuracy fails, near the "edit does nothing" baseline. Label
sampling took four attempts to get informative rows (P18: random masks are mostly no-op
or lethal). *Decision:* stop tuning the model; ask what to model instead.

**2026-10-29 — §17.1–§17.5.** One-hot cannot transfer; local features stop at
lethality; growth = min over precursor capacities. *Decision:* option C, with D (GNN)
as backup.

**2026-10-30 — C rebuilt, then evaluated as a guide (§17.7–§17.11).** Positive transfer
(0.61 pure unseen) with paired targets, but within-state ranking is near chance, while
the state's own LP is near exact for removals. *Decision (§17.12):* the
surrogate-of-`mu` thread is rescoped; build the exact-structure sampler (R1), then
topological enumeration (R2).

**2026-10-30 to 11-02 — V13 sampler (§17.13–§17.18).** r1 beats uniform on wall-clock
once moved to HiGHS; cut-set move helps top-down k = 2; completion move does not help.
*Decision:* productise the sampler, then real data.

**2026-12-18 — switched to this research-plan format.** Milestones and gates are
retired for this thread. Reason: the §14–§17 gates assumed the predictor role and had
to be reinterpreted repeatedly as the role changed. *Also:* the user wants the
reaction-parameterised **model** developed, not only the sampler. That is what D2 and
D4 are for.

**2026-12-18 — read the unrecorded v13g runs (§17.16 step 4: is draft-vs-full
agreement a convergence diagnostic?).** Four organisms (`CP000139.1`, `CP009913.1`,
`CR626927.1`, `GCA_000164675.2`), runs of 2026-11-02, analysed with
`20hm_masks/v13g_converge.py` (no solves). "Bad" = the two-start estimate's max marginal
error > 0.05; flag = disagreement `D > tau`.

| protocol, 20k LPs | bad / n | recall at tau = 0.05 / 0.1 | false-flag rate at 0.05 | worst missed error (its D) |
| --- | --- | --- | --- | --- |
| one chain per start | 166 / 601 | 0.27 / 0.08 | 0.16 | 0.205 (0.043) |
| 5 chains per start, pooled | 9 / 122 | 0.00 / 0.00 | 0.01 | 0.103 (0.021) |

- **Agreement between starts does not certify a chain.** At 20k LPs pooled, all 9 bad
  cases sit at D ≤ ~0.02. The chains agree with each other and are wrong together, so
  they share a mixing trap that neither start escapes. §17.16 step 4's proposed
  reference protocol (accept long chains when the starts agree) is therefore **not
  safe** as written.
- Pooling 5 chains cuts the bad share from 28% to 7%. That is the cheaper lever, but
  it is not a certificate either.
- By arm (pooled, 20k): bad cases are uniform 4/45, r1 4/38, r1cut **1/39**.
- **Uncertified n = 400 tasks:** median D at 20k is 0.03–0.04, max 0.06–0.16, so those
  marginals are not settled at this budget.
- `v13h_*` (same day, 2 of 4 organisms written; the `CR626927.1` run left a log but no
  json) has no write-up and no analysis script names it. Its purpose is unrecorded; I'm
  treating it as a rerun until shown otherwise.

*Follows:* D1 needs a different diagnostic before n = 400 numbers can be quoted. The
candidates are tempering/swap chains (they escape traps rather than detect them), or
certified references on more tasks.

**2026-12-18 — D2 first check: the relaxation's tangent model is a certified bound and
learns nothing about unseen removals.** `20hm_masks/d2_relaxation.py` →
`d2_relaxation.json`, 20 s. Setup:

- The 564 unique labelled states of the three M20/§17 roots (4512 rows) were re-solved,
  plus each medium's unedited control. They match the labels to 5e-8.
- Cut model: `min_j [mu_j + y_ub_j·(ub - ub_j) - y_lb_j·(lb - lb_j)]` over the
  training states' full bound duals, exchanges and internal reactions together.
- Rows and splits are M20's (`train_masked.splits`, seed 0), so the "edit does nothing"
  baselines reproduce exactly.

*Trap found first:* **cobra/GLPK `reduced_costs` are exactly 2× `c − Sᵀy`** on every
non-zero entry, for internal reactions as well as exchanges. With the raw values only
39–51% of predictions were upper bounds. Halved, 100% are. The stored `reduced_cost`
column in `labels_masks4/5` carries the same 2× factor.

| R² against `mu` | by medium | leave-reaction-out | pure unseen | valid (`mu_hat >= mu`) |
| --- | --- | --- | --- | --- |
| edit does nothing (baseline) | 0.103 | −0.622 | −0.603 | — |
| D2 cut model, train tangents | **0.665** | −0.240 | −0.621 | **1.000** |
| + unedited controls as tangents | 0.672 | −0.230 | −0.610 | 1.000 |
| + C's computed reachability gate | 0.665 | **0.372** | **0.539** | 1.000 |
| *reference:* masked Head A, best (M20) | 0.375 | −0.212 | −0.741 | no |
| *reference:* C, paired + computed gate (§17.9) | 0.724 | 0.713 | 0.610 | no |

Against what was stated in advance:

1. **Valid upper bound: confirmed**, on every test row of every split, with no learning
   and no repair. It is the only model in this thread with that property.
2. **Seen edits: good.** By-medium 0.67 is close to C's paired 0.72 and the forest's
   0.69, and well above the masked head's 0.38. The noop class is exact (R² 1.000).
3. **Unseen removals: over-predicted, as predicted, and more completely than
   expected.** Only **3.6%** of (state, removal candidate) directions carry a non-zero
   reduced cost, so a held-out removal almost always reads "no change". 90% of
   pure-unseen lethal rows are over-predicted. The gate fixes most of that (74% then
   predicted dead), and that is the entire leave-reaction-out gain: the gated model is
   reachability plus "no change".
4. **Additions: informative in direction, useless in size.** 25.6% of addition
   directions carry a slope, but it is extrapolated across the full universe bound
   (`rc · 1000`) while the true function kinks almost immediately. Helpful-row R² is
   −50 (by medium) and −551 (leave-reaction-out). This is the `u*`-ramp / `W_CAP`
   problem on the `z` axis, as warned. Here it is a scale problem, not a validity one.
5. Partial removals on the pure-unseen split score R² 0.996 against a −1.15 baseline,
   but n = 32. Noted, not relied on.

*What it means:* the relaxation is the right model **class** for "reactions as
parameters". It is concave and certified, it is exact at every solved state, and it is
differentiable in `z`. But one LP's duals contain almost no information about removing
a reaction that carries flux below its bounds. §17.10's zero-flux theorem is the
removal information a state carries, not its reduced costs. So, as on the medium axis,
the binding constraint is **where the tangents are taken**: tangents at `z = 1` say
nothing about `z_r = 0` for an unseen `r`. A learned head in this class (max-affine
over `(w, z)`, seeded from tangents) would inherit that unless something supplies
slope information away from `z = 1`.

*Decision:* D2 is kept as the certified **upper envelope**, not as a standalone
predictor of unseen edits. Candidate next steps, cheapest first:

- **(a) `min(C, D2)`.** C is a decent estimate but can over-predict, and D2 is a valid
  bound. Clipping C by D2 can only reduce over-prediction and costs nothing beyond the
  two models. It needs C's per-row predictions, which `run_option_c.py` does not save.
- **(b) Additions on the far side of the kink.** One LP per addition with it switched
  on gives the tangent at `z_r = 1` and caps the `rc · 1000` overshoot. In a sampler
  that LP is the proposal's own acceptance solve, so it is not extra cost there.
- **(c) A per-reaction `z` scale** (the `_kink_scale` analogue): scale bounds by the
  flux the reaction actually needs rather than ±1000, so the kink sits near `z = 1`.
  This fixes additions' scale. It does not create slopes for interior removals.

**2026-12-18 — D2 (a): clip option C by the D2 envelope, `min(C, D2)`.** *Why:* D2
is a valid bound everywhere and C is the best estimator but over-predicts (16–17% of
test rows by more than 5% of the spread). The min can only remove over-prediction.
*What would change the plan:* a gain on pure-unseen rows would make D2 a working
component of the predictor rather than a diagnostic; no gain would leave it as a ceiling.

No solves. `run_option_c.py` now writes `<out>.preds.npz` (re-run as `option_c5.json`;
it reproduces §17.9 to four decimals), `d2_relaxation.py` writes `.preds.npz`, and
`d2_clip.py` combines them after asserting both scripts use identical row orders and
test masks. D2 arm: `train+ctrl`, ungated. Violations are at most 1.9e-6, which is
float dust, so the bound holds on 100% of rows.

| R² against `mu` | by-medium | leave-reaction-out | pure unseen |
| --- | --- | --- | --- |
| C, paired + gate (§17.9) | 0.724 | 0.713 | 0.610 |
| D2 envelope | 0.672 | −0.230 | −0.610 |
| **`min(C, D2)`** | **0.996** | **0.842** | **0.626** |
| share of rows where D2 binds | 27% | 26% | 14% |

By class (MAE, C → min):

| class | by-medium | leave-reaction-out | pure unseen |
| --- | --- | --- | --- |
| lethal | 3.04 → **0.00** (n=520) | 1.34 → 0.84 (n=1448) | 1.60 → 1.60 (n=400) |
| partial | 0.21 → 0.20 | 1.47 → **0.92**, R² 0.75 → 0.89 | 2.56 → **0.24**, R² 0.56 → **0.996** (n=32) |
| helpful, no-op | unchanged | unchanged | unchanged |

1. **The two models fail in complementary places.** C's residual is dominated by the
   lethal rows its reachability gate misses (recall 0.775, so these rows are
   stoichiometric lethality). Where an edit or its reactions were seen in training,
   D2's tangents put those rows at exactly zero. By-medium, every lethal row is fixed.
2. **D2 fixes C's over-predicted partial removals on unseen reactions**: pure-unseen
   partial R² 0.56 → 0.996. This is what the D2 log entry would predict, since D2 is
   exact on partial removals on pure rows (0.996 alone). Only n=32.
3. **It does not touch what D2 cannot see.** Pure-unseen lethal rows are unchanged:
   no tangent has a slope on an unseen removal, as in the 3.6% figure. Helpful rows are
   unchanged because D2's addition slopes overshoot and never bind. The headline 0.996
   by-medium is mostly lethal rows, which dominate R²; read the per-class table.

*Decision:* `min(C, D2)` becomes the reference predictor for `mu(u, z)` on this
organism. It costs nothing beyond the two models, and the clip cannot make any row
worse. The remaining errors are now two named gaps: **unseen stoichiometric lethality**
(400 pure rows, neither model) and **additions** (D2 too loose, C weak). (b) is aimed
at the second gap: an addition-on tangent would let D2 bind on helpful rows. Nothing
here addresses the first; it needs either a stoichiometric gate stronger than
reachability (an LP per row costs as much as the truth) or a slope away from `z = 1`.

**2026-12-18 — D2 (b): addition-on tangents.** *Why:* D2 extrapolates each
addition's z = 0 slope out to the full bound, so its helpful-row R² was −49 / −548.
A tangent taken with the addition switched on is still a supporting hyperplane of the
same concave function, so adding it keeps the bound certified. *What would change the
plan:* if helpful rows were still unusable, additions would need (c), the per-reaction
scale. If they became usable, D2 binds on helpful rows and `min(C, D2)` improves there.

`d2_addon.py` solves one FBA per (training state, candidate addition absent from that
state): 12 715 LPs over 564 states × 23 additions, 30 s with 10 workers, cached in
`addon_tangents.npz`. The tangents are never taken at a test medium, because there a
single-addition tangent would be the label of a single-edit row. A strict arm drops
every tangent of a held-out addition (3 of the 12 held reactions are additions). It is
**bit-identical** to the full arm: those tangents (about 550 each) never bind on a test
row, and the cap comes from tangents of *other* additions. So no information leaks,
and the strict and sampler settings agree.

| R² | by-medium | leave-reaction-out | pure unseen |
| --- | --- | --- | --- |
| D2 envelope (`train+ctrl`) | 0.672 | −0.230 | −0.610 |
| D2 + addition tangents | **0.967** | **0.219** | −0.524 |
| — helpful rows | −49.2 → −3.1 | −548 → −41.6 | −8686 → **−0.22** |
| — partial rows | −1.15 → 0.55 | −6.95 → 0.51 | 0.996 → 0.996 |
| `min(C, D2)`, before → after | 0.996 → 0.996 | **0.842 → 0.854** | 0.626 → 0.626 |
| — helpful, clipped | 0.279 → 0.279 | **−0.011 → 0.923** | 0.568 → 0.568 |
| — partial, clipped | 0.995 → 0.995 | 0.889 → **0.951** | 0.996 → 0.996 |

Validity stays at 100% in every arm.

1. **The overshoot shrinks by 13–40,000x but is not gone on D2 alone.** Helpful rows
   are mostly multi-edits, so a tangent with *one* addition on still prices the
   others linearly. Pairwise addition-on tangents would tighten that further, at
   C(23, 2) LPs per state. Not run.
2. **Clipped with C, it fixes C's helpful rows on the reaction-held-out split**
   (R² −0.01 → 0.92, MAE 0.39 → 0.14) and tightens partial rows (0.89 → 0.95).
   By-medium was already saturated. On pure-unseen rows D2 is still looser than C on
   helpful rows (n=16), so nothing changes there.
3. **The extra tangents also tighten removals** (by-medium partial −1.15 → 0.55). A
   tangent at a different vertex prices interior reactions differently. This is the
   "slope information away from z = 1" the D2 entry asked for, obtained here only as
   a side effect.

*Decision:* addition-on tangents are kept in D2. They cost one LP per (state,
addition), and in a sampler that LP is the acceptance solve. The reference predictor
is now `min(C, D2 + addition tangents)`: by-medium 0.996, reaction-held-out 0.854,
pure unseen 0.626. The one large error left is **unseen stoichiometric lethality**
(pure lethal MAE 1.60, n=400, unchanged by every D2 arm). (c) now has a weaker case,
since (b) already made additions usable after the clip. Point 3 suggests a cheaper
probe for removals: **knockout-on tangents**, one LP per (training state, removal
candidate). That would hand D2 a slope at `z_r = 0` for unseen removals, which is
exactly the missing information. Its leakage control is the same strict arm as here.

**2026-12-18 — D2: knockout-on tangents (one LP per state × removal).** *Why:* the
z = 1 tangents carry no slope for an unseen removal, which is the last large error.
A tangent taken with the reaction knocked out supplies that slope and keeps the bound
certified. *What would change the plan:* a gain in the strict arm (no LP ever touches
a held reaction) would mean slopes transfer between reactions. A gain only in the full
arm would mean per-reaction compute replaces transfer, and the question becomes how
few LPs are needed.

`d2_addon.py ko`: 32 639 LPs (564 states × 60 removal candidates), 49 s.
**`solve_state` now carries a 20 s GLPK timeout.** The first attempt hung for over
10 min on one cycling LP, the same trap as in CLAUDE.md. A timed-out tangent is dropped,
which can only loosen the bound.

| R² | by-medium | leave-reaction-out | pure unseen |
| --- | --- | --- | --- |
| D2 `train+ctrl` | 0.672 | −0.230 | −0.610 |
| + ko tangents, strict (no held reaction) | — | −0.102 | **−0.610** |
| + ko tangents, ≤1 state per reaction | — | 0.329 | 0.273 |
| + ko tangents, ≤3 states per reaction | — | 0.600 | **0.915** |
| + ko tangents, all | 0.760 | 0.672 | 0.915 |
| **`min(C, D2+add, D2+ko)`**, ≤1 state | — | **0.997** | **0.9999** |
| **`min(C, D2+add, D2+ko)`**, all | **0.996** | **0.997** | **1.000** |

Validity is 100% in every D2 arm. Pure-unseen lethal rows predicted dead: 0.10 → 1.00
(0.74 at one state per reaction, 1.00 after the clip).

1. **No transfer: the strict arm is the baseline.** The whole gain comes from LPs that
   knock out the held reaction itself. So D2 supplies no free information about an
   unseen reaction; it supplies a certified way to **compose** per-reaction LPs.
2. **It is cheap: one LP per reaction is enough after the clip.** C plus a single
   knockout tangent per candidate reaction (60 LPs here, plus 23 addition LPs for (b))
   gives 0.997 / 0.9999.
3. **Read the gap it closed honestly.** The 400 pure-unseen lethal rows are 344 single
   edits and 56 double or triple edits, and **every one involves PPA, CA2abc or
   AMMQLT8**, three individually essential reactions. So the "unseen stoichiometric
   lethality" named in the D2 (a) entry was **single-reaction essentiality**, which a
   single-knockout FBA answers in milliseconds (§15.2). Synthetic lethality on unseen
   reactions is **not tested** by this split, which has three essential reactions and
   no unseen synthetic pair. The held-out set is 12 reactions; one draw.

*Decision:* the reference predictor is now
**`min(C, D2 + addition tangents + knockout tangents)`**, at a cost of one LP per
candidate reaction (at one training state) plus the usual per-state solves. What this
thread delivers is therefore not a surrogate that knows unseen reactions. It is a
**certified composition of single-edit LPs into multi-edit, multi-medium predictions**.
That is the defensible "reactions as parameters" result: k > 1, varying media, never
over-predicting through the D2 half. The next evaluation has to separate composition
from single-edit lookup. It needs a split whose held-out lethal rows are **synthetic
only**: every held reaction individually non-essential at every training state.

**2026-12-18 — D2 (c): a per-reaction scale, as capped bounds.** *Why:* the
addition overshoot is the ±1000 bound. Scaling `z` alone does nothing to the cut model,
because tangents are affine in the bounds and queries are binary. So (c) caps each
maskable reaction at `k × max(|v_r| over training states, 1)` in the LP itself, and
"on" then means the flux the reaction needs. The capped LP equals the real one only
where the cap does not bind at the test state, so **validity is measured, not
inherited**. *What would change the plan:* if it matched (b) while staying valid, it
would be a free substitute with no extra LPs.

`d2_scale.py`, k ∈ {1, 1.5, 3, 10}, 38 s, scales from training states only.

| | by-medium R² / valid | leave-reaction-out R² / valid | pure unseen | clipped with C (LRO) |
| --- | --- | --- | --- | --- |
| uncapped | 0.666 / 1.000 | −0.246 / 1.000 | −0.610 | 0.842 |
| k = 1 | **0.986** / 0.982 | 0.230 / 0.974 | −0.524 | 0.854 |
| k = 3 | 0.985 / 0.991 | 0.228 / 0.974 | −0.524 | 0.854 |
| k = 10 | 0.984 / 0.991 | 0.185 / **1.000** | −0.524 | 0.852 |
| for comparison: (b) addition tangents | 0.967 / 1.000 | 0.219 / 1.000 | −0.524 | 0.854 |

1. **On D2 alone, (c) matches or beats (b) with no extra LPs.** LRO helpful R² goes
   −548 → −0.11 at k = 1.
2. **But it gives up the certificate.** The cap changes the truth at 1–7% of test
   states (where the test medium needs more flux than any training state used), and
   1–3% of rows become invalid. k = 10 happens to stay valid on this split; that is not
   a guarantee.
3. **Clipped with C it adds nothing over (b)**: 0.854 in both, and pure unseen is
   unchanged.
4. Uncapped re-solves in a worker pool give by-medium 0.666 against 0.672 serially.
   This is degenerate-dual noise: an alternative optimal dual gives a different, still
   valid, tangent. Read D2 differences below ~0.01 as noise.

*Decision:* (c) is **not adopted**. (b) gives the same clipped result and keeps the
certificate. Keep (c) in mind only where the extra addition LPs are unaffordable and a
small invalid rate is acceptable.

**2026-12-18 — the synthetic-lethal test: there is almost none, and D2 does not
compose it.** *Why:* the knockout-tangent entry showed the pure-unseen lethal rows
were three essential reactions. The question left was whether `min(C, D2 + singles)`
**composes** single-edit LPs into multi-edit answers, or only looks them up. *What
would change the plan:* if D2 predicted synthetic lethals from exact single-knockout
LPs, composition would be a real capability and worth building on. If not, the
multi-edit task reduces to cheaper exact pieces.

**Step 1: essentiality (`essentiality.py`, 34k LPs, no timeouts).** Each removal
candidate was knocked out alone on the unedited network (additions off) at all 564
media. **9 of 60 are essential at every medium, 51 at none**, with nothing in between.
**Of the 2487 lethal label rows, only 8 contain no essential reaction**: one edit set
at one state, repeated over α.

> **Retraction (M19 attempt 3, CLAUDE.md and spec §15/§16).** "0 of 464 lethal rows
> are single-edit, i.e. all of them are synthetic lethality ... intractable for
> exhaustive FBA" is wrong. Those rows are multi-edits that **contain an individually
> essential reaction**, and a single-knockout screen already answers them. The
> "52% / 91% non-redundant" shares counted them as combinatorial. Their combinatorial
> part is essentially nil: 8 of 2487 rows here.

**Step 2: an LP-built pair test (`syn_pairs.py`).** All 1275 pairs of the 51
never-essential removals × 40 sampled media = 51 000 queries, with single knockouts
and the unedited LP at each medium as tangents.

| arm (tangents) | valid | R² | lethal recall | MAE, epistatic non-lethal (n=578) |
| --- | --- | --- | --- | --- |
| baseline: unedited mu | — | 0.927 | — | — |
| **baseline: min of the two single knockouts** | — | **0.996** | 0 | **0.599** |
| D2, unedited LP at m only | 1.000 | 0.944 | 0 | 3.919 |
| D2 + the pair's own single knockouts at m | 1.000 | 0.996 | **0** | 0.593 |
| D2 + all single knockouts at m | 1.000 | 0.996 | 0 | 0.593 |
| D2, other media only (no LP at m) | 1.000 | 0.982 | 0 | 1.205 |
| any arm + C's reachability gate | | | **1.000** | |

1. **Synthetic lethality is rare: 2 of 1275 pairs (0.16%)**, THYMt+TMDS3 and
   TMDPP+TMDS3. Both are thymidylate supply (synthesis vs uptake/salvage), lethal at
   all 40 media.
2. **Both are topological.** C's reachability gate catches both, with no false deaths
   on 360 sampled non-lethal pairs.
3. **D2 catches neither, in any arm.** With TMDS3 knocked out, THYMt becomes
   essential but carries interior flux, so its reduced cost is zero. That is the hazard
   recorded under D2 before any of this started, now observed on the one case that
   mattered.
4. **D2's composition equals the min of the singles** (R² 0.996 both; epistatic MAE
   0.593 vs 0.599). A min of tangents taken at the single knockouts reads back each
   single's value and adds almost nothing. What it does add without any LP at the test
   medium (other-media arm, 0.982) is **transfer across media**, the same thing Head A
   does for `u`.

*Decision.* For this organism and candidate set, the multi-edit question decomposes
into **single-knockout essentiality + reachability + min of single-edit effects**.
All three are exact or near-exact and cheap: one LP per reaction per medium, plus an
LP-free expansion. Neither D2 nor any learned `mu(u, z)` is needed for k > 1 *here*,
and the motivation "k > 1 is intractable for FBA" (§15, M19) does not hold on this
data. What D2 still offers is a **certified envelope that transfers across media**:
it predicts a state from tangents at other media, which is where `min(C, D2)` earned
its keep. That points this thread at **edit × medium**, not edit × edit.

Limits: one organism; pairs only, not triples; candidates selected by the live/anchored
screen (60 reactions, of which 9 essential), not a random draw of the 853; additions
off. A broader probe would be pairs over a random 200 of the 853 reactions, about
20k pairs × a few media: an hour at most. That would show whether 0.16% (and
"topological") holds beyond the screened set.

**2026-12-18 — random-reaction pair screen: synthetic lethality is a needle, not a
surface.** *Why:* the previous entry's 0.16% came from the screened 60 candidates,
which were picked for being live. *What would change the plan:* a rate well above
0.1%, or mostly non-topological lethals, would put a learned k > 1 model back on the
table. A rate this low makes k > 1 a search problem, not a regression.

`syn_random.py`: a random 200 of the 853 base reactions (seed 1), 5 growing media,
unedited network, mu only. 81 450 pair queries, no timeouts, about 15 min.

| | random 200 | screened 60 (previous entry) |
| --- | --- | --- |
| essential at ≥1 medium | 19 (9.5%) | 9 (15%) |
| no-op at every medium, singly | **157 (78.5%)** | — |
| synthetic-lethal pairs / pairs | **11 / 16 290 (0.068%)** | 2 / 1275 (0.16%) |
| caught by reachability | **8 of 11** | 2 of 2 |
| non-lethal epistatic queries (>1% below min of singles) | 15 / 81 450 (0.018%), median gap 10% of mu | 578 / 51 000 (1.1%) |
| R², min of singles | **0.9993** | 0.996 |

The three lethals reachability misses are **ASPCT, DHORDfum or ORPT with SUCD1**:
pyrimidine synthesis with succinate dehydrogenase. DHORDfum uses fumarate as its
electron acceptor, so this is redox or stoichiometric coupling, not topology. All three
are lethal at **2 of 5 media**, so medium-dependent. The topological ones (ADPDS/ADPTA
+ SDPDS, DXPS + TMDPK, ENO + galactose transport, NDPK5/RNDR2 + RNTR2, 4HBAt + TMDPK
excepted) are lethal at all 5.

1. **Extrapolated to the whole model:** about 300k non-essential pairs × 0.068% ≈ 200
   synthetic-lethal pairs, about 50 of them non-topological. That is a sparse set to
   **enumerate**, not a function to learn. Pair-exhaustive FBA is about 300k LPs per
   medium (minutes at ~3.5 ms each), so it is tractable. Triples (~10⁸) are not, and
   that is the one place k > 1 is genuinely hard.
2. **The right tool for that residual already exists:** D1's support-branching
   minimal-cut-set enumerator (§17.17) finds exactly these sets at a state, at
   4–264 LPs instead of brute force. It has not been checked against this list; that
   is a cheap validation.
3. **The screened candidate set over-states everything** (2.4× the lethal rate, 60×
   the epistasis), because it was chosen for being live. Use random reactions when
   quoting rates.

*Decision:* for `mu(u, z)` at k > 1, **min of single-edit effects + reachability +
an MCS enumerator for the residual** is the model. No learned component is
motivated by this data. The thread's remaining modelling question is **edit ×
medium**: predicting an edit's effect at a medium where it was not solved. That
question is next (D2 transfer).

**2026-12-18 — D2 transfer across media (edit × medium).** *Why:* the last two
entries left D2 one distinct use: predicting an edit's effect at a medium where that
edit was not solved. *What would change the plan:* if a few training media plus one LP
at the new medium made D2 tight, D2 becomes an amortiser (1 LP per medium instead of
one per edit). If it needed most media, the plan should drop it.

`edit_medium.py`: 60 growing media (20 test, 40 training pool, seed 2) × the 83
candidate edits (60 removals, 23 additions) on the unedited network, all solved, so
the truth is exact (5040 LPs, 0 failed). Test classes: 180 lethal (9 essential
reactions × 20 media), 392 partial, 196 helpful, 892 no-op.

| n training media | D2, no LP at test medium | **D2 + unedited LP at test medium** | ratio transfer | **min(ratio, D2+ctrl)** |
| --- | --- | --- | --- | --- |
| 1 | R² −537 | 0.822, exact 81% | 0.979 | 0.984 |
| 5 | 0.321 | **0.9991, exact 90%** | 0.999 | 0.999 |
| 10 | 0.842 | 0.9993, exact 94% | 0.994 | 0.9997 |
| 40 | 0.998 | 0.9993, exact 94% | 0.979 | **0.9999, exact 99%** |
| (edit does nothing) | | | | 0.717 |

"Exact" means within 1% of the unedited mu. D2 is valid on 100% of rows in every arm.
Ratio transfer is `mu_ctrl(test) × median_train(mu_e / mu_ctrl)`. It is valid on only
64–88% of rows, and it is non-monotone in n: partial R² is 0.99 at n=5 and −0.17 at
n=40, because a removal that is a no-op on most media gets a median ratio of 1.

1. **One LP at the new medium plus about 5 solved media makes D2 near-exact** on
   removals (partial R² 0.99, lethal recall 1.00, no-op 0.9998). Without the test-medium
   LP it needs about 20 media.
2. **The pattern from `min(C, D2)` repeats.** D2 is tight on removals and loose on
   additions (helpful R² −0.35 to −0.73, though the absolute error is under 1% of mu).
   The cheap estimator is the opposite: helpful 0.99, but it misses medium-dependent
   partials. The clipped combination is best on every class.
3. **Read the scale honestly.** Partial and helpful effects here are small (median
   |effect| about 0.25% of mu), and every lethal edit is an essential reaction lethal on
   all media. The media come from the label design, so this measures transfer *within*
   the design distribution, where these edits' effects barely depend on the medium.
   The test that would matter is **media far from the training ones** (deficient or
   community-regime media, where additions rescue and essentiality can switch).
   Not run.

*Decision:* D2 is kept as a **certified edit-effect amortiser across media**.
`min(ratio, D2 + addition/knockout tangents + one unedited LP at the query medium)`
reproduces the full edit screen at a new medium to R² 0.9999 for 1 LP instead of 83.
That is the concrete, defensible output of "reactions as parameters" on this organism.
Before promoting it further, it needs the out-of-distribution media test above, and
one more organism.

### 2026-12-18 — Out-of-distribution transfer and cut-set enumeration (candidates 1 and 2)

**Out-of-distribution media** (`edit_ood.py`; the training media are always the in-distribution pool; 5 training-pool permutations). R² is the median over the permutations. "+ctrl" means one unedited LP at the test medium. "min" means min(ratio, D2+ctrl).

| test set | n | D2+ctrl | ratio | min | ratio valid |
| --- | --- | --- | --- | --- | --- |
| in-distribution | 5 / 40 | 0.872 / 1.000 | 0.983 / 0.983 | 0.992 / 1.000 | 0.92 |
| deficient (3-6 nutrients dropped) | 5 / 40 | 0.869 / 0.988 | 0.973 / 0.973 | 0.987 / 0.996 | 0.90 |
| true-LP drawdown, 0.05 < mu/mu0 < 0.9 | 5 / 40 | 0.874 / 0.957 | 0.952 / 0.952 | 0.974 / 0.992 | 0.95 |

1. **Transfer survives out-of-distribution media.** Deficient media lose about 0.01 and drawdown media about 0.04 for D2+ctrl at n = 40. The clipped estimator stays at 0.99 or above.
2. **D2 stays a valid bound everywhere**, up to solver tolerance: the largest violation is 1.2e-6 absolute, on rows whose truth is about 1e-9.
3. **Retraction: "about 5 training media suffice".** The edit × medium entry's R² of 0.9991 at n = 5 was one lucky draw. Over 5 permutations the median is **0.87** (range 0.84-1.00), so it takes about 20 media to reach 0.9999. D2 is loose on helpful additions (median error about 60% of mu at n = 5), and ratio is what covers them.
4. **The drawdown states are not reproducible run to run.** GLPK returns alternate optimal flux vectors, so the trajectories differ (108 against 149 states in the window). One draw happened to contain no edit effects at all.

**Cut-set enumeration on the 11 synthetic-lethal pairs** (`mcs_check.py`; support branching as in §17.17, pool = the random 200, minimal cut sets of size ≤ 2 per medium). It recovers **every lethal pair at every medium where it is lethal**: 11/11 at media 0-1 and 8/8 at media 2-4 (the SUCD1 pairs are not lethal there). It finds no false pairs, and its singly-essential sets match the brute-force screen exactly. Cost: **1,046-1,227 LPs per medium against 16,490 for brute force (about 14x fewer)**. It also finds 4-5 cut pairs per medium that involve reactions essential at some other medium, which the brute-force screen excluded. So the k > 1 residual has an exact, affordable enumerator.

**Second organism (candidate 3): AAXE02 reproduces both results.** Candidate edits were built with the CP009913.1 pipeline (`make_mask_candidates3.py`): 60 removals (48 partial / 9 lethal / 3 no-op) and 34 of 62 targeted additions helpful. Media are AAXE02's 20hm_probe design media, chosen with `ORG=AAXE02` via `org_env.py`. Outputs are in `20hm_masks/org2/`.

| test set | D2+ctrl, n = 5 / 40 | ratio, n = 40 (valid) | min, n = 40 | D2 max violation |
| --- | --- | --- | --- | --- |
| in-distribution | 0.997 / 0.9999 | 0.995 (0.66) | 0.998 | 3.2e-6 |
| deficient | 0.992 / 0.9997 | 0.990 (0.70) | 0.998 | 3.2e-6 |
| drawdown | 0.965 / 0.969 | 0.996 (0.67) | 0.997 | 1.3e-6 |

R² values are medians over 5 training-pool permutations.

1. **D2 is a valid bound on the second organism too**, up to solver dust.
2. **On AAXE02, D2+ctrl is near-exact from n = 5** (median 0.997, worst permutation 0.997), against a median of 0.87 on CP009913.1. How many training media are needed depends on the organism and the media, so it is not a constant.
3. **Drawdown helpful rows are D2's weak spot on both organisms.** D2+ctrl plateaus at 0.969 because it over-predicts helpful additions (R² -11.5 on that class, median error 22% of mu). Ratio covers these rows, so the clipped estimator reaches 0.997. Ratio alone is invalid on a third of rows on AAXE02.
4. **Synthetic lethality is even rarer on AAXE02: 0 lethal pairs among 18,336 random pairs × 5 media.** 4% of the random 200 reactions are singly essential, and 83.5% are no-ops on their own. Non-lethal epistasis occurs in 0.074% of pair queries (median 3.6% of mu). Predicting each pair as the weaker single knockout gives R² **0.9999**. Support branching gets the 8 essential singles exactly and confirms that no size-2 cut set exists, in **485-580 LPs per medium against 18,536**.

**State after the three candidates.** The certified edit amortiser `min(ratio, D2 + addition/knockout tangents + one unedited LP at the query medium)` holds on 2 organisms and on three media regimes (in-distribution, deficient, drawdown): R² of 0.992 or above everywhere at n = 40, with D2's bound never violated beyond solver tolerance. The multi-edit residual is exact single-edit LPs, plus reachability, plus support-branching cut-set enumeration. Open items:
- Drawdown and community-regime helpful rows, where only the unvalidated ratio is tight.
- Community media proper; the community trajectories are no longer on disk.
- Triples (size-3 cut sets), where enumeration cost grows.

### 2026-12-18 — End goal and usefulness ledger added

**Asked:** keep the end goal in view, because this is research and what proves useful
may differ from what is being pursued now. **Done:** added *End goal* (pillars A
construction under annotation uncertainty, B interaction potential across media, C
simulation across conditions), a *Usefulness ledger* back-filled from §14-§17 and this
log, and a rule that every log entry ends with a **Usefulness** line and that the ledger
is checked before any direction is dropped. Item 12 updated for the AAXE02 result and the
n = 5 retraction.

**Usefulness:** the ledger shows that the thread's most usable outputs so far are
by-products, not the `mu(u, z)` surrogate it set out to build: the exact enumerators,
the reachability gate, the certified edit-screen amortiser and the measured structure of
edit effects. The highest-value next step by the end goal is a join (A x B or A x C),
not a better surrogate.

### 2026-12-18 — A x B join on one community: interaction calls under annotation uncertainty

**Asked:** try the A x B join on one community. **Yardstick, set before running:** if most
draft links (≥ 90%) keep posterior probability ≥ 0.9 and no new links appear, annotation
uncertainty does not matter for interaction detection here, which is a useful negative.
Otherwise the join earns its place.

**Done** (`20hm_masks/join_axb.py`, `join_axb_epsctl.py`):
- **Community:** CP009913.1 + AAXE02.
- **A (networks):** each organism's uncertain reactions are its 60 removal candidates
  (prior present `P_REM`) plus its targeted addition pool (prior present `P_ADD`).
  Posterior given "grows to ≥ 10% of the draft's mu on 3 observed media", by rejection
  sampling with the exact LP; 30 networks per organism.
- **B (interactions):** the elastic-net solve (unique z) of each member at 30 community
  media (the same design medium id for both, union of exchanges; half have 3-6 nutrients
  dropped), equal abundance. A link is metabolite × direction × medium with
  min(secretion, uptake) > 1e-3. The draft is all candidates present, additions off.

| prior (`P_REM`, `P_ADD`) | reactions flipped vs draft | posterior mu / draft | draft links with P ≥ 0.9 / 0.5-0.9 / 0.1-0.5 / < 0.1 (of 20) | new links with P ≥ 0.1 |
| --- | --- | --- | --- | --- |
| 0.8, 0.15 (base) | ~21 | 0.62 / 0.72 | 0 / 1 / 3 / 16 | 71 |
| 0.95, 0.03 (tight) | ~5 | 0.91 / 1.00 | 0 / 2 / 18 / 0 | 59 |
| 0.8, 0 (removals only) | ~10 | 0.59 / 0.70 | 0 / 1 / 3 / 16 | 30 |
| 1.0, 0.15 (additions only) | ~9 | 1.01 / 1.01 | 3 / 17 / 0 / 0 | 30 |

**Control:** the draft's links are stable to the elastic-net weight alone (Jaccard 0.83 /
0.90 at eps 1e-2 / 1e-4 against 1e-3). The fragility comes from the network, not from
picking among degenerate optima.

1. **The yardstick fails decisively: the draft-network interaction calls are fragile.**
   Even with only ~5 reactions per organism differing from the draft and growth unchanged,
   no draft link holds in 90% of plausible networks. The flagship draft link (NH4+,
   AAXE02 → CP009913.1, active on 17/30 media) is active in about half the networks under
   the tight prior and a tenth under the base prior.
2. **The *number* of interactions is robust; *which metabolite* is exchanged is not.**
   Each network shows about 2 distinct links (draft 2, posterior median 2). Total
   interaction rate spreads widely: draft 233, tight q10-q90 2-339, base 4.5-2987.
3. **Removal uncertainty breaks existing links; addition uncertainty creates new ones.**
   Removals alone reproduce the base fragility. Additions alone keep every draft link at
   P ≥ 0.5 (NH4 0.97) but open 30 new links, e.g. histidine CP009913.1 → AAXE02 in 37% of
   networks.
4. **The join points at the reactions an interaction depends on.** Two drivers, both
   biologically readable:
   - Thymidine AAXE02 → CP009913.1 occurs exactly when CP009913.1 lacks TMDS3
     (thymidylate synthase): correlation -1.0 under the tight prior. That is
     auxotrophy-driven cross-feeding.
   - Glycerol AAXE02 → CP009913.1 tracks CP009913.1 lacking PGM (-0.90).

   Each driver is a concrete annotation to check experimentally, and it is the A-side
   experiment-design output arriving through B.

**Caveats:**
- The priors are constants, not annotation scores.
- The removal pool was *selected* for having growth effects (48 of 60 "partial"), so it
  overstates how much a random uncertain annotation matters. A real-score prior over all
  reactions is the next correction.
- Per-member FBA at fixed equal abundance, not a community solve.
- One community, 30 media, 30 samples.

**Usefulness:** high. This is the first end-goal result that is not a by-product. For
interaction detection (pillar B), a single draft network gives interaction calls that a
handful of plausible annotation changes overturn. Reporting P(link) over a network
posterior, with the driver reactions, is more honest and more informative. It also gives
pillar A an experiment-design target: which uncertain reactions decide an interaction.
Cost here: ~1,900 QPs plus ~1,000 LPs, with no surrogate needed. To scale it (more media,
communities, samples), the edit amortiser and the singles + enumeration decomposition are
the relevant tools, but z, not just mu, would need amortising.

### 2026-12-18 — D2's three open gaps: helpful additions on drawn-down media, community media, triples

**Asked:** address the gaps listed in the AAXE02 entry.

**Triples** (`mcs3.py`, `mcs3_val.py`; CP009913.1, unedited network, one medium).
Support branching extended to size 3 and validated exactly against brute force over every
pair and triple of the random 200 reactions (1.06M LPs, 7.6 min): **all 21 minimal cut sets
recovered (15 pairs, 6 triples), no extras, in 15.6k LPs (68x fewer)**. Over all 853 base
reactions: **784k LPs, 7.8 min, against ~103M for brute force (132x fewer)**. That finds 60
essential reactions, 218 minimal pairs and 619 minimal triples at that medium. Several
triples are pairs from the earlier screen with a third reaction added. For example,
ASPCT/DHORDfum/ORPT + FADRx2 + MMSAD1 echoes the SUCD1 pairs, i.e. alternative routes
for the same electron-acceptor coupling.
- *Answer:* triples are affordable exactly. LP throughput is ~2,400 per second over 10
  workers, so even brute force is minutes at 200 reactions.
- *Cost limit:* level 3 is where the node count grows (758k nodes on the full model).
  Size 4 would need a sharper branching rule.

**Helpful additions on drawn-down media, and community media** (`d2_regime.py`; three
runs: `d2_regime{,2,3}.json`).
- *States:* new true-LP batch trajectories, 40 start media. Community: CP009913.1 +
  AAXE02 sharing one pool, the "real community media" gap. Monoculture drawdowns for each
  organism.
- *Split:* trajectories split in half, so training and test states never share a
  trajectory.
- *Training arms:* `rich` (40 design media), `mix` (20 design + 20 regime-matched states
  from the training trajectories), `rich+matched_all` (40 design + up to 160 matched
  states). All arms add one unedited LP at the query state, as before.
- *Hypothesis:* D2 is loose on helpful additions because no training tangent comes from a
  state that shares the query's limitation.

| organism / test regime | arm | R² | helpful R² / median error / within 1% | partial R² |
| --- | --- | --- | --- | --- |
| AAXE02 / monoculture drawdown | rich | 0.896 | -7.6 / 29% / 0.00 | 0.83 |
| | mix | 0.996 | 0.77 / 0.0% / 0.65 | 0.96 |
| CP009913.1 / community | rich | 0.992 | -1.14 / 11% / 0.47 | 0.999 |
| | rich+matched_all | **1.000** | **1.00 / 0.0% / 1.00** | 1.000 |
| AAXE02 / community | rich | 0.943 | -2.2 / 10% / 0.00 | 0.81 |
| | rich+matched_all | 0.960 | -1.2 / 10% / 0.19 | 0.85 |

Run 3 is shown; runs 2 and 3 agree.

1. **D2 is a valid bound on true community media**: largest violation 2.8e-6 in every arm.
   On removals it transfers well for CP009913.1 (partial R² 0.999) and less well for AAXE02
   (0.81-0.85).
2. **The hypothesis holds where the training pool contains a matching limitation.**
   Regime-matched tangents take AAXE02's drawdown helpful rows from 29% median error to
   0.0%, and CP009913.1's community helpful rows from R² -1.1 to exact. This stays
   certified, unlike the ratio estimate.
3. **It fails where no training state shares the pattern: AAXE02 community helpful rows**
   stay at a 10% median error even with 160 matched states. The worst rows are
   amino-acid/peptide transporters (LEUyLAThtc, r1958, ARGLYSex, …) with true gains of
   ~0.5-0.7% and predicted gains of ~33%. D2 prices opening the transporter linearly up to
   its 1000 bound, while in truth the substrate's own scarce uptake caps the gain almost
   at once.
4. **Refuted: "one LP with all additions on bounds every single addition tightly."** It is
   valid (adding reactions only raises mu) but no tighter. Each transporter alone gains
   ~0.7%; all together import many substrates and gain ~33%, so the joint optimum is far
   above any single one.
5. **Trap: GLPK's alternate optima make the drawdown trajectories, and so the test states,
   differ run to run.** CP009913.1's monoculture test set had 330 helpful rows in run 2
   and none in run 3. Arms are paired within a run; across runs, compare only like with
   like.

**What is left of the gap:** a tight *certified* bound on a helpful addition at a state
unlike any training state. The binding constraint is the substrate's uptake at the query,
which only a tangent taken at the query with that addition on carries; that LP is the
answer itself. Two untried options:
- Group additions by the substrate they import and solve one LP per group at the query:
  a valid bound, and tight when each group has one dominant member.
- Accept the LP for helpful-addition magnitudes. There are 23-34 additions per organism,
  and D2 still certifies "this addition cannot gain more than X", which is enough to rank
  or discard candidates.

**Usefulness:**
- The triple enumerator is now **usable** for the full model at one medium (8 min). That
  makes exact synthetic-lethality sets (A: which combinations of uncertain annotations
  matter; C: robustness of simulated growth) available directly, with no learned model.
- D2 becomes **usable for removals on community media** and for additions wherever
  training covers the regime. The practical rule: include training states from the regime
  you will query (community trajectories for community work).
- Helpful-addition magnitudes in a novel regime stay a solve-it case.
- The two community trajectories files are the new "real community media" this thread
  had lost; `d2_regime.py` regenerates them in ~2 min.

### 2026-12-18 — Helpful additions in a new regime: the three remaining options

**Asked:** explore the options left by the previous entry. Same script (`d2_regime.py` →
`d2_regime4.json`), so all options are scored on the same states as each other.

1. **A closed-form substrate cap** (no LP). If an addition's extracellular substrate has no
   other active producer than its exchange, steady state forces the addition's flux
   ≤ |lb(EX)| / coefficient = Vmax·u at the query. Pricing the D2 cut there instead of at
   1000 stays valid, because the cap is implied at every feasible point. Every candidate
   addition has such a rule (23/23, 34/34).
2. **Substrate groups:** one LP per set of additions sharing an extracellular substrate,
   at the query. Valid, since mu only rises when reactions are added.
3. **Screen then solve:** use the LP-free certified bound (rich + matched + cap) to skip
   additions that provably cannot gain more than τ, solve the rest. Also branch and bound
   to certify the best addition per state.

| test | helpful R²: D2 / + cap / + group | rows to solve at τ = 1% (truly above) | at τ = 0.1% | LPs to certify the best addition (median) |
| --- | --- | --- | --- | --- |
| CP009913.1 community | -1.14 / -1.14 / 1.00 | 0 / 460 (0) | 315 / 460 (315) | 1 of 23 |
| AAXE02 community | -2.17 / -1.95 / 1.00 | 423 / 680 (81) | 504 / 680 (480) | 34 of 34 |
| AAXE02 monoculture drawdown | -11.9 / -10.8 / 1.00 | 186 / 680 (78) | 458 / 680 (425) | 3.5 of 34 |

The D2 and + cap columns use design-media tangents; the matched-state arm reaches 1.00
on CP009913.1 community. Validity is 1.0 everywhere; no truly-above row was skipped.

- **Substrate groups give no saving, as the structure shows.** The candidate additions
  form 23 groups out of 23 (CP009913.1) and 33 out of 34 (AAXE02), because each
  transporter carries a different amino acid. "One LP per group" is just solving each
  addition: exact, at full cost. Refuted as an amortisation.
- **The cap is valid and nearly useless, and that corrects the diagnosis.** The previous
  entry blamed the substrate's scarce uptake. In fact the gain saturates on *value*:
  importing an amino acid only saves the cost of making it, and that saving runs out once
  the biomass demand for it is met. D2 extrapolates the marginal value at zero flux
  linearly, so it overshoots whatever the supply cap. A demand-side cap is not closed-form
  (the import can also feed carbon or nitrogen catabolism), so a tight certificate needs
  an LP at the query.
- **Screen then solve works, with regime-dependent savings.** At τ = 1% the certified
  bound removes every addition (CP009913.1 community), 73% (AAXE02 drawdown) or 38%
  (AAXE02 community) of the solves. Certifying the best addition takes 1, 3.5 and 34 LPs
  respectively. At τ = 0.1% it saves little: most additions really do gain more than 0.1%.

**Conclusion:** there is no cheap *tight* certified bound for helpful-addition magnitudes
in a regime the training states don't cover. The answer is ≤ 1 LP per candidate addition
(23-34 here, milliseconds each). D2's role is the certified screen in front of it, saving
0-100% of those solves depending on how much the additions matter in that regime.

**Usefulness:** settles how to use D2 for gap-filling-style questions (A): D2 certifies
removals and discards additions that cannot matter, and the LP answers the rest. Nothing
more to chase here unless the number of candidate additions grows large (e.g. the whole
universe), where the screen's saving would scale.

### 2026-12-18 — A x C join on one community: batch growth under annotation uncertainty

**Asked:** suggest next steps, and do A x C. **Yardstick, set before running:** if the
draft's simulated outcomes (yield, composition, which nutrient runs out first) sit inside
the posterior's central 80% and keep the same dominant member in ≥ 90% of plausible
networks, annotation uncertainty does not matter much for simulation here.

**Done** (`20hm_masks/join_axc.py`): same community, prior arms and posterior
construction as the A x B join (30 networks per organism, growth evidence on 3 media).
- *Simulation:* each network pair is grown as a true-LP batch culture, both members on
  one pool, from 10 start media (half deficient).
- *Unique fluxes:* the elastic-net QP every step, so runs are reproducible; the draft run
  twice agrees to 2e-12 in log X.
- *Event-style steps:* run until the first nutrient is exhausted or a member doubles.
- *Inoculum:* 1e-6.

Two traps cost a run each:
- A step rule letting the scarcest nutrient lose only 30% per step never exhausts a trace
  ion, so 40 steps covered less than one doubling.
- An inoculum of 0.01 exhausts the design media's near-limiting ions almost at once. This
  is the inflated Vmax again (1000 mmol/gDW/h, M15): a batch inoculum must be scaled to
  the medium's capacity.

| prior | draft outcome in posterior 80% | same dominant member as draft (median over media) | CP share IQR (median) | log-yield IQR (median) | same first-exhausted nutrient (median) |
| --- | --- | --- | --- | --- | --- |
| tight (0.95, 0.03), ~5 flips | 10 / 10 media | 0.83 | 0.013 | 0.015 | 0.87 |
| base (0.8, 0.15), ~21 flips | 10 / 10 | 0.75 | 0.44 | 0.048 | 0.57 |

1. **Total community yield is robust.** IQR 0.015-0.05 in log units against yields of
   2-10. Annotation uncertainty barely moves how much biomass the medium supports.
2. **Composition is mostly robust but flips bimodally in a minority of networks.** The
   draft has AAXE02 dominating on 6 of 10 media (CP009913.1 share ~0.5%). In 17% (tight)
   to 25-30% (base) of networks CP009913.1 wins instead (q90 share 0.66-0.97). This is a
   switch, not a drift.
3. **The flips have one main driver: AAXE02 lacking glycolytic GAPD (or PGK).**
   Correlation -0.68 on every medium, and its loss slows AAXE02 enough to hand
   CP009913.1 the culture.
4. **Which nutrient runs out first is fragile:** 0.87 (tight) and 0.57 (base) agreement,
   down to 0.2 on some media. That matters because a batch endpoint turns on it.
5. **Robust where one member cannot compete:** e.g. medium 4, where AAXE02 starts at
   mu 0.5.

**The driver check that changes the reading (no solves):**
- GAPD has **two supporting genes** in AAXE02, and PGK one, so a gene-evidence prior would
  make their absence implausible and remove most of the composition flips.
- TMDS3, the driver of the A x B join's thymidine cross-feeding, has **no gene** in
  CP009913.1: a genuinely uncertain (gap-filled) annotation, so that interaction's
  fragility is real.
- Of the removal candidates, 54/60 (AAXE02) and 49/60 (CP009913.1) carry a gene rule.

So the constant prior over-states uncertainty for well-supported reactions. The joins
cannot be read quantitatively until the prior reflects gene evidence.

**Usefulness:**
- The first network-uncertain community simulation. Its message sorts outcomes:
  - **yield is a robust prediction;**
  - **composition and depletion order are not, and the method names the reactions that
    decide them.**
- The GAPD/TMDS3 contrast is the strongest argument yet for the gene-evidence prior (next
  step): it separates "fragile because the annotation is weak" from "fragile because the
  prior is careless".
- Cost: 620 trajectories, ~25k QPs, about 20 minutes.

**Next:** a gene-evidence prior (GPR present vs absent, gap-fill provenance), then rerun
both joins. Expect the GAPD-type flips to vanish and the TMDS3-type links to survive.

### 2026-12-18 — Gene-evidence prior, A x B at scale, structure tools into `src/cfs/`

**Asked:** do the three next steps. **Predicted before running:** with a gene-evidence
prior the GAPD-driven composition flips vanish and the TMDS3 thymidine link stays
fragile.

**Prior** (`join_axb.py`/`join_axc.py`, `PRIOR=gene`):
- P(present) is 0.99 for a draft reaction with a GPR rule, 0.85 without, and 0.03 for a
  universe addition.
- `POOL=cand` keeps the screened candidates (60-124 per organism) uncertain.
- `POOL=all` makes every maskable reaction uncertain. Gene-less reactions are 13-39% of
  the draft (CP009913.1 124/853, AAXE02 230/1453, ABCC02 227/1781, CR626927.1 254/1481,
  **GCA_000151225.1 386/988**).

**1. The prediction holds** (CP009913.1 + AAXE02, `POOL=cand`, ~3-4 flips per network):
- *A x C:* same dominant member as the draft in **1.00** of networks on every medium
  (was 0.83 tight / 0.75 base); composition IQR 0.000; same first-exhausted nutrient
  1.00. The GAPD flips are gone.
- *A x B:* draft links with P ≥ 0.5 go **2/20 → 16/20**.
- *Top annotation to test:* TMDS3 (gene-less) in both pools.

**2. A x B at scale:** three communities, 60 networks each, 30 media. Draft links by
posterior P, at ≥ 0.9 / 0.5-0.9 / below 0.5:

| community | screened pool (3-7 flips) | all reactions (24-59 flips) | links per network, draft → posterior |
| --- | --- | --- | --- |
| AAXE02 + ABCC02 (10 links) | **9** / 1 / 0 | 6 / 1 / 3 | 4 → 4.5-5 |
| CR626927.1 + GCA_000151225.1 (58) | 17 / 26 / 15 | 0 / 41 / 17 | 6 → 6 |
| CP009913.1 + AAXE02 (20) | 0 / 16 / 4 | 0 / 3 / 17 | 2 → 2 |

- **Robustness is community-dependent.** AAXE02 + ABCC02's phosphate and nitrite
  handovers hold in ≥ 90% of networks under both pools. CP009913.1 + AAXE02's ammonium
  link does not hold under either.
- **The count of links is robust everywhere; their identity is not.** This repeats the
  first join's finding on three communities.
- **The decisive parameter is how uncertain gene-less reactions are.** Moving them from
  "certain" (screened pool) to P = 0.85 (all reactions) turns robust calls fragile on
  two of three communities.
- *Annotations to test* (sum over links of |P(link | present) − P(link | absent)|): on
  the screened pool the top 10 are all gene-less (7-9 universe additions plus
  TMDS3/TARTRt7/IBUTt). On the all-reaction pool, gene-supported reactions enter, but
  each is absent in only 3 of 60 networks, so those scores are noisy. Ranking over the
  full pool needs more samples or a sampler that targets them.

**3. Traps found on the way:**
- **The biomass reaction (`Growth`) was in the all-reaction pool** (§17.13's trap
  again). Rejection discarded every such sample, so results were unaffected, but
  acceptance was understated. Excluded now.
- **Rejection sampling failed outright on GCA_000151225.1** (0/4000): 42 of its
  gene-less reactions are essential, so P(all survive) = 1e-3.
- **Fix: pin draft-essential reactions.** By monotonicity, no removal-only network
  lacking a reaction the draft needs on an observed medium can pass the evidence. Pinned
  54-92 per organism; inexact only where a P_ADD-rare addition rescues an essential.
- **Consistency check passes:** acceptance on AAXE02 + ABCC02 went 0.15 → 0.90 with the
  same link distribution (6/1/3 both).

**4. Into `src/cfs/sampling/structure.py`** (`tests/test_cfs_structure.py`, cut sets
equal brute force on a toy network):
- `reachable`, `precursors_reachable` (the gate);
- `minimal_cut_sets` (support branching; raises instead of truncating past
  `max_nodes`);
- `gene_prior`.

The D1 sampler itself is not ported. It is entangled with the V13 benchmark, and the
explainer's item 4 makes its port wait on a convergence diagnostic.

**Usefulness:**
- **A (construction):** a gene-evidence prior is the minimum for posterior results to
  mean anything. It removed the GAPD artefact exactly as predicted.
- **A (genome quality flag, new):** the gene-less share of the draft (39%, and 42
  essential gene-less reactions, for GCA_000151225.1) flags weakly supported
  reconstructions, with no LP for the share.
- **B:** per-link robustness now separates communities whose interaction calls survive
  annotation uncertainty (AAXE02 + ABCC02) from ones whose calls don't
  (CP009913.1 + AAXE02).
- **Lab-facing:** a ranked list of annotations to test, led by gene-less reactions and
  universe additions.

**Next:** calibrate P(present) for gene-less reactions by provenance (spontaneous /
diffusion vs gap-filled vs orphan enzymatic), since it is now the parameter results
turn on. Then rank over the full pool with enough samples per reaction.

### 2026-12-18 — Calibrated prior for gene-less reactions, and a ranked test list with FDR control

**Asked:** do it: calibrate P(present) for gene-less reactions, then rank annotations to
test over the full pool.

**Calibration** (`20hm_masks/calib_prior.py`):
- *Data:* the strain collections (60 *B. uniformis*, 48 *P. vulgatus* CarveMe models),
  with the 20HM and v2 models as a cross-species reference.
- *No curated ground truth exists locally, so the label is a proxy.*
  - For a gene-less enzymatic reaction or active transporter in strain X: does another
    strain of the species carry it with a gene?
  - For passive transport: is it conserved in ≥ 50% of sibling strains?
- *Features (available for any genome):*
  - class: spontaneous, passive transport, active transport, enzymatic;
  - cross-species gene support: of the reference genomes carrying the reaction, the
    fraction that have a gene for it.

| gene-less class | cross-species support 0 | 0-0.25 | 0.25-0.5 | 0.5-0.75 | 0.75-1 |
| --- | --- | --- | --- | --- | --- |
| enzymatic (n = 16k) | 0.05 | 0.05 | 0.13 | 0.19 | 0.28 |
| active transport (n = 3.5k) | 0.05 | 0.05 | 0.05 | 0.15 | 0.24 |
| passive transport, conservation (n = 9.5k) | 0.78 | 0.90 | 0.78 | 0.67 | 0.28 |

- **Gene evidence for a gene-less enzyme almost never turns up in a sibling strain.** Its
  chance rises monotonically with cross-species support, and the two species agree
  (enzymatic at support 0.75-1: 0.28 and 0.28). The gene-less status is species-wide:
  these are gap-fills that no strain's genome supports.
- **This calibrates P(gene evidence exists), not P(present).** Orphan activities (real
  reactions with no known gene) exist, so a gap-fill with no support can still be real.
- *Prior used:* P = e + (1 − e)·Q for gene-less enzymes and active transporters, where e
  is the table above and Q = P(an unsupported gap-fill is real) is unmeasured. It is run
  at Q = 0.3 and 0.8 as a sensitivity bound. Passive transport uses its conservation rate
  directly; gene-supported reactions stay at 0.99.
- Applied to the roster: 124-439 gene-less reactions per genome (FNPN01 439,
  GCA_000151225.1 385).

**A x B under the calibrated prior** (POOL = all, 120 networks, essentials pinned,
54-178 flips per network): P(draft link active on any medium) under the gene prior and
at Q = 0.8 / 0.3.

| community | link | gene prior | Q = 0.8 | Q = 0.3 |
| --- | --- | --- | --- | --- |
| AAXE02 + ABCC02 | phosphate, ABCC02 → AAXE02 | 1.00 | **0.98** | **0.99** |
| | nitrite, AAXE02 → ABCC02 | 1.00 | **0.90** | **0.90** |
| | acetaldehyde, AAXE02 → ABCC02 | 0.95 | 0.45 | 0.08 |
| CR626927.1 + GCA_000151225.1 | methanol, GCA → CR | 0.90 | 0.84 | 0.71 |
| | arginine, GCA → CR | 1.00 | 0.23 | 0.05 |
| CP009913.1 + AAXE02 | ammonium, AAXE02 → CP | 0.65 | 0.62 | 0.46 |
| | acetaldehyde, AAXE02 → CP | 0.90 | 0.77 | 0.33 |

- **Some calls survive every prior tried.** AAXE02 + ABCC02's phosphate and nitrite
  handovers hold under gene, Q = 0.8 and Q = 0.3 priors. They are the community's most
  defensible interaction predictions.
- **Others hang on one unsupported reaction.** The arginine link, certain under the gene
  prior, collapses (0.23 / 0.05) because its export runs through **ARGt5r**, a gene-less
  arginine transporter with weak calibrated support. That is a single, checkable
  annotation.
- **Q matters most where draft networks lean on gap-fills.** GCA_000151225.1's
  acceptance is 0.013 at Q = 0.3. Its draft cannot grow without many unsupported
  reactions, which is itself evidence that Q is not that low for this genome.

**Ranking the annotations to test** (`20hm_masks/rank_tests.py`):
- *Score:* value = p(1 − p) × shift, where shift = sum over links of |P(link | present) −
  P(link | absent)|.
- *Significance:* a permutation null per reaction (presence shuffled, same counts), a
  z-score, and Benjamini-Hochberg at FDR 0.1.
- **The first version's "top annotations" were noise.** 57 of 867 reactions beat a 95%
  null, against about 43 expected by chance. Gene-supported reactions absent from 3 of
  120 networks topped the list on large, noisy shifts. With FDR control: 6-15 reactions
  pass per community.

| community | reactions to test passing at both Q | meaning |
| --- | --- | --- |
| CP009913.1 + AAXE02 | CP009913.1 **3CMPt6, 3UMPt6** (gene-less CMP/UMP transporters), MLTG2, SR5 | decide the uracil/nucleotide handover |
| CR626927.1 + GCA_000151225.1 | GCA **FALDM** (formaldehyde dehydrogenase), **UDCPPtexi**; CR DGSNtex | FALDM sits on the methanol route; UDCPPtexi on the undecaprenyl-phosphate link |
| AAXE02 + ABCC02 | ABCC02 **TARTRt7** | tartrate transport, in the top two at both Q |

At each Q a further 2-12 reactions pass; the overlap is the Q-robust list.

**Usefulness:**
- **A:** the first prior grounded in data rather than chosen. It turns "gene-less" into
  a graded P from class and cross-species support, and names its one unmeasured
  parameter (Q).
- **B:** interaction calls now come in three grades:
  - robust to every prior (phosphate, nitrite);
  - robust under evidence-based priors only (methanol);
  - hinging on one named, checkable annotation (arginine via ARGt5r).
- **Lab-facing:** a short, FDR-controlled list of reactions whose confirmation would
  most change the interaction calls. It is 1-4 reactions per community when required to
  hold at both Q.

**Next:**
- Bound Q from data: growth phenotypes the draft predicts only through unsupported
  gap-fills (the D1 sampler with real phenotypes), or a curated model comparison. Both
  need inputs not on disk (phenotype data, or a download such as iML1515).
- Port `calib_prior.py` and `rank_tests.py` into `src/cfs/` once Q is pinned.

### 2026-12-18 — Q and P_GENE measured against iML1515, and the rejection sampler's limit

**Asked:** download iML1515 to pin Q. With the user's approval three things were
downloaded:
- iML1515 from BiGG;
- `carveme` 1.6.6 into an isolated venv;
- the MG1655 RefSeq proteome.

The draft was carved with SCIP (`reference/mg1655/mg1655_carveme.xml`, 10 min; CarveMe
reports 1997 annotated + 82 non-annotated reactions included). Scoring:
`20hm_masks/calib_q.py`. A draft reaction counts as present if iML1515 has the same id,
MetaNetX id or stoichiometry.

| draft reactions | n | in iML1515 |
| --- | --- | --- |
| gene-supported | 2056 | **0.905** (0.83-0.94 by class; inner transporters with a specific gene lowest) |
| gene-less | 77 | **0.49** |
| gene-less, no cross-species support | 57 | 0.58 |
| gene-less, supported in other species | 20 | 0.05 |

- **Q = 0.25** pooled over enzymatic and active-transport bins (0.36 / 0.68 in the
  zero-support bins), so the Q = 0.3 runs are the relevant ones.
- **Cross-species support reverses sign in a well-annotated genome.** In E. coli, a
  gene-less reaction that other species annotate with a gene is almost never real
  (1/20), since a missing gene in a thoroughly annotated genome is real absence. In the
  strain collections the same feature *raised* P(gene evidence). The strain-based e table
  should not be read as P(present) where annotation is good.
- **The prior I had used for gene-supported reactions, P_GENE = 0.99, is too high.**
  Measured 0.905, nearly uniform across classes and gene promiscuity, so no cheap feature
  concentrates the errors.
- *Both are lower bounds:* iML1515 is conservative about what it includes, especially
  transport, so "absent from iML1515" overstates absence.

**A x B at the measured values** (P_GENE = 0.92, Q = 0.3, 120 networks requested). P(draft
link active on any medium), Q = 0.3 at P_GENE 0.99 → 0.92:

| community | link | P_GENE 0.99 | P_GENE 0.92 |
| --- | --- | --- | --- |
| AAXE02 + ABCC02 | phosphate, ABCC02 → AAXE02 | 0.99 | **0.87** |
| | nitrite | 0.90 | 0.52 |
| CR626927.1 + GCA_000151225.1 | methanol | 0.71 | 0.50 |
| | undecaprenyl-P, CR → GCA | 0.60 | 0.68 |
| CP009913.1 + AAXE02 | ammonium | 0.46 | 0.31 |

- **About 200 flips per network, and only phosphate stays ≥ 0.85.** That is the one call
  that survives every prior tried, gene-only through measured.
- **Rejection sampling hits its limit:** acceptance 0.001-0.002 for GCA_000151225.1 and
  CP009913.1. Only 22 and 39 networks were accepted in 20,000 tries, too few for the FDR
  ranking: 0 and 3 reactions pass, against 6-15 at P_GENE 0.99.
- **At realistic priors the posterior needs D1's MCMC (`r1` plus moves), not rejection.**
  This is the first time the join's own needs, rather than a benchmark, make that case.
- *Caveat:* sampling every gene-supported reaction as independently 8% absent is the
  pessimistic reading. The independence assumption is untested, and per-reaction CarveMe
  scores (diamond bit scores, which MG1655's `protein.tsv` has but the roster runs do
  not) would concentrate the uncertainty on weak hits.

**Usefulness:**
- **A:** the first measurement of draft-reaction reliability against a curated model:
  ~0.9 for gene-supported, ~0.5 for gene-less. The flat 0.99 overstated confidence in
  draft genes.
- **B:** under the measured, pessimistic prior, only one of seven tracked interaction
  calls survives. Those calls are as much a property of the prior as of the network,
  so the priors must be stated with any GCMM interaction prediction.
- **Method:** the measured prior is the point where the rejection sampler fails. That
  raises porting D1's MCMC from engineering to the critical path.

**Next:**
1. Per-reaction CarveMe scores as the prior. Rerunning diamond on the roster proteomes
   would concentrate uncertainty on weak hits instead of spreading 8% over everything.
2. D1's MCMC for the join, so posteriors at realistic priors have enough samples to rank
   tests.

### 2026-12-18 — D1 sampler for the joins: Gibbs over networks, in `src/cfs/`

**Asked:** do step 2, replacing rejection sampling in the joins with D1's MCMC.
(Step 1, per-reaction scores, waits on the user's Pfam idea.)

**Built:** `cfs.sampling.network_posterior.gibbs_networks`, a random-scan heat-bath Gibbs
sampler over the uncertain reactions under growth evidence, using `r1`'s exact structure:
- **Re-adding a reaction never breaks growth evidence** (monotonicity), so no LP.
- **Removing a reaction that carries no flux** in the stored growing vector on every
  observed medium keeps that vector feasible, so no LP.
- **Only removing a flux-carrying reaction costs LPs** (one per medium). If it passes,
  the new vectors are stored.

The feasible set is up-closed, so the chain is irreducible through the full network.
D1's cut-set move is not needed: it was for no-growth evidence.
- *Test:* `tests/test_cfs_structure.py::test_gibbs_matches_exact_posterior_on_toy`,
  marginals within 0.03 of exact enumeration.
- *Integration:* `join_axb.py SAMPLER=gibbs`, two chains per organism (start at the draft,
  or with every candidate addition present). Pinned essentials are unnecessary: the
  sampler handles them exactly, including rescue by an addition.

**Validation against rejection where rejection works** (gene prior, screened pool,
about 3 changes per network, 400 samples each):
- reaction marginals: max difference 0.032 / 0.038, mean 0.008;
- 0-0.9% of reactions differ by more than 3 standard errors;
- link probabilities equal within error (ammonium 0.72 vs 0.74, acetaldehyde 0.91 vs
  0.85).

**At measured priors** (calibrated, Q = 0.3, P_GENE = 0.92, POOL = all, 120 samples per
chain):

| community | rejection, networks accepted / 20k tries | Gibbs: wall time, LPs per chain, free removals |
| --- | --- | --- |
| CP009913.1 + AAXE02 | 39 (CP009913.1) | 3.7 min, 12-13k, 6.7-13k |
| CR626927.1 + GCA_000151225.1 | 22 (GCA) | 4.1 min, 14-19k, 12-14k |
| AAXE02 + ABCC02 | 120 | 5.7 min, 13-14k, 13-17k |

- **The full 120 networks every time,** where rejection gave 22-39.
- **Link probabilities agree with rejection where rejection had samples:** phosphate 0.87
  vs 0.90, nitrite 0.52 vs 0.55, ammonium 0.31 vs 0.35.
- **Annotations passing FDR rise from 0 / 3 to 5-16 per community.** These recur under
  every prior including the measured one: CP009913.1 **3CMPt6, 3UMPt6**,
  GCA_000151225.1 **FALDM**, AAXE02 KARA1.
- **Chain agreement:** max marginal difference 0.18-0.23, mean 0.03. That is consistent
  with sampling noise at 120 samples (expected max ≈ 0.2 over about 2000 reactions).
  Per the v13g entry, agreement is not a certificate; here the starts differ structurally
  and irreducibility is proven, which v13g's setting lacked.
- **About half of all removal proposals are free:** no LP, because the reaction carries
  no flux in the stored vector.

**Usefulness:**
- **A:** network posteriors at realistic priors (about 200 changes per network) in about
  5 minutes per community on a laptop. This makes the join usable at the priors that
  measurement says are right.
- **A/B:** the reactions-to-test ranking now works at those priors and keeps returning
  the same handful (3CMPt6/3UMPt6, FALDM).
- **Engineering:** the sampler is in the package, tested against exact enumeration.

**Next:** per-reaction evidence scores. The user has a Pfam-based idea to detect
divergent sequences; scores would replace the flat P_GENE = 0.92.

**Pinned (2026-12-18): Pfam-based evidence scores.** The user's idea: use Pfam domains
as a surrogate functional annotation, so divergent sequences that diamond misses still
count as evidence. Two open questions before building it:
1. *Per gene-supported reaction:* P from the best Pfam match among the genes in its
   GPR, replacing the flat P_GENE = 0.92.
2. *Per gene-less reaction:* a Pfam hit lifting a reaction that currently has no gene.
   This is where divergent-sequence detection would matter most.

*Inputs needed:* the 20HM proteomes, or existing Pfam annotations. *Calibration:* the
MG1655 draft against iML1515 (`calib_q.py`), with MG1655's proteome on disk. The sampler
takes any per-reaction prior, so nothing else changes.

**Superseded proposal (kept for the record): D2's first check, cheap and on existing labels.** Do the tangents of
the bound-scaling relaxation, taken from labels already on disk (`labels_masks4/5` carry
`reduced_cost` for the candidate set, plus exchange duals), give a useful cut model in
`(u, z)` on leave-reaction-out?

- Stated in advance: it should be a **valid upper bound** (by theory, up to dual
  degeneracy and dust). It should be **informative for additions** (reduced cost is
  exact there). It should **over-predict removals of interior-flux reactions** (zero
  slope).
- What would change the plan:
  - leave-reaction-out R² clearly above C's 0.61 with under-rate ≈ 0 means D2 becomes
    the main model line;
  - if the removal over-prediction dominates, test the per-reaction capacity rescale
    before anything is trained;
  - if neither works, D2 is parked with its reason.
