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
| **Pfam / KOfam as a stand-in for CarveMe's homology call** (`pfam_evidence/granularity.py`, `ladder.py`) | per-reaction evidence | A | promising | 2026-12-18, 21 genomes, leave-one-genome-out: KO → architecture → Pfam ladder calls 49% of labelled proteins at precision 0.95, including 0.94 below 30% identity. Pfam alone ~26%. Gaps: reference-side labels have no negatives; genome-level LR not yet calibrated (needs Pfam HMMs) |
| **Pfam evidence class as a gene-less prior** (`pfam_evidence/ref_side.py`, `auroc.py`) | per-reaction evidence | A | **speculative** (downgraded same day) | 2026-12-18, 8 curated genomes, own genus held out. The class rates (0.76 vs 0.16) are a reaction-population effect: Pfam alone has AUROC 0.569, and adds +0.001 over gene+prevalence, +0.006 on gene-less rows once a per-reaction effect is pooled in. **But within-reaction it is strong** (371:62 discordant pairs, AUROC 0.857, p=1e-54) on the 196 of 5,908 reactions that vary. Probabilities are not calibrated (slope 0.71, lowest decile 0.016 predicted vs 0.102 observed). Needs a hierarchical fit with bitscore before use |
| **Calibrated hierarchical per-reaction prior** (`pfam_evidence/hier.py`, numpyro) | fixing the above | A | **usable** | 2026-12-18, 8 curated genomes, leave-one-genome-out: AUROC 0.877, calibration slope 0.953, ECE 0.022, monotone; gene-less Brier 0.123 against the flat Q = 0.25's 0.153, spanning 0.02-0.52 per reaction. Per-reaction + per-genome random intercepts, bitscore continuous, posterior intervals. Gaps: 8 genomes, CarveMe-GutMicrobes namespace, absence side unresolved |
| **Gene-less prior calibrated by reaction provenance** (`pfam_evidence/provenance.py`) | the flat Q, and the archaeal gap | A | **usable** | 2026-12-18, 8 curated genomes: AUROC 0.644 on gene-less rows from reference-database features alone (sequence evidence 0.449), +0.011 on top of the fitted reaction effect — ~15x Pfam's +0.0007. On reactions no calibration genome contains it recovers 74% of the reaction-identity term, which is what makes an archaeal draft scorable. Measured spontaneous P = 0.52, not the hand-set 0.97. Gap: counts partly proxy prevalence, so the value is transfer |
| **Probability annotation + D2 completion LP as a reconstruction arm** (`compare/build_prob.py`) | four-way comparison | A, C | **promising** | 2026-12-18: 22 genomes in minutes, posterior threshold + one prior-weighted completion LP, no unitless scores; ~50% more reactions than CarveMe's parsimony MILP (median 2,051 vs 1,384), Jaccard 0.44. Gaps: no GPRs attached, threshold unvalidated, CarveMe-GutMicrobes arm still running |
| **M. smithii: both pipelines omit methanogenesis while Pfam sees it whole** | four-way comparison | A | **usable as knowledge** | 2026-12-18: 28 methanogenesis reactions, 0 with DIAMOND support, all Pfam-class `nofam`; CarveMe 1.6.6 keeps 7 and no MCR, the probability arm none. Pfam finds the complete MCR and Mtr complexes. Cause: `R_MCR` has a GPR in 1 of 650 reference models, below the ladder's 5-member threshold, so the family-to-reaction map — not Pfam — is the bottleneck |
| **Pfam as a divergent-variant detector** (`pfam_evidence/distant.py`) | the idea's motivation | A | **refuted** | 2026-12-18: helps most where homology already works (+0.031 AUROC above 70% identity), nothing where there is none (+0.0007), harmful below 30% (-0.056). Interaction terms straddle zero (`call_far` -0.35 [-2.54, +1.72]). Closes 5.2% of the no-homology recall gap, at 0.76 precision — a ~43-reaction-per-genome gap-fill shortlist, not a prior |
| **Archaeal labels on the reference side** (`pfam_evidence/ref_side.py`, `UNIV`) | the MCR blind spot | A | **usable** | 2026-12-19: reference training filtered the GPR table to the bacterial universe, deleting 353 archaea-only reactions (266 with a GPR, 28,817 gene rows) — `R_MCR` had 0 pure pairs at any n, so the previously recorded "below the 5-member threshold" mechanism is retracted. Fixed: candidates 6,001 -> 6,354, `R_MCR` 0 -> 8 pure pairs on the right families, ladder precision unchanged (0.797). Accuracy effect on the bacterial benchmark is nil by construction |
| **Beta-Binomial family-to-reaction gate** (`pfam_evidence/prior_fit.py`, `pure()`) | replacing `NMIN` | A | **usable** | 2026-12-19: `NMIN=5` discarded 73.5% of pure (family, reaction) pairs and 1,208 reactions entirely, every one of them **unanimous** — it gated on curation depth, not evidence. Replaced by a posterior under an empirical-Bayes Beta(0.1065, 0.6933) fitted on families with n>=20. Both fixes: AUROC 0.8772 -> 0.8788, gene-less AP 0.4914 -> 0.4973, ECE 0.0217 -> 0.0195, and Pfam's margin over the no-Pfam control on gene-less rows +0.020 AP. `pf_lnfam` +0.212 [+0.044, +0.395] — the model learns the discount `NMIN` asserted. Gaps: `PMIN` picked on the precision/recall frontier, not downstream AUROC; MCR (n=1-2) still correctly uncalled |
| **No-homology Pfam shortlist (gap-fill candidates)** (`pfam_evidence/unlabelled.py`) | by-product of the refutation | A, B | **promising** | 2026-12-18: ~43 reactions per genome with no homology support, scored precision 0.76 against curated models; the disputed calls are 82% enzyme, half present in >=4 of 7 other curated models, and fit the target network better than random, so true precision is plausibly 0.85-0.9. Recall of the gap stays 5-7%. Gap: needs non-curated evidence (TnSeq, Biolog) to settle |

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

### 2026-12-18 — Pfam as a stand-in for CarveMe's annotation: first measurement, query side

**The plan (user's).** Replicate CarveMe-GutMicrobes' annotation step. Annotate the
reference sequences with Pfam too. Estimate P(CarveMe reaction annotation | Pfam), keeping
"no information" separate from "confirmed no". Then decide whether bitscore or e-value
should enter, and whether Pfam is fine-grained enough or sub-families or discriminating
residues are needed.

**What could run without downloads: the query side.** The inputs were the 21 20HM
proteomes (71,278 pyrodigal proteins), with their Pfam (`--cut_ga`) and KOfam hits taken
from the genome pipeline outputs. Each proteome was run through DIAMOND against CarveMe
1.6.6's BiGG reference (26,727 proteins), with CarveMe's settings.

- *Label:* the reactions CarveMe credits a protein with. Each reference gene keeps its
  best query in that genome, and a query collects every reference gene it won.
- *Call rule, leave-one-genome-out:* a family calls reaction r when at least 90% of its
  labelled members in the other genomes carry r, with at least 5 such members.

| | top Pfam | Pfam architecture | KOfam | ladder KO → arch → Pfam |
| --- | --- | --- | --- | --- |
| labelled proteins with a family | 99.1% | 99.1% | 75.8% | 99.1% |
| called | 27% | 26% | 54% of the KO subset (~41% of all) | **49%** |
| precision of calls | 0.956 | 0.947 | 0.959 | 0.947 |
| H(label \| family), bits (from 11.4) | 2.52 | 1.80 | 1.21 (arch on the same subset: 1.57) | — |

1. **Pfam is broad enough.** 99% of the proteins CarveMe labels carry a GA-passing
   domain. Among the proteins CarveMe uses, a missing Pfam domain is rare. 18% of the
   proteome (12,815 proteins) has neither a CarveMe hit nor a Pfam domain; that is the
   no-information pool.
2. **Pfam alone is not fine-grained enough.** Architecture decides CarveMe's call for
   about a quarter of labelled proteins. KOfam, a set of function-level HMMs with per-KO
   thresholds, decides it for about half, at the same ~95% precision. In the ladder, 84%
   of calls come from KO and Pfam adds about 8 points of coverage.
3. **For divergent sequences, calls stay precise but get rarer.** Ladder precision is
   0.94 below 30% identity and 0.91-0.96 elsewhere. Coverage falls from 71% of proteins
   called above 60% identity to 23% below 30%. Where a family decides, it decides for
   divergent sequences too; it just decides less often where it is most wanted.
4. **Within a family, domain score carries little function.** There are 220 impure
   architectures with at least 20 members. Keeping the upper half by domain score raises
   the modal label's share from 0.33 to 0.42 (median). Score belongs in family membership
   and in calibrating evidence strength, not in choosing a substrate.
5. **The label itself is noisy.** CarveMe's second-best hit (within 10% of the best
   bitscore) names the same reaction set as the best hit only 41-44% of the time
   (Jaccard 0.52-0.64). Different reference models give orthologues different reaction
   sets. Labels need harmonising (union over the hits a query wins, or MetaNetX) before
   anything is estimated from them.
6. **Purity among labelled members is not monofunctionality.** "Rescue" means calling an
   unlabelled protein from an architecture whose labelled members agree. It gives 1,370
   proteins, but the top families are suspect:
   - MATE efflux (PF01554): 245 calls for FAD/FMN transport, though CarveMe labels only
     6.5% of its 262 members;
   - lysosomal hexosaminidases that come from a human model;
   - TonB-system proteins.

   Requiring that at least 80% of a family's members are labelled leaves 225 proteins in
   145 architectures. Of the reaction calls rescue makes, 40% are already gene-supported
   in the draft, 60% are absent from it and **0.4% are gene-less**. Pfam rescue mostly
   proposes additions; it rarely supports the gene-less reactions the prior penalises.

**What this means for the method.**
- **The reference side has no negatives.** CarveMe's reference DB holds only GPR-linked
  proteins, so every family member there has a reaction. A P(r | Pfam) estimated on it
  never sees the family's other functions (finding 6). It needs a background term:
  P(r | a) = P(r | a, labelled) · P(labelled | a). The second factor must come from whole
  proteomes: reference genomes with curated models, or the query genomes treated as
  positive-unlabelled data.
- **"No information" vs "confirmed no", made formal at genome level** (the level the
  posterior needs). Evidence enters as a likelihood ratio.
  - Absence of reaction r's signature in a genome: LR = (1 − s_r·c) / (1 − b_r). Here
    s_r = P(genome carries the signature | r present), measured on reference genomes;
    c = genome completeness; b_r = P(signature | r absent).
  - The LR is about 1 (no information) whenever s_r is low or b_r is high. s_r is low
    when no family covers r's proteins, or they span several families; b_r is high for
    ubiquitous families such as ABC_tran.
  - A small LR ("confirmed no") needs a specific family covering r and a complete genome.
  - Presence: LR = s_r / b_r, with s and b binned by bitscore. **This is where bitscore
    enters.**
- **Choose granularity per family, cheapest level first.** Pfam GA, then architecture,
  then function-level HMMs (KOfam/NCBIfam). Go to residues (specificity-determining
  positions) only for families that stay impure and whose reactions are in the ranked
  test list. The LDH/MDH pilot is already WS5 in the 20HM genome collection's
  `model-completeness-plan.md`.

**A calibration set is already on disk.** CarveMe's own benchmark data includes six full
proteomes with curated models: *E. coli*, *B. subtilis*, *P. aeruginosa*, *S. oneidensis*,
*R. solanacearum* and *M. genitalium*. They give genome-level s_r and b_r, leave-one-out.
This needs the Pfam HMMs.

**Blocked on two downloads.**
- Pfam-A.hmm.gz: 658 MB, Pfam 39.0, streamed into `hmmsearch`.
- The CarveMe-GutMicrobes 2025 `data.zip`: 293.6 MB, Zenodo 14882984. The 2026 record is
  broken, per the 20HM `carvemegut-setup` notes.
- Only 4.8 GiB of disk is free.

Scripts and outputs: `~/Documents/surrogate-mgems_runs/pfam_evidence/`:
- `granularity.py` (`LABEL=best|carveme`);
- `ladder.py`;
- `labfrac.py`;
- `rescue_check.py`;
- `granularity_{best,carveme}.json`;
- `rescued*.tsv`;
- `impure_architectures.tsv`.

**Usefulness:**
- **A:** a measured answer to "is Pfam enough". It decides CarveMe's call for about a
  quarter of proteins on its own and about half with KOfam, at ~95% precision including
  below 30% identity.
- **A:** a likelihood-ratio form that separates no information (LR ≈ 1) from confirmed
  absence. It plugs into the Gibbs sampler's per-reaction prior unchanged.
- **Warning (A/B):** do not use "pure among labelled" as a rescue rule. It turns MATE
  efflux into FAD transport.

### 2026-12-18 — Pfam on the reference side: a gene-less reaction with a Pfam call is 2-3x more likely to be real

Downloads approved and done: Pfam 39.0 (53,275 families) and the CarveMe-GutMicrobes 2025
reference data (Zenodo 14882984; the 2025 record, since the 2026 one is broken). The zip
also supplies **8** whole proteomes with curated models, not the 6 expected — it adds
*B. thetaiotaomicron* and *P. merdae*, both gut organisms.

`hmmsearch --cut_ga` over 99,897 distinct sequences (85,094 CarveMe-GutMicrobes references
plus the 8 proteomes): 205,433 domains on 95,712 of them, 1 h 33 m on 10 cores. A DIAMOND
all-against-all of the references (7.86 M alignments) supplies the subfamily clustering.
Gene ids in the 8 curated models match their proteomes at 99.2-99.9%, so the join is sound.

**Granularity, coarse first (the user's constraint).** Each protein is called at the most
general level whose labelled members agree: Pfam clan, then Pfam, then domain architecture,
then a sequence subfamily. Subfamilies are built only inside architectures that fail at
their own level: single-linkage components of that architecture at 30%, re-split at 40, 50,
60, 70% identity, each component stopping at the coarsest threshold where it is pure. A new
protein joins one only at or above that component's threshold. Held out by genus, 10 folds,
58,484 labelled reference proteins.

| purity target | called | precision | recall over reactions | levels used (clan / Pfam / arch / sub) |
| --- | --- | --- | --- | --- |
| 0.70 | 0.635 | 0.704 | 0.400 | 0.22 / 0.48 / 0.13 / 0.18 |
| 0.80 | 0.569 | 0.751 | 0.373 | 0.18 / 0.47 / 0.12 / 0.23 |
| **0.90** | **0.478** | **0.797** | 0.314 | 0.15 / 0.46 / 0.12 / **0.27** |
| 0.95 | 0.410 | 0.805 | 0.242 | 0.13 / 0.40 / 0.15 / 0.32 |
| 1.00 | 0.338 | **0.793** | 0.198 | 0.09 / 0.31 / 0.18 / **0.42** |

1. **Generality is free here, which answers the question directly.** Running the same ladder
   fine-first (subfamily first, clan last) gives **the same coverage (0.478) and the same
   precision (0.796 vs 0.797)** while shifting the calls from general families to specific
   ones: architecture carries 58% of fine-first calls against 12% coarse-first, and clan
   carries 15% coarse-first against 0.5%. **Prefer coarse-first.** The same answer comes from
   a much broader family, so a new genome that misses the subfamily threshold still gets the
   call.
2. **Demanding perfect purity costs coverage *and* precision.** At 1.00 held-out precision
   falls back to 0.793 while coverage drops to a third, and the subfamily share rises to 42%
   — small pure groups that do not transfer. The knee is **0.90-0.95**.
3. **Precision is lower than the query side's 0.95** because the label is different: here it
   is the full 4.3 M-row CarveMe-GutMicrobes GPR table (612 AGORA2 models), where one gene
   carries many more reactions than in the BiGG-only table. The ordering of the levels is
   what transfers, not the absolute number.

**The background term was the risk, and it is real.** The share of each family that a curated
model labels at all, over the 8 proteomes: **median 0.06 per clan, 0.19 per Pfam, 0.17 per
architecture**. So a family's labelled members are usually a small minority, and "pure among
labelled" means little on its own. That is the MATE-efflux failure of the query-side entry,
now measured on reference data and quantified.

**The genome-level evidence table — the result that matters for the prior.** For each of the
8 genomes, its own genus is removed from the references (and Swiss-Prot entries of that
organism), the ladder is retrained, and every universe reaction is scored: does DIAMOND find
a gene for it, and does Pfam *call* it, *could* a family call it but no protein in this
genome carries that family ("confirmed absent"), or does no family cover it ("no
information")? `P(reaction is in the curated model)`:

| | Pfam calls it | family exists, absent from genome | no family |
| --- | --- | --- | --- |
| **no DIAMOND gene** | **0.760** (n=450) | 0.238 (n=4,620) | 0.164 (n=31,087) |
| DIAMOND gene | 0.940 (n=3,691) | 0.879 (n=2,224) | 0.809 (n=5,936) |

1. **A Pfam call on a gene-less reaction is worth 3-5x.** This is exactly the quantity the
   sampler's gene-less prior needs. The thread currently uses a flat Q ≈ 0.25, measured
   against iML1515; a Pfam call moves that reaction to ~0.76.
2. **The gene-supported row brackets the independent measurement.** 0.81-0.94 here against
   0.905 for the MG1655 draft vs iML1515 — two different reference sets agreeing.
3. **Requiring a mostly-labelled family helps further**: among gene-less Pfam calls, those
   whose family is ≥50% labelled in the other genomes score **0.840** (n=356) against 0.457
   (n=94). So the background share is a usable second feature, not just a warning.
4. **Level does not order as expected on the genome side.** For gene-less calls: Pfam 0.790,
   architecture 0.747, clan 0.729, subfamily 0.200 (n=5). Subfamilies are too specific to
   fire on a held-out genus at all. More evidence for coarse-first.

**The control that reversed one reading.** The three Pfam classes hold different reaction
populations, so the raw table above conflates the signal with how common a reaction is.
Controlling for prevalence (the share of the *other* 7 genomes whose curated model has that
reaction), for gene-less reactions:

| prevalence | Pfam call | family absent | no family |
| --- | --- | --- | --- |
| 0 of 7 | 0.000 (n=2) | 0.052 | 0.070 |
| rare | 0.158 (n=38) | 0.114 | 0.140 |
| mid | **0.565** (n=85) | 0.191 | 0.273 |
| common | **0.886** (n=325) | 0.377 | 0.495 |

- **The lift survives but shrinks: 2-3x, not 4-5x**, and it exists only for **mid- and
  common-prevalence** reactions (n=85 and n=325). For rare reactions a Pfam call carries
  nothing (0.158 against 0.140), which is where it would be most valuable.
- **"Confirmed no" works, and only the control shows it.** Raw, a family that exists but is
  missing from the genome looked *better* than no family at all (0.238 vs 0.164), which is
  backwards. Within every prevalence band it is **consistently lower** (0.052/0.114/0.191/
  0.377 against 0.070/0.140/0.273/0.495). So the absence likelihood ratio is below 1 as the
  design assumed, and the raw comparison was entirely the reaction population.
- **Lesson: score a Pfam evidence class against reactions of the same prevalence.** A class
  that preferentially covers common reactions will look informative whatever it knows.

**What this changes.** The gene-less prior stops being one number. Three measured classes —
Pfam call (and whether its family is mostly labelled), confirmed absent, no information —
each conditioned on prevalence, which is free from the reference models. It drops into
`gibbs_networks` unchanged, since the sampler takes any per-reaction prior.

**Not done:** applying it to the 20HM genomes (the drafts are plain CarveMe 1.6.6, while this
calibration is on the CarveMe-GutMicrobes namespace); the LDH/MDH residue pilot; UniRef90
leakage is unhandled, since a cluster cannot be traced to a species.

Scripts: `~/Documents/surrogate-mgems_runs/pfam_evidence/ref_side.py` (`A_ONLY=1`, purity as
argv[1]), outputs `ref_side_tau*.json` and `ref_side_C.tsv.gz`.

**Usefulness:**
- **A:** a measured, three-class, prevalence-conditioned prior for gene-less reactions, which
  is the one parameter the interaction and batch joins were most sensitive to.
- **A:** "confirmed absent" is now a measured likelihood ratio below 1, not an assumption.
- **Method:** coarse-first costs nothing against fine-first, and perfect purity is worse than
  0.90 on both axes.

### 2026-12-18 — The Pfam probabilities: AUROC, calibration, and a retraction of the previous entry's headline

Three questions asked of the numbers above: do they discriminate, do they behave like
probabilities, and are they estimated in a principled way. **No, no, and no** — but the
signal is real and the estimator is what is wrong.

**1. Marginally they barely discriminate.** Leave-one-genome-out logistic models over the
same 8 genomes x 6,001 universe reactions, target = reaction is in the curated model:

| features | AUROC | avg precision | Brier |
| --- | --- | --- | --- |
| reaction prevalence alone | 0.771 | 0.619 | 0.176 |
| gene (DIAMOND) alone | 0.724 | 0.662 | 0.143 |
| gene + prevalence | 0.858 | 0.806 | 0.130 |
| **Pfam class alone** | **0.569** | 0.530 | 0.197 |
| Pfam + background share + level | 0.570 | 0.537 | 0.197 |
| **gene + prevalence + Pfam** | **0.859** | 0.818 | 0.128 |

**Pfam adds +0.001 AUROC over gene + prevalence.** On the gene-less rows alone — the case the
prior is for — Pfam scored as a class is **0.552, and 0.449 when fitted**, i.e. at or below
chance, against 0.724 for prevalence alone. Per-genome AUROC for the best model ranges
0.75-0.93.

**So the previous entry's "0.76 against 0.16" is retracted as a discrimination claim.** It is
a difference between reaction *populations*, not a signal that ranks reactions within a
genome. Its own prevalence control already pointed this way; AUROC settles it. The
within-band call indicator has AUROC 0.500 / 0.500 / 0.510 / 0.559 across the four
prevalence bands.

**2. But conditional on the reaction, the Pfam call is strongly informative.** The prior is
applied per (genome, reaction), so the reaction can be its own control. Over the 196
reactions (of 5,908) that vary in both the Pfam call and the outcome across the 8 genomes,
counting discordant pairs — one genome calls it and has it, another does neither:

**371 concordant against 62 discordant, within-reaction AUROC 0.857, binomial p = 1e-54.**

Both results are true and they are not in conflict. Between-reaction variance (some reactions
are nearly universal, most are rare) swamps the marginal statistic; within a reaction the
evidence is worth a lot. A **Simpson's paradox**, and the second one in this data — the first
was "confirmed absent" looking *better* than "no family" until prevalence was controlled.

**The catch, and it bounds the value: only 196 of 5,908 reactions vary.** Putting a shrunk
per-reaction rate in the model (empirical-Bayes partial pooling, Beta(Km, K(1-m)), K = 2,
refitted per fold) and then adding Pfam:

| | AUROC | gene-less AUROC |
| --- | --- | --- |
| per-reaction rate + gene | 0.8562 | 0.7068 |
| **+ Pfam** | **0.8599** | **0.7130** |

So properly conditioned, Pfam pays **+0.004 overall and +0.006 on the gene-less rows**. Real,
reproducible, and small. A strong effect on a few hundred reactions is a small effect on a
genome-wide prior.

**3. They are not calibrated, and they fail where the prior lives.** Reliability by decile,
leave-one-genome-out:

| model | ECE | calibration slope (1 = ideal) | max gap | worst decile |
| --- | --- | --- | --- | --- |
| evidence only | 0.053 | 0.97 | 0.129 | predicted 0.150, observed **0.279** |
| + per-reaction rate | 0.049 | **0.71** | 0.103 | predicted 0.016, observed **0.102** |

- **The aggregate numbers flatter them.** ECE ~0.05 and slope 0.97 look respectable, but both
  models are **non-monotone in the low range**: evidence-only reads 0.150 where the truth is
  0.279 and 0.180 where the truth is 0.078 — the ordering is wrong, not just the level.
- **The conditioned model is overconfident** (slope 0.71: predictions too extreme) and its
  lowest decile says 1.6% where the truth is 10.2%, a **6x error**. Gene-less reactions sit
  exactly there. A sampler fed those numbers would be confidently wrong about the reactions
  it is most uncertain about.

**4. The estimation is not principled, and here is what is wrong with it.**
- **Empirical frequencies with no pooling or uncertainty.** One cell of the headline table has
  n = 2. Nothing reports an interval.
- **Marginal over a heterogeneous population.** Demonstrated twice to reverse the sign of a
  comparison. Any class rate quoted without conditioning on the reaction is uninterpretable.
- **The effective sample size is 8, not 48,000.** Rows within a genome share genes and
  pathways; the 8 genomes are phylogenetically related. Every interval implied by the row
  counts is far too narrow.
- **The target is a curated model, not the truth**, and the reference database and those
  curated models share curation lineage (AGORA2 circularity is already on file). This inflates
  the gene-supported row most.
- **The evidence is thresholded twice before it is counted** — `--cut_ga` and purity >= 0.9 —
  so the bitscore, the one continuous quantity, is discarded. The design said bitscore is
  where presence strength should enter; it currently does not enter at all.
- **The LR form was never fitted.** The design writes evidence as a likelihood ratio
  `s_r / b_r`; what was computed is a posterior-like class rate that mixes the base rate into
  the evidence, which is exactly the confound above.

**What a principled version is**, and it is a small job with the tools already here: a
hierarchical Bayesian logistic regression — per-reaction random intercept (partial pooling
does what the 196-reaction conditional analysis does, for all 5,908), per-genome random
intercept, evidence as fixed effects with **bitscore as a continuous covariate** rather than a
gate, fitted in numpyro. It yields a posterior per (genome, reaction) with honest intervals,
reports the Pfam effect size conditional on the reaction, and is calibrated by construction
in a way these frequencies are not. That, not another feature, is the next step.

Scripts: `pfam_evidence/auroc.py`, `pfam_evidence/auroc.json`.

**Usefulness:**
- **A (correction):** the gene-less Pfam prior is worth +0.006 AUROC, not the 3-5x the class
  rates suggested. Do not swap the flat Q for these numbers as they stand.
- **A:** the within-reaction result (0.857, p = 1e-54) says the signal is real and the
  parametrisation is wrong — condition on the reaction, which the sampler can do for free.
- **Method:** quote AUROC and a reliability table beside any class rate offered as a prior.
  Two Simpson's paradoxes in one dataset, both caught only by conditioning.

### 2026-12-18 — The hierarchical fit: calibration fixed, and Pfam adds nothing to a genome-wide prior

`pfam_evidence/hier.py`, numpyro. All six faults of the previous entry addressed at once:
partial pooling with posterior intervals, a per-reaction random intercept (what the
196-reaction conditional analysis did, for all 5,908), a per-genome random intercept, bitscore
as a **continuous covariate** rather than a gate, evidence as log-odds increments (so the base
rate sits in the random effects instead of being mixed into the evidence), and calibration
measured on genomes the model never saw. Non-centred parametrisation; SVI for the 8
leave-one-genome-out folds, NUTS for the effect intervals; ~1.5 min per fold.

**One addition the smoke test forced.** A held-out genome's own random effect is unknowable,
so without a genome-level covariate the level is systematically off — the *E. coli* fold read
calibration intercept **+0.51**. Adding **log proteome size** as a fixed effect (observable for
any new genome, unlike its curated model) gives **+0.004**. `sigma_g` = 0.66 [0.35, 1.26], so
the genome effect is real and partly captured by size alone.

**Calibration is fixed, which was the question.**

| | marginal logistic | **hierarchical** |
| --- | --- | --- |
| AUROC, all rows | 0.859 | **0.877** |
| AUROC, gene-less rows | 0.713 | **0.736** |
| calibration slope (1 = ideal) | 0.71 | **0.953** |
| ECE | 0.049 | **0.0217** |
| worst decile gap | 0.103 | **0.052** |
| monotone in predicted probability | **no** | **yes** |

So these *are* genuine probabilities now: observed frequency rises monotonically with the
predicted one, the slope is within 5% of ideal, and the worst decile is out by 5 points rather
than by 6x. On the gene-less rows alone, slope 0.911 and ECE 0.030, still not monotone in the
bottom decile.

**And the control kills the Pfam contribution.** Same model, Pfam features removed:

| | with Pfam | no Pfam (control) |
| --- | --- | --- |
| AUROC, all rows | 0.8772 | **0.8774** |
| AUROC, gene-less rows | 0.7363 | **0.7356** |
| avg precision, gene-less | 0.4914 | 0.4750 |
| Brier, gene-less | 0.1227 | 0.1245 |

**+0.0007 AUROC on the rows it was built for.** Once the reaction's own rate is pooled in
properly, Pfam is redundant with it: its apparent value *was* the reaction base rate. The
within-reaction effect (0.857, p = 1e-54) is real and is not contradicted — it holds on the
196 of 5,908 reactions where the call varies, and 3% of reactions cannot move a genome-wide
ranking. Average precision does rise 3.4% relative, so it is not quite zero.

**The effect sizes say the gate was the mistake, as predicted** (log-odds, 95% CrI):

| feature | effect | interpretation |
| --- | --- | --- |
| `dmd_pid100` | **+2.46** [+1.97, +2.97] | DIAMOND identity, per 100 points |
| `pf_lscore` | **+2.24** [+1.61, +2.87] | per decade of Pfam domain score |
| `call` | **-2.11** [-3.50, -0.75] | a call at score 1, i.e. the intercept of the above |
| `bg_share` | +1.07 [+0.59, +1.53] | share of the calling family that is labelled |
| `dmd_lbits` | +0.87 [+0.60, +1.13] | per decade of DIAMOND bitscore |
| `pf_lncall` | **-1.05** [-1.29, -0.80] | more proteins calling the same reaction is *worse* |
| `absent` | +0.69 [+0.57, +0.80] | see the retraction below |

1. **The domain score carries the whole Pfam signal** — `call` alone is strongly negative and
   only the score makes it positive. At the median calling score (10^2.28) the net is about
   +2.3 log-odds. `--cut_ga` plus a purity gate threw exactly this away, which is why the
   class-rate version could not see it. The earlier query-side finding that "within a family,
   domain score carries little function" was about *which substrate*; this is about *whether
   the family call is right at all*, and there the score is the signal.
2. **`pf_lncall` is negative:** a reaction called by many of a genome's proteins is less likely
   to be real — promiscuous families spraying calls. A free quality filter, and it would never
   have appeared as a class rate.
3. **`sigma_rx` = 1.40 [1.35, 1.46]**, i.e. reaction identity moves the log-odds by ~1.4 on its
   own, more than any evidence feature except identity and the Pfam score. That is the formal
   statement of why every marginal comparison in this thread was confounded.

**Third reversal on "confirmed absent", and this time it is a retraction of the retraction.**
`absent` comes out **positive** (+0.69, tight interval), i.e. "a family exists but no protein
in this genome carries it" now reads as *more* likely to be real than "no family covers it" —
the opposite of the prevalence-banded result, and back to the raw reading. The two analyses
condition differently and I cannot presently say which is right: whether a reaction is callable
at all is largely a property of the *reaction*, which the random effect absorbs, leaving this
coefficient identified off a thin, fold-dependent margin. **So "confirmed no is a measured LR
below 1" is withdrawn as well. The absence side is unresolved**, and it needs a design where
absence varies within a reaction for reasons other than the training fold.

**What is actually usable, and it is not the Pfam part.** The hierarchical model is a
calibrated per-reaction prior in its own right, which the thread did not have:

| gene-less prior | Brier |
| --- | --- |
| flat Q = 0.25 (what the joins use now) | 0.1531 |
| flat at the true base rate 0.181 | 0.1484 |
| **hierarchical, per reaction** | **0.1227** |

and it spans 0.019 to 0.515 (5th to 95th percentile) where the flat prior is one number. Its
per-class means track the observed rates closely (nofam 0.160 vs 0.164, absent 0.246 vs 0.238,
call 0.678 vs 0.760).

**Verdict on the user's Pfam idea, stated plainly.** As a *genome-wide* prior it is refuted:
+0.0007 AUROC over gene evidence, reaction identity and genome size. As a *per-reaction* signal
it is strong (within-reaction AUROC 0.857) but applies to 3% of reactions. The thing that came
out of chasing it is the calibrated hierarchical prior, which is worth more to the joins than
the Pfam feature ever was.

**Next, if this is pursued:** the one untested variant is Pfam against *divergent* proteins
specifically — the original motivation. The query-side entry measured that calls stay precise
below 30% identity but get rarer; what is not measured is whether, restricted to genomes whose
best DIAMOND identity is low, the Pfam feature earns its keep in this model. That is a subset
test on data already on disk, not a new pipeline.

Scripts: `pfam_evidence/hier.py` (`svi` | `nuts`), `hier_svi.json`, `hier_p_*.npy`.

**Usefulness:**
- **A (usable):** a calibrated, per-reaction, interval-bearing prior — slope 0.95, ECE 0.022,
  monotone, Brier 0.123 against the flat Q's 0.153. Drops into `gibbs_networks` unchanged.
- **A (refutation):** the Pfam feature adds +0.0007 AUROC once the reaction effect is pooled
  in. Do not build the annotation pipeline for it on this evidence.
- **Method:** the hierarchy *is* the control. Three contradictory readings of the same
  contrast (`absent`) came from three ways of conditioning; only the fit with the reaction
  effect in it is interpretable, and even that leaves the absence side open.
- **Method:** a gate on a continuous score can hide the whole effect. `pf_lscore` is +2.24 per
  decade and `--cut_ga` discarded it.

### 2026-12-18 — Is Pfam good for distant variants? No. The motivating hypothesis is refuted

The original reason for the idea: Pfam should catch divergent sequences that DIAMOND misses.
Tested three ways on the leave-one-genome-out fits already on disk (`distant.py`), "distant"
meaning the best reference *carrying that reaction* is remote or absent.

**1. Stratified by that distance, Pfam helps least where it was supposed to help most**
(`d` = with-Pfam model minus the no-Pfam control; positive AUROC/AP is better, negative Brier
is better):

| best reference identity | n | base rate | Pfam calls | d AUROC | d AP | d Brier |
| --- | --- | --- | --- | --- | --- | --- |
| **no hit at all** | 36,157 | 0.181 | 450 | **+0.0007** | +0.016 | -0.002 |
| **< 30%** | 1,469 | 0.724 | 545 | **-0.0562** | -0.021 | **+0.025** |
| 30-40% | 2,075 | 0.729 | 204 | +0.006 | +0.006 | -0.001 |
| 40-50% | 1,855 | 0.791 | 274 | +0.006 | +0.009 | +0.001 |
| 50-70% | 2,074 | 0.927 | 537 | -0.005 | 0.000 | +0.001 |
| **> 70%** | 4,378 | 0.973 | 2,131 | **+0.0305** | +0.003 | +0.000 |

The gain is **largest in the most similar stratum and negative in the most divergent one with
a hit**. Below 30% identity the Pfam model is *worse* than the control on all three measures,
and that is not a thin stratum (1,469 rows, 545 of them with calls). The ordering is the
reverse of the hypothesis.

**2. The interaction test is null.** Fitting the hierarchical model with explicit
`call x distant` and `Pfam score x distant` terms (distant = no hit or under 40% identity):

| term | log-odds, 95% CrI | P(>0) |
| --- | --- | --- |
| `call_far` | **-0.351 [-2.536, +1.715]** | 0.375 |
| `pfscore_far` | **+0.205 [-0.769, +1.157]** | 0.663 |

Both straddle zero widely, so **there is no evidence the Pfam effect grows as homology fades**.
The main effects are unchanged (`pf_lscore` +2.14, `dmd_pid100` +2.12), and `far` itself is
mildly negative (-0.247), as it must be.

**3. The recall gap it would have to close, and it closes 5% of it.** The operational question:
of the reactions that really are in a curated model but have **no reference carrying them at
all** — exactly what gap-filling must find —

| | |
| --- | --- |
| rows with no reference for that reaction | 36,157 |
| of which really in the curated model | **6,552** |
| Pfam calls among those | **342** |
| **recall of the gap** | **0.052** |
| precision of those calls | **0.760** |
| lift over the 0.181 base rate | **4.2x** |

**Precise but nearly silent.** Where Pfam fires on a homology-free reaction it is right 76% of
the time, a genuine 4.2x lift; it fires on 5% of them. 342 reactions over 8 genomes is ~43 per
genome, which is worth having as a gap-fill shortlist and is not a prior.

**4. One mildly supportive signal, from 8 points, and it does not survive the others.**
Per genome, Spearman(share of reactions with no hit, d average precision) = **+0.810
(p = 0.015)** — genomes more poorly covered by the references gain more. But
Spearman(median best identity, d AUROC) = **-0.036 (p = 0.93)**, i.e. nothing, and the
genome with the highest no-hit share (*M. genitalium*, 0.939) gains only +0.007 AP while
*B. theta* (0.856) gains +0.019. With n = 8, one metric significant and its sibling flat, this
is not evidence.

**Verdict.** The hypothesis was that Pfam adds most where sequence similarity fails. Measured,
it adds most where similarity already succeeds (+0.031 AUROC above 70% identity, where it is
redundant), nothing where there is no homology at all (+0.0007), and is actively harmful in
the sub-30% band. **Pfam as a divergent-variant detector for metabolic annotation is refuted
on this evidence.** What survives is narrow and real: a shortlist of ~43 reactions per genome
that homology misses entirely, right 76% of the time.

**Caveat that bounds the claim.** "Distant" here is the identity of the best reference carrying
the reaction, under DIAMOND `--more-sensitive --top 10` with no identity floor — already a
sensitive search. A genuinely remote homolog that DIAMOND does not report at all falls in the
"no hit" stratum, which is where the +0.0007 and the 5% recall were measured, so the conclusion
does cover that case. What it does not cover is a *more* sensitive sequence search (HMM-vs-HMM,
or a protein language model) as the comparator rather than Pfam.

Scripts: `pfam_evidence/distant.py`, `distant.json`.

**Usefulness:**
- **A (refutation, and it closes the direction):** the motivating hypothesis is measured and
  wrong in the direction it was proposed. The Pfam annotation pipeline should not be built for
  this purpose.
- **A (narrow keeper):** ~43 reactions per genome with no homology support at all, called at
  76% precision. A gap-fill shortlist for the experiment-ranking by-product, not a prior.
- **Method:** a hypothesis about *where* a feature helps is testable as an interaction, in one
  fit, on data already collected. Stratified scores and the interaction agreed here; the
  per-genome correlation would have been read as support on its own.

### 2026-12-18 — Are the Pfam "false positives" curation gaps? Partly, and only in the subset that matters

Precision was scored against 8 curated models, which are themselves incomplete, so a call
marked wrong may be an unannotated reaction rather than a Pfam error — the positive-unlabelled
problem flagged on the query side, now tested (`unlabelled.py`). Four tests, and they **split
the false-positive pool in two**.

**1. Apparent precision does track curation depth, weakly.** Sorted by how many reactions each
curator included:

| genome | curated reactions | calls | precision | no-homology calls | precision there |
| --- | --- | --- | --- | --- | --- |
| *M. genitalium* | 768 | 80 | 0.800 | 14 | 0.500 |
| *P. merdae* | 1,536 | 476 | 0.943 | 29 | 0.310 |
| *B. theta* | 1,588 | 277 | 0.884 | 149 | 0.872 |
| *B. subtilis* | 1,866 | 408 | 0.924 | 111 | 0.811 |
| *S. oneidensis* | 2,587 | 837 | 0.901 | 16 | 0.500 |
| *R. solanacearum* | 2,600 | 777 | 0.874 | 21 | 0.381 |
| *P. aeruginosa* | 2,781 | 508 | 0.933 | 84 | 0.810 |
| **iML1515 (*E. coli*)** | **3,053** | 778 | **0.990** | 26 | 0.846 |

Spearman(curated size, precision) = **+0.476 (p = 0.23)**, and the best-curated model in
biology scores 0.990 while the least-curated scores 0.800. Directionally exactly what
incompleteness predicts, **not significant at n = 8**.

**2. The false calls land on reactions other curators did include.** Share of a reaction's
*other* 7 curated models that contain it:

| | n | median | in >= 4 of 7 |
| --- | --- | --- | --- |
| false Pfam calls | 329 | 0.286 | 0.301 |
| true Pfam calls | 3,812 | 0.857 | 0.817 |
| absent from this model and not called (control) | 30,900 | 0.143 | 0.145 |
| **no-homology false calls** | **108** | **0.571** | **0.509** |

Among reactions absent from a model, a Pfam call doubles the chance it is in >= 4 of the other
7 (0.145 -> 0.301; **0.509** for no-homology calls), p = 1.6e-34. **But this is confounded**: a
family calls a common reaction partly because common reactions have more reference members, so
"false calls are on common reactions" is partly a property of the caller. The test cannot
separate "real but unannotated" from "biased toward common reactions".

**3. The coherence test splits the pool, and it is the informative one.** Share of a reaction's
metabolites already present in the model it is missing from, against random absent reactions as
the control (true calls are excluded as circular — a reaction in the model has all its
metabolites in the model by construction):

| | n | median metabolites present | fully contained |
| --- | --- | --- | --- |
| **all false calls** | 329 | **0.500** | 0.198 |
| absent and not called (control) | 20,000 | **0.714** | 0.259 |
| **no-homology false calls** | **108** | **0.800** | **0.417** |

**The bulk of the false calls are less coherent than a random absent reaction** — they drag in
orphan metabolites, which is what a wrong call looks like, not a curation gap. **The
no-homology subset is more coherent than the control**, which is what a gap looks like.

**4. Composition confirms the split.** All false calls are **54% transport**; no-homology false
calls are **82% enzyme**, the same as the true calls (90%). Transport is where a Pfam family
cannot name its substrate — the MATE-efflux and TonB cases from the query-side entry — so the
incoherent bulk and the transport share are the same failure.

**One alternative explanation tested and mostly dismissed.** Several false calls are reactions
a curated model can hardly lack (`R_ATPS4rpp` ATP synthase, `R_PPCK`, `R_NO3R1bpp`), suggesting
the model holds an equivalent reaction under a different BiGG id — and matching by id alone is
a known flaw of this comparison. Matching by **signed stoichiometry, either direction**, against
each model's full reaction set: only **6 of 108** no-homology false calls (5.6%) and 7 of 329
overall are duplicates. Precision on the gap moves **0.760 -> 0.773**, overall 0.921 -> 0.922.
Namespace variance is real but small here; `R_ATPS4rpp` is not among the duplicates, so its
proton convention genuinely differs from the model's version.

**Answer to the question.** **Yes for the no-homology subset, no for the bulk.** Of the 108
calls scored wrong where no reference carries the reaction, half are in >= 4 of the other 7
curated models, 82% are enzymes, and they fit their target network better than random. A good
number are probably real. The other ~220 false calls — transport-heavy and less coherent than
random — are Pfam errors. So **0.76 precision on the gap is a lower bound**, plausibly nearer
0.85-0.9; settling it needs evidence outside curated models (TnSeq fitness, Biolog,
metabolomics), which the 20HM collection's plans already call for.

**But it does not rescue the refutation, and this is the load-bearing point.** The
distant-variant hypothesis died on **recall**, not precision: Pfam calls 342 of 6,552
homology-free reactions. If every one of the 108 disputed calls were real, recall goes
**5.2% -> 6.8%** (450 of 6,660) — both numerator and denominator move. Unannotated truth makes
the shortlist cleaner; it cannot make a 5% detector a 50% one.

Scripts: `pfam_evidence/unlabelled.py`, `unlabelled.json`, `dupes.json`.

**Usefulness:**
- **A:** the gap shortlist is better than it scored — ~43 reactions per genome at a true
  precision plausibly near 0.85, so it is worth carrying into the experiment ranking.
- **A:** the refutation stands on recall, which no amount of unlabelled truth can move. Useful
  to have checked rather than assumed.
- **Method:** a false-positive pool is not homogeneous. Metabolic coherence against a random
  control split it in two, and the split lines up with transport-vs-enzyme — neither visible
  from a precision figure.
- **Method (standing flaw):** this comparison matches reactions by id. Here that costs only
  1.3 points of precision, but it is a real bias and the fix is one stoichiometry pass.

### 2026-12-18 — Calibrating the gene-less prior by provenance, and it fixes the archaeal blind spot

A gene-less draft reaction is not one thing. It can be spontaneous (needs no gene by
definition), a transport reaction (BiGG GPRs are sparse there for curation reasons, not
biology), a reaction no reference model anywhere associates a gene with (so the absence of a
gene here is no information at all), or an enzymatic reaction with plenty of reference GPRs,
where absence *is* informative. **Provenance** is that distinction, computed from the reference
database and the universe only — never from the genome being modelled (`provenance.py`).

Two properties make it worth more than the Pfam features: it is free for any new genome, and
**unlike the per-reaction random effect it is defined for reactions the calibration set has
never seen**. That is the gap measured the same day — 0 of 353 archaea-only reactions have a
fitted reaction effect, and the effect is the largest single term in the model.

**1. The classes, on the 36,157 gene-less rows of the 8 curated genomes** (base rate 0.181):

| provenance | n | share | P(real) |
| --- | --- | --- | --- |
| transport, has GPRs | 6,740 | 0.186 | 0.168 |
| no GPR anywhere in the reference | 9,464 | 0.262 | 0.174 |
| enzymatic, has GPRs | 19,423 | 0.537 | 0.180 |
| **spontaneous** | 530 | 0.015 | **0.519** |

**The top-level classes barely separate, and one hypothesis dies here**: "no GPR anywhere"
should have been the pure no-information class and is **0.174, indistinguishable from the
0.181 base rate** — so it is neither evidence for nor against. Only spontaneous stands out, at
2.9x the base rate, which is what CarveMe's own `spontaneous_score` already encodes and what
the thread's `calib` prior set to 0.97 by hand (measured here: 0.52 — the hand-set value was
far too high).

**The graded version is where the signal is.** Within "enzymatic, has GPRs", by how many of the
650 reference models carry a GPR for that reaction:

| reference models with a GPR | n | P(real) |
| --- | --- | --- |
| 1-5 | 12,864 | **0.118** |
| 5-25 | 3,254 | 0.222 |
| 25-100 | 991 | 0.211 |
| **> 100** | 2,314 | **0.453** |

**2. Against the alternatives, on the gene-less rows, held out by genome:**

| features | AUROC | AP | Brier |
| --- | --- | --- | --- |
| evidence only (Pfam + DIAMOND) | 0.4495 | 0.215 | 0.1456 |
| **evidence + provenance** | **0.6437** | 0.337 | 0.1394 |
| evidence + fitted reaction effect | 0.6987 | 0.375 | 0.1346 |
| **evidence + reaction effect + provenance** | **0.7101** | **0.402** | **0.1327** |
| provenance alone | 0.6431 | 0.294 | 0.1418 |

**Provenance alone nearly matches the fitted reaction effect** (0.643 against 0.699) and still
adds **+0.011 AUROC / +0.027 AP** on top of it. Set against the Pfam features' **+0.0007
AUROC** on the same rows, provenance is worth roughly **15x more**, and it costs one pass over
the reference GPR table.

**3. Held out by REACTION, which is the archaeal case measured on bacteria.** A reaction the
calibration set has never seen has no fitted effect, so it falls back to the population mean —
exactly the position every archaea-only reaction is in:

| features | AUROC | AP |
| --- | --- | --- |
| evidence only | 0.5440 | 0.247 |
| **evidence + provenance** | **0.6786** | **0.375** |
| evidence + reaction effect *(leaks — an upper bound)* | 0.7264 | 0.422 |
| provenance alone | 0.6756 | 0.344 |

**Provenance recovers 74% of the gap** between evidence-only and the (leaking) reaction effect,
0.544 -> 0.679 against a ceiling of 0.726. So for the 353 archaea-only reactions, and for any
reaction a bacterial calibration set has never seen, provenance supplies most of what the
reaction-identity term would have given. **This is the fix for the M. smithii blind spot**, and
it needs no archaeal curated model.

**4. Which features carry it**, added cumulatively on unseen reactions:

| | AUROC |
| --- | --- |
| evidence only | 0.5440 |
| + log reference-model count | 0.5851 |
| + log reference-gene count | 0.5849 |
| + spontaneous flag | 0.5901 |
| + transport flag | 0.5952 |
| + no-GPR flag | 0.6474 |
| + reversibility | 0.6510 |
| **+ number of metabolites** | **0.6784** |

**The reaction's own structure is half the signal, and that was not the hypothesis.** The
GPR-count features — the ones provenance was designed around — give +0.05; the structural
features (no-GPR flag, reversibility, **size**) give +0.08 more, with the metabolite count
alone worth +0.027. Coefficients: spontaneous **+1.61**, log models +0.31, no-GPR +0.28,
reversible +0.21, **n_mets -0.19**, transport -0.44. A big reaction is less likely to be real;
a reversible one more so.

**Caveat on what the counts mean.** The reference-model count is partly a proxy for how common
a reaction is, which is what the reaction random effect captures directly — hence provenance
adding only +0.011 when the effect is already present, and +0.135 when it is not. **The value
of provenance is transfer, not extra information in-distribution.**

**What to change in the joins.** The gene-less prior stops being a flat Q and stops needing a
curated model per organism:
- spontaneous -> ~0.52, **not the hand-set 0.97**;
- enzymatic, graded by reference-model count -> 0.12 to 0.45;
- transport -> 0.17;
- no GPR anywhere -> the base rate, i.e. genuinely no information, as the design hoped, though
  not for the reason it gave.

Scripts: `pfam_evidence/provenance.py`, `provenance.json`.

**Usefulness:**
- **A (usable):** a gene-less prior calibrated by reaction provenance, 0.644 AUROC from
  reference-database features alone, against 0.449 for sequence evidence. It replaces the flat
  Q and the hand-set spontaneous value, whose measured figure is 0.52 rather than 0.97.
- **A (fixes a named gap):** on reactions no calibration genome contains, provenance recovers
  74% of the reaction-identity term. That is what makes an archaeal draft scorable without an
  archaeal curated model.
- **Method:** the hypothesis that drove the feature set ("no GPR anywhere means no
  information") is right in its conclusion and wrong in its mechanism, and the structural
  features nobody proposed carry more than the designed ones.

### 2026-12-18 — Four-way comparison on the 20HM panel: both pipelines build a methanogen with no methanogenesis, and Pfam can see it

Arms: **CarveMe 1.6.6** (models on disk), **CarveMe-GutMicrobes 0.4.8** on the 2025 data,
and **probability annotation + D2 gap-fill** with the Pfam features on and off
(`compare/build_prob.py`, `fourway.py`). 21 panel genomes plus **M. smithii**, whose genes were
called here (pyrodigal, 1,782 proteins) since it is absent from the 21-genome metabolic run.

**Arm 3 as built.** Include a universe reaction when the calibrated posterior says it is more
likely present than not (P >= 0.5, from gene evidence with bitscore continuous, Pfam class and
score, provenance, and the per-reaction effect where one exists); keep exchanges, biomass and
maintenance as structure rather than evidence; then repair growth with **one prior-weighted
completion LP** — open every excluded reaction, charge its flux by log-odds-against, require
growth — and prune additions carrying no flux. No parsimony objective anywhere. 7-18 s per
genome.

| arm | genomes | median reactions | note |
| --- | --- | --- | --- |
| CarveMe 1.6.6 | 21 | **1,384** | parsimony MILP |
| probability + D2, with Pfam | 22 | **2,051** | P >= 0.5 then completion LP |
| probability + D2, no Pfam | 22 | 2,099 | the Pfam ablation |
| CarveMe-GutMicrobes | **0** | — | **still running** — 54 min per genome under scip and none finished; 22 in 5 parallel streams |

Median pairwise Jaccard: CarveMe against either probability arm **0.44**; the two probability
arms against each other **0.973**. So the probability arm is ~50% larger than a parsimony
reconstruction and the Pfam ablation barely moves it — 0-17 reactions gained, 26-77 lost per
genome, Jaccard 0.95-0.99. **A probability threshold is not a parsimony objective**, and the
difference between the two reconstructions is far larger than anything Pfam does.

**Two defects in arm 3, stated rather than hidden.** It attaches no GPRs, so its "gene-less
fraction" reads 1.000 and is meaningless; and the reachability repair in the first version
added 37 reactions of which the prune dropped 30 — it ranked by probability without checking a
reaction could fire — so it is now a diagnostic and the completion LP does the work.

**The result that matters, and it is about the shared reference, not about arm 3.**
*M. smithii* is a methanogen. In the archaeal universe, 28 reactions touch methanogenesis
cofactors (CoM, CoB, F420, H4SPT, methanophenazine).

| | methanogenesis reactions | MCR present? |
| --- | --- | --- |
| CarveMe 1.6.6 | **7 of 28** (all F420-related, all with GPRs) | **no** |
| probability + D2 | 0 of 28 above P = 0.5 (median P **0.107**) | **no** |

**Both automated methods build a methanogen without methyl-coenzyme M reductase**, the
defining enzyme of methanogenesis. All 28 reactions have **zero DIAMOND gene support** and all
are Pfam-class `nofam`.

**But Pfam sees the pathway completely.** The `--cut_ga` scan of this genome returns the whole
MCR complex — `MCR_alpha`, `MCR_alpha_N`, `MCR_beta`, `MCR_beta_N`, `MCR_gamma`, `MCR_C`,
`MCR_D` — the entire eight-subunit Mtr complex (`MtrA`-`MtrH`), `FTR`, `F420_oxidored`,
`F420_ligase`, `CofH_C`, `McrA_Arg_MT_C` and `Methan_mark_11_N`. There is no ambiguity in the
genome at all.

**Why that knowledge cannot reach the model, precisely.** `R_MCR` has a GPR in **1 of the 650
reference models** (iAF692, 3 genes). The Pfam -> reaction ladder is trained on those same
reference labels and needs >= 5 members for a call, so **MCR is permanently below the threshold
and the ladder can never propose it.** Pfam holds the information; the label source does not.
iAF692's 668 proteins are in the reference FASTA, so this is not a missing-sequence problem —
*M. smithii*'s MCR is simply too far from *M. barkeri*'s for DIAMOND at these settings.

**This bounds the earlier refutation rather than overturning it.** "Pfam adds +0.0007 AUROC"
was measured on 8 genomes the reference covers well, and stands there. Where the reference does
*not* cover the organism, Pfam carries information nothing else in the pipeline has — and the
pipeline still cannot use it, because the family-to-reaction map is derived from the reference
it is meant to compensate for. **The fix is not more Pfam; it is a curated family-to-reaction
mapping** (KEGG KO, MetaCyc, Pfam -> EC) instead of one learned from reference GPRs. That is
exactly the E3 tier in the 20HM collection's `evidence-graph-plan.md`, and this is the first
measurement showing what it would buy.

**And it is an argument for the thread's own framing.** A threshold discards everything the
evidence is silent about: `nofam` with no gene is the no-information class, which the
provenance work measured at the base rate (~0.17), so at P >= 0.5 it is deleted. A posterior
over networks under a **phenotype constraint** — "this organism produces methane" — keeps
methanogenesis on evidence the threshold throws away. The user's standing constraint against
single-optimum models is, in this case, also the only thing that recovers the organism.

Scripts: `compare/{build_prob,annotate22,prior22,fourway}.py`, `compare/fourway_models.tsv`.

**Usefulness:**
- **A/C:** a reconstruction arm driven by the calibrated posterior and one completion LP, 22
  genomes in minutes, with no unitless scores. Gaps: no GPRs attached, threshold unvalidated.
- **A (the finding):** two independent pipelines omit the defining pathway of a panel member,
  and the genome evidence for it is unambiguous. A concrete, bounded case where annotation
  uncertainty is the binding constraint on GCMM construction — the end goal's first clause.
- **A:** the family-to-reaction map, not Pfam sensitivity, is the bottleneck. Measured: 1 of
  650 reference models carries an MCR GPR.
- **Method:** verify a pathway by its cofactors, not by reaction-id keywords. The keyword pass
  returned 77 "methanogenesis-like" reactions that were aminopeptidases and methylthioribose
  isomerase, and would have reported the pathway present.

### 2026-12-19 — The MCR threshold, revisited: the recorded mechanism was wrong, and two fixes

The previous entry recorded that `R_MCR` "has a GPR in 1 of the 650 reference models (iAF692, 3
genes) ... needs >= 5 members for a call, so **MCR is permanently below the threshold**". That
mechanism is **retracted**. Measured (`pfam_evidence/nmin.py`, no solves): `R_MCR` had **0 pure
(family, reaction) pairs at any `n`, including n=1** — it never reached the member threshold,
because it was deleted from the label set before any family was counted.

**Defect 1 — the reference side trained on one domain of life.** `ref_side.py` filtered the GPR
table to `universe_bacteria.txt`. `R_MCR` and `R_MCMMT` are archaea-only, so `isin(uni)` removed
them outright. `R_MCMMT` has **54 GPR rows** — ample at any threshold — and was removed for the
same reason. Scale: **353 archaea-only reactions, 266 carrying a GPR, 28,817 gene rows**, all
invisible to reference-side training. Fixed: `UNIV` env var, default `bacteria+archaea`.

**Defect 2 — `NMIN` gated on curation depth and called it evidence.** `pure()` emitted a
reaction when `k/n >= TAU` and `n >= NMIN = 5`. Measured over clan/pf/arch:

| | clan | pf | arch | total |
| --- | --- | --- | --- | --- |
| pure pairs kept (n >= 5) | 185 | 866 | 1673 | 2,724 |
| **suppressed by `NMIN`** | 505 | 1298 | 5747 | **7,550** |

**73.5% of pure pairs discarded, and 1,208 reactions unreachable at any `TAU`.** The decisive
number: every suppressed pair has purity **exactly 1.0** (mean 1.0, min 1.0, at every n from 1
to 4). `TAU` already removes mixed families; `NMIN` was removing **unanimous** ones. Three
failures: a hard zero stands in for a wide interval, so a 3/3 family is reported identically to
no evidence at all; "the family is mixed" and "I have seen three proteins" collapse onto one
output; and **`n` counts proteins in the reference GPR table, which is curation depth, not
biology** — MCR's n is 3 because BiGG holds one methanogen, not because the enzyme is doubtful.
The bias is systematic and falls on the under-curated lineages. Telling detail: `TAU` was made
sweepable and swept 0.7-1.0; **`NMIN` was hard-coded and never varied once.**

**Fix 2: a Beta-Binomial posterior, prior estimated not asserted.** Moment-matched on families
with n >= 20, where `k/n` is well measured: **Beta(0.1065, 0.6933)**, prior mean 0.1331, matching
the pooled share (`prior_fit.py`). A unanimous family's posterior share is 0.615 / 0.752 /
**0.818** / 0.856 / 0.881 at n = 1..5 and 0.967 at n = 20 — so the old cliff sat between n=4
(0.856) and n=5 (0.881), **0.025 of posterior deciding whether a reaction could exist.** The
posterior mean and `log n` of the calling family now go downstream as features.

**Effect of fix 1 alone — a null on accuracy, and a prerequisite.** On the **same 48,008 rows**
(the baseline's own reaction set): AUROC all 0.8772 -> **0.8775**, gene-less 0.7363 -> **0.7383**,
AP gene-less 0.4914 -> **0.4932**, ladder precision **0.797 -> 0.797**. The unrestricted numbers
read far better — AUROC 0.8820, ECE 0.0217 -> 0.0202 — and that is an artefact: **all 2,824 added
rows are `true=False`**, archaea-only reactions scored against eight bacterial benchmark genomes,
so prevalence falls 0.3495 -> 0.3301 and AUROC rises for free. Same trap as the retracted
0.76-vs-0.16 headline. What it bought: candidates 6,001 -> 6,354, labelled proteins 58,484 ->
59,943, and **`R_MCR` from 0 pure pairs to 8** — on the right families (PF02745/PF02249 MCR alpha,
PF02241/PF02783 beta, PF02240 gamma) — at precision unchanged to three decimals.

**Effect of fix 2 — `NMIN` was a point on a frontier it could not see.** Genus-held-out,
coarse-first:

| gate | called | precision | recall |
| --- | --- | --- | --- |
| `PMIN` 0.60 | 0.817 | 0.614 | 0.464 |
| 0.70 | 0.682 | 0.699 | 0.422 |
| 0.75 | 0.649 | 0.725 | 0.409 |
| **0.80 (shipped)** | 0.573 | 0.764 | 0.374 |
| 0.85 | 0.505 | 0.780 | 0.302 |
| 0.90 | 0.398 | 0.832 | 0.233 |
| **old `NMIN` = 5** | 0.466 | 0.797 | 0.307 |

The old gate lies roughly *on* this curve near `PMIN` ~ 0.86. **Replacing it buys no accuracy by
itself — it buys a sweepable knob and a continuous feature the model can price.**

**Both fixes, on the fixed ruler:** AUROC all 0.8772 -> **0.8788**, gene-less 0.7363 ->
**0.7397**, AP all 0.8518 -> **0.8532**, AP gene-less 0.4914 -> **0.4973**; ECE 0.0217 ->
**0.0195**, slope 0.962, monotone. Small, positive on every metric, calibration intact. The
meaningful one is **Pfam's margin over the no-Pfam control on gene-less rows: AP 0.4914 vs
0.4750 before, 0.4959 vs 0.4759 after, i.e. +0.020** — in the regime the channel exists for.

**The fitted effects confirm the diagnosis.** `pf_lnfam` **+0.212 [+0.044, +0.395], P(>0) =
0.995** — the model learns the family-size discount `NMIN` asserted. `pf_post` is +0.785 with a
CrI straddling zero [-1.687, +3.036], because thresholding at 0.8 leaves it only the 0.8-1.0
range: **the evidence in a thin family is carried by how many members it has, not by the share.**

**MCR is still not called, and that is the correct answer.** `R_MCMMT` (PF12176, n=3, posterior
0.818) is now called; `R_MCR`'s families are n=1-2 (posterior 0.61-0.75) and are not. `PMIN`
0.75 would admit its n=2 clan call at ladder precision 0.764 -> 0.725 — **not done**, because
tuning a global threshold until one test case passes is the original error with its sign
flipped. The posterior is behaving correctly: the reference set genuinely holds one to three MCR
proteins, and **no recalibration of a reference-derived gate manufactures evidence that is not
in it.** This is the gap the curated family-to-reaction map (KO / EC / Rhea) is for.

**Transferable rule: a minimum-sample gate is a refusal to answer standing in for a posterior.**
It is defensible only when the count it gates on measures evidence. Here `n` measured how many
reference models happened to include the clade, and the gate silently converted that into a
biological claim. Check what a filter's count actually measures before trusting its output.

Scripts (`pfam_evidence/`): `nmin.py`, `prior_fit.py`, `ref_side.py` (`UNIV`, `GATE`, `PMIN`),
`hier.py`. Baselines kept as `*.baseline.*`, arms as `hier_svi.fix{1,2}.json`.

**Usefulness:**
- **A:** the reference-side label set covers archaea for the first time — 353 reactions, 266 with
  GPR evidence. Required for any archaeal draft, and free of accuracy cost.
- **A:** the family-to-reaction call is now a probability with a measured prior instead of a
  pass/fail, so it composes with the other evidence channels rather than pre-empting them.
- **Method (the durable one):** two retractions in one pass, both from a filter whose count was
  not measuring what its name implied. The population-change trap caught itself a second time —
  quote metrics on a fixed row set, always.
- **Gap:** MCR still needs an evidence source independent of reference GPRs; `PMIN` is chosen on
  one frontier and not yet by downstream AUROC.

### 2026-12-19 — The curated family-to-reaction channel: Pfam -> EC -> reaction, and MCR appears

The previous entry closed with "MCR needs an evidence source independent of reference GPRs".
Built (`pfam_evidence/curated_map.py`, `curated_eval.py`). Downloads: Swiss-Prot reviewed
Pfam/EC (279,887 entries), MetaNetX 4.4 `reac_xref` + `reac_prop`, Rhea `rhea2ec` /
`rhea2kegg_reaction`, KEGG `link/reaction/ko` + `list/ko`.

**Stage 1, P(EC | Pfam family), is the strong half.** Swiss-Prot counts under the same
empirical-Bayes estimator as the reference gate: prior **Beta(0.1031, 0.4029)** from 12,042
pairs at n >= 20, 6,905 families, 17,029 (family, EC) pairs. For methyl-CoM reductase it gives
**PF02745 / PF02249 at 0.970 and PF02783 / PF02241 / PF02240 at 0.965, on 11-13 entries each**
— against n = 1-3 in the reference GPR table. The independent source has an order of magnitude
more evidence for exactly the reaction the reference set is blind to. It also behaves sensibly
where a family is promiscuous: PF00107 (ADH zinc-binding) scores 0.247 for EC 1.1.1.1 across
691 entries, which is honest rather than a failure.

**Stage 2 is where the identifier graph turns out to be broken, and that is a finding.**
MetaNetX 4.4 splits one chemistry across three MNXR ids: **MNXR108956** (EC 2.8.4.1, RHEA
12532-5, KEGG R04541, MetaCyc, seed rxn03127), **MNXR145558** (`biggR:MCR`) and **MNXR145559**
(seed rxn10569). They differ in one or two metabolites — protonation and heterodisulfide
variants. BiGG's own `R_MCR` xref points at **MNXR101423, which does not exist in 4.4**. So a
single-namespace lookup returns nothing, which is why an earlier probe here recorded "KEGG
R04541 maps to no BiGG reaction". **An identifier join is not a lookup; it needs several routes
and a chemistry fallback.**

Implemented as routes counted (`rhea`, `rhea2kegg`, `ko2kegg`, direct BiGG xref) plus an
equation-similarity hop at MetaNetX metabolite level. Two details were load-bearing:
**rarity weighting** — plain Jaccard is swamped by cofactors, since two unrelated 4-metabolite
reactions sharing water and a proton already score 0.33, exactly what MCR scores against its own
counterpart; IDF from the measured document frequency fixes it — and **one transitive hop**,
because the splits chain (108956 -0.57- 145559 -0.59- 145558) where the direct link is 0.31.
Path similarity is the product, so longer paths are penalised without asserting a cut-off. An
exact inverted index over metabolites makes it ~1 s per EC.

**Validation on the 8 curated genomes** (no holdout needed: Swiss-Prot and the identifier
databases are independent of the models being predicted). 44,007 (genome, reaction) calls over
5,623 reactions, and **the provenance hierarchy is real and measured**:

| route | n | precision | AP |
| --- | --- | --- | --- |
| **direct identifier xref** | 5,463 | **0.595** | 0.633 |
| chemistry route only | 38,544 | 0.311 | 0.351 |
| base rate | — | 0.347 | — |

**As a channel in the hierarchical fit it is null on this benchmark** — fixed ruler (48,008
rows) AUROC 0.8788 -> **0.8790**, gene-less AP 0.4973 -> **0.5000** — for the third time with
the same bound: on 8 well-curated bacteria, homology already explains nearly everything. The
fitted effects are the useful part:

| feature | log-odds, 95% CrI | P(>0) |
| --- | --- | --- |
| `cur_sim` (equation match) | **+0.882 [+0.404, +1.361]** | 1.00 |
| `cur_lroutes` (routes agreeing) | **+0.605 [+0.245, +1.004]** | 0.998 |
| `cur_direct` (a direct xref exists) | -0.276 [-0.806, +0.215] | 0.12 |
| `cur_call` (a call exists at all) | -0.054 [-0.205, +0.114] | 0.25 |

**How well the chemistry matches and how many independent routes agree carry real signal; the
bare existence of a curated call carries none,** and `cur_direct` adds nothing once similarity
is in the model. So provenance should enter as continuous agreement, not as discrete tiers — the
tiering above is a description of the data, not a design to hard-code.

**The test case it was built for passes.** On *M. smithii*, 1,565 Pfam families give 3,649
curated calls into the archaeal universe, and **25 of the 28 methanogenesis reactions are
proposed, `R_MCR` among them** (score 0.324, via PF02249 / EC 2.8.4.1 on the chemistry route;
`R_MCMMT` scores 0.732 on a direct xref). Both CarveMe pipelines omit MCR entirely and the
learned ladder cannot reach it at any threshold.

**Read the scores as candidates, not as calls.** 0.32 is low, and the chemistry route's measured
precision is 0.311 — barely above the 0.347 base rate. The right consumer is a posterior over
networks under a phenotype constraint ("this organism makes methane"), not a P >= 0.5 cut: a
threshold deletes exactly the evidence that recovers the organism.

**Operational note, costly twice:** two jobs died with zero output and no traceback. The box has
24 GB and was down to ~137 MB free with the 66 MB MetaNetX tables, jax and a carve MILP resident
at once. **An empty log plus a vanished process is OOM, not a crash** — the same class as the
"a background job is not dead because it stopped printing" rule already on file.

Scripts: `pfam_evidence/{curated_map,curated_eval}.py`, `curated_calls.tsv.gz`,
`curated_eval.json`, `hier_svi.fix3.json`.

**Usefulness:**
- **A (the one that matters):** a reaction-proposal channel that does not inherit the reference
  set's taxonomic bias. It recovers the defining pathway of a panel member that both production
  pipelines omit — the end goal's annotation-uncertainty clause, on a real failure.
- **A:** `P(EC | family)` from Swiss-Prot is reusable on its own: 6,905 families with calibrated
  EC posteriors, independent of any GEM.
- **Method:** identifier databases disagree with themselves. Route count and chemistry
  similarity are measurable and worth fitting; a namespace join on its own is not trustworthy.
- **Gap:** precision on the chemistry route is near the base rate, so this needs the phenotype
  constraint to be useful; and it is validated on bacteria while its value is on archaea.

### 2026-12-19 — D2 screen: each 20HM member against M. smithii, with methane required

*M. smithii*'s P >= 0.5 draft **grows but cannot make methane** (max `EX_ch4_e` = 0 in all three
probability arms) even though `MCR` is now in it: MCR has no substrate, because the other 25
pathway reactions sit below threshold. A threshold deletes exactly the evidence that defines the
organism, which is what D2 plus a phenotype constraint is for.

**Phenotype completion.** `EX_ch4_e >= 0.1` and growth `>= 0.1` as constraints, excluded
universe reactions opened at log-odds-against: **51 reactions added, max CH4 305.7, growth
16.959 -> 16.958** — methane costs essentially nothing once the pathway closes. `HDR`
(heterodisulfide reductase, p = 0.391) and `MEOHtex` are in the completion.

**The route is wrong for the organism, and that changes the screen.** Left free, the completion
takes the cheapest route by prior, which is **methylotrophic** (methanol -> MCMMT -> MCR -> HDR)
— valid chemistry, wrong organism: *M. smithii* is hydrogenotrophic. Blocking the methyl donors
and re-completing still routes through an internally-made methanol and **secretes** CO2 rather
than fixing it, so the true Wolfe cycle is not reachable from this universe at these priors.
What it does require absolutely is **H2** (blocking H2 uptake gives CH4 = 0), which is the real
syntrophic currency, so the screen is meaningful on that axis even with the route imperfect.
**Check which route a phenotype completion picked before reading any interaction off it.**

**Demand, by D2 dual.** On an inorganic medium *M. smithii* makes no methane; opening uptake
bounds at a cost and minimising gives **methanol and H2, 0.1 each, dual +1.0000 on both** — both
strictly required, nothing else.

**Supply.** Maximising each member's secretion subject to growth >= 0.1 of its own maximum:
**7 of 21 can secrete methanol** (to 1000), **0 of 21 can secrete H2**.

**The interaction, priced in annotation uncertainty.** D2 applied to the supplier: open each
member's excluded reactions at log-odds-against, require it to secrete the metabolite while
growing, and report the cost **over and above the cost of growing alone**. Ranked by total:

| member | methanol | H2 | total | H2 rests on |
| --- | --- | --- | --- | --- |
| CP001820.1 | **0.000** | 0.178 | **0.178** | `HADPCOADH` (0.14) |
| CP002109.1 | **0.000** | 0.185 | 0.185 | `H2tex` (0.37); `HADPCOADH` (0.21) |
| CP027002.1 | 0.000 | 0.206 | 0.206 | `H2tex` (0.34); `HADPCOADH` (0.19) |
| CP070062.1 | 0.003 | 0.217 | 0.220 | `H2tex` (0.33); `HADPCOADH` (0.19) |
| ABFX02 | 0.000 | 0.221 | 0.221 | `H2tex` (0.33); `HADPCOADH` (0.18) |
| GCA_000164675.2 (worst) | 0.237 | 0.290 | 0.527 | — |

**The whole canonical syntrophy rests on one or two poorly-supported reactions.** For every
member the H2 handover needs only `HADPCOADH` (3-hydroxyadipyl-CoA dehydrogenase, posterior
**0.14-0.21**) plus H2 transport `H2tex` (0.33-0.37). Methanol is **free** for five members —
zero extra reactions.

**And the universe cannot represent gut H2 production.** No genome has any homology support for
`H2ASE_syn` (DIAMOND **0 of 22**, posterior 0.041-0.080), and the bacterial universe's only
general H2-producing reactions are that NADPH hydrogenase plus `HADPCOADH`/`DHPACCOAHIT`. Real
gut anaerobes make H2 with a **ferredoxin** FeFe-hydrogenase coupled to pyruvate:ferredoxin
oxidoreductase, which is not in this universe. So "no member can secrete H2" is a statement
about the reconstruction resource, not about the organisms.

**Two self-inflicted bugs worth the rule they give.** `EX_ch4_e` was in the list of bounds the
D2 probe reopens, so the reopen loop **erased the phenotype constraint** and the LP reported
that methane needs nothing — now asserted. And the supplier growth floor was first set from
*universe*-max growth rather than each member's own, which made the cost measure
distance-from-universe-max: methanol and H2 came out with near-identical costs on every genome,
which is how it announced itself. **A marginal cost needs its own baseline subtracted** — the
reaction attribution had the same defect until differenced against the growth-only completion,
and before that it named generic biosynthesis reactions for both currencies.

Scripts: `compare/{methanogen,pair_screen,pair_d2}.py`, `pair_screen.json`, `pair_d2.tsv`.

**Usefulness:**
- **A x B (the join this thread wants):** an interaction screen whose output is a *price in
  annotation uncertainty* — which reaction, at what posterior, the handover depends on. That is
  interaction potential with error bars from annotation, on a real community.
- **A:** the phenotype constraint recovers a pathway a threshold deletes, at no growth cost.
  Methane goes from impossible to 305 flux for 51 reactions the prior already ranked.
- **B:** a ranked, testable shortlist — `HADPCOADH` and `H2tex` in CP001820.1 / CP002109.1 are
  the two reactions to check first if the H2 syntrophy matters.
- **Gap:** the completion's route is methylotrophic where the organism is hydrogenotrophic, and
  the universe has no ferredoxin hydrogenase, so the H2 arm is a lower bound on what is really
  there. Fixing it needs universe reactions, not better priors.

### 2026-12-19 — Universe audit: one tracked modification, and four refuted hypotheses

After the D2 screen found no member could secrete H2, four universe additions were proposed —
ferredoxin hydrogenase, PFOR, Fmd/Fwd, Mch. **All four were wrong.** The useful output of this
round is the refutation and the method that produced it.

**The unbiased census.** Rather than looking for the reactions a pathway hypothesis predicts,
enumerate every reaction the curated Pfam -> EC -> reaction chain reaches from each genome's own
domains and report those the universe lacks. Rule declared before looking: P(EC|family) >= 0.50,
**direct** identifier xref only (the tier measured at precision 0.595), reaction absent, ranked
by prevalence; no pathway privileged. It took four passes:

| pass | coverage test | reactions | what it got wrong |
| --- | --- | --- | --- |
| 1 | reaction id absent | 885 | top ranks all eukaryotic compartment duplicates (`PGKm`, `ENO_h`, `CYTK1n`) |
| 2 | EC absent | 116 | too coarse |
| 3 | **chemistry** absent (IDF equation similarity) | 227 | alternative ids for covered chemistry (`PGI3` where `PGI` is present) |
| 4 | + prokaryotic source | 81 | still carried `r0###` Recon duplicates |
| **final** | **passes 2 AND 4** | **49** | — |

**The conjunction was the fix, and I had both halves and used them separately.** EC-level alone
keeps alternative ids; chemistry-level alone keeps same-EC duplicates whose equations differ in
detail. Intersecting removes ~half of each list: 1,078 and 864 rows -> **469**.

**What survives** (49 reactions, 46 ECs, >= 12 of 22 genomes) is coherent and peripheral:
quinone methyltransferases (`DMQMT`, `OHPHM`, `OMBZLM`), LPS (`KDOPS`), dTDP-rhamnose
(`TDPDRE/R`), cobalamin (`ADOCBLS`, `CBIAT`, `CCGS`), galactofuranose (`UDPGALM`), lipid A
modification (`UDPKAAT`), glycerol-1-phosphate dehydrogenase (`G1PDH`). Cell-envelope and
cofactor chemistry — where a curated universe thins out. **Not verified per item**, and given
this round's hit rate nothing in it should be acted on without the same three checks.

**The four refutations, each a distinct failure mode:**

| proposed | reality |
| --- | --- |
| PFOR | present as `POR_syn`, selected in the drafts at p = 0.746 |
| Mch | present as `R_MTSPC`; I searched the id `MTSPCT`, which does not exist |
| Fmd/Fwd | **no BiGG reaction and no Pfam family** for EC 1.2.99.5 — adding it would be writing chemistry |
| ferredoxin hydrogenase | present — it **is** `FNRR3`, equation similarity **1.000** to BiGG `R_HYDA` |

Also retracted: that pass 2's EC filter was a false negative hiding `HYDA`. It was not; `FNRR3`
genuinely is that enzyme. The filter was right and the pathway intuition wrong, three times.

**The real cause, fully traced on `ABCC02`.** Every piece is present — `FNRR3` (p=0.805),
`POR_syn` (0.746), `H2tpp` (0.827), `EX_h2_e` (0.939), ferredoxin producers — and max H2 is 0.
Two things block it and **both are needed**: `H2tex` (p = **0.413**, below our 0.5 threshold)
and `FNRR3`'s bounds. as built 0 / +`H2tex` 0 / +`H2tex` + reversible `FNRR3` **1000**.

**The one modification, and why it is an override rather than a fix.** `FNRR3`
(`fdxo_2_2_c + h2_c --> fdxrd_c + 2 h_c`) is bounded `(0, 1000)`: H2-consuming only, so
syntrophic H2 production is structurally impossible for every genome at any confidence.
Relaxed to `(-1000, 1000)` on enzymology (reversibility *is* the mechanism of interspecies H2
transfer), with PF02906 in 16/21, PF02773 in 20/21, PF00037 in 19/21. **Result: 4 of 21 members
now secrete H2, from 0** — and exactly those with `H2tex`; every genome without it stays at 0
regardless. So the remaining gate is our threshold, not the universe.

**A systematic bounds audit was run and is a negative result.** Comparing every shared reaction
against `bigg_universe.xml` flags **6,399** reactions as one-way in the domain builds — until
one checks the source, which is **100% `(-1000, 1000)` across all 25,348 reactions**. It carries
no directionality at all, so the domain universes are *adding* curation (63% of
`universe_bacteria` irreversible), not stripping it. **`FNRR3`'s bound was chosen, not
defaulted**, which changes the upstream message from "a bug" to "a question". Only `FNRR3` was
touched; no claim is made about the other 6,398. **Lesson: before reporting a systematic defect,
check whether the baseline encodes the property at all.**

**Everything is tracked.** `universe_modifications.tsv` / `.json` records each change with its
evidence, whether it overrides curation, and three FLAG rows for defects that are *ours* —
`H2tex` and `FMFTSPFT_b` (0.499, misses by 0.001) are threshold artefacts, and the eukaryotic
contamination was in our candidate space, not their universes. Originals are never edited;
patched copies live in `universe_patched/` and `build_prob._universe()` prefers them.
`universe_feedback.md` is the upstream report, including the four refutations, since each is a
mistake another user of the universe could repeat.

Scripts: `compare/{universe_gaps,gap_filter,gap_filter2,gap_filter3,bounds_audit,universe_mods}.py`,
`_domains.py`; `universe_gaps_final_ranked.tsv`, `universe_feedback.md`.

**Usefulness:**
- **A:** H2 syntrophy is representable for the first time — the binding constraint was one
  reaction bound, not annotation and not reaction content.
- **A:** a vetted 49-reaction candidate-gap list, with a four-pass method whose failure modes
  are documented, reusable on any genome set against any universe.
- **Method (the durable one):** an id-level gap search is dominated by namespace artefacts; a
  chemistry-level one by alternative ids; only the conjunction is usable. And a hypothesis-led
  search for missing reactions had a 1-in-4 hit rate against a census that cost less.
- **Upstream:** a reproducible report for the CarveMe authors that distinguishes their issue
  (one bound) from ours (two thresholds, one contaminated candidate space).
- **Gap:** the 49 are unverified per item; the *M. smithii* methylotrophy question is unresolved
  and was deliberately not "fixed" by adding reactions.

### 2026-12-19 — VFA interactions, and a systematic bounds review that half works

The interaction screen was pointed at methane because that was the question asked, then at
folate/menaquinone/haem when the vitamin census found producer/recipient structure. Both were
hypothesis-testing one metabolite at a time. The user's objection -- "why do I need to point at
anything?" -- is correct and the census is cheap unpointed, so the work below is the unpointed
version plus what it exposed about the universe's bounds.

**Vitamin synthesis is covered in the reference set**, which separates this cleanly from the
earlier gap hunts: the bacterial universe makes 9 of 10 de novo (cobalamin's `adocbl_c` is
absent entirely). On the panel, B3/B6 have 21 producers, B1 20, B2 16, B5 15 -- so the gap-fill
importing thiamine transport was filling a gap the organism could close itself. The scarce ones
are **folate (9 producers), menaquinone (3), haem (3), biotin (0 despite the universe being
capable)**. So the interaction space is not thin; it was not where I was looking.

**The handover census, unpointed.** Two LPs per (genome, metabolite): can it be exported while
the organism grows (donor), and does allowing its uptake raise growth (consumer). The first
version used "is it REQUIRED" as the recipient test, which only applies to what the medium
supplies -- so VFAs, succinate and lactate all read "not required" **by construction**, and the
question could not be asked. Replacing it with uptake-benefit tripled the table, 10 -> 30
metabolites, and **nucleobases dominate**: uracil 20x18, guanine 17x13, thymine/inosine/adenine
17x10 each. Purine/pyrimidine salvage is a real and well-documented gut cross-feeding axis, and
it was invisible before because mGAM does not supply nucleobases.

**The VFAs needed three separate fixes and each was a correction to something I had just
reported.** (i) "VFA transporters score below threshold" -- **wrong**, `ACtex` is 0.825 and in
the draft; I checked four hand-picked ids and generalised. (ii) "acetate cannot be exported by
this universe" -- **wrong**, it can; the draft missed the inner-membrane step (`ACt2rpp` 0.22,
`ACt4pp` 0.48). Acetate is a reconstruction problem; butyrate and propionate were the universe
problem, and I conflated them. (iii) "the threshold is the problem for VFAs" -- wrong for
butyrate and propionate, where **no** threshold change helps because no outward route existed.

**The transport survey is the measurement that should have come first.** 583 exchangeable
metabolites: **250 import-only, 0 export-only, 67 with no diffusion route at all.** A universe
that can absorb but not excrete. Butyrate, propionate, D-lactate, hexanoate and octanoate are
import-only -- two of the three major gut SCFAs. SCFAs cross membranes by non-ionic diffusion of
the protonated acid, and an ion symporter is thermodynamically reversible anyway, so this makes
the dominant cross-feeding currency of a gut community unrepresentable.

**Independent of any biochemistry, the identifiers contradict the bounds.** In BiGG the trailing
`r` in `*t2r` / `*t2rpp` / `*tr` / `*trpp` denotes a reversible transporter. **129 of the 141
reactions so named are set (0, 1000) -- 91%.** And L-lactate can be exported while D-lactate
cannot, which is not a defensible asymmetry between enantiomers.

**Full relaxation of those 129 is safe and substantial.** With every exchange closed, biomass
and `atp_c, nadh_c, nadph_c, accoa_c, pyr_c, glu__L_c, f6p_c, but_c, ppa_c, ac_c, lac__D_c` are
all 0 before and after -- zero probes worsen -- while **38 of the 250 import-only metabolites
become exportable**, including butyrate, propionate, hexanoate and twelve peptides.
`universe_modifications.tsv` now carries 8 applied modifications and 4 flags.

**Corrected flag:** the universe does NOT generate ATP from nothing. `h_p` (periplasmic proton
pool) reaches 1000 with all exchanges closed; `atp_c` is 0. An earlier note here said ATP and
overstated it -- the probe returning 1000 was ATPM, whose flux the proton pool supports without
net ATP synthesis. Present before any modification and unchanged by all of them.

**The VFA axis is now measurable, from the posterior.** Sampling each genome's network from its
posterior over the patched universe with no gap-fill (`gibbs_networks`, 30 samples): panel means
**L-lactate 0.68 > succinate 0.61 > propionate 0.40 > D-lactate 0.28 > acetate 0.27 > H2 0.23 >
formate 0.19 > butyrate 0.12**. Butyrate discriminates best -- *C. bolteae* 0.77, *Coprococcus*
0.30, eight organisms at 0.00 -- and *V. parvula* at propionate 0.73 / succinate 0.93 /
butyrate 0.03 is right for a succinate-pathway propionate producer. These are **capability
probabilities under annotation uncertainty, not fluxes**.

**One clear prediction failure, traced.** *R. intestinalis* is a canonical butyrate producer and
scores 0.03. Cause is NOT the pathway -- it carries `ACOAD1fr` 0.918, `T2ECR` 0.760, `ACOAD1`
0.553, better than *C. bolteae* on two of three. It is (a) **`BUTCT`**, butyryl-CoA:acetate
CoA-transferase and the dominant butyrate-FORMING route in the gut, written
`accoa_c + but_c --> ac_c + btcoa_c` and irreversible, so the universe can only CONSUME butyrate
by it, while `BUTKr` (the alternative route to the same product) is reversible -- and (b) the
transporter, `BUTt2r` 0.186 against *C. bolteae*'s 0.708, leaving only a two-step chain at
0.35 x 0.29 ~ 0.10. Relaxing `BUTCT` moved it 0.03 -> 0.07: **a real defect, not the binding
one.** Third instance of this class after `FNRR3` and the symporters, and the first in a
metabolic enzyme rather than a transporter -- so the problem is not confined to transport.

**Hence a systematic review, which half works.** Four criteria, each from files already on disk:

| criterion | flagged | recovers the 12 hand-found cases? |
| --- | --- | --- |
| C1 identifier encodes reversibility, bounds disagree | 129 | 4 |
| C2 identical MetaNetX chemistry, bounds disagree with a reversible sibling | 157 (140 groups) | 1 |
| C3 directionality-created dead-end metabolites | 16 | 0 |
| C4 minimal relaxation that unlocks an export | 268 | 6 |
| **union** | **526** | **8 of 12** |

**C2 is the find I did not anticipate and the strongest for an upstream report**: 157 reactions
chemically *identical* to a reversible sibling in the same universe, judged with no biochemistry
at all. Pure self-inconsistency, independent of the naming argument.

**C4 took three iterations and the first two were wrong.** (1) count any flux in the fully
relaxed model -> 250/250 metabolites flagged and **78 "unlocks" attributed to the biomass
reaction**, which was the tell. (2) count flux in the forbidden direction -> still 2,171 of
3,810 (57%): relaxing everything at once lets the LP use reverse flux wherever convenient, not
only where needed. (3) **charge forbidden-direction flux and minimise it** subject to export
happening -> 268 reactions, one metabolite each, which is the signature of a correct minimal
attribution.

**And it still misses `FNRR3` and `BUTCT`, explicably.** C4 probes one consequence only --
export of an import-only metabolite. `FNRR3` enables H2 *production* and H2 was never
import-only; `BUTCT` is cytosolic chemistry that changes no metabolite's export class. **A
review ranked by consequence needs more than one consequence probe**; production and
growth-on-a-medium probes are the missing two.

Scripts (`compare/`): `vitamins.py`, `handover_census.py`, `transport_survey.py`,
`full_relax.py`, `vfa_posterior.py`, `census_posterior.py`, `but_recheck.py`,
`bounds_review.py`, `universe_mods.py`; `universe_modifications.tsv`, `universe_feedback.md`.

**Usefulness:**
- **A x B:** the VFA and nucleobase cross-feeding axes are measurable for the first time, as
  posterior capability probabilities rather than binary draft properties.
- **A:** a 526-reaction bounds-review shortlist with two criteria (C1, C2) needing no
  biochemical judgement, reusable against any universe.
- **Upstream:** 250/583 import-only, 0 export-only; 129/141 naming contradictions; 157
  same-chemistry inconsistencies; and a corrected EGC statement.
- **Method (the durable one):** I diagnosed from hand-picked reaction ids and generalised, three
  times running, and was wrong each time while the survey was cheap and right. Also: when a
  ranking attributes anything to the biomass reaction, the attribution is broken.
- **Gap:** C4 needs production and growth probes; `R. intestinalis` butyrate is still wrong and
  is an annotation problem no bounds change reaches.

### 2026-12-19 — Scored against an experimental dataset, and the answer depends on which quantity you score

Detail and tables: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md). The
comparator turned out to be a supplementary table rather than an artefact: AGORA2's Table S4c
lists **experimentally observed** uptake, secretion and enzyme activity per strain (NJC19,
BacDive, Madin) already scored for six reconstruction tools including CarveMe. Europe PMC
serves it openly; the 7,302 models are behind a form and would only have produced another
model to agree or disagree with.

**The posterior scores 0.59 on exchange phenotypes and 0.90 on reaction presence.** Same
panel, same `p_cur` posterior, same day. On block `a` (NJC19 exchange, 18 of 21 species)
n-weighted mean AUC is **0.586** with nothing significant, landing on CarveMe's published
accuracy with better specificity and 0.25 accuracy points below curated AGORA2. On block `c`
(BacDive enzyme activity, 430 rows, 13 genomes) it is **0.897**, and it **beats the CarveMe
draft it was built from** on identical cells — accuracy 0.791 vs 0.687, sensitivity 0.825 vs
0.596 at equal specificity, right on 29 of 44 disagreements across 8 of 13 assays. Robust to
prior arm (0.872–0.897), leave-one-assay-out (0.877–0.917) and threshold (flat 0.5–0.9).

So **the failure is the composition, not the posterior.** Reaction presence is what this
project fits and it is in decent shape; predicting an exchange phenotype routes it through
presence → FBA → flux → exchange, and that is where 0.3 AUC goes. Any accuracy claim here has
to name which of the two it measured.

**Two error classes that no amount of sampling reaches.** (i) The positive direction of a "can
make" claim: urease mean P **0.63** on 13 organisms none of which show the activity, haem
predicted producible for *B. fragilis* and *B. theta* when haem auxotrophy is the clade's
defining requirement, MK-8 predicted not producible when it is measured leaving the cell.
Negative calls are reliable (8 of 9 cofactors), positive ones are not. (ii) **Universe
content**: four assayed activities — generic β-glucuronidase, α-fucosidase, β-mannosidase,
N-acetyl-β-glucosaminidase — have no representing reaction at all, and **curated AGORA2 misses
every observed fucosidase and NAG-ase identically**. These are the mucin- and
glucuronide-foraging activities that structure gut ecology, so it is a blind spot of the
reconstruction literature rather than of CarveMe.

Retracted the same day: the earlier "the butyrate posterior carries no information". NJC19
independently picks out the same five butyrate secretors the literature column did and gives
AUC 0.66 — the ranking is weakly right and the **level** is wrong (0.12 on a canonical
producer). An export number right in rank and an order of magnitude low is a score, not a
probability.

Scripts (`compare/`): `njc19_score.py`, `enzyme_map.py`, `enzyme_score.py`;
`njc19_panel.tsv`, `njc19_observed.tsv`, `enzyme_score.tsv`.

**Usefulness:**
- **A (construction):** first direct evidence that sampling over annotation-consistent
  networks *adds* information to the draft rather than smoothing it — but only on reaction
  presence, measured against experiment, not against another model.
- **A x B:** the composition presence → exchange is now the located defect, with a 0.3 AUC
  price tag, which is where effort should go rather than into the posterior.
- **Upstream:** a universe-content gap list (four assayed hydrolase activities + `adocbl_c`)
  that curation does not close, and an EC-based assay→reaction map reusable for any BacDive
  panel.
- **Method (the durable one):** score the posterior's own quantity. Scoring it through a
  simulation measured the simulation, and the two readings differ by more than every
  model-side intervention in this thread put together.
- **Gap:** blocks `b` (255 BacDive exchange rows) and `d` (10 Madin uptake) unmined; `b` would
  say whether 0.59 is the exchange task's ceiling or NJC19's particular media.

### 2026-12-19 — All four validation blocks, and the false positives have one cause

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md). Blocks `b` and `d` of
AGORA2 Table S4c turned out to be **carbon-source uptake**, not the exchange task block `a` is —
the `direction` column says so and the earlier note here guessed otherwise. Probed on networks
sampled by `gibbs_networks` exactly as `vfa_posterior.py` samples them, 173 cells over 15
genomes.

**The three blocks form a curve, not three results.** Reaction presence **0.90** → carbon-source
uptake **0.755** (pooled 0.782) → exchange secretion **0.59**, same posterior, same panel.
Uptake is presence plus a transporter and a catabolic route; secretion is presence plus a whole
flux distribution and its direction. **Accuracy decays monotonically with distance from the
fitted quantity.** Uptake beats the CarveMe draft on all three of accuracy, sensitivity and
specificity (+0.16 each), so the block-`c` win was not a property of enzyme assays. The
growth-benefit probe ranks identically (0.771) and cannot be thresholded — mean P 0.19 against
0.05 on a rich medium — so **the probe choice moves calibration and not ranking**.

**Urease traced, and it explains the whole positive-direction asymmetry** (`prevalence_prior.py`,
no solves). Two mechanisms:

1. **A prevalence prior overrides absence of evidence.** With no DIAMOND hit and no Pfam the
   posterior should fall back to a base rate, and for reactions with ≤20 genes in the reference
   GPR set it does (mean P 0.110, observed 0.143). It instead tracks reference prevalence:
   101–400 genes → P 0.342 at an observed 0.000; >400 → 0.346 at 0.105. **R_UREA has 574 genes
   over 164 reference models, the 97.5th percentile**, hence 0.38–0.55 on 13 organisms with no
   evidence at all. The other >400 reactions are `R_ALKP`, `R_LACZ`, `R_GALS3`, `R_BGLA` — so
   urease, the saturated alkaline-phosphatase assay and the saturated glucose/sucrose/mannose
   columns are **one mechanism with three symptoms**.
2. **Twilight-zone homology is priced like real homology.** A DIAMOND hit at ≤30% identity —
   **2887 calls in this panel** — carries median p_cur 0.768 against 0.987 at >90%, while
   precision against observed activity runs **0.000 (n=4) to 0.852 (n=27)**. P is nearly flat
   where precision spans the whole range. This is the most likely single cause of "reliable when
   it says no, unreliable when it says yes", and it is a **one-parameter fix**: make the DIAMOND
   channel's contribution depend on identity rather than on hit/no-hit.

The three *Bacteroides* urease calls (93–98% identity, 573–598 bits) are a separate case and may
not be errors: the reference set asserts urease for nine *Bacteroides*/*Parabacteroides* models
**including *B. ureolyticus***. A Europe PMC pass found no paper addressing urease in
*B. fragilis*, *B. thetaiotaomicron* or *B. uniformis* either way. The limit stands: no posterior
over a reference set can tell a correct reference GPR from a wrong one.

Refuted on the way: a GPR gene-count artefact inflating urease's prevalence (*M. populi*'s 483
urease rows are gene × protein pairs — 20 unique genes, a plausible operon plus paralogues).

Scripts (`compare/`): `carbon_score.py`, `carbon_report.py`, `prevalence_prior.py`.

**Usefulness:**
- **A (construction):** the first defect in this thread with a concrete one-parameter fix —
  identity-weighted DIAMOND evidence. Exposure is 2887 calls at ≤30% identity in 22 genomes.
- **A:** the prevalence prior is the second, and it is the reason "can make" claims are
  unreliable; it also retires three separate "high in both classes" observations as one artefact.
- **A x B:** the presence → uptake → secretion curve prices the composition directly (0.90 →
  0.73 → 0.59), so effort spent on the FBA composition has a measured payoff ceiling.
- **Upstream:** five more universe gaps (glycogen, inulin, pullulan, starch, tagatose). Every
  known gap is now one class — extracellular glycan foraging, which is what *Bacteroides* are
  selected for.
- **Method:** read a data column's own `direction` field before choosing a probe; and a
  suspicious call is traceable to its features in minutes with no solves, which is cheaper than
  any amount of reasoning about it.
- **Gap:** the two fixes are identified and unimplemented. The *Bacteroides* urease question
  needs a genome check for `ureDEFG` and nickel transport, not more literature search.

### 2026-12-19 — Asked to implement the two fixes; the training data refuted both

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "The two fixes are
refuted". The precondition check should have been the first thing run last turn and was not:
**what does `prior22`'s own training data say?** It is fitted on the 8 curated genomes with the
label *"is this reaction in the curated GEM"*, n = 50 832, and against that target both proposed
defects are correct behaviour:

| training behaviour | true rate | the panel's phenotype rate |
| --- | --- | --- |
| no evidence, reaction **common** in reference (>300 genes) | **0.398** | 0.105 |
| DIAMOND hit at **≤30% identity** | **0.695** | precision 0.000 (n=4) |

So the posterior is **well fitted and mis-read**. It estimates P(reaction ∈ a curated
reconstruction of this genome); it was scored as P(phenotype). Changing the prior to close that
gap would have been tuning on the validation set, so **neither fix was implemented** and last
turn's "one-parameter fix identified" is withdrawn. Caveat that cuts the other way and is not
resolvable here: the curated GEMs' own GPRs came from homology search, so the 0.695 is partly
circular — which weakens the training number without rescuing the fix.

**What was implemented is a target recalibration, and only its per-task form survives**
(`compare/phenotype_calibrate.py`, 475 pooled validation cells; AUC is invariant under a monotone
map, so Brier / log-loss / calibration gap are the measures).

| | Brier | log-loss | \|mean P − rate\| | acc @0.5 |
| --- | --- | --- | --- | --- |
| as shipped | 0.231 | 0.839 | 0.136 | 0.673 |
| **per-task shift, 1 parameter, held out by item** | **0.211** | **0.762** | **0.000** | **0.700** |
| per-task shift + slope | 0.302 | 3.596 | 0.198 | 0.685 |
| global shift, fitted on the other blocks | 0.245 | 0.906 | 0.179 | 0.679 |

**A global recalibration is worse than shipping it raw, because the blocks need opposite
shifts**: exchange under-predicts (mean P 0.354 against an observed 0.451 — a whole flux route
has to work out) while the presence-like tasks over-predict (0.542 and 0.529 against 0.347 and
0.414). **The sign of the target mismatch is task-dependent**, which is a stronger and more
useful statement than the mismatch itself. Two parameters overfit at this n (log-loss 0.50 on
enzyme against 4.23 on carbon).

This separates cleanly from the previous entry's result. The AUC curve — presence 0.90, uptake
0.73, secretion 0.59 — is about **ranking** and is a real composition effect. This is about
**level**, and it is task-signed rather than monotone. Different failures, different remedies,
and conflating them is what produced the refuted prescription.

**Usefulness:**
- **A (construction):** the operational rule, now measured — report the posterior as
  P(reaction present) uncalibrated, or fit a one-parameter shift against the labels of the
  specific task. Never globally; never a slope at this n.
- **A:** three candidate fixes refuted in one pass, two of them before any code changed, by
  reading the training data rather than the validation data. The prior needs no repair.
- **Method (the durable one):** before "fixing" a calibration, check the model's own training
  target. A number that looks miscalibrated against a new label set may be correctly calibrated
  against the one it was fitted on, in which case the fix is a relabelling problem and changing
  the model is fitting to the test set.
- **By-product:** a pooled 475-cell validation table and a cross-task calibration harness that
  will refute the next such proposal in seconds.
- **Gap:** the circularity of the training label (curated GPRs came from homology search) is
  unquantified and would need a GEM whose reactions were assigned without sequence evidence.
  The 6 open disagreements and the shuffled-annotation null are untouched.

### 2026-12-20 — The shuffled-annotation null, and it reprices the whole validation

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "The shuffled-annotation
null". Every AUC in that document answered "better than chance?" with chance unmeasured.
`compare/shuffle_null.py` refits nothing differently — same training data, seed, betas and
reaction effects, **refit reproduces the shipped posterior at r = 1.0000** — and permutes which
reaction each genome's evidence attaches to. Null A keeps reaction identity and the genome's
evidence budget, destroying only the pairing; null B permutes everything (chance).

| block | real | null A | null B | **real − null A** | 95% CI | real − null B | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c enzyme activity | 0.897 | 0.582 | 0.453 | **+0.316** | **[+0.18, +0.46]** | **+0.447** | **[+0.31, +0.58]** |
| b+d carbon-source use | 0.755 | 0.632 | 0.459 | +0.123 | [−0.03, +0.29] | **+0.299** | **[+0.16, +0.44]** |
| a exchange secretion | 0.587 | 0.549 | **0.642** | +0.038 | [−0.11, +0.18] | −0.057 | [−0.21, +0.09] |

**Only the enzyme block shows the annotation contributing** — +0.316 over the prior-only null with
the CI clear of zero, of which +0.13 is the reaction prior and **+0.32 is the genome's own evidence
landing on the right reaction**. **Carbon-source use beats chance and not the prior** (+0.299 vs
+0.123, CI [−0.03, +0.29]). **Exchange secretion beats neither**: both CIs contain zero and its
null B came out at **0.642, above its real 0.587**, inverting the ordering outright — three of nine
metabolites moving on n=18 each.

**So the CIs are load-bearing, and the first reading of this table was wrong.** Quoted bare, the
gaps read "+0.32 / +0.12 / +0.04, an eight-fold spread on a smooth curve". With `null_ci.py`'s
2000 within-item resamples there is **no curve**: one block where the annotation demonstrably
works, one where only the prior does, one where nothing does. The raw AUCs (0.90 / 0.76 / 0.59)
imply a gentle gradient over what is actually a cliff.

Null B first hung on both FBA-backed blocks at 99% CPU with a frozen log for 7 h — the GLPK
degenerate-cycling failure `CLAUDE.md` records, which a fully scrambled annotation provokes
readily. `LP_TIMEOUT` now caps every solve through one `_slim()` wrapper; at 10 s both blocks
completed and **the cap never fired**, so nothing is truncated and the hang is unexplained rather
than fixed. Two silent traps in adding it: optlang's GLPK map never emits `"time_limit"` (a capped
solve reads `undefined`, so the first counter was dead code and a truncated run would have looked
clean), and `vfa_posterior.py` has no `main()`, so the helper landed as call sites without
definitions — valid syntax, `NameError` at runtime.

**Also this pass: a published number of mine was wrong.** The carbon figures were taken from the
8-sample pilot, because the 30-sample job was launched with `nohup … &` — the wrapper exited,
fired a completion notification, and I scored the file still on disk. Caught when the null made
`carbon_report.py` print different per-metabolite AUCs from the same path; a tagged regeneration
is **bit-identical on all 173 cells**, so the file was fine and the numbers were not. n-weighted
AUC **0.725 → 0.755**, benefit probe 0.713 → 0.771, and **sucrose is withdrawn as an inversion**
(0.33 → 0.72; three inversions, not five). Both scorers now take `PRIOR_TSV` and `RUN_TAG` so a
variant cannot overwrite a baseline.

**Usefulness:**
- **A (construction):** the number the validation lacked. "The annotation is worth +0.32 on
  presence-like observables and +0.04 on secretion" is what decides where to use the posterior;
  "0.90 vs 0.59" was not.
- **A:** the enzyme arm is the one validated use, against a measured floor rather than an assumed
  one — and the null narrowed that claim rather than widening it: carbon and exchange are not
  distinguishable from their own priors.
- **Method:** a null that preserves everything *except* the association under test separates a
  model's two contributions — here prior vs evidence — where a chance baseline cannot. **Quote it
  with a CI**: at per-item n of 6-18 the bare gaps read as a smooth curve and two of the three
  were noise.
- **Method:** `nohup … &` inside a backgrounded call reports success when the wrapper exits, not
  when the work ends; see [[a-background-wrapper-is-not-the-job]]. Regenerate under a distinct
  tag and diff before publishing a number.
- **By-product:** `shuffle_null.py` plus `PRIOR_TSV`/`RUN_TAG` on three scorers — any future
  block gets its null for one re-sample.
- **Gap:** null B on the FBA blocks needs a per-solve LP time limit. The six open 40–70%-identity
  cells and the *Bacteroides* urease `hmmsearch` are still untouched.

### 2026-12-20 — The six open cells close without a new mechanism, and the GPR's gene counts are 97% placeholders

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "The six open cells are two
known classes". Two results, and the incidental one is the larger.

**1. The six are two known classes.** `open_cells.py` re-applies the same fitted model with each
cell's evidence features zeroed, giving what the posterior would say from reaction identity alone:

| cell | P real | P prior-only | evidence | real ref genes |
| --- | --- | --- | --- | --- |
| 6-phospho-β-galactosidase, *C. aerofaciens* | 0.653 | 0.034 | **+0.619** | 1 |
| β-glucosidase, *C. aerofaciens* | 0.813 | 0.077 | **+0.736** | 2 |
| catalase, *V. parvula* | 0.896 | 0.138 | **+0.758** | 25 |
| alkaline phosphatase, *C. aerofaciens* | 0.939 | **0.454** | +0.485 | 357 |
| glutamate decarboxylase, *C. perfringens* | 0.988 | **0.430** | +0.558 | 17 |
| β-galactosidase, *E. lenta* | 0.735 | **0.152** | +0.583 | 29 |

Three are a mid-identity hit over a near-zero prior (the weak-homology class at higher identity);
three are prevalence-driven, as urease is (prior 0.55). **"40–70% unexplained" was an artefact of
the triage's own band boundaries** — it tested ≤40% and >70% and left a gap with no mechanism in
it. And the model is *conservative* there against its own target: at 50–70% identity with 1–2
reference genes the training true rate is **0.909** (n=243) where the model said 0.65 and 0.81.

**2. `G_195` is not a gene.** Reference ids of the form `G_<digits>` are placeholders: **`G_195`
appears in 524 of the 650 models**, carrying hexokinase, acetoacetyl-CoA transferase and
fatty-acyl-CoA ligase at once. **96.7% of all GPR rows are placeholder rows; 28% of reactions have
gene counts that are entirely placeholders.** `R_UREA`'s "574 genes" is **75 real + 499
placeholders**; `R_LACZ` 812 → 29; `R_GLUDC` 294 → 17. So the previous entry's "574 genes across
164 models, the 97.5th percentile" is **wrong as stated**, corrected in place.

It is a description error rather than necessarily a modelling one — a placeholder row means "this
model has this reaction, gene unknown", so the count is a legitimate *model-prevalence* proxy, and
that is how the prior behaves. But it cannot be called a gene count, and the two are not separable
in the feature as built. Placeholder share predicts the false positives directly (FP rate 0.050 at
<20% placeholder support vs 0.351 at >80%, Spearman 0.669, n=82), largely by re-measuring
prevalence.

**Usefulness:**
- **A (construction):** six open disagreements closed with no new mechanism — the cheap outcome,
  and it means the FP catalogue is now fully accounted for by two causes plus the target mismatch.
- **A:** every "N genes support this reaction" statement in this project is wrong by 4–96%. The
  placeholder share is a free per-reaction flag for how much of a reaction's support is real.
- **Method:** when a triage leaves an "unexplained" bucket, check whether the bucket is a gap
  between the tests' own thresholds before hunting for a mechanism in it.
- **Gap, and the one thing that would make this a modelling finding:** refit `prior22` with the
  prevalence feature restricted to real locus tags. One SVI run (~1 min), not done, and it should
  be scored against the null rather than the validation panel.

### 2026-12-20 — The real-locus-tag refit is a null; `log_genes` should be deleted, not fixed

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "The real-locus-tag refit is
a null". The placeholder finding left one testable modelling question, and it is answered.
`log_models` deliberately untouched — a placeholder row still says "this model contains this
reaction", so only the gene count was mislabelled.

**Scored on the model's own target.** `prior22` ships with **no held-out evaluation of any kind**,
so this adds leave-one-curated-genome-out over the 8 training genomes, target "in the curated GEM",
12 000 SVI steps per fold. Picking a feature on the validation panel would be fitting to the test
set.

| arm | mean AUROC | mean Brier | vs baseline |
| --- | --- | --- | --- |
| baseline (as shipped) | **0.8829** | **0.1088** | — |
| real locus tags only | 0.8824 | 0.1090 | −0.0005, better on 4/8 folds |
| **drop `log_genes` entirely** | 0.8827 | **0.1088** | −0.0002; Brier better on **6/8** |

**A null, and not a trivial one.** Collinearity over 17 766 reactions: `log_models` vs `log_genes`
**r = 0.933**, `log_models` vs real-gene count **0.394**, `log_genes` vs real **0.456** — so the
swap put *genuinely different* information in and nothing moved. The real-gene count carries
nothing about GEM membership beyond model prevalence, which is sensible: a curated GEM holds a
reaction because other curated GEMs do, and whether locus tags were recorded is source-database
bookkeeping, not biology.

**So the feature goes rather than gets fixed.** Zeroing `log_genes` costs AUROC 0.0002 and nothing
on Brier. Not applied — rebuilding `prior22.tsv.gz`, both null tables and all three scored blocks
for 0.0002 AUROC is not worth it; recorded for the next rebuild.

**Usefulness:**
- **A (construction):** the placeholder problem is confirmed a *description* error. Prevalence is
  carried by `log_models`, correctly named; `log_genes` was a redundant mislabelled copy.
  [[prevalence-prior-overrides-absent-evidence]] is unchanged — urease is still prevalence-driven,
  the prevalence is just counted by the other feature.
- **A:** a concrete deletion to make at the next rebuild, measured safe.
- **Method:** fourth proposed model fix in this effort, fourth refuted — but the first refuted by a
  *held-out* measurement rather than by reading the training data. A null is only interpretable
  once you check how different the thing you substituted actually was (r=0.39, not r=0.99).
- **By-product:** the leave-one-genome-out harness. `prior22` had none, so its headline numbers had
  never been held out at all.

### 2026-12-20 — Urease resolved: no urease gene at all, and the placeholder finding is retracted

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "Urease resolved".

**1. The apo-enzyme hypothesis is refuted and the answer is stronger.** `hmmsearch --cut_ga` of
nine Pfam families (InterPro HMMs, self-validated by their `NAME` line) over 21 panel genomes and
14 reference proteomes asserting `R_UREA`: *B. thetaiotaomicron*, *B. fragilis* and *B. uniformis*
score **zero against all nine** — no structural subunits to activate, let alone UreDEFG. The
controls work: iIT341 (*H. pylori*) returns αβγ + UreD/UreF/UreE_N/UreE_C.

**2. The 93–98% hits are to proteins that are not ureases.** Each genome hits six reference
subjects (`B. faecis_MAJ27.57` at 98.0%, `B. fluxus.365` at 96.6%, four more) and **zero real
ureases**. Those six sequences are **294–296 aa with 0 hits to all nine families** (urease α is
~570 aa). Six *Bacteroides* reconstructions assign a real ~294 aa protein to `R_UREA`; the query
genomes hit it because they are close relatives; they inherit the call; they assay negative,
correctly. **So the posterior is wrong about the gene, not mis-read as a phenotype** — urease is
the "reference GPR correctness" class, the one FP class with no defence.

**3. RETRACTION — the previous entry's placeholder finding was a `groupby` artefact.** **619 of the
650 reference models name genes by a model-local protein index** (`G_<n>` = n-th protein of *that*
model); only 30 use locus tags. Pooling `groupby("gene")` across models made one id denote a
different protein in 524 models and summed their reactions. Per `(model, gene)` — the correct unit
— `G_195`'s median is **1 reaction**, global median 1, p99 27. So: "96.7% of rows are not genes" is
wrong; "`R_UREA` is 75 real genes + 499 placeholders" is wrong (it is **814 distinct (model, gene)
pairs over 164 models**, so `nunique(gene)`'s 574 *undercounts*); "`G_195` carries hexokinase and
two others at once" is three proteins in three models; and the FP-rate-by-placeholder-share result
is withdrawn as prevalence under a mislabelled variable. The numbering is sound — `B. faecis`'s ids
run 2–901 against exactly 901 proteins in `refs.faa` — so the hit→reaction join is **not** a
mis-join. **The real-locus-tag refit being null stands**, with a clearer reason: `log_genes`
collapses ids across models, a mild undercount, r=0.93 with `log_models`, hence inert.

What survives: **80% of the panel's hit→reaction links, and 99.2% of those at ≥90% identity, run
through numerically-named genes**, which cannot be audited by name — the protein has to be checked.
For urease that check fails. How often it fails in general is unmeasured.

**Usefulness:**
- **A (construction):** the urease FP is fully explained and is a reference-annotation error, not a
  prior artefact. Reference GPR assignments are checkable against Pfam, cheaply, and at least one
  is wrong across six sibling models.
- **A:** `ure_accessory.py` generalises — give it any reaction's Pfam families and it audits the
  reference assignment behind a call.
- **Method, and the expensive one:** a `groupby` on a non-unique key produced a confident,
  quantified, wrong finding that survived two commits because every follow-up measurement was
  internally consistent. Check the grouping key's uniqueness before believing an aggregate.
  See [[group-by-the-key-that-is-unique]].
- **Gap:** how often reference GPR assignments disagree with Pfam, across reactions rather than
  this one.

### 2026-12-20 — The GPR-vs-Pfam disagreement rate: ~15%, over all 14 assays

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "How often reference GPR
assignments disagree with Pfam". The open question from the urease entry, answered.

`gpr_pfam_audit.py` over nine reactions whose Pfam families can be stated unambiguously, using
every assigned reference protein that has a sequence (only 75 of the GPR's 650 models do):

| reaction | sequenced | carries the domain | share |
| --- | --- | --- | --- |
| `R_CAT` / `R_TRPAS2` / `R_ARGDI` | 26 / 7 / 1 | 26 / 7 / 1 | **1.00** |
| `R_GLUDC` | 64 | 59 | **0.92** |
| `R_BGLA` | 426 | 376 | **0.88** |
| `R_LACZ` | 1113 | 959 | **0.86** |
| **`R_UREA`** | 81 | 70 | **0.86** |
| `R_ALKP` (EC 3.1.3.1 *and* 3.1.3.2) | 494 | 242 | 0.49 |
| `R_MALT` (GH13 *or* GH31) | 329 | 105 | 0.32 |

**Where the family set is well defined — seven of nine — agreement is 0.86–1.00, median 0.88**, so
~15% of checkable assignments carry no domain the reaction needs. **The audit independently finds
the six urease culprits** among `R_UREA`'s 11 non-hitters, blind, by a different route than the one
that proved them wrong — which is what makes the rest of the table readable.

**A low share means an incomplete family list at least as readily as a wrong assignment, and
catalase proves it:** 0.58 on `PF00199` alone, **1.00** once catalase-peroxidase (`PF00141`, a
peroxidase fold) and Mn-catalase were added, because the reaction carries EC 1.11.1.6 *and*
1.11.1.21. The two stragglers have the broadest EC scope and their shares are lower bounds, so the
pooled 72.6% should not be the headline.

Secondary: `gpr_coherence.py` asks whether a reaction's assigned proteins are homologous to each
other — 28.6% of 8522 reactions form one group, median largest-group share 0.750, urease 81 proteins
→ 16 groups. It **conflates wrong assignments with genuine multi-subunit complexes** (urease α/β/γ
are three families), so it stays a ranking for choosing audit targets, not a rate.

**Usefulness:**
- **A (construction):** a rate for the one FP class with no defence. **85.3% of checkable reference
  assignments carry an expected domain** (core panel: EC-grounded, n>=10, excluding the two whose EC
  scope spans unrelated classes), so ~15% do not, and the specific offenders are identifiable.
- **A:** `gpr_pfam_audit.py` takes a reaction plus its families and audits the assignments behind any
  call; `gpr_coherence.py` ranks what to audit next, no network and no solves.
- **Method:** the second input-coverage trap in two analyses — the coherence screen first read 749
  groups for urease because only 75 of 650 models have sequences, so proteins from the other 575
  were forced singletons. Check what share of your keys the lookup actually covers.
- **Method:** automatic reaction → Pfam mapping does not work (a name search gives GH42 for
  β-galactosidase when `R_LACZ` is GH2, and nothing for α-glucosidase). Hand-curate and validate
  each HMM by its `NAME` line.
- **Gap:** only 2541 of this panel's ~9000 assignments are checkable; scaling needs an EC → Pfam
  map, which InterPro does not expose directly.

### 2026-12-20 — The audit extended to all 14 assays

The remaining five of `enzyme_score.MAP` (acid phosphatase, α-galactosidase, 6-phospho-β-
galactosidase, α-arabinosidase, cytochrome-c oxidase), families again taken from each reaction's own
EC annotation where it has one. Core-panel agreement is **85.3% (1803 of 2114), median 0.86**.

| added reaction | sequenced | share |
| --- | --- | --- |
| `R_GALS3` / `R_RAFGH` α-galactosidase | 199 / 188 | **0.78** / **0.78** |
| `R_ACP1_FMN` acid phosphatase | 17 | 0.59 |
| `R_CYOO2pp` cytochrome-c oxidase | 4 | 0.75 |
| `R_6PGALSZ_1` / `R_ABFA` / `R_LAAF` | 1 / 1 / 2 | 1.00 |
| `R_6PGALSZ` | **0 assigned in any of the 650 models** | — |

Only α-galactosidase adds information (n≈190, 22% of assignments lacking a melibiase or GH4 domain);
the rest are n ≤ 17. Four of the new reactions carry **no EC annotation at all**, so their family
lists rest on the reaction name — flagged `^` in the table and excluded from the core rate.

**The `R_6PGALSZ` row connects back to the open cells.** The reaction has no gene assignment
anywhere, and `R_6PGALSZ_1` has exactly one; that single assignment is what carries *C. aerofaciens*
to P 0.65 (prior-only 0.034, so **+0.62 from a 58%-identity hit to one protein in one model**). The
protein does carry GH1, so the assignment is defensible and the posterior matches its training data
(50–70% identity with 1–2 reference genes → true rate 0.909). The thinness of the support is the
finding, not an error.

**Usefulness:**
- **A:** the audit now covers every reaction behind the enzyme validation block, so any FP in it can
  be attributed to reference annotation or not, in seconds.
- **Method:** the shares are **lower bounds** — every time a family list was widened the share rose
  (catalase 0.58 → 1.00). Stop widening when the EC itself spans unrelated classes and report those
  reactions separately rather than tuning the list toward a nicer number.
- **Gap:** unchanged — only 2 953 of this panel's ~11 000 assignments have sequences at all.

### 2026-12-20 — Widening the two stragglers: one was my error, one is unanswerable as posed

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "Widening the two
stragglers". Tested in **nested** tiers — tier 1 = families carrying that reaction's own EC, tier 2
= tier 1 plus the whole InterPro function class (178 GH / 126 phosphatase families, 149 / 81 with an
HMM), deliberately over-broad as an upper bound.

| reaction | tier 0 | tier 1 | tier 2 | saturated? |
| --- | --- | --- | --- | --- |
| `R_MALT` α-glucosidase | 0.32 | **0.91** | 0.95 | **yes, at tier 1** |
| `R_ALKP` phosphatase | 0.49 | 0.73 | **0.83** | **no** |

**`R_MALT`'s 0.32 was my incomplete list, and GH97 explains it**: `PF10566` alone covers 196 of 329
assignments and is the *Bacteroides* α-glucosidase clan. At tier 1 it reads **0.91**; tier 2's extra
+0.04 is GH38 α-mannosidase, not an α-glucosidase, i.e. the over-broad part behaving as designed.
It joins the core panel, which becomes **2104 of 2443 = 86.1%**, median 0.86.

**`R_ALKP` does not saturate, and that is the finding.** It carries EC 3.1.3.1, 3.1.3.2 **and a bare
`3.1.3`** — an entire EC sub-subclass — so "the expected family" is not well defined and 0.83 is a
lower bound, not an error rate. Reclassified from "suspicious" to "unanswerable as posed"; it stays
out of the core rate.

**Usefulness:**
- **A:** one straggler closed at 0.91, the other reclassified. The ~15% headline is unchanged.
- **A:** a reaction annotated with a bare EC sub-subclass cannot be audited this way at all, and
  `R_ALKP` will not be the only one — worth checking the EC's specificity before trusting a low share.
- **Method:** tiers must nest. The first design took tier 2 from InterPro's text search alone, which
  does not return every hand-named family, so `R_ALKP` reported tier 2 *below* tier 1 — impossible
  for a saturation curve, and the only reason I noticed was the monotonicity invariant.
- **Method:** InterPro has no HMM for 74 of 304 class accessions, and a silently skipped family
  deflates a share; missing files are now counted and reported rather than passed to `hmmsearch`.

### 2026-12-20 — The "missing carbon sources": three were never missing, and bile acids are the real gap

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "Can the missing carbon
sources be added?". The audit's lesson — resolve by identity, not by a string rule — applied to the
exchange side. `agora_to_bigg()` implemented one rule (`_D` → `__D`), so any id AGORA2 spells
differently from BiGG became "no representing reaction". `resolve_ex.py` replaces it with id
variants → BiGG-name match against this universe → BiGG-only, adjudicated by `bigg_universe.xml`.

**Three of the five are representable now, with complete routes, no universe edit:** `tagat_D` →
`EX_tag__D_e` (exact synonym; tagatose-6-P → glycolysis), `strch1` → `EX_starch_e` (`AAMYL_1` →
dextrin → `MLTG6` → glucose), `glygn2` → `EX_glygn4_e` (`O16G1e` → glucose). Only inulin and
pullulan are genuine gaps. **"Five of the 30 carbon sources have no representing reaction" is
retracted.**

Roster-wide over 5962 exchange rows / 125 exchanges: 86 scoreable (4328 rows), **19 in BiGG but
absent here (941 rows)**, 20 absent from both (693 rows).

**Bile acids are the biggest addressable gap — 9 exchanges, 567 rows**, all already in
`bigg_universe.xml`: cholate, chenodeoxycholate, deoxycholate, lithocholate and the tauro/glyco
conjugates. Deconjugation and 7α-dehydroxylation are the canonical gut transformations. The other
notable absentees are adenosylcobalamin, pectin, dimethylamine, valerate; the absent-from-both set
is dietary polysaccharides (inulin, xylan, mannan, arabinogalactan, galactan, arabinan) plus mucin
`core2`.

**Usefulness:**
- **A (construction):** a ranked, evidence-backed list of what to add to the universe, bile acids
  first, each checked against a reference namespace rather than guessed.
- **A:** three carbon-source columns become scoreable by mapping, not curation (14 cells, 3
  observed-positive — correct but too few to move the carbon AUC).
- **Gap/cost:** the reaction is the cheap half. A reaction with no GPR cannot be *predicted* from a
  genome, so each addition needs a family basis (GH32 inulinase, GH10/11 xylanase, GH26 mannanase,
  BSH) — the same instrument as the Pfam audit, at the same ~15% reliability.
- **Method:** "absent from both" is a lower bound for the same reason the Pfam shares were — the
  resolver can only name a molecule whose id BiGG recognises, so a novel id and a differently-spelt
  one are indistinguishable. Tagatose was caught only because BiGG knew `tag__D`.

### 2026-12-20 — Direction set: annotation suitability first, then FBA methodology for 20HM behaviours

**Decision (user, 2026-12-20):** once the suitability of the annotations is established, the next
thread is developing FBA methodology to capture the known metabolic behaviours of the 20HM panel.

This matches where the validation evidence already points. On one posterior, scored three ways:
**presence 0.90 → carbon-source uptake 0.755 → secretion 0.587**, and the shuffled-annotation null
says the sequence evidence is load-bearing for enzyme capability (+0.32/+0.45 AUC) and does nothing
for secretion (its chance-level permutation landed *above* the real value). **The loss is in the
composition through FBA, not in the annotation** — so more sequence evidence is the wrong spend and
the FBA layer is the right one.

**What the new thread has to beat**, i.e. the concrete behaviours currently missed:

| organism | established behaviour | current prediction |
| --- | --- | --- |
| *Roseburia intestinalis* | canonical butyrate producer | butyrate in **3% of networks** |
| *M. smithii* | hydrogenotrophic methanogen | obligate **methylotroph** |
| *V. parvula* | lactate-utilising propionate producer | secretes **methanol** |
| VFA panel, 9 metabolites | — | AUC 0.586, **0 of 9 significant**, ethanol and L-lactate inverted |

**Levers already in this repo, so the thread does not start cold:** the uptake/secretion bound
review (what moved *Roseburia* in the first place, and the single largest effect found so far);
§13.11's thermodynamic product-inhibition bound `ub = Vmax max(0, 1 - c/c^eq)`, which already
changes which secretions are feasible and is built on both the LP and the surrogate side;
`gibbs_networks` network-posterior sampling, which is how a prediction becomes a distribution rather
than one FBA; and the `--fallback-depth` LP hybrid for the regimes the surrogate extrapolates into.

**One measurement problem to fix before tuning anything against it. RESOLVED 2026-12-20, and the
concern was wrong — see the next entry: strains disagree in 0 of 397 cells, but the benchmark's
negative class was never measured at all.** The VFA comparison is
**species-level and different-strain** — 18 of the 21 panel species, 1–26 AGORA2 strains each, not a
matched comparison — so an unknown share of that 0.586 is strain mismatch rather than FBA error.
Tuning FBA methodology against it would partly be tuning against noise. Establishing how much of the
gap survives a matched comparison is the cheapest first step and it needs no new method.

**And one structural bound on what any FBA can reach here:** four assayed activities (the
mucin/glucuronide class) and nine bile-acid exchanges are not in the universe at all, so those
columns cannot improve by method. Costed in `20hm-validation-knowledge.md` — the gene evidence is
present, the blocker is the frozen 444-exchange index.

**Usefulness:** names the next thread, its target behaviours, the levers already built for it, and
the two things that would otherwise waste the effort — an unmatched benchmark, and columns no method
can reach.

### 2026-12-20 — Roster-wide GPR-vs-Pfam: 87.3% over 816 reactions, and annotation suitability is settled

> **Corrected later the same day: 89.3% over 817 reactions**, median 0.98. 88 families missing from
> InterPro's endpoint were scored as absent; see `20hm-validation-knowledge.md`.

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "The roster-wide
disagreement distribution". The hand panel generalised: families derived per EC from UniProt (685
ECs -> 1507 families, 1418 with an HMM), one `hmmsearch --cut_ga` pass over the whole 85 094-protein
reference proteome, joined per reaction.

**816 reactions, 75 645 sequenced assignments, pooled 87.3%, median per reaction 0.97** — against
86.1% on the 14-reaction hand panel, i.e. it cross-validates on 60x the reactions. The derivation
also recovers all eight hand-curated family sets including GH97 at 1.4%, so it would have caught
unaided both errors I fixed by hand.

Bimodal and concentrated: **502 reactions at >=0.95 holding 43 724 assignments (58%)**, and a low
tail (<0.50) of only **64 reactions / 5828 assignments (7.7%)**.

Tail diagnosis, because a low share has now been the question rather than the answer four times:
`R_ZNabcpp`/`R_ZNabc`/`R_CA2tex` score ~0 because **EC 3.6.3.x was abolished and renumbered to
7.2.2.x** -- UniProt holds 278 proteins under 3.6.3.5 against 107 804 under 7.2.2.- -- so the
derived families are the wrong transporter class. Excluding the 42 such reactions gives **88.1%**.
The aminopeptidases were already unscoreable. The six `R_DASYN*` variants (0 of ~87 each, against a
plausible `PF01148` from 31 139 proteins) are the strongest candidate real finding, unverified.

**Usefulness:**
- **A (construction):** the reference GPR is ~87-88% Pfam-consistent where the EC pins a family, and
  the doubt is concentrated in 64 reactions rather than spread -- so a targeted audit is tractable.
- **A:** `audit_all.tsv` ranks every reaction, so any specific call's annotation basis can be checked
  before it is trusted or reported.
- **Direction:** this is the measurement the FBA-methodology thread needed before treating annotation
  as settled. Annotation suitability is now established; the gap is the composition.
- **Method:** `hmmsearch --tblout` reports the query accession **with a version suffix**
  (`PF00449.24`), so a `startswith("PF")` test passes while the string never equals `PF00449`. That
  read as 0.0% agreement on all 816 reactions -- loud enough to catch, unlike a share that is merely
  low.

### 2026-12-20 — The strain caution was wrong; NJC19 is presence-only, so score recall not AUC

> **Corrected later the same day:** the recall baseline below dropped 13 L-lactate pairs; over 73
> pairs it is 37.0% / 63.0% / 94.5%, and the first two do not beat a base-rate null (36.1% / 62.3%).
> Zero strain disagreement is true by construction, so strain mismatch is untestable here, not zero.
> See [`fba-methodology-20hm.md`](fba-methodology-20hm.md), items 2 and 4.

Detail: [`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), "The strain caution was
wrong". Done first, as the direction entry asked, before any FBA work.

**Retraction: strain mismatch contributes nothing.** Over **397 multi-strain (genome, exchange)
cells, strains disagree about the observed phenotype in 0** — NJC19's truth is species-level and
replicated across AGORA2 strain rows, which inflate the secretion block **12.8x** (1813 rows → 142
cells). My "part of the 0.586 is strain mismatch" was wrong.

**The real defect, previously unrecorded: the negative class was never measured.** Every Secretion
cell is observed-positive (acetate 14/0, propionate 9/0, butyrate 5/0 — matching the published "n
obs" exactly), and `njc19_observed.tsv` holds only observed lists. **NJC19 is presence-only**, so the
"n not" class is *species not on the list*, conflating "measured absent" with "not assayed". An AUC
against it has a ceiling that is not a model property, and correctly predicting an unassayed
secretion is scored as a false positive — so it cannot cleanly reward the one thing the FBA thread
means to improve.

**Use recall on the observed set instead** — well posed without a negative class. Baseline over 60
(genome, metabolite) pairs: **25.0% at P >= 0.5, 55.0% at P >= 0.25**, 93.3% at P >= 0.1, median P on
observed secretions **0.300**. And it names targets an AUC did not: butyrate at `ABYJ02` 0.033,
`GCA_000209935.1` 0.033, `GCA_000007325.1` 0.100 — the *Roseburia* failure class on three more
genomes — plus H2 at 0.033-0.100 on four.

**Usefulness:**
- **Direction:** the FBA thread is unblocked and has a well-posed metric and baseline; score
  recall-at-threshold on observed secretions, with the named butyrate/H2 cells as targets.
- **A (analysis):** a recorded limit on what this benchmark can measure, which applies to every
  future secretion number taken from it, not just this thread's.
- **Method:** presence-only data cannot support a discrimination metric. Check whether the negative
  class was *measured* before computing an AUC over it.
- **Method:** the strain rows are 12.8x replication, not independent evidence; the scoring did
  deduplicate to cells, but anything treating rows as independent inflates n thirteenfold.

### 2026-12-20 — Thread handed off to FBA methodology

The annotation-suitability question that this thread's validation work ended on is answered, so the
active thread is now **[`fba-methodology-20hm.md`](fba-methodology-20hm.md)**. That plan carries the
decision, the target behaviours, the recall metric and baseline, the two universe ceilings, and the
settled traps; new FBA work goes there. This file stays the record for the reaction-parameterised
model and its by-products.

**Usefulness:** a clean handoff — the next session starts with a well-posed metric and a target list
rather than re-deriving either.
