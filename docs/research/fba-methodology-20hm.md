# Research plan: FBA methodology for the 20HM's known metabolic behaviours

A living document, same conventions as
[`reaction-parameterised-model.md`](reaction-parameterised-model.md): it records **why**,
**what was tried**, **what came out** and **what was decided**. No milestones, no pass/fail
gates. When an experiment needs a yardstick, state it in the log entry *before* running —
what result would change the plan — then record what happened. A missed yardstick is
information, not a blocker. Every log entry ends with a **Usefulness** line.

**Opened 2026-12-20** by decision: once the suitability of the annotations was established,
the next thread is developing FBA methodology to capture the known metabolic behaviours of
the 20HM panel. The annotation work that preceded it is in
[`20hm-validation-knowledge.md`](20hm-validation-knowledge.md), which stays the validation
record; new FBA work goes here.

**Scope.** Constraint-based (FBA) modelling of 22 cultured human gut commensals, using published
reaction universes, public genome annotations and published culture phenotypes. Everything is
computational: no wet-lab protocol, no organism is modified, and the panel is ordinary gut flora.

---

## End goal

**More robust and useful GCMM construction and analysis.** FBA methodology is a means. The
specific aim of this thread: make a reconstruction's *predicted behaviour* match what the
20HM organisms are known to do, because community modelling is built out of who secretes
what, and that is the part currently not supported by validation.

---

## Why this thread, and why now

On one posterior, scored three ways, the same predictions give:

| what is asked | n | AUC | annotation load-bearing? |
| --- | --- | --- | --- |
| is this reaction in the GEM | — | **0.90** | — |
| does this organism have this enzyme activity | 111 cells | **0.897** | **yes, +0.32 / +0.45** |
| can it use this carbon source | 173 cells | 0.755 | beats chance, not the prior |
| does it secrete this metabolite | 142 cells | **0.587** | **neither null** |
| does it export this fermentation product | 18 genomes | **0.586** | — |

**Working hypothesis: the loss is in the composition through FBA, not in the annotation.** The
shuffled-annotation null shows the sequence evidence is load-bearing for capability and not
detectably so for secretion, and the roster-wide Pfam audit puts reference GPR consistency at
**89.3% over 817 reactions** (median 0.98). It is a hypothesis because the rows above use different
truth sets, and the last two use an unmeasured negative class and are near-duplicates of one
benchmark.

---

## What we know (established before this thread opened)

**1. The target behaviours currently missed.**

| organism | established behaviour | current prediction (30 networks, re-run 2026-12-20) |
| --- | --- | --- |
| *Roseburia intestinalis* | canonical butyrate producer | butyrate in **2 of 30** networks (was 1 of 30) |
| *M. smithii* | hydrogenotrophic methanogen | methane in **0 of 30** on both assemblies, with or without methanol |
| *V. parvula* | lactate-utilising propionate producer | propionate in 22 of 30; methanol in **7 of 30** |

None was caught by held-out fit, calibration or any LP residual. **Validation has to come from
outside the model.**

**2. The metric, and why it is not AUC.** For the nine fermentation products NJC19 is
**presence-only**: no product has a tested-negative cell. (Over the whole secretion block 2 of 142
cells are tested negatives, indole and urea at `AAXE02`.) The published table's negative class is
"species not on the list", which conflates *measured absent* with *never assayed*. **Score
recall-at-threshold on observed secretions, always beside its null**: recall alone is maximised by
predicting every secretion. The null permutes genomes within a metabolite, so it keeps each
product's base rate and breaks only the genome link. Corrected baseline, 73 (genome, metabolite)
pairs (`compare/recall_null.py`):

| threshold | recall | null mean [95%] | rate on unlisted pairs |
| --- | --- | --- | --- |
| P ≥ 0.5 | 38.4% | 36.5% [31.5, 42.5] | 30.3% |
| P ≥ 0.25 | 64.4% | 62.7% [57.5, 68.5] | 50.6% |
| P ≥ 0.1 | 95.9% | 88.9% [84.9, 93.2] | 80.9% |

Median P is 0.400 on listed pairs and 0.267 on unlisted. **At P ≥ 0.5 and P ≥ 0.25 recall is
indistinguishable from the null**; only P ≥ 0.1 beats it (p = 0.002, uncorrected for three
thresholds). So the baseline is mostly each product's base rate, not genome-specific skill.

`P` here is the fraction of sampled networks whose **maximum feasible** export is non-zero with
growth held at ≥ 10% of the full universe's. It is not flux at the growth optimum.

*Corrected 2026-12-20:* this first read 25.0% / 55.0% / 93.3% over 60 pairs, median 0.300. The
scorer looked for `lac__L` where the truth file writes `lac_L`, dropping all 13 L-lactate pairs. The table is the re-run on the patched universe and
current prior; the older file gave 37.0% / 63.0% / 94.5%.

**3. The named targets**, which an aggregate did not give: butyrate at `ABYJ02` 0.067 (which is
*R. intestinalis* itself) and `GCA_000209935.1` 0.100 — plus H2 at 0.033–0.100 on `CP048433.1`, `CP001820.1`, `DACTBY01`, `GCA_000169235.1`.

**4. Strain mismatch is untestable with this panel**, not absent. The observation is recorded per
species and copied to AGORA2 strain rows (**12.8x**, 1813 rows → 142 cells), so "strains disagree in
0 of 397 cells" is true by construction. Row coverage says the same: 17 of 18 genomes have identical
secretion coverage across strains, and the exception (`CP040530.1`) is one strain of 12 lacking 24
exchanges. The comparison stays species-level and different-strain. Never treat rows as independent.

**5. Two ceilings no FBA method can lift**, because the universe cannot express them:
- the mucin/glucuronide class — α-fucosidase, NAG-ase, generic β-glucuronidase, β-mannosidase.
  Gene evidence **is** present (GH29 in 10/22 genomes, GH20 in 9/22, and all three *Bacteroides*
  carry both), BiGG has the reactions and the substrates, this universe has neither. Adding them moves the
  frozen **444-exchange index** and so forces a surrogate relabel, but it does not block this thread:
  additions can be tested in direct FBA and `gibbs_networks`.
- **nine bile-acid exchanges, 567 panel rows**, absent entirely and importable from
  `reference/bigg_universe.xml` with no new chemistry.

---

## Directions (open lines of work)

**D1 — Uptake and secretion bounds.** Necessary but not sufficient: on the re-run the bounds
patch moved *Roseburia* butyrate only from 1 to 2 networks of 30. State: the per-genome survey exists and recovered every hand-found
case once run per genome. Next: re-run it against the recall metric rather than by inspection.

**D2 — Thermodynamic product inhibition.** §13.11's `ub = Vmax max(0, 1 - c/c^eq)` is already
built on both the LP and surrogate side and already changes which secretions are feasible. State:
measured for interaction design at `c^eq` = 0.1 and 1.0 mM; never evaluated against observed
secretion. Cheap to test — it needs no relabel for the LP arm.

**D3 — Objective and flux distribution.** Biomass maximisation does not predict secretion;
candidate alternatives are pFBA, ATP maintenance, proteome allocation. State: untried here.
Yardstick before running: does it move recall at P ≥ 0.25 outside its own null interval? Note that a
change of objective cannot raise `P` as defined, which is already a maximum over feasible fluxes.

**D4 — Posterior rather than point prediction.** `gibbs_networks` already makes a prediction a
distribution over networks, which is where the "3% of networks" number comes from. State: in use.
**Answered 2026-12-20: it is network sampling.** `P` already maximises export over all feasible
fluxes, so a zero means that the sampled network has no route at that growth level, not that the
route is idle. **Which reactions are missing is also answered:** transporters and single terminal steps, not
long routes. See the last log entry.

**D5 — Universe content.** Bile acids first (import only), mucin/glucuronide second (needs the
index relabel). Costed in `20hm-validation-knowledge.md`.

---

## Traps and settled questions — do not redo these

- **Do not compute an AUC against NJC19 secretion.** Presence-only; see *What we know* 2.
- **Do not attribute the gap to strain mismatch, or rule it out.** This panel cannot measure it; see 4.
- **Do not treat panel rows as independent.** 12.8x replication.
- **Do not expect the mucin/glucuronide or bile-acid columns to improve by method.** Content gap.
- **Do not trust a single field to resolve an identifier.** EC-only lookup returns 0 reactions for
  α-fucosidase where a name lookup returns 6; the one-rule `_D` → `__D` translation published
  three carbon sources as universe gaps when starch, glycogen and D-tagatose are all representable
  by metabolite and exchange (routes read from stoichiometry, not tested by FBA).
- **Check whether a low number is the question rather than the answer.** Four times now a low
  agreement share turned out to be a deprecated EC, an incomplete hand list, or a reaction
  annotated with a bare EC sub-subclass.
- **Score a change against a matched re-run, not against the checkpoint it started from** — a
  fresh fit at the same seed moves the deep-horizon mean more than a label round does.
- **Run the zero-weight ablation** before believing a new loss term did anything.

---

## Where things are

| what | where |
| --- | --- |
| validation record, all blocks | `docs/research/20hm-validation-knowledge.md` |
| recall metric with its null | `compare/recall_null.py` |
| strain analysis | `compare/strain_match.py` |
| VFA posteriors, observed truth | `compare/{vfa_posterior.tsv,njc19_observed.tsv,njc19_panel.tsv}` |
| network posterior sampling | `cfs.sampling.network_posterior`, `compare/vfa_posterior.py` |
| product inhibition | design spec §13.11; `cfs generate --inhibition`, `solve.mm_upper_bound` |
| GPR audit, roster-wide | `compare/{audit_all.py,ec2pfam.py,audit_all.tsv}` |
| exchange resolution table | `compare/exchange_resolution.tsv` |
| universes | `reference/carvemegut_2025/generated/universe_bacteria.xml.gz`, `reference/bigg_universe.xml` |

---

## Log

### 2026-12-20 — Thread opened

Carried over from the annotation thread: the direction decision, the five *What we know* items
above, and D1–D5. Nothing run under this plan yet.

**First action, and the reason it is first:** D4's open question — whether low recall is network
sampling or FBA — is answerable from runs already on disk and splits the remaining directions.
Answer it before spending anything on D1 or D3.

**Usefulness:** the thread starts with a well-posed metric (recall-at-threshold, baseline 25% /
55%, median P 0.300), an organism-level target list, two measured ceilings it must not chase, and
eight settled traps — so none of the annotation thread's dead ends has to be rediscovered.

### 2026-12-20 — Baseline corrected: recall does not beat its null at P ≥ 0.25 or 0.5

An identifier mismatch dropped 13 of 73 observed pairs (item 2). The corrected recall is higher, and
it is also what the per-metabolite base rates give on their own, so the 25% / 55% figures quoted in
the opening entry are superseded, and so is "a well-posed metric": recall needs its null beside it.
The strain claim is withdrawn to "untestable here" (item 4). No solves.

**Usefulness:** a later gain in recall can now be told apart from a uniform rise in every
organism's predicted secretions, which the first baseline would have scored as progress.

### 2026-12-20 — D4 answered: the routes are missing from the sampled networks

**The published posterior was stale.** `vfa_posterior.tsv` predated both the patched universe
(`BUTCT` made reversible) and the refitted prior. Re-run on current inputs at the same seed and
sample count, **only butyrate changes**, in 11 of 22 genomes: *F. nucleatum* 0.10 → 0.50,
*V. parvula* 0.03 → 0.13, *R. intestinalis* 0.03 → 0.07. Recall still does not beat its null at
P ≥ 0.25 or 0.5. The shuffled-annotation comparison had mixed old and new universes; on matched ones
secretion AUC is 0.598 (was 0.587) and beats neither null: +0.048 [-0.10, +0.19] and
-0.047 [-0.20, +0.10]. The null priors were still built before the last prior refit.

**Why it is sampling.** `P` counts networks whose maximum feasible export is non-zero. Every one of
the nine products is exportable in some genome, so the universe has the routes. Methane is the sharp
case (`compare/target_check.py`): **0 of 60** sampled networks export any on four media, all of which
supply H2 and CO2 and one of which adds methanol, while the full archaeal universe does. All 60
still grow, so the growth evidence does not hold the route in place. "Obligate methylotroph"
described an earlier completed GEM, not this posterior. (The full-universe control was first quoted
as 372 on H2 + CO2. That is wrong: see the next entry.)

**What follows.**
- **D3 cannot raise `P`.** A different objective picks among feasible fluxes. It matters only for a
  flux-level score, which does not exist yet.
- **D2 cannot raise `P` either**: product inhibition only tightens bounds.
- **The network prior is the place to work.** `gibbs_networks` draws each reaction independently given
  growth, so a long route survives only if every step does. That is the leading explanation and it is
  **not tested**: the missing steps have not been listed.

**Usefulness:** rules two of the five directions out of fixing recall before any were built, and
replaces a stale target table with measured ones.

### 2026-12-20 — The universes make electrons from nothing, and the noise floor of `P`

**Found by asking whether methane stops when its substrates are removed. It does not.** On the rich
medium the full archaeal universe makes more methane (502) without H2, methanol or formate, drawing
on sugars and amino acids. On an inorganic medium with **CO2 as the only carbon and no electron
donor** it still turns all 20 CO2 into methane. Atoms balance; the chemistry is impossible.

- **Both published universes do it**, so it is not our bounds patch. Donor-free, from CO2 alone, the
  bacterial one makes acetate, L-lactate, succinate, formate, ethanol and H2 (to the 1000 bound). The
  patch extends the leak to butyrate and propionate by making them exportable
  (`compare/free_electrons.py`, thiosulfate, Mn2+, Fe2+, H2 and H2S closed).
- **At least two mechanisms** (`compare/ch4_free_electrons.py`). `F4H2O` (F420H2 oxidase) is
  reversible and runs backwards as water oxidation. Closing O2 and the other oxidised byproducts does
  not stop it, so some reaction must create charge: 1090 bacterial and 139 archaeal reactions balance
  in atoms and not in charge by the universe's own annotations. Which of them carry the leak is not known.
- **Sampled networks mostly escape** (`compare/leak_sampled.py`): **34 of 600** bacterial and **18 of
  60** archaeal networks can reduce NAD+ with no donor. One sink was probed, so these are minimum counts.
  The leak can only raise `P`, so the missing-route conclusion stands, and 0 of 60 for methane stands
  despite it.

**Noise floor**, three seeds x 30 networks: between-seed sd of `P` is **0.072**, as expected from
binomial sampling alone (0.075), so there is no sign of extra between-chain variance. Recall ranges over
35.6-38.4% (P ≥ 0.5), 63.0-64.4% (P ≥ 0.25) and 90.4-95.9% (P ≥ 0.1). Pooled over 90 networks the first
two still do not beat the null (p = 0.31, 0.11); the third does (p = 0.018). *F. nucleatum* butyrate
holds at 0.50-0.63; both named *Roseburia*-type targets stay at or below 0.10.

**Order of work this implies.** Close the electron leak before changing the prior: a prior that keeps
more routes also keeps more leaks, and the leak would read as improved recall.

**Usefulness:** a donor-free test any universe or GEM can be given in seconds, a defect worth
reporting upstream, and a noise floor (0.07 per cell) for judging every later change.

### 2026-12-20 — The electron leak, located and closed

**Most charge imbalance is annotation; a small residue is real.** A wrong metabolite charge unbalances
every reaction it appears in and cancels at steady state, so an L1 fit of metabolite-charge
corrections separates the two (`compare/charge_l1.py`). Bacteria: 1090 unbalanced reactions, of which
**77** stay unbalanced. Archaea: 139, of which **9**. Core steps such as `GAPD` and `PRPPS` are
cleared. The residue includes `GCDH` and `MECDPDH`, written without their electron carrier.
The L1 solution need not be unique, so a listed reaction is a suspect, not a verdict.

**Fix (`compare/electron_guard.py`):** (0) repair 11 bacterial reactions that move two electrons on
one ferredoxin, by doubling the ferredoxin (`FNRR3`, `FPRA`, `OOR3r`, ...; next entry); (1) the other
residual reactions cannot run in their electron-creating direction; (2) O2-consuming reactions cannot run backwards; (3) nitrite and
hydroxylamine reductases cannot run backwards. Two earlier versions failed and are worth knowing:
deleting the 77 reactions stops bacterial growth, and one global "no net creation" constraint is evaded
by pairing a faulty reaction that makes electrons with one that destroys them.

| full universe | growth, rich medium | products from CO2 alone, no donor |
| --- | --- | --- |
| bacteria, before → after | 11.53 → 8.12 | acetate, butyrate, propionate, lactate, succinate, formate, ethanol, H2 → **none** |
| archaea, before → after | 11.46 → 7.31 | the same plus methane → **none** |

**It recovers textbook methanogenesis yields, which were not fitted.** On an inorganic medium:

| substrate | CH4 before | CH4 after | expected |
| --- | --- | --- | --- |
| 40 H2 + 20 CO2 | 20 | **10** | 4 H2 : 1 CH4 |
| 20 methanol | 20 | **15** | 4 : 3 |
| 80 formate | 80 | **20** | 4 : 1 |

So the archaeal universe does contain a correct hydrogenotrophic route, and *M. smithii*'s missing
methane is a matter of which reactions its networks keep. The fix began as a run option
(`ELECTRON_GUARD=1`) and has since been applied to `universe_patched/`; see the last entry.

**Usefulness:** yields from any GEM built on these universes are overstated until this is applied: the
growth ceiling drops by 30-36% on the rich medium. That bears on every GCMM, not only this thread.

### 2026-12-20 — The leak fix changes yields, not which products are feasible

Matched comparison, 3 seeds x 30 networks x 22 genomes, with and without the fix
(`compare/run_guard.sh`, `guard_compare.py`): **no product's `P` moves beyond noise.** The largest of
198 changes is 0.08 against an sd of about 0.06. Recall against its null is also unchanged in
substance: 37.0% vs 35.0% at P ≥ 0.5 (p = 0.31), 69.9% vs 64.4% at P ≥ 0.25 (p = 0.06). Mean `P` on
observed pairs, which needs no threshold, is 0.400 against a null of 0.384 (p = 0.09). Methane stays at
0 of 60 and *V. parvula* methanol at 7 of 30.

**A first version was wrong, and its result looked like a finding.** It closed the electron-creating
direction of `FNRR3`, undoing the reversal approved on 2026-12-19 for H2 production, and P(H2) fell by up to
0.40. The fault in `FNRR3` is stoichiometry: ferredoxin carries one electron here and H2 needs two.
With the equation repaired, H2 recovers and the leak stays shut. **Rule: repair an unbalanced reaction
before restricting it, and check any large effect against the list of edits that could have caused it.**

**Where this leaves the thread.** Bounds, objective, product inhibition and electron balance are now each
excluded as the cause of low `P`, by argument or by measurement. What remains is which reactions the
sampled networks keep.

**Usefulness:** separates two questions that had been run together. *Can it secrete this* depends on the
network prior; *how much* depends on the universe's electron balance, which is now correct in this option.

### 2026-12-20 — Electron fix applied to the patched universes

Approved by the user and added as the last step of `compare/universe_mods.py`, so a rebuild keeps it.
Both files were rebuilt from the published universes. `compare/verify_patch.py` finds no difference from
the previous files beyond the fix: bacteria 11 ferredoxin repairs and 52 directions closed, archaea 13
directions closed. Re-applying it changes nothing. The previous files are in
`compare/universe_patched_pre_electron/`.

**Carbon-source use does not depend on it** (`compare/carbon_arms.py`, same prior, seed and probes, only
the universe files differing): 3 of 173 cells change, by at most 0.07, and pooled AUC goes 0.782 → 0.783
(genome bootstrap on the change [-0.002, +0.003]). `carbon_score.tsv` and `vfa_posterior.tsv` now hold
the electron-balanced versions; the earlier ones are beside them as `*_pre_electron.tsv`.

**Not re-run:** any other stored yield or growth number that came from the old files. The drafts and
the nulls are rebuilt in the next entry.

**Usefulness:** every later run on these files is electron-balanced by default.

### 2026-12-20 — Drafts and nulls rebuilt: every conclusion holds

All three draft arms (66 GEMs) and both shuffled-annotation nulls re-run on the electron-balanced
universes (`compare/rebuild_all.sh`, `rebuild_check.py`; 140 jobs, none failed, no LP timeouts). The
previous files are kept as `prob_*_0.5_pre_electron/` and `*_null?_pre_electron.tsv`.

| block, n-weighted AUC | real, before → after | real − null A | real − null B |
| --- | --- | --- | --- |
| c enzyme activity | 0.897 → **0.897** | +0.315 [+0.18, +0.46] | +0.447 [+0.31, +0.58] |
| b+d carbon-source use | 0.755 → **0.752** | +0.122 [-0.04, +0.29] | +0.293 [+0.15, +0.43] |
| a exchange secretion | 0.598 → **0.609** | +0.066 [-0.07, +0.21] | **-0.028** [-0.18, +0.12] |

**Unchanged in substance.** Enzyme activity is identical to three decimals, as it must be — that block
reads reaction presence and touches no FBA, which makes it a check on the rebuild. Secretion still beats
**neither** null: its null B remains above its real value. The shuffled-annotation reading stands, now
on inputs that cannot make electrons from nothing.

**The drafts gain reactions rather than losing them.** On the arm used downstream (`cur`), median growth
on the defined medium goes 0.32 → 0.42 and median gap-filled additions 11 → 7, with 11 of 22 genomes
getting the identical addition set. Closing a direction removes a cheap wrong completion, so the
prior-weighted completion LP finds a better one.

**Two of the three arms were stale for unrelated reasons**, found by reading their build logs rather
than their numbers: `with` and `no` name the *unpatched* universe and record no medium, so they predate
both the bounds patch and the medium constraint. Their apparent growth collapse (median 23.0 → 0.4) is
that medium, not this fix. Only `cur` was a like-for-like comparison. All three are now on the same
footing. **Rule: check what an arm was built from before comparing arms.**

**Usefulness:** the three validation blocks, the drafts and the nulls now share one universe and one
prior, so a later change moves one thing at a time.

### 2026-12-20 — Step 1 answered: weak links, not independent dropout; step 2 is dropped

**Question.** In networks that fail to export a known product, does one step recur or do different steps
drop out? `compare/route_gap.py`, 3 seeds x 30 networks per target, same sampler and seeds as the stored
table (seed 0 reproduces 2/30, 0/30, 0/30 and 22/30; the 66-run re-sample matches it exactly). For each failing
network: an inclusion-minimal, prior-weighted set of absent reactions that restores export. The sets come
from a reweighted LP, so they are minimal but not proven cheapest. No unresolved LPs.

| target | exports of 90 | reactions missing per failing network | what recurs (p; share of failing networks) |
| --- | --- | --- | --- |
| butyrate, *R. intestinalis* `ABYJ02` | 8 | 1-2, always | `BUTCT` (0.21; 41%), `BUTt2r` (0.19; 35%), `BUTtex` (0.35; 28%) |
| butyrate, *E. rectale* `GCA_000209935.1` | 7 | 1-3, median 2 | `BUTCT` (0.18; 45%), `BUTt2r` (0.16; 45%), `BUTtex` (0.31; 27%) |
| propionate, *V. parvula* `CP001820.1` | 70 | 1 in 19 of 20 | `PPAtex` (0.78; 70%) |
| methane, *M. smithii*, both assemblies | 0, 0 | 2-10, median 5-6 | `CH4t` (0.03-0.05; 96%), `F4NH` (0.03-0.05; 93%) |

**The butyrate route does not fail along its length.** Its upstream steps sit at p 0.88-0.98. It fails at
the end: the terminal enzyme and the transporters.

**Step 2 (a route-level Gibbs move) is dropped, for two reasons.** It keeps the target distribution, so it
can change `P` only if the chain mixes badly, and it mixes completely: mean lag-1 autocorrelation is 0.00
over 3 471-5 133 free reactions. And making presence *correlated* would not help either. With every reaction
tied to one shared draw and marginals unchanged, `P` is the largest cut-off at which the network still
exports (`route_gap.py ceiling`). It gives butyrate at most 0.26 in *Roseburia* and methane 0.01-0.02, and
over the panel mean `P` on observed pairs is 0.358 against a null of 0.355 (growth requirement dropped, the generous case). This is not a strict upper bound
(parallel routes can exceed it), but it shows no skill waiting to be released by correlation.

**Transporter priors were hiding genome-specific skill.** Yardstick, set before running: give every genome
the pure transporters of all nine products; if recall at P ≥ 0.25 clears its own null, they are the problem.

| 73 observed pairs, 90 networks | as sampled | null | p | transporters on | null | p |
| --- | --- | --- | --- | --- | --- | --- |
| recall, P ≥ 0.25 (**the yardstick**) | 0.699 | 0.643 | 0.07 | 0.973 | 0.939 | **0.06** |
| recall, P ≥ 0.5 | 0.370 | 0.350 | 0.33 | 0.918 | 0.883 | 0.07 |
| mean `P`, no threshold | 0.400 | 0.384 | 0.15 | **0.904** | 0.855 | **0.0003** |

The null is stricter than before: one genome permutation shared by all products. **The stated yardstick is
missed** (p = 0.06; at 97% recall it has almost no room left). Mean `P`, which `guard_compare.py` already
reported, does clear it, and does so whichever product is left out (p ≤ 0.004). Read it as good evidence, not as the
pre-stated test. Acetate, succinate and formate reach 1.00 for every genome, listed or not, so they carry no
information; the signal is in propionate, butyrate, L-lactate and H2.

**Butyrate: an evidence-mapping gap.** `BUTCT` has no Pfam family mapped in any of the 22 genomes and a
DIAMOND hit in one, so its prior is flat (0.14-0.24, *F. nucleatum* 0.80) whoever makes butyrate. The
proteins are there: PF13336 scores 203 and 197 in the two producers, 236 in *F. nucleatum*, 207 in `ABCC02`
(not listed) and 139-153 in six others, mostly *Bacteroides*. Presence of the family is therefore not specific; the
score might be. Switching on transporters and `BUTCT` takes export from 8 to **90 of 90** and 7 to **87 of 90**;
either alone gives 15-28.

**Methane: partly a universe gap.** `HDR` and `F4NH` both run on methanophenazine, the cytochrome-containing
pathway. *M. smithii* is not known to have it (literature, not tested here), so a low p on `F4NH` is probably right. Its own
route couples H2 to heterodisulfide and ferredoxin (Mvh/Hdr), and no such reaction exists in the universe.
Both assemblies have the MvhD domain (PF02662, score 190). Adding that reaction in memory, with `CH4t` and the
eight core steps on, gives **86 and 87 of 90**; the same without it gives 0 and 1. Without the core steps it
gives 1-2, so methane also needs the core at p 0.38-0.66 raised. The added reaction makes no CH4 or H2 from
CO2 and water and keeps the 4 H2 : 1 CH4 limit.

**Found on the way: both universes make ATP from nothing.** With every exchange shut, ATP production is
unbounded in the current and pre-electron files; the published files carry the same reversible bounds on the
reactions of the smallest loop (read, not solved). The smallest loops run a hydrolysis
backwards: `NTP9` (dTTP from dTDP and phosphate) and `ACOAH` (acetyl-CoA from acetate and CoA). Larger loops
remain after those are closed, and a greedy search for the rest wrongly cut ATP synthase, so there is no
complete fix yet. It can only raise `P` and growth.

**Today's results survive closing the four smallest loops** (`ATP_GUARD=1`, in memory; 66 + 12 runs repeated):
transporters-on mean `P` 0.910 against 0.860 (p = 0.0003), the yardstick still p = 0.06, the same missing
reactions, and the same rescues (butyrate 90 and 87 of 90, methane 86 and 87). **But the growth evidence does
not survive.** Of the 90 networks sampled per target before closing them, those that still grow at the
(recomputed) threshold are 66 and 83 for the butyrate producers and only **13 and 1** for *M. smithii*. The sampled
methanogen networks were living on free ATP. A first reading of this arm looked like the methane rescue
failing (87 to 13, 86 to 1); it was networks that no longer grew. **Rule: report how many networks grow beside
how many export.**

**Decision.** Work on the evidence for specific reactions, not on the sampler. Nothing in the universe files
or the prior was changed today.

**Usefulness:** replaces a sampler project with three named, checkable fixes, and gives the first evidence
on this panel that the annotation carries genome-specific secretion signal once transporters are set aside.

### 2026-12-20 — ATP leak: a complete closure list, applied to bacteria, held for archaea

**The leak came with the published universes.** With every exchange shut, all 15 energy-carrier tests leak in the
published, pre-electron and current files, both domains (`compare/egc.py`): ATP and the other NTPs, the proton and
sodium gradients, and the redox carriers. Closing ATP loops alone would not do, because ATP synthase refills
from the proton gradient. **Our ledger has this wrong:** `universe_mods.py` flags the universe as "ATP is clean"
on the strength of net `atp_c` production being 0. A loop that recharges ADP makes no new adenosine, so that
probe cannot see it, and the ATPM result it explained away was the leak.

**Method** (`compare/egc_fix.py`). A shut network cannot create energy exactly when every compound can be given a
potential such that all open directions run downhill. One linear program finds the cheapest set of directions
that break this, weighted by evidence: iML1515's directions, hydrolyses running backwards, and protection for
fermentation enzymes, ATP synthase and ion pumps. Each closure is then reopened if it proves unnecessary. This
is minimal, not unique: where two reactions form a loop, the weights choose which one gives way.

**Cause.** Mostly pairs of transporters for one solute, one ion-coupled and one plain diffusion. Run against each
other they pump protons for free. The list is **65 closures in bacteria and 56 in archaea**
([`atp-closures-proposal.tsv`](atp-closures-proposal.tsv)); 18 and 8 of them take back a direction we opened on
2026-12-19.

| check, none used by the solver | before | after, bacteria | after, archaea |
| --- | --- | --- | --- |
| ATP from salts, or salts + CO2 | unlimited | **0** | **0** |
| ATP per glucose, no O2 / with O2 | unlimited | 5.75 / 29.25 | 7.47 / 28.25 |
| CH4 from H2, methanol, formate | exact | — | **still exact** |
| metabolites importable / exportable | 580 / 346; 410 / 219 | 580 / **344** | 410 / 219 |
| fermentation products exportable | all nine | all nine | all nine, and CH4 |
| universe growth, rich medium | 8.12; 7.31 | 2.63 | 3.13 |
| genomes whose allowed reactions reach 10% of that | — | **20 of 20** | **2 of 2** |

The two lost exports are sulfite and thiosulfate. `NADPH>NADH` still transfers freely; that is a small energy
difference and was left out of the target on purpose. Yields are measured without iron or sulfate: a first version
supplied both, and read 123 ATP per glucose because the cell was oxidising the Fe2+.

**What it exposes.** Draft growth was inflated by free ATP in six of 20 bacterial drafts (`ABCC02` 6.13 to 0.50,
`CP001820.1` 3.19 to 0.43) and is nearly all of it in *M. smithii* (0.65 to 0.003, 2.27 to 0.09). Reopening `NTP9`
alone restores most of that. Adding methanogenesis does not, so missing energy supply was a wrong guess.
Those drafts need re-gap-filling. Separately, and true before the closures as well, both
*M. smithii* assemblies can grow only if reactions with p ≤ 0.02 are allowed: an evidence gap, not a leak.

**Needs a decision, archaea.** `OORr`, `IOR`, `IOR2`, `IOR3`, `VOR` and `POR3` lose their CO2-fixing direction, which
methanogens are reported to use (literature, not checked here). Protecting them costs 77 closures and cuts into
core metabolism, including the Ech hydrogenase pump, so that version was rejected. The likely root cause is four
separate ferredoxin/flavodoxin pools with inconsistent energies, which is a repair and not a closure.

**Applied to bacteria, approved by the user; archaea held** until its ferredoxin pools are repaired. It is the last
step of `universe_mods.py`, reading the frozen list `compare/atp_closures_bacteria.tsv`. Rebuilt from the
published universes, the bacterial file differs from the previous one by exactly the 65 closures and the
archaeal file by nothing (`verify_atp.py`); no target carrier leaks. The ledger flag is corrected. Previous files:
`universe_patched_pre_atp/`. Bacterial drafts, nulls and phenotype scores were re-run the same day (next entry).

**Usefulness:** every growth rate and yield built on these universes, ours or published, rests on free energy
until this is applied.

---

### 2026-12-20 — Bacterial re-run on the ATP-closed universe, and transporters on for uptake

**Goal fixed by the user: who could feed whom, not abundance dynamics. Shared fixes come before per-genome edits.**

**Re-run: 225 jobs, none failed, all checks pass** (`rebuild_bacteria.sh`, `rebuild_atp_check.py`). Archaeal rows are carried
over, because that universe is unchanged. Enzyme activity does not use the universe, so it cannot move.

| block | AUC before -> after | real - null A, after | real - null B, after |
| --- | --- | --- | --- |
| enzyme activity | 0.897 -> 0.897 | +0.315 [+0.18, +0.46] | +0.447 [+0.31, +0.58] |
| carbon-source use | 0.752 -> 0.749 | +0.134 [-0.03, +0.29] | +0.280 [+0.14, +0.42] |
| secretion | 0.609 -> 0.598 | +0.041 [-0.10, +0.19] | -0.028 [-0.18, +0.12] |

All 20 drafts grow in each arm. Growth falls most in `ABCC02` 6.13 -> 0.50, `CP001820.1` 3.19 -> 0.43, `CP002109.1` 2.84 -> 0.45,
`ABYJ02` 2.84 -> 0.42 and `DACTBY01` 2.22 -> 0.57 (current-evidence arm). Capability scores barely move: **the leak inflated rates, not who-can-do-what.**

**Secretion transporters on, repeated:** mean `P` 0.903 vs null 0.854, p = 0.0003. The pre-stated yardstick, recall at
P >= 0.25, still misses: 0.973 vs 0.939, p = 0.06. Same verdict as before the fix.

**Uptake transporters on** (`carbon_transport.py`: only the probed compound's own transporters, switched on after sampling).
No yardstick was written before this run, so it is exploratory. AUC 0.749 -> 0.784, change +0.029 [-0.081, +0.132] over whole genomes:
**no detectable harm, no demonstrated gain.** Mean `P` rises for users 0.75 -> 0.91 and for non-users 0.44 -> 0.57, so
it trades misses for false positives.

**`BUTCT`: which proteins.** Eleven proteins in ten genomes carry the acetyl-CoA hydrolase/transferase family. Best hits among BiGG proteins
(`phmmer`) split them: the five *Bacteroides*/*Parabacteroides*-type ones (about 498 aa) match `PPCSCT`, already scored 0.80-0.89, and
`CP001820.1` matches `SUCOAACTr`. The *Roseburia* and *E. rectale* ones (447 and 446 aa) match short transferases annotated
`OCOAT1` or `A4HBCT`, and carry `BUTCT` at only 0.21 and 0.18. BiGG's `BUTCT` genes are all the unrelated two-subunit type, which is why only
*F. nucleatum* scores high (0.80). **So the family alone must not be mapped to `BUTCT`: it would credit the *Bacteroides*.**
Separating butyryl-CoA from 4-hydroxybutyrate transferases needs characterised reference sequences, which are not held locally.

**Usefulness:** capability calls survive the energy fix, so the cross-feeding use stands; growth rates from older drafts do not.

### 2026-12-20 — Archaea closed, methanogenesis given evidence, and most "missing HMMs" are a mapping gap

**Archaeal ATP leak closed (57 directions), and the ferredoxin repair was not needed.** The earlier blocker was that the
closure solver took away the CO2-fixing direction of `OORr`, `IOR`, `IOR2`, `IOR3`, `VOR` and `POR3`, which methanogens
use. Protecting exactly those six (`egc_fix_v4.py`, `CO2FIX`) solves at **57 closures** against the rejected
77, and every carrier reads 0 afterwards. **`MVHHDR` added**: cytochrome-free methanogens reduce the heterodisulfide
with H2 and bifurcate to ferredoxin, where the universe only had the methanophenazine route (Thauer et al. 2008).
No import or export is lost; CH4 stoichiometry stays exact on all five substrates; ATP per glucose 7.48 without O2
and 28.25 with; ATP from salts 0. Rich-medium growth ceiling 7.31 -> 3.10. Both universes are now leak-free.

**Methanogenesis evidence, from marker families rather than by hand** (`reference_evidence.py`, now called by
`prior22.py`). The reference maps no Pfam family to any of these reactions, so the whole Wolfe cycle sat at p
0.38-0.66 and `CH4t` at 0.03. All-or-nothing on 14 single-function marker families (`FTR`, `MTD`, `MCR_alpha/beta/gamma`,
`MtrA-H`), plus adjacent mvhD/G/A for the bifurcating step; `HDR` is pushed to 0.02 where `HdrE` is absent, which it is in
both assemblies. The rule fires on **exactly the two archaea, no bacterium**.

| *M. smithii* / *M. stadtmanae* | before | after |
| --- | --- | --- |
| networks exporting methane (3 seeds x 30) | **0 / 90** and 0 / 90 | **77 / 90** and 82 / 90 |
| draft growth, current-evidence arm | 0.652 / 2.274 | 0.350 / 0.341 |
| reactions, gap-filled | 1253, +46 / 1364, +35 | 1274, +58 / 1378, +42 |

All 22 drafts grow in all three evidence arms. The full universe and the all-positive-p network exported methane in
every run **before** the fix too, so this was never a route gap — it was the prior, as D4 said.

**The nulls were deliberately left unmodified.** The marker override is exactly the "genome's own evidence, attached to
the right reaction" link that null A exists to break, so applying it to the null would destroy its meaning. Reported both
ways instead: the secretion block is AUC **0.577** over all genomes and **0.565** over bacteria only (gaps +0.022 and
+0.013 against null A), so the override does not carry the block — only one archaeon has observed secretions, and
methane is not among the nine products. *(Narrowed 2026-12-20: this holds for an override that attaches a
genome's own evidence to a reaction. A credit that is identical under a genome permutation — unaided diffusion — belongs in the
nulls instead, or the real arm alone gets it. See the promotion entry.)*

**`BUTCT` given a cut-off from reference proteins only.** The least similar pair of butyryl-CoA:acetate CoA-transferases
is 54.1% identical, the closest relative with another function 41.8%, so the cut is **48.0%**; the two producers' proteins
match `G2SYC0` at 94.2% and 81.2% and take p 0.21 -> 0.990 and 0.18 -> 0.989. **It is a stopgap**: five producers in this
panel cannot both set a threshold and test it.

**Then the HMM question, and the answer reframes it** ([`hmm-targets-20hm.md`](hmm-targets-20hm.md),
`compare/hmm_targets.py`, no solves). 101 reactions block an observed phenotype; 80 are not already called. **Most are a
mapping gap, not a missing family**: the route is EC -> Pfam, so a reaction with no EC gets no family whatever its proteins
look like, and every transport reaction is in that class. Pfam 39 already holds the carboxylate-transporter families
(`SCFA_trans`, `Form_Nir_trans`, `Lactate_perm`, `DcuA_DcuB`, `DcuC`, `SDF`, `SSF`) with hits in **all 22 genomes**. So:
50 reactions need a substrate -> family table, 11 are correctly absent, 6 should be pinned open because they diffuse
(ethanol, H2 — no protein exists to find), 3 invented symporters should be dropped, and **10 need an HMM**. The one class
that genuinely needs new families is **a family that spans several functions**: PF13336 carries four EC numbers, which is
why five *Bacteroides* genomes have it and none makes butyrate. `compare/pfam_ec_breadth.tsv` ranks all 6905 families by
EC count and is what any new mapping should be screened against.

**Usefulness:** both universes leak-free; methane recovered in 77-82 of 90 networks from 0; and the annotation gap is
re-diagnosed as mostly a cheap mapping fix, which redirects effort away from building families that already exist.

### 2026-12-20 — Transporter families mapped by substrate

**Written before running.** Arms: the current prior, and the same prior with (a) an export or uptake reaction raised to 0.96
where a genome protein's nearest reviewed relative moves that product, and (b) ethanol and H2 diffusion pinned open with the
three proton-coupled ethanol carriers closed. 22 genomes x 3 seeds x 30 networks per arm, same seeds. **Yardstick:** mean `P` on
observed pairs against the shared-permutation null, with recall at 0.5 and 0.25; products at 1.00 in every genome leave the
headline. **What would change the plan:** if acetate, lactate, succinate and formate together do not beat the null, transporter
evidence does not carry genome-specific secretion skill and more transporter families are not worth building. Part (b) applies
to every genome alike, so any gain from it is base rate, not skill.

**Result: the yardstick is missed, and the premise behind step 1 is refuted.** 22 genomes x 3 seeds x 30 networks per arm,
132 jobs, no failures, 0 unresolved LPs. Baseline reproduces the stored table. Mean `P` on the 73 observed pairs against the
shared-permutation null:

| products | baseline | null | p | transporter evidence | null | p |
| --- | --- | --- | --- | --- | --- | --- |
| **mapped by family (ac, lac, succ, for) — the yardstick** | 0.387 | 0.387 | 0.52 | **0.506** | **0.502** | **0.45** |
| ethanol + H2, pinned open for every genome alike | 0.305 | 0.319 | 0.67 | 0.716 | 0.657 | 0.03 |
| butyrate + propionate, **no evidence added** | **0.429** | 0.316 | **0.002** | 0.396 | 0.296 | **0.006** |
| all nine | 0.376 | 0.358 | 0.12 | 0.534 | 0.499 | 0.04 |

Change in (mean `P` − null), bootstrapped over genomes: **all +0.018 [−0.022, +0.056], mapped +0.005 [−0.058, +0.060]**.

1. **The mapped products gain 0.12 of mean `P` and none of it is genome-specific.** Raising a transporter raises the null by
   as much as the observation, which is what a base-rate effect looks like. Stated in advance as the condition that would say
   transporter evidence does not carry secretion skill, so: it does not.
2. **The skill that exists is in butyrate and propionate, where nothing was added** (p = 0.002 and 0.006), and the evidence
   arm slightly *dilutes* it by lifting every genome's background.
3. **A no-FBA check agrees, and was run first**: of calls landing on an observed secretion, 12 against 10.7 expected under
   genome permutation, p = 0.31. Succinate alone looks specific (5 of 7 producers, 1 of 11 others); acetate and formate do not.
4. The ethanol/H2 row is above its null, which the pre-statement said to read as base rate — the pin is uniform over genomes.
   It is 17 pairs and two products and should not be quoted as skill without the per-genome route being checked.

**Why, and it is a subfamily problem** (`transport_families.py`, `subfamily_split.py`, no solves). Splitting the eleven families
by substrate purity separates them cleanly:

| | families | what presence alone says |
| --- | --- | --- |
| pure (purity 0.93-1.00) | `DcuA_DcuB`, `DcuC`, `Na_sulph_symp`, `Lactate_perm`, `Gpr1_Fun34_YaaH`, `Form_Nir_trans` | names the substrate; nothing more is needed |
| promiscuous (0.50-0.70) | **`SDF` (343 reviewed, 52% succinate), `SSF` (92, 66% acetate)**, `2HCT`, `SulP`, `CitMHS` | nothing |

**Substrate is a subfamily property, and the subfamilies are cleanly separable**: clustering the reviewed members at only 30%
identity splits `SDF` into 179 succinate / 162 other and `SSF` into 61 acetate / 25 other, **pure on every cluster of >= 3
members in 4 of the 5 promiscuous families**. So the "weefam" idea has a real target and a *per-subfamily profile* is the right
instrument — but nothing here calls for a model class beyond a profile HMM, because plain clustering already recovers the split.
What is missing is depth, not model capacity.

**And the mapping premise was wrong about which genomes.** `hmm-targets-20hm.md` reads "all 22 genomes have hits" as meaning a
mapping would lift all 22. Our proteins sit at a median **28-30%** identity to any reviewed member (45 of 231 above 40%), and
their best-matching subfamily is **the non-transporting one in 34 of 35 `SDF`, 48 of 48 `SSF` and 21 of 21 `CitMHS` cases**.
The families are present; the characterised DctA/ActP-type carriers are mostly not. That is the same trap as `BUTCT`
(PF13336 in five *Bacteroides* that make no butyrate), one level finer — and it is why crediting the family cannot work.

**Where a profile would actually earn its keep**: **42 of our proteins** (19 `SDF`, 13 `SSF`, 10 `CitMHS`) are near-ties between
two subfamilies at ~30% identity (bitscore ratio < 1.25), which pairwise similarity cannot call either way. A profile pools a
subfamily's conservation rather than one pairwise alignment, which is the standard remedy at that depth. Unbuilt; `mafft` is not
installed, `mmseqs` is and can build profiles without it.

**Retraction, same session: "nearest-relative accuracy is 0.000 below 40% in the promiscuous families" is an artefact of my own
test.** The leave-one-out bins hide every reference above the bin ceiling; with two pure subfamilies whose *internal* identity is
uniformly >40%, that deletes the correct subfamily wholesale and leaves only the wrong one. It measures the hiding rule, not
identity. The pooled cut-off of 30% was calibrated the same way and is therefore not supported for promiscuous families.
**It did not bite**: the only promiscuous-family calls credited with export are `2HCT` at 73% identity, since `SDF`, `SulP` and
`CitMHS` were excluded as uptake carriers (DauA and DctA take C4-dicarboxylates *up*) — a correct biological call that happened
to remove exactly the unsupported ones. **Rule: when a family splits into subfamilies of uniformly high internal identity, an
identity-binned leave-one-out measures the binning, not the method.**

**The live prior was not touched.** Evidence is in `prior22_transport.tsv.gz` (61 raises from calls, 16 reactions), with
`transport_calls.tsv`, `subfamily_margin.tsv` and the arms in `route_gap/{base2_,tev_}transport_*.json`.

**Usefulness:** closes step 1 with a negative result and names its cause — the mapping would credit the wrong genomes, because
the families are present as the wrong subfamilies. Converts "build HMMs for transporters" into a specific, bounded job (five
promiscuous families, 42 ambiguous proteins, per-subfamily profiles) and rules out needing a custom model for it.

### 2026-12-20 — `BUTCT` evidence moved butyrate, so the butyrate *transporter* is now the binding constraint

Checked while writing the next steps, from runs already on disk (`vfa_posterior_butct_*.tsv`, `route_gap/tev_transport_*`):

| *R. intestinalis* `ABYJ02` / *E. rectale* `GCA_000209935.1` | before `BUTCT` | after | + product transporters |
| --- | --- | --- | --- |
| networks exporting butyrate, of 30 | 0.067 / 0.100 | **0.267 / 0.367** | **0.90-1.00** |

**The `BUTCT` evidence is worth 4x on the named target**, which no aggregate showed, and it is the second reaction-level
evidence fix to pay off after methanogenesis. **`vfa_posterior.tsv` is stale for these two genomes** — the `BUTCT` re-run wrote
`vfa_posterior_butct_<genome>.tsv` beside it and the main table was never refreshed, so *What we know* 1's "butyrate in 2 of 30"
should read **8 of 30 and 11 of 30**.

**What this makes the top sequence target.** With `BUTCT` called, butyrate reaches 0.9-1.0 only when the transporters are forced
on, so the transporter is what is left — and **butyrate transport has no Pfam family at all**. The reviewed-protein search for
this session returned families for acetate, formate, lactate and succinate and **none** for butyrate or propionate; the only
butyrate-adjacent family, `BCCT`, carries carnitine and gamma-butyrobetaine, not butyrate. So `BUTtex`/`BUTt2r`/`BUTt2rpp`/
`BUTt4pp` are the genuine "no family describes this function" class, not the mapping class — unlike the five carboxylate
families, where the family exists and our genomes carry the wrong subfamily.

**Usefulness:** names one target that is both on the product where genome-specific skill actually lives and in the one class
that cannot be fixed by mapping, and corrects a stale headline.

### 2026-12-20 — Step 1 is unnecessary: the missing butyrate transporter needs no protein

**Premise check before the sequence job, read off `universe_patched/` with no solves.** BiGG writes the diffusion of an
undissociated weak acid as a reversible proton symport. `BUTt2r` is `but_e + h_e <=> but_c + h_c`, which translocates HBut and
nothing else; `PPAt6`, `PPAt2pp`, `ACt2r`, `L_LACt2r` and `D_LACt2` have the same form. Butyric, propionic and acetic acid are
pKa ~4.8 and lactic 3.9, so a few percent to a few per mil of a tens-of-mM pool is neutral at gut pH and crosses unaided. The
other recurring gap, `BUTtex`/`PPAtex`, is `but_e <=> but_p` — anion diffusion through a general outer-membrane porin, and the
periplasm is a modelling fiction for a Gram-positive *Roseburia* in the first place. So the reactions the failing networks lack
are **in the same class as `ETOHt` and `H2td`, which `transport_evidence.py` already gives every genome at 0.99** — not in the
"no family describes this function" class the last rewrite put them in.

**The arm.** `diffusion_evidence.py` -> `prior22_diffusion.tsv.gz`: the eleven neutral-acid symports and seven `*tex` porins to
0.99 for all 22 genomes, and — the matching half of the same argument, so the arm is not a one-sided gift — the *uncompensated*
anion uniports (`ACtr`, `PPAtr`, `LACLt2`, `SUCCt`, `FORt`, `SUCCt1pp`) suppressed to 0.02, a charged species crossing a membrane
unaided. Excluded on chemistry: `*t4pp` (Na+ does not cross as part of a neutral molecule), succinate at one H+ (the monoanion,
not the diacid), `FORt2`/`FORt2pp` (the neutral form, written irreversibly as uptake, so raising them cannot export), `ACt2r_1`,
the `*t3` antiports and `SUCCabc`. 24 reactions, 521 rows, 22 genomes. 66 jobs, ~12 min, 0 unresolved LPs, matched against the
existing `base2_` arm (same genomes, seeds and sampler); growth is already inside the metric.

**Yardstick, written to `log/diffusion_arm_yardstick.txt` before the run:** mean `P` on the observed butyrate and propionate
pairs against the shared-permutation null. The credit is uniform over all 22 genomes, so it cancels in a genome permutation —
a preserved or larger margin means crediting the chemistry *unmasks* production-pathway skill, a shrinking one means it masks it.

| 14 observed but+ppa pairs | as sampled (`base2_`) | null | p | diffusion credited | null | p |
| --- | --- | --- | --- | --- | --- | --- |
| mean `P` (**the yardstick**) | 0.429 | 0.316 | 0.0022 | **0.945** | 0.710 | **0.0000** |
| recall, `P` >= 0.5 | 0.357 | 0.234 | 0.15 | **1.000** | 0.781 | **0.0025** |
| recall, `P` >= 0.25 | 0.929 | 0.618 | 0.0019 | 1.000 | 0.841 | 0.029 |

**The margin doubles, +0.112 -> +0.237**, and `P` >= 0.5 clears its null on these products for the first time. Over all 73 pairs
the bootstrap change in (mean `P` - null) is **+0.033 [+0.006, +0.057]**, i.e. the skill margin rises significantly; on the
family-mapped products it is +0.017 [-0.009, +0.043], consistent with their having no genome-specific skill. Leave-one-genome-out
on the but+ppa row holds at **+0.214 to +0.258, p <= 0.0002 on all 18** — not one genome.

**It discriminates rather than inflating.** Per product, listed -> unlisted genomes: butyrate **0.34 -> 0.91** against
**0.11 -> 0.23**, propionate 0.48 -> 0.96 against 0.32 -> 0.78. Crediting a step that every genome has raises the known producers
~4x more than the non-producers, because what is left deciding the outcome is the production pathway, which *is* genome-specific.
Ethanol and H2 are the internal control and do not move (0.34 -> 0.37, 0.28 -> 0.26): they were already credited.

**Costs, stated.** D-lactate goes 0.27 -> 0.97 in the unlisted genomes with no observed pairs to score it against; acetate
saturates at 1.00 in both arms and still carries no information; succinate and formate rise only through the porin half
(0.36 -> 0.63, 0.16 -> 0.31) because their symports were excluded on chemistry. And the symports are reversible, so every genome
now also gets free acetate and lactate *uptake* — the carbon-use block was **not** re-run under this prior.

**The live prior was not touched.** `prior22.tsv.gz` is unchanged; promoting this is a decision about what counts as evidence,
not a measurement, and it is the first thing to settle next session.

**Usefulness:** retires the top-ranked sequence-collection job by showing the gap it was aimed at needs no gene, and converts the
one arm that beat its null into a chemically justified prior that doubles the margin. **Rule: before collecting sequences for a
transport reaction, read its stoichiometry — a reversible 1-H+ symport of a weak-acid anion is the neutral acid diffusing, and no
protein is implied.**

### 2026-12-20 — The diffusion prior is promoted, and it is neutral for carbon use

**Promoted.** `diffusion_evidence.py` now exposes `apply(P)` and is called at the end of `prior22.py` after
`reference_evidence.py`; clipping is idempotent, so a second run is a no-op (verified: 521 rows differ, then 0).
`prior22.tsv.gz` now equals the arm's `prior22_diffusion.tsv.gz` exactly, with `BUTCT`, `MCR`, `MVHHDR` and `CH4t` untouched.

**The nulls get the credit too, and that decision is load-bearing.** Null A permutes which reaction a genome's *sequence
evidence* points at; this credit is neither sequence evidence nor genome-specific — it is one reaction-level fact, identical
under any permutation of genome labels. Applying it to the real arm alone would have manufactured the gap the null exists to
measure. (The methanogenesis marker override is the opposite case and is still kept out of them.) So `prior22_nullA.tsv.gz` and
`prior22_nullB.tsv.gz` were credited as well, and every arm of every block re-scored under matching priors: 82 jobs for the
carbon block (real, both nulls, the transporters-on arm) and the VFA table, then 44 for the VFA nulls, 0 failures, 0 LP timeouts.

| n-weighted AUC | real, before -> after | null A | null B | real - null A |
| --- | --- | --- | --- | --- |
| c enzyme activity | 0.897 -> **0.897** | 0.582 -> 0.582 | 0.453 -> 0.453 | +0.316 -> +0.316 |
| b+d carbon-source use | 0.749 -> 0.781 | 0.620 -> 0.667 | 0.469 -> 0.487 | +0.130 -> **+0.114** |
| a exchange secretion | 0.574 -> 0.624 | 0.557 -> 0.560 | 0.599 -> 0.541 | +0.017 -> **+0.064** |

**1. The carbon-use block is neutral, and the worry that prompted the re-run is answered precisely: none of the 173 cells is
one of the credited metabolites.** The panel is sugars and nitrate — acetate, lactate, butyrate, propionate, succinate and
formate do not appear in it at all — so the free *uptake* side of the reversible symports has nothing scored to distort. Every
change is indirect: real +0.024 [-0.040, +0.095], skill -0.018 [-0.126, +0.093], gap to the transporters-on arm +0.021
[-0.049, +0.105], all spanning zero on a genome bootstrap, and mean `P` for users 0.746 -> 0.726 against non-users
0.444 -> 0.445. The per-cell movement is resampling: with two independent 30-network estimates the observed sd is 0.112 against
0.094 expected, z centred at -0.06 with sd 1.11 and 16 cells over |z| = 2 where 7 are expected — mildly over-dispersed, because
a different prior does draw different networks, with no net direction. The largest movers (`EX_no3_e`, `EX_indole_e`,
`EX_glyc_e`, up to 0.367) are all observed-negative cells.

**2. Block c is exactly unchanged**, 0 of 140 cells to 4 decimal places in all three arms — the enzyme assays touch none of the
24 credited reactions. It is a pure prior readout (no FBA), so this was re-run rather than argued.

**3. The secretion block moves the right way and an AUC cannot show it well.** Real 0.574 -> 0.624 with the nulls nearly still
(null A 0.557 -> 0.560), so the margin rises +0.017 -> +0.064; the genome bootstrap is +0.050 [-0.043, +0.142] and +0.047
[-0.082, +0.164], i.e. not significant over 18 genomes. **Saturation is why:** acetate is 1.00 for every genome in both arms and
L-lactate 1.00/0.93, so most of the panel carries no ranking information, and the arm's own statistic — mean `P` on the observed
butyrate and propionate pairs against the shared-permutation null, p < 0.0001 — is the better-powered test of the same thing.
Quote that, not the block AUC.

**4. The headline table, which is what the promotion was for.** `vfa_posterior.tsv` under the promoted prior: *R. intestinalis*
butyrate **1.000** (0.067 as first sampled, 0.267 with `BUTCT`), *E. rectale* **0.933** (0.100, 0.367), *V. parvula* propionate
**1.000**. And it discriminates: butyrate is **0.033** in *V. parvula* and **0.100** in *M. smithii*, which do not make it.

**Housekeeping, and one slip.** `merge_promote.py` folds the per-genome parts into the headline tables and keeps the old ones as
`*_pre_diffusion.tsv`. Run twice, it backed the *promoted* file up over the original; the live tables are unaffected (merging the
same parts is idempotent) and every comparison above was taken before that, but `carbon_transport_pre_diffusion.tsv` is lost — it
is regenerable from `prior22_pre_diffusion.tsv.gz`, which is kept. The script now writes a backup only if none exists.
**Rule: a backup step inside a re-runnable script must refuse to overwrite.**

**Usefulness:** the prior now says what the chemistry says, the headline secretion table reads 1.00 and 0.93 on the two butyrate
producers against 0.03-0.10 on the non-producers, and the one risk the promotion carried — free weak-acid uptake leaking into the
carbon-use block — is measured and absent, because those metabolites are not in that panel.

### 2026-12-20 — Drafts regenerated under the promoted prior, and the secretion block restated

Next steps 1 and 4 of the previous session, in that order. Neither needed new evidence; both are re-runs.

**1. The 22 drafts x 3 arms, rebuilt on the promoted prior** (`rebuild_drafts.sh`, 66 jobs, ~4 min at 8-way, 0 failures, all 66
grow). They were the one artefact still built pre-promotion and the one most downstream work reads. The previous session's
`rebuild_bacteria.sh` was the wrong driver for this — 225 jobs and ~45 min, of which the drafts are 66 jobs and ~4 min, because
the vfa and carbon arms carry the cost and those are already current. A drafts-only driver is what this needed;
`build_prob.py` picks each genome's own universe, so the archaea need no separate arm and `run_archaea.sh` was not required either.

**Every genome in every arm changed, and the diff is exactly the diffusion class.** +13 to +21 reactions per genome
(+358/-14, +357/-9, +355/-5 over the three arms). Of the 23 distinct reactions added in the `cur` arm, **18 are weak-acid or
porin diffusion** — `ACt2r`/`ACt2rpp`/`ACt2ipp`/`ACtex`, `PPAt2pp`/`PPAt6`/`PPAtex`, `BUTt2r`/`BUTt2rpp`/`BUTtex`,
`L_LACt2r`/`L_LACt2rpp`/`L_LACtex`, `D_LACt2`/`D_LACt2pp`/`D_LACtex`, `FORtex`, `SUCCtex` — in 15 to 22 of the 22 genomes. The
only others are `BUTCT` in the two butyrate producers, as it should be, and five incidental gap-fill by-products
(`GCALDt` x2, `APSR2`, `SHSL4r`, `THRD`). The 14-reaction removals are gap-fill substitutions, not losses: `GLCpts` x3,
`FOLR2`/`FOLt` x2, the rest singletons — a cheaper route displacing one the minimisation had previously bought.

So at the 0.5 threshold **the VFA export step is now present in all 22 drafts, producers and non-producers alike.** That is the
credit being what it claims to be — one reaction-level fact, invariant under genome permutation — and it means the draft no
longer distinguishes producers on transport at all. Discrimination has to come from the CoA route, and the measured posterior
says it does (listed producers 0.91 against unlisted 0.23, and butyrate 1.000/0.933 against 0.033-0.100).

**2. The secretion block, restated on a statistic the panel can carry** (`secretion_metric.py`, no solves). The complaint was
that `null_report.py`'s n-weighted AUC is diluted by products that cannot rank: measured now, **only acetate** is at 1.00 in every
genome of the real arm (L-lactate is no longer). Dropping it is worth something but not much. The statistic is
`transport_compare.py`'s — mean `P` on the observed pairs against permuting genome labels within each product — and the truth set
is verified identical to `recall_null.py`'s and `null_report.py`'s (73 pairs, 18 genomes).

| arm | mean `P` | perm null | skill | p |
| --- | --- | --- | --- | --- |
| real | 0.659 | 0.597 | **+0.061** | **0.0016** |
| null A (evidence permuted) | 0.546 | 0.520 | +0.025 | 0.0655 |
| null B (all permuted) | 0.453 | 0.429 | +0.023 | 0.1135 |

(non-saturated products, n=59; all nine products give +0.050 / +0.021 / +0.019 at the same p-values.)

**The within-arm test is now decisive and the between-arm one still is not.** Real beats its permutation null at p = 0.0016 where
neither shuffled-annotation arm does (0.066, 0.114) — a statement the AUC could not make. But real minus null A is
**+0.036 [-0.004, +0.080]**, which still includes zero.

**The power claim checks out, once the resampling unit is held fixed** — and that was worth checking, because `null_ci.py`
resamples cells within item while this resamples genomes, so comparing the published AUC CI against this one would have conflated
the statistic with the unit. On the same genome bootstrap:

| real - null A | all products | not saturated |
| --- | --- | --- |
| n-weighted AUC | +0.064 [-0.098, +0.218] | +0.073 [-0.114, +0.251] |
| mean `P` - perm null | +0.029 [-0.003, +0.067] | +0.036 [-0.004, +0.080] |

Half-width relative to the point estimate goes **2.5 -> 1.2**, i.e. about twice the power on the same data, and the lower bound
moves from -0.114 to -0.004. **Quote the mean-`P` statistic for this block, with the per-arm permutation p-values beside it; the
AUC is retired for block a.** It stays the right metric for blocks b-d, whose panels are not saturated.

**State.** `prob_{cur,with,no}_0.5/` are current (old generation kept as `prob_*_0.5_pre_diffusion/`); every artefact in
`compare/` now rests on the promoted prior except `carbon_arms/` and the non-`dif_` `route_gap/` outputs, neither of which is
quoted. Disk is at **2.2 GiB free** with three generations of draft backups on it — `*_pre_electron` (534 MB) is the first to go.

**Usefulness:** the networks downstream work reads now match the prior that is quoted, with the added set measured rather than
assumed; and block a has a metric that can resolve its real arm from chance, which the AUC could not.

## Next session starts here — rewritten 2026-12-20, after regenerating the drafts and restating block a

### What the promotion session did

1. **Refreshed the stale headline.** `vfa_posterior.tsv` had never been updated for the `BUTCT` re-run of the two butyrate
   producers (old step 5).
2. **Retired the top-ranked sequence job on a premise check.** `BUTt2r` is `but_e + h_e <=> but_c + h_c`, the translocation of
   undissociated butyric acid; `BUTtex`/`PPAtex` are porin diffusion of the anion. Those are exactly the reactions the
   butyrate- and propionate-failing networks lack, so no gene is implied and there was nothing to collect sequences for.
3. **Measured crediting it**, yardstick written first (`log/diffusion_arm_yardstick.txt`): mean `P` on the observed butyrate and
   propionate pairs goes 0.429 (null 0.316) -> **0.945 (null 0.710)**, the margin **doubling, +0.112 -> +0.237**, stable at
   +0.214 to +0.258 under leave-one-genome-out. Listed producers rise 0.34 -> 0.91 against unlisted 0.11 -> 0.23, so it
   discriminates rather than inflating; ethanol and H2, already credited, are the control and do not move.
4. **Promoted it** into `prior22.tsv.gz` **and both nulls**, and re-scored every block under matching priors (126 jobs, no
   failures): carbon use 0.749 -> 0.781 with its own null rising as much (skill +0.130 -> +0.114, change not significant),
   block c unchanged to 4 dp, secretion **0.574 -> 0.624** all genomes / 0.562 -> 0.609 bacteria only. Headline: butyrate
   **1.000** and **0.933** on the two producers against **0.033** and **0.100** on genomes that do not make it.

**Where the skill is, measured.** Butyrate and propionate, on every arm run; not acetate, lactate, succinate or formate.
Acetate saturates at 1.00 whatever is done. **Spend effort there.**

### Next steps

**Done since** (see the log entry above): the 22 drafts x 3 arms are regenerated on the promoted prior and swapped in, and
block a is restated on the mean-`P` statistic. Steps 1 and 4 of the list below are therefore struck; three remain.

**1. Sub-family HMMs where a family spans several functions** — the one sequence job still standing, and the recipe is validated.
The user is assembling sequence collections; PF13336 is the worked case (four EC numbers, five *Bacteroides* carry it, none makes
butyrate). **Recipe:** cluster the reviewed members at 30% identity, check the clusters are function-pure, build one profile per
cluster — that separated `SDF` (179 succinate / 162 other) and `SSF` (61 acetate / 25 other) cleanly. Screen any new family
against `compare/pfam_ec_breadth.tsv`, and **check each "BUILD AN HMM" row of `hmm_targets.tsv` for a missing EC first** —
`CODHr`, `DHORD7`, `POR2`, `POR3` and `ALDD4` have families in Pfam already.

**2. Replace the `BUTCT` cut-off once a collection exists.** Currently 48.0% identity, midway between the least similar reference
positive pair (54.1%) and the closest other-function relative (41.8%), from UniProt reference proteins only. Five producers in
this panel cannot both set a threshold and test it. **With the transporters no longer binding, `BUTCT` is the only
genome-specific step left in the butyrate route**, so the cut-off now decides the headline rather than trimming it.

**3. Low expected value, recorded so it is not mistaken for a gap: per-subfamily profiles for the five promiscuous carboxylate
families.** The target is the **42 proteins** that are near-ties between two subfamilies at ~30% identity
(`subfamily_margin.tsv`). It would sharpen the annotation record and is unlikely to move `P`: the best-matching subfamily is
already the *non*-transporting one in 34/35 `SDF`, 48/48 `SSF` and 21/21 `CitMHS` cases, and those four products show no
genome-specific skill even when credited generously. Do it for annotation accuracy, not for the phenotype metric.

**Do not spend effort on**: a butyrate or propionate transporter HMM (done, 2026-12-20 — the reaction is weak-acid diffusion and
needs no gene, and crediting it doubles the margin); mapping the carboxylate transporter families by substrate (done, negative);
a model class beyond profile HMMs for those families (clustering already separates them); a route-level or correlated sampler
(measured); an AUC for the secretion block (done, 2026-12-20 — its panel saturates, mean `P` against the shared-permutation null
is twice as well powered on the same data); a different FBA objective or product inhibition for `P` (already a maximum over feasible fluxes); strain mismatch
(unmeasurable with this panel); the mucin/glucuronide and bile-acid columns (content gap); an AUC against NJC19 secretion
(presence-only); the archaeal ferredoxin-pool repair (not needed); building families that Pfam already has.

**Amended 2026-12-21 after a first-pass review (`annotation-system-review-brief.md` section 7).** Before any further
credit arm: (a) the raffinose transport credit is **clade-confounded** -- the PUL test fires only in Bacteroidales and every
panel Bacteroidales is a user -- so its `p = 0.0025` is not evidence for the method; (b) the validation stage is replaced by
the survey's new steps 7-10: validate each evidence class once on an external trait set (Madin/BacDive) with a within-clade
null and no solves, credit wherever a validated class fires, use the 22-genome panel as a contradiction check, enumerate
small nulls and check gate feasibility before running, and run FBA only where the network composition can change the answer.
**Do not** re-run the raffinose arm at any `n`, or design another per-credit permutation null on the 14-cell panel.

### State of the run directory (`~/Documents/surrogate-mgems_runs/compare/`, not in git)

**Live and current:** `universe_patched/` (both universes leak-free; archaea carries `MVHHDR`),
`universe_modifications.{tsv,json}` (15 modifications, 4 flags; the "ATP is clean" flag is corrected),
`prior22.tsv.gz` (`BUTCT` + methanogenesis + unaided diffusion; `reference_evidence.py` then `diffusion_evidence.py`, both
idempotent, both called at the end of `prior22.py`), `prior22_null{A,B}.tsv.gz` (the diffusion credit only),
`vfa_posterior{,_nullA,_nullB}.tsv`, `carbon_score{,_nullA,_nullB}.tsv`, `carbon_transport.tsv`,
`enzyme_score{,_nullA,_nullB}.tsv` — all five blocks scored under the promoted prior — and
`route_gap/` (bacterial transport seeds, archaeal methane re-run, and the `dif_` arm).
`prob_{cur,with,no}_0.5/` (22 drafts each, all grow, regenerated on the promoted prior 2026-12-20; the pre-promotion
generation is kept as `prob_*_0.5_pre_diffusion/`), and `secretion_metric.py` (block a on the mean-`P` statistic, no solves).
**Stale against the live prior:** `carbon_arms/` and `route_gap/` outputs other than the `dif_` arm. Neither is quoted.

**Backups, ~1.1 GB in total, reclaimable:** `*_pre_atp` (before the bacterial closures), `*_pre_arch` (before the
archaeal ones), `*_pre_butct` / `*_pre_methane` (prior before each evidence addition), `*_pre_electron` (older).
Disk is at **2.2 GiB free** with three generations of draft backups (`*_pre_atp`, `*_pre_electron`, `*_pre_diffusion`), so clear `prob_*_pre_electron` (534 MB) first if a run needs room.

**What goes into the nulls, corrected 2026-12-20.** The earlier blanket "the nulls were deliberately left unmodified" now
splits in two. The methanogenesis and `BUTCT` overrides stay out of them: they attach *this genome's* evidence to a named
reaction, which is exactly the link null A exists to break. The diffusion credit goes **in**: it is one reaction-level fact,
identical under any permutation of genome labels, so crediting the real arm alone would manufacture the gap. Test to apply to the
next addition: *would a genome permutation change it?* If no, it belongs in the nulls.
Secretion block, n-weighted AUC, pre-promotion -> promoted: **0.574 -> 0.624** all genomes, **0.562 -> 0.609** bacteria only
(the previously recorded 0.577 / 0.565 predates the `BUTCT` refresh of the two producers; the quantity is the same). **That AUC is
retired for block a as of 2026-12-20** — quote mean `P` against the shared-permutation null instead (`secretion_metric.py`): real
0.659 vs null 0.597, p = 0.0016, against null A's p = 0.066 and null B's 0.114. The AUC stays right for blocks b-d.
If a future evidence addition touches many genomes, re-check that it does not carry the block.

**Careful: another session was in this directory.** On 2026-12-20 at ~20:42 a stray shell from a different Claude session was
found part-way through patching `reference_evidence.py` to honour `PRIOR_TSV`. It did not land (that file is untouched, mtime
17:28, and contains no `TSV`) and nothing was running, but `compare/` is not exclusively ours — check mtimes against your own
work before trusting a table you did not just write.

**New this session (promotion):** `diffusion_evidence.py` is now `apply(P)` + a CLI and is called at the end of `prior22.py`;
`merge_promote.py` (parts -> headline tables, backup written once), `run_diffusion_promote.sh` (82 jobs, ~20 min at 8-way),
`run_promote_vfa_nulls.sh` (44 jobs). Backups: `prior22{,_nullA,_nullB}_pre_diffusion.tsv.gz` and
`{vfa_posterior,carbon_score,enzyme_score}{,_nullA,_nullB}_pre_diffusion.tsv`; `carbon_transport_pre_diffusion.tsv` was lost to
the backup slip and is regenerable from the kept prior. Disk is at **2.9 GiB free**.

**New this session (diffusion arm):** `diffusion_evidence.py` (writes `prior22_diffusion.tsv.gz`, never the live prior),
`run_diffusion_arm.sh` (66 jobs, ~12 min at 8-way), `log/diffusion_arm_yardstick.txt`, and `route_gap/dif_transport_*.json` (66).
`vfa_posterior.tsv` is refreshed for `ABYJ02` and `GCA_000209935.1` from the `BUTCT` re-run (butyrate 0.267 and 0.367;
`vfa_posterior_pre_butctmerge.tsv` is the old file).

**New this session (transporter arms):** `transport_map.py` (substrate calls from nearest reviewed relative, no solves),
`transport_evidence.py` (writes `prior22_transport.tsv.gz`, never the live prior), `transport_compare.py` (matched two-arm
comparison with the shared-permutation null), `transport_families.py` (purity, nearest-neighbour skill, reach),
`subfamily_split.py` (mmseqs clustering and the subfamily margin), the driver `run_transport_arms.sh` (132 jobs, ~1 h at 8-way),
and the tables `transport_calls.tsv`, `subfamily_margin.tsv`, `prior22_transport.tsv.gz`, plus
`route_gap/{base2_,tev_}transport_*.json` (66 each). New reference data: `reference/uniprot_transporters/` (576 reviewed
proteins over 12 families). **`route_gap.py` now honours `PRIOR_TSV` and `RUN_TAG`**, so two priors can be compared without
swapping the live file. **Gone from disk:** `20hm_bands/` and `~/Documents/20hm_carveme_models` (the user deleted them as old),
so every surrogate number in `CLAUDE.md` and the design spec now rests on those documents alone; the frozen
`20hm/results/qc/metabolite_index.json` survives. Disk is at **2.6 GiB free** — clear `*_pre_electron` first.

**New scripts this session** (none solves more than a few LPs unless noted): `hmm_targets.py` (the HMM/mapping
survey, no solves), `reference_evidence.py` (`BUTCT` + methanogenesis evidence; `PRIOR_TSV` is **not** honoured —
it edits `prior22.tsv.gz`), `mvhhdr.py`, `egc_fix_v4.py` (archaeal closure solver with `CO2FIX` protected),
`carbon_transport.py` (carbon-use with the probed compound's transporters on), `verify_atp.py`,
`rebuild_atp_check.py`, `arch_check.py`, `hmm_targets.tsv`, `pfam_ec_breadth.tsv`, `atp_closures_{bacteria,archaea}.tsv`,
and the drivers `rebuild_bacteria.sh` (225 jobs, ~45 min) / `rebuild_drafts.sh` (the drafts alone, 66 jobs, ~4 min, all 22 genomes including archaea) / `run_archaea.sh` (24 jobs, ~3.5 min) /
`run_butct.sh`. New reference data: `reference/uniprot_coa_transferases/` (79 sequences + hits) and
`reference/methanogenesis_markers/` (19 Pfam markers + per-genome hits).

**Usefulness:** what the last two sessions did, three remaining next steps with their yardsticks, twelve excluded directions, and
the run-directory state a fresh session needs — the drafts and every quoted table now on the promoted prior, with only
`carbon_arms/` and the non-`dif_` `route_gap/` outputs behind it.

### 2026-12-20 — The remaining misses were formate, ethanol and H2, and they were an omitted transport class

**Motivation.** Asked whether the predictions now match the known phenotypes. Measured rather than
guessed, and the answer split: butyrate and propionate — where all the effort went — are solved, and
the misses have moved to three products nobody had looked at.

Per-product `P` on NJC19 observed secretions, live prior: butyrate n=5 min **0.77** median 0.93, none
below 0.5, *including the three observed producers that lack the CoA-transferase entirely*;
propionate n=9 min 0.80 median 0.97; acetate and L-lactate 1.00; succinate min 0.50. Against that,
**formate 7 of 8 below 0.5 (0.13-0.37), ethanol 6 of 7 (0.27-0.47), H2 8 of 10 (0.10-0.47)**, and
formate and ethanol *anti*-discriminating (observed-vs-unlisted margin -0.02 and -0.06).

**Correction to this file's own headline.** Overall recall at `P>=0.5` is **0.712 against a null of
0.693, p = 0.303** (at 0.25: 0.877 vs 0.829, p = 0.063). The recorded "1.000 vs 0.781, p = 0.0025"
is the **but+ppa subset only**; it reads here as though it were overall.

**The cause, already recorded as a decision and never applied.** `route_gap/` covers only
`EX_but_e`, `EX_ch4_e` and `EX_ppa_e`, so these three never had the D4 diagnosis. Going at the
transport priors and the universe directly instead: ethanol's and H2's three membrane steps are all
fully reversible, so there is no directionality problem, but `diffusion_evidence.py`'s `PORIN` list
credits `ACtex/BUTtex/PPAtex/L_LACtex/D_LACtex/SUCCtex/FORtex` and **omits `ETOHtex` and `H2tex`** —
so the periplasmic step is credited (0.765 / 0.767) while the outer-membrane step sits at 0.32 / 0.33
and the single-step bypass at 0.07. `hmm-targets-20hm.md` already recorded "pin open: it diffuses"
for exactly those six reactions and it was applied **only to the two archaea**; the 20 bacteria never
got it. Formate is a third case: `FORtex` *is* credited, and its export then needs `FORtppi`
(`for_c --> for_p`, irreversible outward), which has no credit, or `FORt`, which the `CHARGED` rule
actively suppresses to <= 0.02.

**The arm** (`run_gas.sh`, 22/22 genomes, 0 failures, 30 samples) credits those
seven reactions at `P_DIFF`, with the yardstick written first in `log/gas_arm_yardstick.txt`.

| | listed med `P` | | | overall recall `P>=0.5` | `P>=0.25` |
| --- | --- | --- | --- | --- | --- |
| | for | etoh | h2 | recall / null / p | recall / null / p |
| live prior | 0.23 | 0.33 | 0.28 | 0.712 / 0.693 / **0.303** | 0.877 / 0.829 / 0.063 |
| **gas arm** | **1.00** | **1.00** | **0.53** | **0.918 / 0.856 / 0.009** | **0.986 / 0.931 / 0.006** |

1. **The decisive pre-stated test passes at both thresholds**, where the live prior failed it. This
   is the first time overall recall has beaten its genome-permutation null.
2. **Prediction 2 was wrong, and the mechanism is the butyrate precedent.** The yardstick said a
   genome-invariant credit goes into both nulls and so cannot manufacture skill, predicting ethanol
   and H2 would join the saturated class. Formate did (1.00 vs 1.00). **Ethanol and H2 gained
   discrimination instead** — margin -0.20 -> **+0.13** and +0.15 -> **+0.23** — because raising the
   transport ceiling for everyone *unmasks* the production-route signal that the transport bottleneck
   was hiding, exactly as the weak-acid credit let `BUTCT` discriminate. **A genome-invariant credit
   cannot create skill of its own and can reveal skill already present downstream.**
3. **Prediction 4 named the wrong statistic.** Butyrate's *median over the 5 observed producers* fell
   0.93 -> 0.83 and read as a leak; its **mean over 22 genomes is +0.001** with max single-genome
   0.13 (~4 of 30 draws), and acetate is **exactly 0.000 on all 22**. Sampler noise, not coupling.
   Read the statistic that has the n.
4. **Against it, honestly:** at `P>=0.1` the p-value moves **0.007 -> 0.099**, both arms reaching
   recall 1.000 against a null of 0.977 — the test saturates. And the rate on unlisted products rises
   0.663 -> 0.775; the recall gain (+0.206) is the larger, which is why the null is cleared, but
   unlisted is not a measured negative.
5. **Not done: the arm is not promoted.** `prior22_nullA_gas`/`nullB_gas` are generated but blocks a,
   b, c and d are not re-scored on them, and the 22 drafts are not regenerated. Promotion is the
   126-job re-score plus the 66-job draft rebuild, and it refreshes every number in this file.

**A process failure worth recording.** `diffusion_evidence.py` **writes back to its input** (it is
called at the end of `prior22.py`), and I ran a copy of it expecting an output argument, overwriting
the live `prior22.tsv.gz`. Restored exactly from `prior22_pre_diffusion.tsv.gz` plus a clean re-run,
and verified: the restore differs from the contaminated file on precisely the 7 reactions added, the
acid reactions read 0.990 (100% >= 0.9), the gas reactions 0.423 matching pre-diffusion, and `BUTCT`
keeps its discriminating pattern. `gas_evidence.py` now asserts its output path differs from its
input. **A script called at the end of a build step edits in place; a script run as an arm must not.**

**Usefulness.** Three of nine products went from unusable to credited, and overall secretion recall
beats its null for the first time, which is the block's headline statistic. For GCMM construction the
concrete gain is that formate, ethanol and H2 — the three commonest fermentation by-products after
acetate — can now be asked "who can dispose of this", which is half of a cross-feeding question. The
transferable half is that a credit applied to one clade and recorded as done had never been applied
to the other twenty genomes: a recorded decision is not a shipped one.

#### Seed 1, and the noise floor this block never had (2026-12-20)

Both arms re-run at `SEED=1` (`run_seed1.sh`, 44/44 jobs, 0 failures). Two reasons it was needed: a
stale single-process run of the gas arm — declared dead on a 0-byte log and an empty `ps`, and alive
for another 12 minutes — overwrote `vfa_posterior_gas.tsv` after it had been scored, and nothing on
this block had ever measured its own seed-to-seed scatter.

**The contamination was harmless, and checking cost nothing.** The merged file was deleted and
rebuilt from the intact per-genome shards (mtimes 22:55-22:58 against the stale run's 23:10:24), and
the two are **bit-identical, 0 of 198 cells differing** — `vfa_posterior.py` seeds
`default_rng(SEED)` per genome, so invocation shape is irrelevant. Every number above stands.
**But two runs at one seed are the same computation, not a replicate**, so they measure nothing.

| recall on observed secretions | seed 0 | seed 1 | replicates |
| --- | --- | --- | --- |
| live, `P>=0.5` | 0.712, null 0.693, p=0.303 | 0.658, null 0.635, p=0.275 | fails its null in both |
| **gas, `P>=0.5`** | **0.918, null 0.856, p=0.009** | **0.904, null 0.845, p=0.015** | **yes** |
| live, `P>=0.25` | 0.877, p=0.063 | 0.836, p=0.105 | — |
| gas, `P>=0.25` | 0.986, p=**0.006** | 0.959, p=**0.096** | **no** |

1. **The decisive test replicates and the second threshold does not.** `P>=0.5` clears its null on
   both seeds; `P>=0.25` moves p = 0.006 -> 0.096. **Quote the `P>=0.5` result only.** Overall recall
   itself shifts 0.054 (live) and 0.014 (gas) between seeds, against a credit effect of +0.206 and
   +0.246 — the effect is far above the scatter, the significance of the weaker threshold is not.
2. **The credit is sharply targeted.** Per-genome |delta| median, seed-change against credit-change:
   `P_for` **0.000 vs 0.733**, `Ptoh` 0.050 vs **0.567**, `P_h2` 0.067 vs **0.200**, and `P_ac`
   **0.000 in both** (saturated, shares no credited reaction).
3. **RETRACTION OF A RETRACTION.** The entry above explained butyrate's median falling 0.93 -> 0.83
   as sampler noise; I then retracted that, reasoning that a chain deterministic at a fixed seed
   cannot produce noise from a prior change, and proposed electron-sink competition (H2/formate as
   alternative sinks to butyrate) instead. **The original claim was right.** For `P_but` the
   credit-change distribution is *identical* to the seed-change distribution — median 0.034 both,
   p90 0.100 both — and the same holds for `P_ppa`. The chain is deterministic **given** a seed and
   **chaotic in the prior**: changing the prior changes which reactions are sampled and so reseeds
   the trajectory for every product off the credited route. **A deterministic sampler still produces
   noise-like differences under an input change; "no RNG difference" does not imply "no scatter".**
   The electron-sink hypothesis is unsupported and should not be carried: it predicts a *consistent*
   sign, and only DACTBY01 shows one (-0.10 at both seeds, which is at the seed floor's own p90 and
   would need more seeds to call).

**Usefulness.** The block has a noise floor for the first time, so a future per-product change can be
read against it for the price of one extra seed, and one of the two thresholds this arm was credited
on turns out not to survive. The transferable half is point 3: determinism at a fixed seed was
mistaken for insensitivity to the input, and the fix — run the other seed before attributing anything
to noise *or* to mechanism — costs minutes.

#### The credit is promoted, and it improved a block it shares no metabolite with (2026-12-21)

Promoted: all three priors swapped (`*_pre_gas` backups, exactly the 7 reactions changed in each),
22 drafts rebuilt (66/66 jobs, all grow), blocks a-d re-scored (82 + 44 + 45 jobs, 0 failures).
Drivers `run_gas_promote.sh`, `run_gas_promote_nulls.sh`, `run_carbon_seed1.sh`; the diffusion
promotion's 45 `_d*` files are kept under their own tag for comparison.

| block | promoted | pre-gas |
| --- | --- | --- |
| **a secretion**, recall `P>=0.5` | **0.918, null 0.856, p=0.009** | 0.712, null 0.693, p=0.303 |
| **c enzyme** | **exactly 0 cells changed in all three arms** | — |
| **b+d carbon**, `P_capability` real-nullA | **+0.1732** | +0.1152 |
| **b+d carbon**, `P_benefit` real-nullA | **+0.2107** | +0.1127 |

Draft diff, all three arms: **+92/+92/+94 added, -8/-6/-0 removed**, +3..6 per genome, the additions
being exactly `ETOHt` x22, `H2td` x20, `FORtppi` x20, `ETOHtex` x15, `H2tex` x15 (the 15 being the
Gram-negatives, the only genomes with a periplasm); every removal is a single-occurrence gap-fill
substitution.

**The carbon result is the interesting one, and it is not a direct effect: none of the 25 carbon
metabolites is a credited reaction.** Scored against a seed floor rather than asserted
(`run_carbon_seed1.sh`): `P_capability` real-nullA moves 0.0122 between seeds against a credit effect
of **0.0580 (4.7x)**, `P_benefit` 0.0036 against **0.0980 (27.5x)**. So a transport credit on three
gases improved the **carbon-use** block, by a margin well clear of scatter, through **redox
coupling**: fermenting a sugar requires disposing of reducing equivalents, and H2 and formate are the
canonical electron sinks, so opening them lets more sampled networks grow on a sugar they could
otherwise not. The real arm's gap rose while **both** nulls' gaps fell, which is the signature of an
effect that needs the genome-specific evidence to pay off.

**`carbon_score.py` hardcoded `default_rng(0)` and ignored `SEED`.** The first floor run came back at
**exactly 0.0000** over 173 cells x 2 columns — read as a broken knob rather than a result, and it
was: 45 jobs that were identical by construction, one step from being reported as `ratio = infinity`.
Now wired to match `vfa_posterior.py`. **A control that returns exactly zero is a control to check,
not a floor.**

Three controls failed this way in one session, each exiting 0 with plausible output: a job declared
dead on a 0-byte log that ran for another 12 minutes and overwrote a scored file; a
`while pgrep -qf "vfa_posterior.py"` wait-loop that matched its own command line and never exited;
and this seed sweep on a hardcoded seed. In each case the tell was a value that was *too clean* —
bit-identical files, `0.0000` — not an error.

**Caveats.** The floor rests on **two seeds**, so it is an order-of-magnitude estimate. `P>=0.25`
must not be quoted for block a: it moves p = 0.006 -> 0.096 between seeds. And every §13.5 number
taken at `c^eq` = 0.1 mM predates this promotion.

**Usefulness.** The secretion block's headline statistic beats its null for the first time and the
carbon block improved with it, so formate, ethanol and H2 — the commonest fermentation by-products
after acetate — are now usable for "who can dispose of this", which is half a cross-feeding question.
The transferable half is that **a credit can pay off in a block it shares no metabolite with**, via
redox balance, so a change's blast radius is not the set of reactions it names.

#### The promotion was not reproducible, and now is (2026-12-21)

`prior22.py` ends by calling `reference_evidence.py` then `diffusion_evidence.py`; **`gas_evidence.py`
was never wired in**, so the promotion existed only as a manual file swap and any re-run of the prior
build would have silently reverted it. Third instance this session of a recorded decision not being a
shipped one, and the same shape as the bug the arm was built to fix: the "pin open: it diffuses" note
applied to two archaea and never to the twenty bacteria.

Fixed by folding the credit into `diffusion_evidence.py`'s own lists rather than adding a second
call: same mechanism, same `P_DIFF`, already called by `prior22.py`, and the nulls are covered by that
file's default argument list. `ETOHtex`/`H2tex` join `PORIN`; a new `GAS` list carries `ETOHt`,
`ETOHtrpp`, `H2td`, `H2tpp`, `FORtppi`. `gas_evidence.py` is deleted as a duplicate.

Verified two ways. **Reproduction**: `prior22_pre_diffusion.tsv.gz` plus the fixed script gives the
live promoted prior with **0 of 128 268 rows differing, max |delta| 0.00e+00**. **Idempotency**: a
second run over all three priors reports 0 rows changed and the `p_cur` md5 of each is unchanged and
equal to the corresponding arm file, so the credit cannot double-apply — both operations are clips
(`max(p, P_DIFF)` and `min(p, 0.02)`).

**Usefulness.** The promoted prior is now a product of the build script rather than of a swap, so the
22 drafts and every block score can be regenerated from source. Worth stating as a rule: **a credit
promoted by editing data files is not promoted until the script that builds those files produces it**,
and the cheap check is to rebuild from the pre-credit backup and diff.

#### The raffinose transport-evidence arm: a technical pass that I do not think is established (2026-12-21)

Transport is the undiscriminating half of the raffinose route. Measured on the priors already on disk, over the
14 scored carbon-block cells (7 observed users, 7 not): **`RAFGH` (alpha-galactosidase) alone AUC 0.98,
transport (`RAFFINt2`|`RAFFabc`) alone 0.796, the two combined 0.878** — and `P(capability) ~= P(transport) x
P(RAFGH)` reproduces the sampled posterior at **r = 0.939**, so the effect of any prior change can be priced
with no sampling. The transport term *dilutes* the hydrolase, and the one false positive (*R. intestinalis*, a
non-user) carries the **highest** transport term in the set.

The arm credits `RAFFINt2`/`RAFFabc` to 0.99 for the 5 genomes with actual importer evidence — 4 Bacteroidales
with a raffinose PUL (`reference/raff_pul/`) and *S. parasanguinis* from the CUT1 profile at >= TC
(`reference/raff_abc_phenotype/`). Nothing is suppressed. Yardstick in `log/raff_arm_yardstick.txt`, written
first. `raff_evidence.py`, `run_raff_arm.sh` (42/42), `run_raff_perm.sh` (280/280, 0 failures).

| | AUC over the 14 cells |
| --- | --- |
| live prior | 0.929 |
| **real arm** | **0.9796** |
| shuffled-annotation nullA / nullB | 0.612 / 0.602 |
| **credit-permutation null** (20 sets, 5 arbitrary scored genomes each) | median 0.939, max **0.9796** |

1. **The pre-stated margin test was tautological, and I should have caught it when writing the yardstick.**
   The credit is correctly *excluded* from nullA/nullB (it is genome-specific and sequence-derived — the
   "right evidence, right reaction" link null A exists to break, unlike the genome-invariant diffusion
   credits), so those arms cannot move and `real - null = (live - null) + (real - live)` identically. Measured:
   live-nullA +0.317, real-nullA +0.367, difference +0.050 = the AUC gain to 3 dp. **A null that contains no
   credit cannot adjudicate a credit.** The shuffled nulls do establish that the *live* prior has
   genome-specific skill (0.929 vs 0.61); that is all.
2. **The right null permutes which genomes are credited, and the arm does not clear it.** Real 0.9796 is
   **tied exactly by permutation k=10** and strictly beaten by none, giving **empirical p = 0.095**. It sits
   above the 95th percentile (0.960) only because with 20 points that quantile falls between the top two order
   statistics — so the pre-stated pass condition is satisfied on a technicality. **Report p = 0.095: not
   established.**
3. **The metric has almost no headroom, which is the real problem.** At baseline only **4 of 49 user/non-user
   pairs are mis-ranked, and all four involve `ABYJ02`** alone. So raffinose AUC on these cells is essentially
   the single question "is *R. intestinalis* out-ranked", and any permutation that lifts one user past it
   without crediting it captures most of the gain — which is why 16 of 20 score 0.93-0.96 and the 4 that credit
   `ABYJ02` are the 4 worst (median 0.867 against 0.949). **This is the fail condition the yardstick named**
   ("if AUC rises because every user saturates, report level fixed, skill unchanged").
4. **An exploratory statistic does clear it, and it was chosen after seeing the data.** The user-minus-non-user
   mean margin has headroom where AUC does not: real **0.638** against a permutation max of 0.581, **0 of 20**
   reaching it, p = 0.048. By this project's own standard that is a hypothesis, not a result — it needs its own
   pre-stated run.
5. **Every per-genome prediction passed exactly.** Credited users 0.693 -> 0.967 (the 4 Bacteroidales saturate
   at 1.000); `ABYJ02`, uncredited, moves **+0.000**; uncredited non-users move **0.000**, not "at the seed
   floor" as predicted — `carbon_score.py` seeds per genome, so a prior change in one genome cannot reach
   another, and the chaos argument applies only within a changed genome. The two-term model's advance
   prediction of 0.980 matched the measured 0.9796 to 3 dp, which is the most useful thing here: **it prices an
   arm before spending the run.**

**Four failed launches, all process management, none of them science.** (i) I blamed a full disk — the disk was
at 100% with 2.5 GiB free and 301 MB of priors was written, but that is not what failed; (ii) and (i) both died
because the stdout redirect `> log/raffperm/run.log` is opened by the shell *before* the script that runs
`mkdir -p` on that directory — a disk death would have left partial output and a non-empty `failed.txt`, and
there was neither; (iii) my own diagnostic `| head -25` sent SIGPIPE and killed the run after permutation 0,
and the exit 0 shown to me was `head`'s; (iv) `nohup ... &` *inside* the harness's own background mode, so the
reported completion was the wrapper's. Three of the four are one error: **the status shown belonged to a
wrapper, not to the work** ([[a-background-wrapper-is-not-the-job]]). What works is `mkdir` as its own link in
the chain, the script with its redirect, nothing wrapped around it — and verification by counting live
processes and output files, never by an exit code. I also edited the runner *while it was executing*, which
shells read incrementally; restored byte-for-byte and verified, no run corrupted.

**Usefulness.** The durable gains are the **two-term decomposition** (`P(transport) x P(RAFGH)` at r = 0.939,
which prices any prior change on this route for free and is the first such predictor in this block), the
**demonstration that a genome-specific credit needs a credit-permutation null** rather than the shuffled-
annotation ones, and the **headroom audit** — 4 mis-ranked pairs out of 49 — which says this metric cannot
support a strong claim about any transport credit and that future raffinose work should be scored on a
statistic with room, pre-stated. For GCMM construction the concrete gain is unchanged and modest: four
Bacteroidales and one streptococcus now have a transport prior that reflects an actual importer rather than a
family-level baseline, which matters for "who can take up raffinose" in a cross-feeding question. The credit
itself is **not promoted**, on p = 0.095.

#### The margin re-run: the test passes, its own pre-stated seed check voids it, and the cause is 30 samples (2026-12-21)

AUC was retired for having no headroom (4 of 49 pairs mis-ranked, all involving `ABYJ02`). The replacement
statistic, **pre-stated in `log/raff_arm_yardstick.txt` addendum 2 before anything ran**, is the margin
`M = mean(P_capability | observed user) - mean(P_capability | non-user)` over the same 14 cells, with a null of
**60** credit permutations (sets 0-19 reused — `raff_permute.py` is seeded, verified by regenerating set 7 and
matching the recorded one) and a pass needing **both** p < 0.05 with ties counting against **and** strict
exceedance of every permutation. 840 permutation jobs + 28 seed-check jobs, 0 failures.

| | M |
| --- | --- |
| live prior | 0.4429 |
| **real arm** | **0.6380** |
| 60 credit permutations | median 0.4525, p95 0.5583, **max 0.6047** |

**(a) p = 0.0164, 0 of 60 tie or beat. (b) strict exceedance holds. The test passes on both conditions it was
given — and the pre-stated seed check voids it:** the real arm's M moves **0.0617** between SEED=0 and SEED=1,
which is **1.85x** the 0.0333 gap between the real arm and the best permutation. The yardstick's own words were
"the honest report is *inside the seed floor*", so that is the report. **The credit is not established.**

1. **The statistic behaved exactly as designed, which is the methodological gain.** M is driven by *how many*
   true users are credited -- monotone 0.300 / 0.367 / 0.426 / 0.486 / 0.557 / 0.593 across 0-5 users credited,
   **Spearman +0.863** -- and is near-indifferent to whether `ABYJ02` is credited (0.457 against 0.428), where
   AUC made those the four worst permutations. Prediction 2 confirmed. So M is structurally the right statistic
   for a credit arm and AUC is not; it is the *resolution* that failed, not the design.
2. **Prediction 3 was wrong, and its failure is the useful part.** I predicted the seed floor on M would be
   small because the credit saturates its genomes at ~1.0. It is 0.0617 for the real arm and **0.1143** for the
   live baseline. The error was looking at the credited genomes (which do saturate) and not at the **uncredited**
   ones, which carry half of M and are resampled freely: `CR626927.1` reads 0.867 at seed 0 and 0.533 at seed 1.
3. **The noise is Monte Carlo at 30 samples, quantitatively.** For `M` as a difference of two means of 7
   genomes, each a mean of `n` Bernoulli draws, the predicted seed-to-seed move is `sqrt(2) x sqrt(2 x 0.25/n/7)`
   = **0.069 at n = 30**, against an observed 0.062. Fully explained -- not chaos
   ([[determinism-is-not-insensitivity]] does not apply), not a modelling artefact, not the null's design.
   Predicted moves: **0.038 at n=100, 0.022 at n=300, 0.012 at n=1000**, so **n >= 300 puts the noise under the
   0.033 gap** and n=30 ran the whole arm at twice its own effect size.
4. **The credit's own effect is stable and the baseline is what moves.** Within a seed, uncredited genomes are
   bit-identical between arms (per-genome seeding), so `real - live` isolates the credit: **0.1951 at seed 0 and
   0.2477 at seed 1**, i.e. *larger* at the seed where absolute M is lower. The noise lives entirely in the
   baseline. **Pair the statistic against the live prior at the same seed** rather than scoring absolute M, and
   the arm becomes far cheaper to resolve.
5. **Three generations of this test, and only the third found the real constraint.** The shuffled-annotation
   null was tautological (it holds no credit); the credit-permutation null on AUC had no headroom; the margin
   null has headroom and is swamped by sampling noise. **The binding constraint was never the null or the
   statistic -- it was 30 posterior samples per genome**, and that is checkable in closed form before spending
   a single job.

**Usefulness.** The transferable result is a **power calculation for every credit arm in this block**: with 7
users and 7 non-users at 30 samples, the margin's seed-to-seed noise is ~0.07, so **an arm whose effect is below
~0.07 in M cannot be resolved at n=30 whatever null it is given**, and `sqrt` scaling says the fix is sample
count, not permutations. Compute that bound before designing the next arm. Second, **M is validated as the
statistic for a credit arm** (Spearman +0.863 with users credited, indifferent to any single genome) and AUC is
disqualified for this block. Third, **score the credit paired against the same-seed baseline**, since the credit
saturates and the baseline is what resamples. For GCMM construction nothing changes: the five transport priors
stay un-promoted, and the cheapest route to settling them is a re-run at `n >= 300` on the paired statistic --
~3x the per-job cost of a run that is already affordable, against the 840 jobs just spent on permutations.

### 2026-12-21 -- the paired statistic at n = 300: an exact null, and the FBA composition turns out to be inert

**Motivation.** The previous entry's recommendation: re-run the raffinose transport-evidence arm at `n >= 300`
on the paired statistic `D = M(arm) - M(live)`, which cancels the baseline noise that voided the n=30 result.
Pre-stated in `log/raff_arm_yardstick.txt` addendum 3 before any job ran: `D` as the statistic, n = 300, the
same 60 seeded permutation sets, and **three required pass conditions** -- (a) empirical `p < 0.05` with ties
against, (b) `D_real` strictly exceeding every permutation, (c) `|D_real(seed1) - D_real(seed0)|` below
`D_real - max(D_perm)`. 319 jobs instead of 854, by re-solving only the 5 credited genomes per arm.

**What was run.** Baselines and real arm at both seeds (38 jobs) complete; the permutation phase reached
**25 of 60 sets** before it was stopped, at a measured and steady ~24 jobs/hour (~7.5 h remaining). The partial
26th set was deleted, not resumed.

**It was stopped because the null is computable exactly, and the data for it was already on disk.**

1. **Pairing is total, not approximate.** `P_capability` for a credited genome is **bit-identical across every
   permutation set it appears in** -- 14 genomes appearing in 4-14 sets each, **max spread 0.0000000000**. So
   `P` is a function of `(genome, credited?)` alone: the other four genomes sharing an arm are irrelevant. This
   is a stronger check than the n=30 one (which only showed uncredited genomes do not move) and it was free,
   from files the run had already written.
2. **Therefore 28 numbers determine all 2002 assignments.** With credited and uncredited `P` known for all 14
   genomes, the credit-permutation null can be **enumerated exactly over every `C(14,5) = 2002` assignment**
   rather than sampled. Monte Carlo was buying a floor of `p = 1/61` at ~14 hours of LP solves for a
   distribution available in closed form in seconds.
3. **The exact null passes (a) decisively and fails (b) and (c).** `D_real = +0.2310`; the 2002 assignments have
   median +0.0520, p95 +0.1567, **max +0.2349**, with the real assignment ranked **5th of 2002**: exact
   **p = 0.0025**, but **4 assignments beat it**, so strict exceedance fails and the gap to the best is
   **-0.0039** against a seed move of 0.0171, failing (c) too.
4. **The 60-draw run was on course to pass (b) by luck.** Those 4 better assignments are 0.2% of the space, so
   60 draws would almost certainly have returned zero ties and reported strict exceedance -- and 25 sets had
   already done exactly that (0 of 25 >= real, p at its 0.0417 floor, (c) passing at 0.0171 vs 0.0247). **A
   sampled null cannot establish strict exceedance; only enumeration can.** Where the assignment space is small
   enough to enumerate, a pre-stated exceedance condition should never be scored on draws.
5. **(b) was unmeetable for this statistic, which is a defect in the test and not in the credit.** The real
   credit lands on `CP000139.1 CP040530.1 CR626927.1 FNPN01 GCA_000164675.2` -- **5 of 5 true raffinose users**.
   The only assignments that beat it are other all-user 5-subsets, differing by swapping in `AAXE02` (also a
   user, lift +0.337 against `GCA_000164675.2`'s +0.333). With 7 users and a 5-genome credit, **21 of the 2002
   assignments are all-user** and they are mutually indistinguishable at this resolution. An exceedance
   condition is only meetable where the maximally favourable null draw is separable from the truth.

**And the FBA composition contributes nothing to the inference.** The credit raises `P` on **every one of the 14
genomes** (+0.087 to +0.347, users and non-users alike), so `D` is a monotone function of how many true users
were credited. The arm therefore reduces to a hypergeometric question -- 5 users drawn from 7 of 14,
`21/2002 = 0.0105` -- with the magnitude ordering within all-user sets tightening it to 0.0025. The two agree to
a factor of 4, so **854 LP-solve jobs were an expensive way to ask which genomes received the annotation.**

**Usefulness.** Three transferable results, in order. (i) **Check whether the null can be enumerated before
sampling it**: a credit arm assigns `k` of `G` genomes, so the space is `C(G,k)`, and `C(14,5)` is 2002 --
trivially enumerable, giving an exact `p` with no floor and the true maximum rather than a sampled one. (ii)
**A pre-stated strict-exceedance condition needs a feasibility check against the maximally favourable
assignment**, which costs nothing: here 21 all-user subsets existed, so the condition could not be met whatever
the evidence. State exceedance against a *margin* over the best null assignment, or not at all. (iii) **Test the
credit before composing it** -- if the credited quantity moves monotonically in the same direction for every
genome, the downstream FBA adds no discriminating information and the hypergeometric statement on the credit
assignment is the whole result. Check that by running the credit on the posterior alone, which needs no solves.
For GCMM construction the position is unchanged: the raffinose transport prior **remains un-promoted** -- the
sequence evidence does pick out true users at `p ~ 0.003-0.01`, which is real and was never in doubt after the
AUC 0.98, but the pre-stated gate it was asked to clear was not a gate it could clear, and no arm in this block
has yet produced a promoted annotation change.

### 2026-12-21 -- First-pass review of the annotation-improvement system: the raffinose arm tested phylogeny

**Motivation.** A review of `annotation-system-review-brief.md`, asked to critique it all at once before a step-by-step pass.

**Result.** (1) The truth set is internally consistent (0 of 265 block b/d rows disagree across tools) but is AGORA
reference-strain phenotype joined by species name, OR-merged across strains. (2) The PUL credit can only fire in
Bacteroidales, and all 5 panel Bacteroidales are raffinose users with no SusD-carrying non-user anywhere in the panel, so the
exact `p = 0.0025` measures the clade. (3) The PUL test requires an alpha-galactosidase, the families behind `RAFGH`, so the
transport credit double-counts hydrolase evidence. (4) C11/C12 confirmed: strict exceedance was infeasible by construction and
the FBA composition adds nothing to an uptake credit.

**Decision.** Split validation in two -- evidence class validated once on an external trait set with a within-clade null and
no solves; credits applied wherever a validated class fires; the 14-cell panel demoted to a contradiction check. Survey method
steps 7-10 rewritten accordingly. C5-C9 and the process audit are still open.

**Usefulness.** The framework gains a route to "yes" that does not depend on a 7/7 panel, and stops spending solver time on
observables the composition cannot change. Nothing is promoted yet.
