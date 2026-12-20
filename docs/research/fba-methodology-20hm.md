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

**The loss is in the composition through FBA, not in the annotation.** The shuffled-annotation
null shows the sequence evidence is load-bearing for capability and inert for secretion, and the
roster-wide Pfam audit puts reference GPR consistency at **87.3% over 816 reactions** (median
0.97; 88.1% excluding reactions whose ECs are deprecated transporter numbers). So annotation is
settled enough to stop being the suspect, and more sequence evidence is the wrong spend.

---

## What we know (established before this thread opened)

**1. The target behaviours currently missed.**

| organism | established behaviour | current prediction |
| --- | --- | --- |
| *Roseburia intestinalis* | canonical butyrate producer | butyrate in **3% of networks** |
| *M. smithii* | hydrogenotrophic methanogen | obligate **methylotroph** |
| *V. parvula* | lactate-utilising propionate producer | secretes **methanol** |

None was caught by held-out fit, calibration or any LP residual. **Validation has to come from
outside the model.**

**2. The metric, and why it is not AUC.** NJC19 is **presence-only**: every Secretion cell is
observed-positive (acetate 14/0, propionate 9/0, butyrate 5/0), and `njc19_observed.tsv` carries
only observed lists. The published table's negative class is "species not on the list", which
conflates *measured absent* with *never assayed* — so an AUC has a ceiling that is not a model
property, and correctly predicting an unassayed secretion scores as a false positive. **Score
recall-at-threshold on observed secretions.** Baseline over 60 (genome, metabolite) pairs:

| threshold | recall |
| --- | --- |
| P ≥ 0.5 | **25.0%** (15/60) |
| P ≥ 0.25 | **55.0%** (33/60) |
| P ≥ 0.1 | 93.3% (56/60) |

median P on observed secretions **0.300**. `compare/strain_match.py::recall_observed`.

**3. The named targets**, which an aggregate did not give: butyrate at `ABYJ02` 0.033,
`GCA_000209935.1` 0.033, `GCA_000007325.1` 0.100 — the *Roseburia* class on three further
genomes — plus H2 at 0.033–0.100 on `CP048433.1`, `CP001820.1`, `DACTBY01`, `GCA_000169235.1`.

**4. Strain mismatch contributes nothing** (retracted caution). Strains disagree about the
observed phenotype in **0 of 397** multi-strain cells, because the truth is species-level and
replicated **12.8x** across AGORA2 strain rows (1813 rows → 142 cells). Anything treating rows
as independent inflates n thirteenfold; the existing scoring deduplicates to cells.

**5. Two ceilings no FBA method can lift**, because the universe cannot express them:
- the mucin/glucuronide class — α-fucosidase, NAG-ase, generic β-glucuronidase, β-mannosidase.
  Gene evidence **is** present (GH29 in 10/22 genomes, GH20 in 9/22, and all three *Bacteroides*
  carry both), BiGG has the reactions and the substrates, this universe has neither. Blocker is
  the frozen **444-exchange index**, which a new exchange moves, forcing a relabel of all 21
  organisms.
- **nine bile-acid exchanges, 567 panel rows**, absent entirely and importable from
  `reference/bigg_universe.xml` with no new chemistry.

---

## Directions (open lines of work)

**D1 — Uptake and secretion bounds.** The largest single effect found so far: the bounds review
is what moved *Roseburia*. State: the per-genome survey exists and recovered every hand-found
case once run per genome. Next: re-run it against the recall metric rather than by inspection.

**D2 — Thermodynamic product inhibition.** §13.11's `ub = Vmax max(0, 1 - c/c^eq)` is already
built on both the LP and surrogate side and already changes which secretions are feasible. State:
measured for interaction design at `c^eq` = 0.1 and 1.0 mM; never evaluated against observed
secretion. Cheap to test — it needs no relabel for the LP arm.

**D3 — Objective and flux distribution.** Biomass maximisation does not predict secretion;
candidate alternatives are pFBA, ATP maintenance, proteome allocation. State: untried here.
Yardstick before running: does it move recall at P ≥ 0.25 by more than the retrain noise floor?

**D4 — Posterior rather than point prediction.** `gibbs_networks` already makes a prediction a
distribution over networks, which is where the "3% of networks" number comes from. State: in use.
Open question: is low recall a *network sampling* problem (the butyrate route is present in few
sampled networks) or an *FBA* problem (present but carrying no flux)? **Decide this first — it
splits D1/D3 from D4, and it is answerable from runs already on disk.**

**D5 — Universe content.** Bile acids first (import only), mucin/glucuronide second (needs the
index relabel). Costed in `20hm-validation-knowledge.md`.

---

## Traps and settled questions — do not redo these

- **Do not compute an AUC against NJC19 secretion.** Presence-only; see *What we know* 2.
- **Do not attribute the gap to strain mismatch.** Measured at zero; see 4.
- **Do not treat panel rows as independent.** 12.8x replication.
- **Do not expect the mucin/glucuronide or bile-acid columns to improve by method.** Content gap.
- **Do not trust a single field to resolve an identifier.** EC-only lookup returns 0 reactions for
  α-fucosidase where a name lookup returns 6; the one-rule `_D` → `__D` translation published
  three carbon sources as universe gaps when starch, glycogen and D-tagatose are all representable
  with complete catabolic routes.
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
| recall metric + strain analysis | `compare/strain_match.py` |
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
