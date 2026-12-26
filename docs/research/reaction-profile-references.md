# Purpose-built reference profiles for reactions and processes

Opened 2026-12-21. Research plan, not milestones: a dated log of motivations, results and decisions (the
convention of `reaction-parameterised-model.md`). It supersedes the per-credit validation in
`hmm-candidates-survey.md` (steps 7-10 there are the bridge) and is the route by which the annotation work in
`fba-methodology-20hm.md` is meant to start promoting changes.

## Target

**Annotate reactions and processes mainly from purpose-built references, one per function**, rather than by
piggybacking generic Pfam domains through EC numbers. The EC -> Pfam route is a stand-in: it borrows
profiles built for other purposes, cannot reach a reaction with no EC (most transport), and reads family
presence where function is a subfamily property.

A "reference" is a profile HMM by default, but the method is chosen per function:

- a profile HMM, optionally **masked to discriminating positions** (low-information regions and shared
  family-wide positions removed, or scored discriminatively);
- **placement on a reference tree** to assign a subfamily, where subfamilies are close;
- **gene neighbourhood / co-location** (PULs, operons), where locus context carries the function;
- **protein language model embeddings + a classifier**, where function changes too subtly for a profile;
- **gene-reaction rules** combining several references, for complexes and pathways.

## Recruiting sequences

The hard part is a diverse, reliable set of sequences per function.

1. **Draft reference:** a few characterised seeds (Swiss-Prot/TCDB with protein-level evidence), low
   diversity, loose match threshold.
2. **Search genomes whose phenotype confirms the function.** For import or export, the phenotype (grows on X,
   secretes Y) is direct. For internal reactions, sample a **network posterior given the recorded phenotype**,
   with gap-filling and a loose prior on the reactions of interest, to estimate which reactions the phenotype
   implies; recruit from genomes where they are confidently present.
3. **Rebuild and widen** over 2-3 rounds (the BUTCT method, `butct-phenotype-reference.md`).

## Design requirements (accepted 2026-12-21)

1. **One reaction, several unrelated gene families.** Phenotype or posterior presence does not say which
   family does the reaction (butyrate: BUTCT in some clades, butyrate kinase in others). Expect **several
   references per reaction**, one per non-homologous family; the route pre-check (survey step 0) is mandatory
   for every reaction.
2. **Negatives set specificity.** Hard negatives = organisms carrying the confusable related family but
   lacking the function. Phenotype negatives are weaker than positives (not tested, not induced, strain
   differences) and get their own reliability grade.
3. **Clade is the confound.** Validate with within-clade negatives, a null that permutes only within clade,
   and leave-one-clade-out testing; weight sequences so well-sampled clades do not dominate the profile or the
   cutoffs. (The raffinose PUL test measured "is a Bacteroidales", not the method.)
4. **Transport: easy phenotype, hard sequence.** Substrate specificity is set at the subfamily level, families
   are promiscuous, and some export needs no gene at all (weak-acid diffusion). Expect neighbourhood,
   placement and co-location with the catabolic gene to be needed here most.
5. **The internal-process route is partly circular.** The gap-filling posterior uses today's Pfam/EC prior for
   every *other* reaction, so the method being replaced decides which genomes count as positives. Bootstrap and
   iterate: later rounds re-run the posterior on the new references; measure how sensitive the recruited set is
   to that prior.
6. **Complexes and pathways need rules.** One reference per subunit, an AND/OR gene-reaction rule, and
   co-location as supporting evidence.
7. **Scores must become probabilities.** The network posterior consumes `P(reaction)`. Each reference ships a
   **calibrated score -> probability map** fitted on its validation set, not only TC/NC/GA cutoffs.
8. **Use what exists before building.** KOfam (per-KO HMMs with per-KO adaptive thresholds), NCBIfam/TIGRFAM
   equivalogs, dbCAN CAZyme subfamilies and TCDB already provide purpose-built references for a large share of
   functions. **Build only where these are vague or absent** -- and benchmark them first, since that sets the
   baseline a home-built reference must beat.
9. **Pair phenotype and genome at the strain level.** BacDive strain records linked to assemblies give
   same-strain pairs; species-level labels (the current 20HM truth, AGORA reference strains joined by name)
   carry less weight and are marked as such.

## Validation (shared by every reference)

Per the amended survey steps 7-10: validate each reference **once**, on an external phenotype set, scoring
the annotation call itself (no FBA), with a within-clade null; credit wherever a validated reference fires;
the 22-genome panel is a **contradiction check**, used in no round; enumerate small nulls; FBA only for
observables where composition can change the answer.

## Roadmap

- **Stage A -- benchmark harness and baselines.** A per-(genome, function) scorer against phenotype truth with
  a clade-aware null, run on the current prior and on existing references (KOfam first). Start on the enzyme
  block (block c: BacDive chromogenic assays, 14 scoreable activities, 140 cells, no FBA). Answers: where do
  existing purpose-built references already beat the Pfam/EC prior, and where must we build?
- **Stage B -- one end-to-end pilot** of the recruitment method on a function where both baselines fail, with
  an external validation set, scored by the harness.
- **Stage C -- scale out with agents.** Only once A and B fix the recipe. Unit of work = one function. Each
  agent gets: the function, its route pre-check, the harness, a fixed output layout
  (`reference/profiles/<function>/{seeds,rounds,profile,calibration.tsv,METHOD.md,validation.json}`) and the
  acceptance criteria above. A coordinator owns the shared registry (function -> reference -> calibration)
  and the merge into the prior; agents never edit the live prior. Read-only work (searches, scoring) can share
  the checkout; builders need separate output dirs, not separate code.

## Log

### 2026-12-21 -- Plan opened

From the first-pass review of the annotation system (`annotation-system-review-brief.md` section 7) and the
user's statement of the target method. Requirements 1-9 accepted. Stage A started on block c.

### 2026-12-21 -- Stage A harness, the prior's baseline, and the external data source

**Harness.** `compare/ref_bench.py` scores any `(genome, assay, score)` table against block c with three numbers per
assay: AUC, a null permuting scores **within taxonomic order** (truth fixed), and a "phylogeny alone" reference (each
cell predicted by the observed rate in other genomes of its order, leave-one-out).

**Baseline, the live prior (`p_cur`, max over `enzyme_score.MAP`):** pooled AUC **0.897** over 10 assays / 111 cells,
against **0.614** for phylogeny alone. Weak assays: alkaline phosphatase 0.629, catalase 0.333 (5 cells),
beta-glucosidase 0.844. Four assays have no negatives or no positives here (urease 0/13, 6-P-beta-gal 0/11).
**No assay clears the within-order null** (p 0.17-1.0): with 11-13 genomes per assay and most orders holding one
or two of them, there is almost nothing to permute. **So the 22-genome panel can rank references but cannot
validate one -- requirement 3 needs an external set, as planned.**

**External set: BacDive, crawled through its open API (no account needed as of 2026-12-21).** Each record has an
EC-tagged `enzymes` list, the API zym panel, NCBI genome accessions, and `metabolite utilization`/`production` --
so one crawl also serves raffinose use and secretion. `reference/bacdive/crawl.py` keeps only those fields plus
taxonomy (~180k IDs, 100 per call). Proteomes are **streamed, never stored** (`compare/stream_search.py`: NCBI
datasets download of 20 proteomes -> hmmsearch -> keep domtbl -> delete), because ~10k proteomes would exceed the
9 GiB free.

**First existing-reference baseline: KOfam**, 63 KOs carrying the assays' ECs (`reference/kofam/assay_ko.tsv`),
scored as best score / KO's adaptive threshold (`compare/kofam_preds.py`). Results to follow.

### 2026-12-21 -- Stage A on the external set: KOfam validates eight assays; the rest hit an assay ceiling

The search: 2,779 BacDive genomes (≤2 per genus, 1,868 genera) streamed through 101 HMMs (62 KOfam, 37 Pfam
families in the EC→Pfam stand-in), with 2,761 searched and 18 having no protein file. Scored by `compare/ext_bench.py`, output in
`reference/bacdive/ext_bench.tsv`. Score = best bitscore / own threshold (KOfam threshold, Pfam GA), max over
an assay's profiles. **The validation number is the within-family pair AUC**: positive/negative strains are compared
only inside one family, so clade cannot contribute.

| within-family AUC | KOfam | EC→Pfam | pairs |
| --- | --- | --- | --- |
| α-arabinosidase | **0.99** | 0.96 | 265 |
| β-galactosidase | **0.84** | 0.77 | 8,735 |
| α-fucosidase | **0.79** | 0.76 | 2,158 |
| β-glucosidase | **0.78** | 0.74 | 12,066 |
| catalase | 0.77 | **0.81** | 4,585 |
| α-galactosidase | **0.76** | 0.57 | 9,657 |
| N-acetyl-β-glucosaminidase | **0.76** | 0.53 | 5,644 |
| β-glucuronidase | **0.75** | 0.62 | 2,855 |
| α-glucosidase | 0.70 | 0.70 | 10,734 |
| arginine dihydrolase | 0.66 | 0.66 | 2,415 |
| urease | 0.60 | 0.63 | 9,068 |
| alkaline phosphatase | 0.59 | 0.57 | 8,646 |
| cytochrome c oxidase | 0.57 | 0.53 | 4,911 |
| tryptophanase | 0.56 | 0.52 | 301 |
| acid phosphatase | 0.52 | 0.54 | 9,204 |
| glutamate decarboxylase | 0.40 | 0.50 | 143 |

1. **KOfam beats the EC→Pfam route on 8 of the 10 assays that read sequence at all**, by the most where the route's families
   are shared (α-gal 0.76 vs 0.57, NAG 0.76 vs 0.53, β-glucuronidase 0.75 vs 0.62). This is the "Pfam is a hack"
   claim, measured. Catalase is the one exception.
2. **The EC→Pfam GA cutoffs are uncalibrated for function**: specificity 0.001 for urease (Amidohydro_1 is in every genome),
   0.07 tryptophanase and 0.12 β-glucosidase. GA is a family-membership threshold, and a family is not a function
   (requirement 7, measured).
3. **The bottom six are an assay ceiling, not a reference failure, and the evidence is internal.** For urease, the three
   structural subunits (K01428/9/30, independent HMMs) co-occur in the same genomes. Where they are present only ~50% of strains test positive;
   where they are absent 9-12% do. Three agreeing references against one disagreeing label puts the noise in the label
   (urease is nickel-dependent and regulated). Tryptophanase (indole test, catabolite-repressed, P(+|gene) 0.30), the
   oxidase test (P(+|no gene) 0.47-0.58) and the phosphatases (non-specific assays) show the same pattern. **A within-family AUC
   below ~0.65 on these assays cannot rank references**, so building a reference there would be scored against noise.
4. **So the assay truth needs a reliability grade before Stage B uses it**: agreement between independent subunit
   references against the label (as for urease above) is a free estimate of label noise per assay.
5. Panel check (22 genomes): KOfam AUC 0.904 vs the prior's 0.897, over 4 more assays than the prior can express.

**Decision:** KOfam is the baseline evidence class for these eight assays. For Stage B, pick a function where KOfam
*and* the route fail on a *reliable* label. Arginine dihydrolase (0.66/0.66, ADI pathway, a non-regulated readout) and
α-glucosidase are the candidates, and urease-style label grading comes first.

### 2026-12-21 -- The "assay ceiling" is retracted: the mismatch is systematic, and a gene hit is not a phenotype

**Retracts point 3 of the previous entry.** Label noise was graded without references, from same-species strain pairs
(flip rate e from P(disagree) = 2e(1-e)). It is low exactly where the within-family AUC was worst: tryptophanase
**0.6%**, arginine dihydrolase **2.0%**, cytochrome c oxidase **3.1%**, urease **5.4%**. That is far too little to explain
urease's P(+ | subunits present) of ~50%. The urease argument was wrong in kind: the three subunits are one operon, so their
agreement is not independent evidence of *activity*.

**The mismatch has two halves, measured by KOfam score bin (`ext_bench.py` scores, external set):**

1. **A strong hit does not predict the phenotype**: P(+) at ratio > 1 is 0.30 for tnaA (K01667), 0.37 for arcA
   (K01478 at ratio > 1.5) and 0.28 for GAD (K01580). It is flat in score, so no threshold fixes it. An enzyme assay reads out a pathway,
   an inducer and the test conditions, not a gene. **Phenotype negatives are not gene negatives** (requirement 2,
   measured), so a reference must be validated on **P(gene | phenotype +)** and on hard (enzymatic) negatives, and never on
   specificity against phenotype negatives.
2. **Positives without the gene are far from the threshold, not just under it.** 30 indole-positive strains with no
   tnaA call, re-searched at E 10 against K01667 and Beta_elim_lyase with 40 indole-negative no-hit strains as control:
   best K01667 score 25 bits, against 26 in the control, so there is **no divergent tnaA** for the draft-reference
   recruitment to reach. Beta_elim_lyase is present at similar rates in both groups (24/30 vs 20/40 above 100 bits).
   So each of these is either a label error or an unrelated enzyme (requirement 1). At least one is a label error:
   *Proteus mirabilis*, the textbook indole-negative Proteus, is labelled positive on both of its strains.
3. **Same-species concordance cannot grade those labels**: 29 of the 30 species have a single tested strain (most are
   type-strain descriptions of new genera), and the one replicated species is wrong on both strains, consistently.
   Concordance grades well-studied species and misses exactly the labels that drive the discordance.

**Consequence for the method.** Recruitment needs phenotype-*positive* genomes, which is what the plan says, but a
positive label is only as good as its source, and singly-described type strains are the weakest source. Weight a
positive by replication (≥2 strains or ≥2 sources); treat a "positive with no homologue at any threshold" as a
candidate label error or an alternative route, never as recruitment material. **Next test (running):** arginine dihydrolase as an AND rule over
the ADI pathway (arcA K01478 + catabolic OTC K00611 + carbamate kinase K00926 + antiporter arcD K03758), to see
whether part 1 above is the single-gene rule's fault. OTC does not separate catabolic arcB from anabolic argF, so co-location with arcA is the
better form if presence alone fails.

### 2026-12-22 -- Arginine dihydrolase is not a pathway-presence phenotype; the assays split into two failure types

**The ADI AND rule does not rescue arginine dihydrolase** (`compare/adi_rule.py`, 1,226 strains, 221 positive; rule score =
min over the AND-ed KOs of score/threshold):

| rule | called | P(+ \| called) | P(+ \| not called) | sens | within-family AUC |
| --- | --- | --- | --- | --- | --- |
| arcA | 0.29 | 0.38 | 0.10 | 0.60 | 0.661 |
| arcA + arcB | 0.25 | 0.43 | 0.10 | 0.58 | 0.667 |
| arcA + arcB + arcC | 0.18 | 0.44 | 0.12 | 0.44 | 0.654 |
| arcABC + arcD | 0.09 | 0.60 | 0.14 | 0.29 | 0.582 |

A complete pathway raises P(+) to 0.60, so 40% of strains with all four genes still test negative, and 10-14% of positives
have no arcA. The within-family AUC does not move. So requirement 6 (complex/AND rules) is correct in form and not the binding constraint here:
the ADH readout is condition-dependent (anaerobic induction; the test reads alkalinisation, which arginine
decarboxylase also produces).

**A per-assay grade that needs no reference to be right.** It has two numbers: *penetrance* P(+ | KOfam ratio >= 1.5) and
P(+ | no hit at all). They separate the assays into two failure types with different fixes:

| assay | penetrance | P(+ \| no hit) | within | reading |
| --- | --- | --- | --- | --- |
| acid phosphatase | 0.95 | **0.70** | 0.52 | positives without the gene: missing families or a non-specific assay |
| alkaline phosphatase | 0.85 | **0.55** | 0.59 | same; PhoX (K07093, KOfam "uncharacterized protein", no EC) was not in the set |
| cytochrome c oxidase | 0.86 | **0.28** | 0.57 | same |
| catalase | 0.91 | 0.11 | 0.77 | works |
| β-galactosidase | 0.83 | 0.05 | 0.84 | works |
| α-arabinosidase | 0.64 | 0.00 | 0.99 | gene present, test negative, but separable within family |
| β-glucosidase / β-glucuronidase / α-gal / NAG | 0.50-0.59 | 0.02-0.09 | 0.74-0.78 | gene present, test negative |
| urease | 0.50 | 0.08 | 0.60 | gene present, test negative |
| arginine dihydrolase | 0.37 | 0.13 | 0.66 | gene present, test negative (above) |
| α-fucosidase | **0.21** | 0.01 | 0.79 | gene present, test negative |

1. **High P(+ | no hit) = a detection gap**, fixable by adding unrelated families (requirement 1). The phosphatases are the
   test case: PhoX has no EC-annotated KO, so the EC route could never have selected it. That is the mapping gap again,
   in KOfam. **Running:** K07093 over all 2,779 genomes.
2. **Low penetrance with P(+ | no hit) near 0 = gene present, test negative.** This cannot be fixed by detection. For the
   glycosidases it is substrate specificity inside a family (API zym uses one chromogenic substrate, a KO is a GH
   family), which is exactly where subfamily references (the plan's discriminating-region profiles) should help. For
   urease/ADH it is expression and the test conditions, which no sequence reference can reach. **Stage B should pick
   a glycosidase**, where a subfamily reference has a measurable target: raise penetrance without losing P(+ | no hit) ~ 0.
   α-fucosidase (0.21, GH29 vs GH95, 479 strong calls) is the strongest candidate.
3. **Validation consequence:** a reference is scored on P(gene | replicated positive) and on hard enzymatic negatives. A
   phenotype negative with a strong hit is evidence about expression or specificity, not about the reference, unless
   the subfamily separates it.

### 2026-12-22 -- Stage B, first pass on α-fucosidase: GH95 is inert, and GH29 clusters add nothing within family

API zym's α-fucosidase uses an aryl fucoside. The literature expectation: GH29 hydrolyses aryl fucosides (subfamily A), while GH95
and GH29-B mostly do not. KOfam call combinations over 1,807 labelled strains:

| GH29 (K01206) | GH95 (K15923) | strains | P(+) |
| --- | --- | --- | --- |
| no | no | 1,325 | 0.01 |
| no | yes | 94 | **0.01** |
| yes | no | 128 | 0.19 |
| yes | yes | 260 | 0.28 |

**GH95 alone is exactly as negative as having neither**, so the assay reads GH29 only, as predicted. All the remaining question is
inside GH29: carriers test positive 25% of the time. 2,188 GH29 proteins (K01206 at ≥ 0.5 x threshold, 598 genomes,
~3.7 paralogs each) were fetched with `compare/fetch_hits.py` (a keep-list companion to `stream_search.py`; the
download moved to `stream_search_get.py`) and clustered with mmseqs at 30% and 50% identity (117 and 448 clusters, coverage 0.6),
in `reference/gh29/`.

1. **Clusters do carry signal, mostly between families.** At 30% identity four large clusters double P(+) among GH29 carriers
   (0.40-0.45 vs 0.15-0.19, Fisher p < 0.001), each spanning 24-28 orders, so they are not one clade. But carrying one ranks only
   0.59-0.66 within family. At 50% identity one cluster is 12/13 positive and 0.52 within family (4 orders): a clade.
2. **The deciding test is null.** Logistic regression on the GH29/GH95 ratios plus cluster presence, leave-one-order-out:

   | predictor | AUC | within-family AUC |
   | --- | --- | --- |
   | GH29 + GH95 ratios | 0.814 | 0.732 |
   | + clusters at 30% | 0.845 | 0.732 |
   | + clusters at 50% | 0.849 | 0.778 |
   | **KOfam max ratio (no fitting)** | **0.881** | **0.787** |

   Cluster membership does not beat the raw KOfam score on either measure. The enrichment in (1) is between-family signal the
   KOfam score already ranks. So **at cluster resolution, "gene present, test negative" for α-fucosidase is not
   sequence-determined**. What is left is a residue-level, discriminating-region model (the plan's masked profile),
   expression, or the label grade. BacDive's '+' threshold on API zym's 0-5 intensity scale is not recorded in the
   compact fields, and a weak reaction would be called either way.
3. **What this says about Stage B.** The best-studied failure type (penetrance) is the one a better sequence reference is
   *least* likely to fix. The detection-gap type (high P(+ | no hit): phosphatases, oxidase) is where a new family directly
   raises the number. PhoX (K07093) is that test, and it is running.

### 2026-12-22 -- PhoX closes little of the phosphatase gap; which BacDive assays can validate a gene reference

PhoX (K07093) was searched over all 2,761 genomes. Alkaline phosphatase, 2,104 strains, base rate P(+) = 0.73:

| rule | called | P(+ \| call) | P(+ \| none) | sens | AUC | within-family |
| --- | --- | --- | --- | --- | --- | --- |
| PhoA | 0.35 | 0.85 | 0.66 | 0.41 | 0.607 | 0.558 |
| PhoD | 0.37 | 0.88 | 0.64 | 0.45 | 0.664 | 0.569 |
| PhoX | 0.39 | 0.84 | 0.66 | 0.45 | 0.621 | 0.529 |
| PhoA or PhoD | 0.58 | 0.85 | 0.56 | 0.68 | 0.690 | 0.590 |
| **PhoA, PhoD or PhoX** | 0.69 | 0.83 | **0.50** | **0.78** | 0.699 | **0.587** |

The third family adds sensitivity (0.68 -> 0.78) and leaves the within-family ranking where it was. Half of the strains with none
of the three still test positive, so **the "detection gap" reading of the previous entry is mostly wrong for the
phosphatases**: API zym's naphthyl-phosphate substrate is cleaved by phosphomonoesterases in general. The assay is not
specific to the enzyme it is named for. Requirement 1 (unrelated families) is real, and PhoX was a genuine EC-mapping miss,
but it does not move this test.

**So the enzyme-assay set validates gene references for a subset only.** Usable, meaning a gene reference can be scored on it:
α-arabinosidase, β-galactosidase, catalase, β-glucosidase, α-galactosidase, NAG, β-glucuronidase, α-fucosidase (KOfam within
family 0.75-0.99, P(+ | no hit) <= 0.11). Not usable: the phosphatases and the oxidase (non-specific readouts), and
tryptophanase, urease, arginine dihydrolase and GAD (gene present, test negative, flat in score; conditions or
regulation). For those, a reference has no external truth in this set. The four not-usable "gene present" assays and the GH29
null together say that **an enzyme assay grades detection, and almost never grades a better reference within a family**.

**Implication for the plan.** The 20HM's targets are cross-feeding capabilities: uptake, secretion and internal steps. The
enzyme assays were the cheap first validation set and have now told us what they can. KOfam is the baseline
on the eight usable assays and beats the EC→Pfam route. The next validation set should be BacDive's
`metabolite_utilization` / `metabolite_production` (9,449 strains with a genome, already crawled). Those are the
phenotypes the posterior is scored on, and where transport (requirement 4) and the internal-step posterior (requirement 5)
can be tested.

### 2026-12-22 -- BacDive can validate carbon use, not products; the carbon-use set is built

Surveyed BacDive's `metabolite_production` / `metabolite_utilization` over strains with a genome:

- **The 20HM products cannot be validated here.** Butyrate has 15 strains, propionate 12, methane 9, H2 27, acetate 54. All are
  essentially all-positive (no negatives recorded) and none is replicated across sources. BacDive records a product when a
  description mentions it, not as a test. Product validation needs another source (curated fermentation-product tables,
  or the NJC19 / AGORA reference strains the panel already uses).
- **Carbon use is rich and two-sided.** API 50CH "builds acid from" covers ~2,000-2,600 genome-bearing strains per sugar
  roster-wide, and 600-750 of the 2,734 selected strains (≤2 per genus): rhamnose 632/112+, arabinose 681/201+, xylose
  621/202+, raffinose 659/129+, lactose 657/163+, melibiose 614/136+, trehalose 651/256+, cellobiose 632/217+, sucrose 744/296+.
  These match the 20HM carbon block, and they are the uptake-plus-catabolism phenotype, where requirement 4 (transport) and
  gene-reaction AND rules can be tested.
- `reference/bacdive/util_truth.py` -> `util_truth.tsv`, with one row per (strain, metabolite, kind). Records must agree
  unanimously, and `n_src` = distinct BacDive references. **Replicated positives (n_src >= 2) are scarce: 3-28 per sugar**, so the
  replication grade from the tryptophanase finding is usable as a weight, not as a filter.

**First test (running):** dedicated catabolic pathways where "pathway present => phenotype" has its best chance: L-rhamnose
(rhaA K01813, rhaB K00848, rhaD K01629, transporter rhaT K02856), L-arabinose (araA K01804, araB K00853, araD K03077, araE
K08138 or araFGH K10537-9) and D-xylose (xylA K01805, xylB K00854, xylE K08138 or xylFGH K10543-5). Scorer:
`compare/sugar_rule.py`. The KOfam archive is now kept locally (`reference/kofam/profiles.tar.gz`, 1.57 GB): repeat full
streams from genome.jp began failing silently after five, and a failed stream reads to `tar` as an empty archive.

### 2026-12-22 -- Dedicated sugar catabolism is where gene evidence works; the transporter adds nothing

16 KOfam profiles over 2 761 BacDive genomes (`reference/sugar/`, `compare/sugar_rule.py`), scored against
"builds acid from" (unanimous labels; within-family AUC compares positive/negative pairs inside one family only).

| sugar | strains | P(+) | best single gene, within-family | whole pathway | + transporter |
| --- | --- | --- | --- | --- | --- |
| L-rhamnose | 629 | 0.18 | rhaB **0.871** (rhaA 0.848) | rhaABD 0.817 | 0.560, sens 0.29 |
| L-arabinose | 674 | 0.29 | araA **0.860** | araABD 0.818 | 0.845, sens 0.23 |
| D-xylose | 616 | 0.32 | xylA **0.819** | xylAB 0.796 | 0.821, sens 0.34 |

1. **This is the best external result in the programme.** Within-family 0.82-0.87, against 0.56-0.79 for every
   enzyme assay (best α-arabinosidase 0.99 on few pairs). The first committed enzyme alone is enough:
   P(+ | none) is 0.08-0.11 for rhaA/araA/xylA, i.e. a strain without it almost never acidifies the sugar.
2. **The AND rule does not beat its best member.** Requiring all three catabolic genes lowers sensitivity and
   within-family AUC on all three sugars. The bottleneck step carries the information; the rest is shared or
   paralogous (xylB and araB are the generic sugar kinases' neighbours).
3. **Requirement 4 measured: transport is hard sequence.** Adding the transporter raises P(+ | call) to
   0.62-0.97 but cuts sensitivity to 0.23-0.34 and never raises within-family AUC (rhamnose falls to 0.560).
   `araE` and `xylE` are the same KO (K08138) and the ABC KOs miss most real importers, so a transporter KO
   is a false negative far more often than the isomerase is. For carbon use, score the committed enzyme and
   let the transporter be permissive (the weak-acid diffusion credit's logic, applied to sugars).
4. **The assimilation labels are not usable here**: 57-512 strains, within-family pairs as few as 13, and
   arabinose assimilation scores 0.46 where acid production scores 0.86 on the same genes -- a different assay
   population (largely aerobes/API 20NE), not a different biology. Use "builds acid from".

**Decision:** the 20HM carbon block should be scored from the committed catabolic enzyme's KOfam ratio with a
permissive transport term, not from an AND over the pathway. Next: the same test on the oligosaccharides
(raffinose, melibiose, lactose, cellobiose, trehalose), where the committed step is a glycoside hydrolase and
transport (PTS/ABC/PUL) is the open question.

### 2026-12-22 -- Oligosaccharides: the glycoside hydrolase is necessary, not sufficient

No new search: the GH KOs already searched for the enzyme assays (`compare/oligo_rule.py`), "builds acid from".

| sugar | strains | P(+) | best rule | P(+ \| call) | P(+ \| none) | sens | within-family |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raffinose | 653 | 0.19 | any α-gal (GH36/GH4/GH27) | 0.36 | **0.07** | 0.80 | 0.773 |
| melibiose | 611 | 0.22 | any α-gal | 0.41 | **0.09** | 0.78 | 0.790 |
| lactose | 653 | 0.25 | GH2 lacZ | 0.45 | **0.10** | 0.76 | 0.779 |
| cellobiose | 627 | 0.34 | GH1 bglB | 0.49 | 0.31 | 0.26 | 0.676 |
| maltose | 714 | 0.52 | malZ | 0.54 | 0.50 | 0.42 | 0.635 |
| trehalose | 645 | 0.39 | K01182 | 0.57 | 0.35 | 0.28 | 0.659 |

1. **For the α/β-galactosides the hydrolase is a near-necessary condition** -- without one, 7-10% of strains
   acidify the sugar -- but only 36-45% of carriers do. Against the monosaccharides (P(+ | call) 0.6-0.8) the
   gap is the missing import step: a GH36 α-galactosidase is also used on host glycans and on intracellular
   substrates, so its presence does not imply raffinose uptake. That is requirement 4 as a number.
2. **Cellobiose, salicin, maltose and trehalose are uninformative because the wrong routes were searched**:
   P(+ | none) 0.31-0.50 means most users have none of these hydrolases. Their catabolism in Firmicutes runs
   through PTS + phospho-glycosidase (`bglA` K01223, `treC` K01226, `malH` K01232) or phosphorylases (K00691,
   K00702, K05342). Searching those now, with the specific transporters (lacY, lacEF, melB, msmEFG, celABC,
   treB) to test whether a *specific* transporter closes the galactoside gap that the generic MFS KO could not.

### 2026-12-22 -- Specific transporters do not close the galactoside gap; the missing routes were the phospho-glycosidases

17 more KOfam profiles over the same genomes (`reference/sugar2/`, `compare/oligo2_rule.py`; 139/139 chunks).

| sugar | rule | P(+ \| call) | P(+ \| none) | sens | within-family |
| --- | --- | --- | --- | --- | --- |
| raffinose | α-gal | 0.36 | 0.07 | 0.80 | **0.772** |
| | α-gal + msmEFG | 0.30 | 0.18 | 0.22 | 0.712 |
| melibiose | α-gal | 0.41 | 0.09 | 0.78 | **0.789** |
| | α-gal + (melB \| msmEFG) | 0.40 | 0.19 | 0.32 | 0.705 |
| lactose | lacZ \| lacG | 0.45 | 0.10 | 0.78 | **0.771** |
| | lacZ+lacY \| lacG+lacEF | 0.61 | 0.21 | 0.25 | 0.729 |
| salicin | any β-glucosidase (assay KOs) | 0.42 | 0.11 | 0.88 | 0.726 |
| | **bglA K01223** (6-P-β-glucosidase) | 0.61 | 0.19 | 0.57 | **0.823** |
| cellobiose | bglA K01223 | 0.53 | 0.27 | 0.45 | **0.751** (was 0.676) |
| trehalose | treC K01226 | 0.77 | 0.26 | 0.50 | 0.671 |
| maltose | malZ \| malH \| malP | 0.63 | 0.37 | 0.70 | 0.662 |

1. **No transporter rule beats its hydrolase alone, on any sugar, with specific transporters as well as generic
   ones.** lacY, melB, msmEFG, lacEF, celABC and treB each raise P(+ | call) by cutting sensitivity to 0.07-0.41,
   and within-family AUC falls every time. The galactoside gap (P(+ | call) 0.36-0.45) is not a missing import
   KO. The plausible remaining causes are regulation, carbohydrate-active-enzyme localisation (periplasmic or
   surface GH acting on host glycans), and the assay itself (acid from a slow sugar inside a 24-48 h test) --
   none of which a sequence reference fixes.
2. **The cellobiose/salicin gap was the wrong route, as predicted.** The PTS phospho-glycosidase `bglA` lifts
   salicin to 0.823 and cellobiose to 0.751. The Pfam/EC route maps both to "β-glucosidase" and loses the
   distinction; this is the first case where the *specific* reference beats the generic one on an external
   phenotype by a clear margin (+0.10 within family).
3. **Trehalose and maltose stay weak** (0.67, 0.66): ~25-37% of users carry none of the searched routes
   (maltose has amylomaltase `malQ`, maltodextrin phosphorylase and several α-glucosidase families still
   unsearched). Not pursued: neither is a 20HM-block bottleneck.

**Rule for the 20HM carbon block, now measured on 10 sugars:** score the committed catabolic enzyme with the
route-specific KO (phospho-glycosidase where the PTS route exists), take the max over alternative routes, and
make transport permissive. Expected within-family discrimination 0.75-0.87 for monosaccharides and
galactosides, which sets the ceiling the purpose-built references (Stage B) must beat.

### 2026-12-22 -- Literature as a second phenotype source, and the scale-out tiers

**Literature fills BacDive's gaps** (user, 2026-12-22). BacDive has no usable product data (butyrate 15 strains,
methane 9, no negatives), but species protologues state end products and substrates routinely ("major end
products of glucose fermentation are butyrate and acetate"). Sources, in order: compiled trait tables first
(Madin et al. 2020 Sci Data, which merges ~26 sources; the IJSEM-protologue table of Barberán et al. 2017;
NJC19, already in use), then agent literature search for what remains. Grading: literature labels are
species-level unless a strain is named, are biased towards positives, and **every label must carry its
citation and the sentence it came from**, with a spot-check sample read by a person before a label set is
used for validation. They sit below BacDive's strain-level labels in requirement 9's grade.

**Not every universe reaction needs a reference.** Universes: bacteria 6 002 reactions (664 exchanges,
~1 990 transports, ~3 350 internal), archaea 4 125 (473 / ~1 460 / ~2 200), largely overlapping. Tiers:

| tier | which reactions | what is done | phenotype data needed |
| --- | --- | --- | --- |
| 0 | near-universal biosynthesis, housekeeping | keep the prior; errors do not change who-feeds-whom | none |
| 1 | reactions with a KO | swap EC->Pfam for KOfam + a calibrated score map (measured better on 8/8 usable assays) | a calibration set per evidence class, not per reaction |
| 2 | exchange/transport and the committed steps of catabolic and fermentation routes the 20HM questions turn on | purpose-built reference only if KOfam is vague or absent and an external set exists | per function, both signs, >= ~5 families |
| 3 | internal steps with no observable phenotype | network posterior with gap-filling (circular, requirement 5) | indirect |

Tier 2 is the only one that scales with agents, and its size is set by which functions are both
decision-relevant and have phenotype data -- an estimate, to be counted: low hundreds, not thousands.

**Tier 2, counted (2026-12-22).** The 24 20HM CarveMe GEMs carry 431 exchanges, **386 organic**, and 366 of
those are not in every GEM. BacDive phenotypes usable for validation (>= 20 strains of each sign, >= 5
families containing both signs; `reference/bacdive/usable_phenotypes.tsv`): **196 (metabolite, assay) pairs
over 110 metabolites**, mostly carbon source / acid from / assimilation / fermentation. Matched by name to a
universe exchange: 81; **64 of the 386 20HM organic exchanges have a usable phenotype**, 55 of them
genome-variable (`reference/bacdive/tier2_candidates.tsv`). 13 usable phenotypes are for exchanges no 20HM GEM
carries; 29 are substrates with no universe exchange (gelatin, casein, Tweens, DNA, esculin, pectin, inulin,
methyl glycosides) -- extracellular hydrolysis functions outside the network. On the product side BacDive
contributes **none**. So:

- **validatable now: ~64 uptake functions** (one per metabolite: committed step, permissive transport);
- **needs literature: the secretion side** (fermentation products, ~15-25 functions) and the ~150 variable
  exchanges present in 1/4-3/4 of the GEMs that BacDive does not cover (153 such exchanges, 30 covered);
- the other ~170 organic exchanges sit in one or two GEMs or all of them, and mostly carry no cross-feeding.

That is ~250 functions at most and ~100 that both matter and can be validated with today's data, i.e. low
hundreds, as estimated.

### 2026-12-22 -- Stage B on GH1 β-glucosides: the phenotype-recruited profile recovers KOfam, and does not beat it

The recruitment method end to end on one family. 3 752 GH1 proteins (KOfam K01223/K05350/K01220 at >= 0.3 x
threshold) in 1 276 BacDive genomes (`reference/gh1/`). Five folds held out **by order**. Per fold:
**hard negatives** = every GH1 copy in a training strain that is phenotype-negative (clean: none of them can be
the active one); **recruited positives** = GH1 copies in training-positive strains that are more identical to
another positive strain's GH1 than to any negative strain's (the phenotype gate). Both sets aligned to K01223 with
`hmmalign` and built with `hmmbuild` (its position-based weighting is the clade weighting); held-out proteins
scored by bits(pos) and by bits(pos) - bits(neg). `compare/gh1_profile.py`; the cruder nearest-neighbour version
is `compare/gh1_pilot.py`.

| sugar | KOfam (no fitting) | nearest-neighbour | recruited profile | profile pair |
| --- | --- | --- | --- | --- |
| salicin | **0.820** | 0.744 | 0.809 | 0.812 |
| cellobiose | **0.753** | 0.652 | 0.736 | 0.721 |
| arbutin | **0.715** | 0.715 | 0.677 | 0.703 |
| lactose (GH1 route only) | 0.608 | 0.605 | 0.626 | **0.653** |

(within-family AUC; whole-set AUC moves by <= 0.03 throughout.)

1. **The recipe works**: starting from nothing but a seed alignment and strain phenotypes, the recruited profile
   lands within 0.01-0.04 of KOfam's hand-curated per-KO thresholds on held-out orders. Where no KO exists, this
   is how a reference gets built.
2. **It does not beat KOfam** where KOfam already splits the family into substrate KOs. The hard-negative profile
   adds nothing for the β-glucosides; the one gain (lactose, +0.045) is on a minor route (lacG; lactose is mostly
   GH2 lacZ) and is inside the fold-seed spread, which was not measured.
3. Nearest-neighbour identity is the wrong representation: across held-out orders the nearest GH1 is 40-60%
   identical whatever its function.

**Decision for Stage C.** With α-fucosidase (clusters null) and GH1 (profile ties), the measured rule is:
**adopt KOfam + calibration wherever a substrate-specific KO exists; build only where none does**, using this
recipe (seed alignment, order-held-out folds, hard negatives from phenotype-negative strains, phenotype-gated
positives, hmmbuild weighting). The Stage C work list is therefore tier-2 functions **without** a specific KO --
to be counted next by mapping each candidate function's committed step to KOs.

### 2026-12-22 -- Gene neighbourhood: a real channel for β-glucosides, anti-correlated for galactosides

GFF3 streamed for 1 592 genomes (`compare/stream_gff.py`, windows of ±5 CDS around all 6 929 GH1 and α-galactosidase
hits, products kept, genomes not stored; `reference/nbhd/`). GFF coverage 1.00. Neighbour products: 22%
transporters, 10% sugar transporters, **0.74% SusC/SusD** (these genomes are mostly not Bacteroidetes, so the PUL
feature is rare by construction, not broken). `compare/nbhd_test.py`; scored **among carriers only** (the paralog
question), within-family AUC, leave-one-order-out for the fitted rows.

| sugar | carriers | KOfam ratio | sugar transporter ±5 | operon w/ transporter | regulator | neighbourhood logit |
| --- | --- | --- | --- | --- | --- | --- |
| salicin | 257 | 0.752 | 0.691 | 0.569 | 0.596 | 0.702 |
| cellobiose | 276 | 0.769 | 0.674 | 0.627 | 0.586 | 0.700 |
| arbutin | 249 | 0.619 | 0.627 | 0.581 | 0.563 | **0.643** |
| raffinose | 243 | 0.689 | **0.443** | **0.378** | 0.498 | 0.490 |
| melibiose | 224 | 0.623 | **0.424** | **0.373** | 0.507 | 0.446 |

1. **Neighbourhood is an independent channel of comparable strength for β-glucosides** -- 0.63-0.70 within family
   from gene position alone, with no sequence score at all, and on arbutin it beats the KOfam ratio (0.643 vs
   0.619). Two 10%-prevalence features (sugar transporter, regulator) carry it; `SusCD` is inert at 0.5 from rarity.
2. **It does not add to KOfam.** Every combined row is at or below the matched logit baseline on the full strain
   sets. The two channels rank the same strains. (Note the matched baseline matters: logistic regression on the raw
   ratio alone scores 0.02-0.05 *below* the raw ratio's own ranking, because the ratio is heavy-tailed -- compare
   fitted rows with fitted rows.)
3. **For the galactosides it is reversed, consistently and on ~230 strains each**: an α-galactosidase next to a
   sugar transporter is *less* likely to be in a raffinose- or melibiose-acidifying strain (0.42-0.48, operon
   0.37-0.38). So the galactoside gap (P(+ | call) 0.36-0.45) is **not** a missing-import problem, which is the
   third independent refutation of that hypothesis after the generic and specific transporter KOs. Unexplained;
   the plausible reading is that the organisms carrying melAB-style operons are not the ones scoring positive in
   this assay, i.e. the feature is tracking a route rather than an activity.

**So neighbourhood earns a place as evidence where no substrate-specific KO exists** (its strength matches KOfam's
on the β-glucosides without using any sequence score) and is not the fix for the galactosides. Next: the
phylogeny-controlled genome-wide co-location survey, to get operon/PUL priors from data rather than from a
curated list -- the first rung being STRING's precomputed, phylogeny-normalised neighbourhood channel.

### 2026-12-22 -- Handover: data, scripts and state for the co-location work

Everything below is under `~/Documents/surrogate-mgems_runs/` (outside the repo). **Disk was at 4.5 GiB free when
this was written** -- `reference/nbhd/order/` is 596 MB and is the first thing to compress or delete, since
`compare/stream_gff.py` regenerates it in ~35 min.

| path | what | size |
| --- | --- | --- |
| `reference/bacdive/util_truth.tsv` | 88 366 unanimous BacDive utilisation labels, 2 734 strains (`id, metabolite, kind, active, n_src, resolved`) | 5 MB |
| `reference/bacdive/enzyme_truth.tsv` | strain -> `acc, phylum, order, family, genus, species, assay, active` (the taxonomy join for every clade control; the key is `acc`, and it is an **unversioned `GCA_`** accession while every other file here is versioned and sometimes `GCF_` -- join on the bare number) | |
| `reference/bacdive/usable_phenotypes.tsv` | the tier-2 count: 196 (metabolite, assay) pairs over 110 metabolites meeting >= 20 of each sign and >= 5 two-sign families, with the matched universe exchange | |
| `reference/bacdive/tier2_candidates.tsv` | 386 organic 20HM exchanges x (n GEMs carrying it, has usable phenotype) | |
| `reference/bacdive/search/` | 63 assay KOfam profiles x 2 761 genomes, domtbl | |
| `reference/sugar/`, `reference/sugar2/` | 16 + 17 catabolic/transport KOfam profiles x 2 779 genomes, with `kos.tsv` (ko, threshold, **score_type**, definition) | |
| `reference/gh1/` | 3 752 GH1 proteins, `ratios.tsv`, `gh1.faa`, `allvall.m8` (8.4 M mmseqs hits) | 1.8 MB faa |
| `reference/nbhd/targets.tsv` | 6 929 GH1 + α-galactosidase hits at >= 0.3 x threshold, 1 592 genomes | |
| `reference/nbhd/win/` | ±5-CDS windows around every target: `acc, target, offset, strand, same_strand, gap_bp, product` | 7 MB |
| `reference/nbhd/order/` | **full CDS order for all 1 592 genomes**, 6 574 129 rows: `acc, protein, index, contig, start, strand, product` | 596 MB |
| `reference/nbhd/colocation.tsv` | **the survey output**: 1 213 913 product-family pairs, `adjacent/expected/obs_exp` plus the clade control at family, order and phylum level | 118 MB |
| `reference/nbhd/colocation_BROKEN_no_taxonomy.tsv` | the void first run (taxonomy join failed, every clade count = 1). Kept only so it is not mistaken for the real one | 115 MB |
| `reference/string/COG.links.detailed.v12.0.txt.gz` | STRING v12 COG-level links, including the phylogeny-normalised `neighborhood` channel | 250 MB |
| `reference/kofam/profiles.tar.gz` | the whole KOfam profile set, so any new KO costs no download | 1.5 GB |

Scripts in `compare/` (none need the repo; all read the paths above):
`stream_search.py` (+ `stream_search_get.py`) search profiles over streamed proteomes; `fetch_hits.py` keep-list
proteome fetch; **`stream_gff.py`** streams GFF3 -- target windows, or full gene order with `-` as the targets
argument; `ext_bench.py` holds `auc`, **`within_auc`** (the clade-safe statistic every result here uses) and the
threshold loader; `sugar_rule.py` / `oligo_rule.py` / `oligo2_rule.py` gene-reaction rules vs carbon use;
`gh1_pilot.py` / `gh1_profile.py` the Stage B recruitment pilot; `nbhd_test.py` the neighbourhood test;
**`coloc_survey.py`** the genome-wide survey (`W min_genomes MINOBS`; prints each phase).

**Open for the next session**, in the order they were left:
1. **Interpret `reference/nbhd/colocation.tsv`** (the survey ran 2026-12-23: W=5, min 20 genomes, MINOBS 3; 1 213 913 pairs, 693 681 adjacent in >= 3 orders).
2. **The galactoside reversal is unexplained** -- α-galactosidase next to a sugar transporter is *less* likely in
   an acidifying strain (0.42-0.48 within family, two sugars, ~230 strains each).
3. **STRING is unused**: it needs a KO -> COG map to reach our functions. Its `neighborhood` channel is the
   existing phylogeny-normalised answer and should be benchmarked against `colocation.tsv` before ours is trusted.
4. **Product names are the family label, and that is the survey's ceiling** -- synonyms split a family and
   "ABC transporter permease" merges many. mmseqs clusters over the proteomes, or KOfam genome-wide, are the
   upgrades; both cost a full re-search.
5. Stage C's work list still needs each tier-2 function's committed step mapped to a KO, to separate
   "adopt KOfam + calibration" from "build a reference".

### 2026-12-23 -- The co-location survey landed, and its first completed run was void

`compare/coloc_survey.py 5 20 3` over `reference/nbhd/order/` (6 574 129 CDS rows, 1 592 genomes).
Output: **`reference/nbhd/colocation.tsv`**, 1 213 913 pairs, 118 MB, ~30 min.

Method, as run: a product-name family is adjacent to another when two of their CDS sit within **W = 5** positions
on the same contig; families are kept at **>= 20 genomes**; a pair is reported when seen adjacent in **>= 3
genomes** (`MINOBS`, argv[3]). The expectation is a **content null** -- per genome, `2 W nA nB / N` -- which holds
copy number and genome size and destroys position only. The **clade null** is separate and is the one that
matters: `clades_adjacent` counts each taxonomic family at most once, so a pair carried by one radiation reads as
1 however many genomes it spans, and `orders_adjacent` / `phyla_adjacent` do the same one level up.

| column | |
| --- | --- |
| `adjacent`, `expected`, `obs_exp` | observed vs the content null, and their ratio |
| `genomes_cooccur` | genomes carrying both families at all (the denominator) |
| `clades_adjacent`, `clades_cooccur`, `clade_frac` | the clade control, at taxonomic-family level |
| `orders_adjacent`, `phyla_adjacent` | the same at order and phylum |

**693 681 pairs are adjacent in >= 3 orders**; of those, 211 179 are at `obs_exp >= 2`, 112 595 at `>= 5` and
76 972 at `>= 10`. Taxonomy resolved for **2 733 accessions**. The top of the table is ribosomal-protein pairs at
`obs_exp` ~ 280-300 across 104-105 orders and 26 phyla, which is the expected positive control -- the ribosomal
superoperon is the most conserved gene order in bacteria, so a survey that did not find it would be broken. Below
those, examples at >= 50 genomes and >= 3 orders: `stm4011/stm4012/stm4013` radical-SAM + hydrolase (18-19 orders,
`obs_exp` ~ 525), `atpase bagA/bagB`, `hisB` + histidine-operon protein, `3-isopropylmalate dehydratase`
small/large + `sco5555`.

**Retraction: the first completed run of this survey was void and its table has been renamed.** It wrote
1 213 913 pairs and reported `>= 3 orders: 0` with an empty filtered report. The cause was the taxonomy join:
`enzyme_truth.tsv`'s `acc` is an **unversioned** `GCA_` accession (`GCA_000425045`) while `order/` and
`util_truth.resolved` carry versioned ones, sometimes `GCF_` (`GCF_000007705.1`). Almost nothing matched, every
genome fell back to `"?"`, and `clades_adjacent`/`orders_adjacent` were therefore 1 for every pair -- so the
clade control, the whole point of the survey, was silently a no-op rather than an error. Fixed by joining genome
accession -> BacDive id -> taxonomy on the **bare accession number**, ignoring prefix and version. The void table
is kept as `reference/nbhd/colocation_BROKEN_no_taxonomy.tsv` so it cannot be read as a result.

Two notes for anyone re-running it. The first attempt was killed at 16 min with nothing on disk and no way to tell
which phase it was in, because the script printed nothing while running; it now prints each phase and a
progress counter, and `MINOBS` exists because computing an expectation for all 4 299 515 observed pairs is what
made it unbearable (1 215 136 at `>= 3`). Peak RSS is 4-10 GB.

**Not interpreted here, by instruction.** The table is the deliverable; open item 1 of the handover above is
unchanged, and items 3 and 4 (STRING as the external benchmark, product names as the family label) are the two
caveats that bound what can be concluded from it.

### 2026-12-23 -- The co-location survey's controls were not sufficient, and the fix is a per-clade test

Auditing `coloc_survey.py` before interpreting its table found that **`orders_adjacent` is not an enrichment
statistic**: it counts the clades a pair is adjacent in, and **46% of the headline 693 681 pairs sit at
`obs_exp < 1`** (69% below 2). A pair adjacent in 20 orders while being *less* adjacent than gene content predicts
in each of them passes the published filter. So the survey's deliverable could not be read as "693k co-located
pairs" at all. Two smaller defects on the same axis:

- **Taxon synonyms split one clade in two.** `Clostridiales` 174 / `Eubacteriales` 78 are the same order, and
  Firmicutes/Bacillota, Proteobacteria/Pseudomonadota, Actinobacteria/Actinomycetota, Bacteroidetes/Bacteroidota,
  Fusobacteria/Fusobacteriota, Planctomycetes/Planctomycetota, Spirochaetes/Spirochaetota and
  Deinococcus-Thermus/Deinococcota all co-occur in `enzyme_truth.tsv`. Each split **inflates** clade support.
- **489 strains shared one `"not assigned to order"` pseudo-order**, merging unrelated genomes into a single clade,
  which **deflates** it. They now get one pseudo-clade each.

`compare/coloc_survey2.py` is the controlled version. Every taxonomic **order is tested on its own** against its
own content expectation, and support is `orders_sig`, the number of orders in which the pair's adjacency count
clears a one-sided **Poisson** tail at 0.05 -- not merely `obs > exp`, because per-order expectations are routinely
below 1, so a single adjacency "enriches" an order. Sufficiency: gene order was streamed for the **1 155 BacDive
genomes the first survey had left out** (`reference/nbhd/order_ext/`, `stream_gff.py`, ~20 min), taking the corpus
from 1 592 genomes / 104 orders to **2 730 / 139** -- i.e. every BacDive strain with a resolved assembly, which is
the whole population the phenotype work can test against.

**The third null is what makes the clade control auditable.** Each contig's gene labels are **shuffled** -- content,
copy number and contig structure identical, position destroyed -- and the entire statistic recomputed, so
`orders_sig` has an empirical null that the analytic expectation cannot give it. Calibrated on 160 genomes / 51
orders / 102 746 pairs:

| per-order criterion | pairs at >= 3 orders | same under the shuffle | empirical FDR |
| --- | --- | --- | --- |
| `obs > exp` (as published) | 54 968 | 29 296 | **0.533** |
| one-sided Poisson at 0.05 | 18 488 | 881 | **0.048** |

**So the original filter's false-discovery rate is ~0.53 and the Poisson one's is ~0.05** -- an order of magnitude,
measured rather than argued, and the direct answer to whether the controls were sufficient. They were not.

**Trap, and it voided the first null: a circular rotation is not a position null.** Rotating a contig's labels by
`r` maps the pair at offsets `(n, n+k)` to `(n+r, n+k+r)` -- the *same* label pair -- so every adjacency survives
and only the contig's seam breaks. The first shuffle arm reported FDR **0.92** with the ribosomal superoperon
scoring 49 of 51 orders *under the null*, which is what exposed it. Shuffle, never rotate. (Both runs keep the
positive control: ribosomal-protein pairs at `obs_exp` ~ 210-300 across every order tested.)

### 2026-12-23 -- Stage C work list: 79 of 81 tier-2 functions have a candidate KO, 2 are universe gaps

Handover item 5, done: `compare/tier2_ko.py` walks each tier-2 function's **committed step** in the universe and
maps it to KOs, so "adopt KOfam + calibration" can be separated from "build a reference".
Output `reference/bacdive/tier2_ko.tsv` (81 usable (metabolite, assay) pairs over 66 exchanges).

The committed step is the first **internal** reaction downstream of uptake -- transport excluded, requirement 4
having measured it to be permissive -- and the KOs come from the `kegg.reaction` and `ec-code` annotations the
universe reactions already carry. **Verdict: 79 `test`, 2 `build`.** Only **D-tagatose and cellulose** have no KO
on any committed step: tagatose has no cytosolic form or phospho-ester in the universe at all, and cellulose's
`CELASE1` carries neither an EC nor a KEGG reaction. Both are universe content/annotation gaps rather than
reference-building jobs, which is [[universe-content-is-not-a-prediction-error]] again.

**Self-check (`--check`): the walk recovers, for all 11 sugars whose rules were measured on 2026-12-22, the KO
that measurement used** -- xylA K01805, araA K01804, rhaA K01813, lacZ K01190, alpha-gal K07406/K07407,
bglA K01223 for *both* salicin and arbutin, K00702, treC K01226, malZ K01232. That is the only evidence the
automatic walk finds what a person picked by hand, and it is asserted in the script.

**Two specificity heuristics were tried and both are refuted; they are kept only as columns.**

1. **The KO definition naming the metabolite.** KOs are named for the enzyme, so `lacZ` is "beta-galactosidase"
   and never contains "lactose" -- this under-called every galactoside whose rule was measured to work (lactose
   0.779, melibiose 0.789, raffinose 0.772).
2. **The route** (reached by KEGG reaction id = specific, by EC only = generic). Only **1 242 of 6 002** universe
   reactions carry a `kegg.reaction`, so L-arabinose read as generic because `ARAI` lacks the annotation, not
   because araA K01804 is broad. **An annotation gap, not a biology one** -- [[annotation-gap-is-a-mapping-gap]].

So the verdict is two-way by design: whether a candidate KO is substrate-specific is settled **by measurement**,
which is how all 10 sugars were settled. `compare/tier2_score.py` is that scorer (within-family AUC against each
function's own phenotype, beside the clade-alone baseline, with the best-of-k selection paid for by choosing the
KO on odd-numbered families and scoring it on the even ones). The 499 candidate KOs not already searched are
being searched now over the 2 779 BacDive genomes (`reference/tier2ko/`, ~80 s per 20-genome chunk, ~3.5 h;
the local profile archive meant no downloads -- K29357 is the one KO newer than it).

**Four traps, all of which read as biology until traced.** Each silently removed real functions:

| symptom | cause |
| --- | --- |
| xylose, arabinose, rhamnose "have no KO" | **MetaNetX gives the two directions of one reaction different MNXR ids** (`XYLI1` -> MNXR146751 against `kegg.reaction:R01432` -> MNXR146750), so a bigg->mnx->kegg join misses by one. The universe's own annotations make the hop unnecessary |
| 14 functions with "0 consuming reactions" | `usable_phenotypes.tsv`'s `exch` cell **lists several exchanges** (`EX_mal__D_e,EX_mal__L_e`); the regex swallowed the comma |
| every PTS sugar has no committed step | a PTS substrate has **no cytosolic form** -- it enters as the phosphate ester (`salcn_e` -> `salcn6p_c` -> `S6PG`), so uptake must be followed one step |
| salicin and arbutin still had none | compartments in these SBMLs are **`C_c`/`C_e`, not `c`/`e`**; a literal `compartment == "c"` test silently matched nothing |

The lesson they share is the one already on file for the first survey's taxonomy join: **a join that fails
silently reads as a negative result.** Each of these four returned "this function has no gene evidence", which is
a publishable-looking claim, and all four were my own plumbing. The guard that caught them was knowing 11
functions' answers in advance -- which is why that self-check is now in the script rather than in a session log.

### 2026-12-23 -- The galactoside reversal is inside its own null; the beta-glucoside channel survives

`compare/nbhd_clade.py` gives the 2026-12-22 neighbourhood result the control it lacked. Within-family AUC
controls clade only where a family holds both signs *and* several carriers, which for these features it mostly does
not -- so the statistic gets a null by permuting the phenotype **within family** (clade structure, carrier
composition and the feature all held fixed; only the feature-phenotype association destroyed), 200 permutations,
plus a per-order breakdown and a drop-the-largest-order refit. Feature `sugtr` (a sugar transporter within +-5
CDS), carriers only.

| sugar | carriers | within-family | null mean [2.5, 97.5] | verdict | orders agree / reverse | drop largest order |
| --- | --- | --- | --- | --- | --- | --- |
| salicin | 257 | **0.691** | 0.506 [0.409, 0.614] | outside | 7 / 3 | 0.711 |
| cellobiose | 276 | **0.674** | 0.493 [0.398, 0.591] | outside | 11 / 3 | — |
| arbutin | 249 | **0.627** | 0.499 [0.391, 0.610] | outside | 4 / 2 | 0.649 |
| raffinose | 243 | 0.443 | 0.497 [0.381, 0.616] | **INSIDE** | 8 / 5 | 0.443 |
| melibiose | 224 | 0.424 | 0.505 [0.379, 0.642] | **INSIDE** | 6 / 3 | 0.419 |

1. **RETRACTION: "for the galactosides it is reversed, consistently and on ~230 strains each" is not
   established.** Both sit inside a null whose 95% interval is **+-0.13 wide** -- the pair count is large but
   concentrated in a few families, so the effective sample is far smaller than 230 strains suggests. Per order the
   galactosides mostly *agree* (median order AUC 0.625 raffinose, 0.543 melibiose) while the aggregate is pulled
   under 0.5 by a few large orders: the reversal is the clade confound, not a signal. It was also offered as "the
   third independent refutation" of the missing-import hypothesis -- **that refutation now rests on the two
   transporter-KO results only**, which stand on their own (generic and specific KOs, `oligo_rule.py` /
   `oligo2_rule.py`, where adding any transporter lowered within-family AUC on every sugar).
2. **The beta-glucoside channel stands and is now controlled**: 0.63-0.69 against null ceilings of 0.59-0.61,
   agreeing in 7-11 of 10-14 testable orders, and *better* with the largest order removed. So "neighbourhood is an
   independent channel of comparable strength to KOfam where no substrate-specific KO exists" survives its null.
3. **The lesson is about which null, not about more data.** A within-family AUC is not self-validating: permuting
   the label inside the clade is what prices it, and here it priced two of five results out of existence. Both
   signs of the 2026-12-22 table were read as findings; only one was.

### 2026-12-23 -- STRING cannot be reached by name, so open items 3 and 4 are one job

Open item 3 was to benchmark our co-location table against STRING's precomputed, phylogeny-normalised
`neighborhood` channel (`reference/string/COG.links.detailed.v12.0.txt.gz`, 39.5 M COG pairs with the channel split
out). It needs our families to carry COGs. The cheap route -- matching normalised product names against the COG
definitions (`cog-20.def.tab`, 4 579 named COGs) -- covers **361 of 9 912 families, 3.6%**: NCBI product strings
and COG names are different vocabularies ("yccs/yhfk family putative transporter", "high-affinity branched-chain
amino acid abc transporter permease livh"), and the 3.6% that match are mostly ribosomal proteins, i.e. exactly the
pairs that need no benchmark.

So **item 3 is blocked on the same thing as item 4**: the family label. Assigning COGs (rpsblast/eggNOG) or KOs
genome-wide over 2 730 proteomes is one streamed re-search, and it would make the families functional *and*
STRING-comparable at once -- but the full KOfam set is ~26 000 profiles against the 499 that already cost ~100 s per
20-genome chunk, so that route is hours x50, and eggNOG's database does not fit the 11 GiB free. The feasible
version is **mmseqs linclust over the proteomes** (~4 GB stored, no external vocabulary): it fixes synonym splitting
and "ABC transporter permease" merging, which is what item 4 is about, and leaves STRING comparability unsolved.

This is not a blocker for trusting our own statistic: the shuffle null and the per-order Poisson test are internal
and measured (FDR 0.048), and the ribosomal superoperon is recovered as the positive control. STRING would answer a
different question -- whether our numbers agree with the field's -- and it is not worth a 50x search to ask it.

### 2026-12-23 -- The tier-2 scorer, and the annotation patch worth +0.18 on cellobiose

`compare/tier2_score.py` scores each tier-2 function's candidate KOs against its own BacDive phenotype --
within-family AUC, the clade-alone reference, a within-family permutation null, and the best-of-k selection paid for
by choosing the KO on odd-numbered families and scoring it on the even ones. Run on the 33 KOs already searched
(the 499-KO search is still going), it **reproduces every 2026-12-22 number exactly** (L-arabinose 0.860, D-xylose
0.819, L-rhamnose 0.848, salicin 0.823, trehalose 0.671), which is the check that it is measuring the same thing:
14 functions scorable, 8 of 14 at held-out >= 0.70, **9 of 14 beat their within-family permutation null**, clade
alone 0.63-0.82 globally.

**A control bug of mine, worth recording because the output looked plausible.** `auc_clade` first came out as
**0.000 for every function**, because I scored the clade reference *within family*: inside one family a
leave-one-out positive rate is lower for a positive strain than for a negative one by construction, `(p-1)/(n-1)`
against `p/(n-1)`, so its within-family AUC is ~0 whatever the biology. Every gene rule then "beat its clade
baseline" trivially. Score the clade reference globally, the gene rule within family, and compare the gene rule to
the **permutation** null -- which is the control that actually binds (null ceilings 0.55-0.72, and it is what
demotes L-xylose, glucose-fermentation, D-glucose and D-fructose).

**The annotation finding, and it is actionable.** `compare/tier2_unannotated.py`: of **729 committed steps over 80
metabolites, 317 reach no KO at all, and 303 of those carry neither an EC nor a KEGG reaction**
(`reference/bacdive/tier2_unannotated.tsv`). Most of the bulk is hub chemistry where "committed step" is the wrong
idea (2-oxoglutarate's transaminases), but the functions with **few** steps are blind outright:

| function | steps | reaching no KO |
| --- | --- | --- |
| cellulose hydrolysis | 1 | 1 (`CELASE1`) |
| D-xylose / L-xylose acid | 4 | 3 |
| D-galactose, D-gluconate, 3-hydroxybutyrate | 3 | 2 |
| cellobiose, arbutin, sucrose, D-ribose, myo-inositol, D-glucuronate | 2-4 | 1-2 |

**Cellobiose is the measured case.** Its PTS route -- `6PHBG_2` (6-phospho-beta-glucosidase on cellobiose-6-P) and
`BGLK` (beta-glucoside kinase) -- carries **no EC and no KEGG reaction**, while the identical enzyme class on
salicin (`S6PG`) and arbutin (`AB6PGH`) does carry EC 3.2.1.86. So the walk proposes K00702/K05349/K05350 and
cannot propose `bglA` K01223, which is the rule 2026-12-22 measured as cellobiose's best. Measured on the genomes
already searched:

| cellobiose rule, within-family AUC | |
| --- | --- |
| max over the candidates the walk finds today | **0.577** |
| K00702 cellobiose phosphorylase alone | 0.577 |
| **K01223 bglA alone** | **0.750** |
| max over candidates if `6PHBG_2` carried EC 3.2.1.86 | **0.759** |

**One EC annotation on one universe reaction is worth +0.18 within-family AUC on that function.** That is the
cheapest annotation work on the board -- cheaper than a reference, cheaper than a new HMM -- and it generalises:
patching an unannotated committed step whose chemistry already has an annotated sibling elsewhere in the universe.
No patch has been applied; the candidates are in the TSV and `universe_mods.py` is where one would go. Deliberately
**not** automated into an EC-inference step: `6PHBG_2` has no name at all, so any automatic assignment would be
guessing at the chemistry, and a wrong EC propagates into the prior for every genome.

### 2026-12-23 -- The controlled survey ran: the `>=3 orders` threshold does not hold at scale

`coloc_survey2.py 5 20 3 1` over the full **2 730 genomes / 256 clades** (139 real
taxonomic orders plus one pseudo-order per unplaced strain), 1 867 051 family pairs,
`reference/nbhd/colocation2.tsv` (183 MB). The paired label-shuffle null prices every
threshold, and **the threshold calibrated on the 160-genome smoke test fails at full
scale**:

| per-clade criterion | passing | under shuffle | FDR |
| --- | --- | --- | --- |
| `obs > exp` in >= 3 orders (the published rule) | 997 475 | 940 384 | **0.943** |
| Poisson tail in >= 3 orders (the smoke-test rule) | 350 416 | 162 505 | **0.464** |
| Poisson tail in >= 10 orders | 52 035 | 4 691 | 0.090 |
| **Poisson tail in >= 20 orders** | **23 122** | **995** | **0.043** |
| Poisson tail in >= 50 orders | 7 621 | 101 | 0.013 |

**The threshold is a count, not a fraction, and it has to be re-priced per corpus.**
The smoke test measured FDR 0.048 at `>= 3` *because it had 51 clades*; with 256,
three significant clades by chance is easy, and the same rule reads 0.464. Scaling the
criterion to `orders_sig / orders_tested` is **worse at every level** (FDR 0.29 at >= 5%
of orders, 0.11 even at >= 50%) — a pair present in few clades passes a ratio test on
luck, where an absolute count cannot. So: **re-run the shuffle null whenever the corpus
changes, and read the FDR curve rather than carrying a threshold over.**

`reference/nbhd/colocation2_supported.tsv` (3.5 MB) is the `orders_sig >= 20` table.
Positive control intact: ribosomal-protein pairs sit at `obs_exp` 259-277 and are
significant in 254-255 of 256 clades against 50-55 under their own shuffle. The top
non-ribosomal hits are real operons, not artefacts — the *Salmonella* STM4011-4015
cluster (`obs_exp` 440-498, significant in every clade it occurs in, 1-5 under shuffle),
the 2-aminoethylphosphonate ABC transporter pair (434), the alpha-D-ribose
1-methylphosphonate operon (411). Composition of the 23 122: 795 ribosomal,
**2 685 transporter-transporter and 2 173 transporter-other** — i.e. **4 858 pairs that
pair a transport function with something**, which is the slice the GEM thread can use as
a prior for a transport reaction with no gene of its own.

**The within-clade shuffle is slightly anti-conservative for a clustered family** and
the ribosomal row shows it: the content null's expectation `2*W*nA*nB/N` is genome-wide
while the shuffle is per contig, so a family concentrated on one contig beats the
genome-wide rate under its own null (50 of 256 clades, against 0-5 for the operons).
That inflates the null, so the quoted FDRs are upper bounds — but it is the reason a
pair should be read with its own `orders_sig_perm` beside it, not against the corpus
FDR alone.

### 2026-12-23 -- The tier-2 scorer over all 520 KOs: 20 of 73 adopt, and the clade baseline wins the median

The 499-profile search finished (139/139 chunks, **520 KOs with a usable threshold over
2 761 genomes**) and `tier2_score.py` scored every tier-2 function against its own
BacDive phenotype. The adopt criterion is deliberately strict — the **held-out** KO rule
(KO chosen on odd-numbered families, scored on even) must beat **both** its own
within-family label-permutation ceiling **and** its clade baseline:

| | count |
| --- | --- |
| functions scored | 73 |
| beat the within-family permutation null | 44 |
| **also beat the clade baseline (adopt KOfam)** | **20** |

**The uncomfortable control result: the clade baseline beats the gene rule on the
median** — median held-out AUC **0.596** against median clade **0.663**, and the gene
rule wins on only **28 of 73**. For the median tier-2 function, knowing the strain's
taxonomic order is more informative than knowing whether it carries the committed-step
KO. This is only visible because the clade baseline is now scored **globally**; the
earlier within-family version of that control returned 0.000 for every function by
construction and made every gene rule look like a winner.

The 20 that adopt, held-out AUC with its clade baseline and permutation ceiling:

| function | n | clade | held out | null <= | KO |
| --- | --- | --- | --- | --- | --- |
| N-acetyl-D-glucosamine assimilation | 55 | 0.480 | **1.000** | 0.770 | K28207 |
| L-alanine carbon source | 98 | 0.722 | **1.000** | 0.778 | K00835 |
| potassium 5-ketogluconate acid | 350 | 0.632 | **0.944** | 0.631 | K00046 |
| L-arabinose acid | 674 | 0.750 | **0.920** | 0.585 | K01804 |
| L-proline assimilation | 62 | 0.613 | 0.875 | 0.800 | K00286 |
| D-glucose 6-phosphate carbon source | 52 | 0.480 | 0.875 | 0.776 | K00036 |
| D-glucuronate carbon source | 61 | 0.545 | 0.875 | 0.773 | K01812 |
| D-xylose acid | 616 | 0.706 | 0.868 | 0.605 | K01805 |
| raffinose acid | 653 | 0.666 | 0.864 | 0.586 | K01193 |
| salicin acid | 569 | 0.714 | 0.833 | 0.593 | K01223 |
| D-galacturonic acid carbon source | 59 | 0.458 | 0.833 | 0.714 | K01812 |
| L-histidine assimilation | 79 | 0.555 | 0.771 | 0.686 | K01590 |
| L-glutamate degradation | 281 | 0.701 | 0.769 | 0.712 | K05825 |
| arbutin acid | 496 | 0.686 | 0.762 | 0.609 | K01223 |
| L-rhamnose acid | 629 | 0.725 | 0.760 | 0.595 | K01813 |
| trehalose acid | 645 | 0.657 | 0.743 | 0.587 | K01226 |
| L-fucose acid | 502 | 0.637 | 0.735 | 0.612 | K01818 |
| sucrose acid | 740 | 0.622 | 0.732 | 0.559 | K01193 |
| myo-inositol acid | 607 | 0.676 | 0.719 | 0.638 | K00010 |
| D-galactose acid | 539 | 0.675 | 0.718 | 0.576 | K00849 |

Three readings. **(1) The adopt set is the sugars** — 13 of 20 are a `builds acid from`
assay, which is where sequence evidence for a committed step genuinely carries and where
the clade baseline is weakest relative to it. **(2) One KO serves two functions on three
occasions** (K01812 for both uronates, K01193 for raffinose and sucrose, K01223 for
salicin and arbutin), which is the family-breadth caveat showing up as a *measurement*
rather than a worry: these rules are substrate-class specific, not substrate specific.
**(3) 44 beat their permutation null but only 20 beat the clade baseline, so for 24
functions the sequence signal is real and still not worth adopting** — the phylogeny
already knows it. Those 24 plus the 29 that fail the null are the "build a reference"
list; nothing about them says a profile would help, only that KOfam's does not.

**Caveat on the strictness**: `beats_null` is computed on the fixed max-rule while the
table above gates on the held-out rule, so 22 functions pass the looser conjunction
(`beats_null` and held-out above clade) and 20 the strict one. Quote the strict count.

### 2026-12-23 -- Handover: state after the controlled survey and the full tier-2 scorer

Supersedes the 2026-12-22 handover. **All five of its open items are closed or
restated** -- see the ledger at the end. Everything is under
`~/Documents/surrogate-mgems_runs/` (outside the repo); **disk is now 20 GiB free**
(was 4.5), so nothing needs deleting, but `reference/tier2ko/` is 1.3 GB and
`reference/nbhd/order{,_ext}/` 946 MB together, and all three regenerate from scripts.

#### New on disk this session

| path | what | size |
| --- | --- | --- |
| `reference/nbhd/genomes_ext.txt` | the 1 155 BacDive accessions the first survey omitted | 20 KB |
| `reference/nbhd/order_ext/` | CDS order for 1 138 of them (17 had no GFF), 58 chunk files -- **with `order/` this is the 2 730-genome corpus** | 350 MB |
| `reference/nbhd/colocation2.tsv` | **the controlled survey**: 1 867 051 pairs x 2 730 genomes / 256 clades, with the paired shuffle null (`orders_sig_perm`) | 183 MB |
| `reference/nbhd/colocation2_supported.tsv` | the `orders_sig >= 20` slice, FDR 0.043, **23 122 pairs** -- this is the usable table | 2.5 MB |
| `reference/nbhd/survey2.log` | per-phase progress of that run | 8 KB |
| `reference/tier2ko/{want.txt,kos.tsv,tier2ko.hmm,search/}` | 499 candidate KOfam profiles searched over 2 779 genomes, 139 domtbl chunks | 1.3 GB |
| `reference/kofam/profiles/` | extracted profiles, 63 -> 562 | 152 MB |
| `reference/bacdive/tier2_ko.tsv` | 81 tier-2 functions -> committed step -> candidate KOs, with `test`/`build` verdict | 12 KB |
| `reference/bacdive/tier2_score.tsv` | **the adopt/build result**: 73 functions x clade / max / best-of-k / held-out AUC, permutation null, `beats_null` | 20 KB |
| `reference/bacdive/tier2_unannotated.tsv` | 317 universe committed steps reaching no KO (303 carry neither EC nor KEGG reaction) | 24 KB |

#### New scripts in `compare/`

- **`coloc_survey2.py`** `[W] [min_genomes] [MINOBS] [n_perm] [n_files]` -- the controlled
  survey. Streams gene order as `array("i")` pairs (the old script peaked at 4-10 GB and
  would not survive 1.7x more genomes), folds taxon synonyms via `SYN`, gives each
  unplaced strain its own pseudo-order, tests each clade by Poisson tail (`psig`), and
  runs a paired **label shuffle** null. Non-zero `n_files` is a smoke test and writes
  `colocation2_smoke_W<W>.tsv`, so it can no longer clobber the real output.
- **`tier2_ko.py`** `[universe.xml] [--check]` -- walks each function's committed step
  (first *internal* reaction downstream of uptake, following uptake one step because PTS
  substrates enter as the phosphate ester) and collects candidate KOs. `--check` asserts
  the walk still recovers all 11 hand-picked KOs from the measured sugars.
- **`tier2_score.py`** -- scores candidates against each function's own phenotype:
  `best` (selection-inflated), `max` (fixed rule), `heldout` (KO picked on odd families,
  scored on even), with the clade baseline scored **globally** and a 200-rep
  within-family label-permutation null.
- **`nbhd_clade.py`** -- per-clade breakdown plus the same permutation null for the
  neighbourhood features, with a drop-the-largest-order refit.
- **`tier2_unannotated.py`** -- universe committed steps that reach no KO.
- `nbhd_test.py` was wrapped in `def main(mets)` so its `feat`/`tg`/`prots`/`KOS` are
  importable; it still reproduces its published numbers.

#### How to read each deliverable

- **The survey**: use `colocation2_supported.tsv`, not `colocation2.tsv`. Read each pair
  with its own `orders_sig_perm` beside it, because the within-contig shuffle is mildly
  anti-conservative for a clustered family (ribosomal pairs score 50 of 256 under their
  own null, genuine operons 0-5), so the corpus FDR is an upper bound.
- **The scorer**: the adopt set is the 20 functions whose **held-out** AUC exceeds both
  `null_hi` and `auc_clade`. `beats_null` is computed on the fixed max-rule, so the
  looser conjunction gives 22; quote 20.

#### The previous handover's five items

| was | now |
| --- | --- |
| 1. Interpret `colocation.tsv` | **Closed, and the table it names is superseded.** Its `>= 3 orders` rule measures FDR 0.943 (`obs > exp`) and 0.464 (Poisson); `colocation2_supported.tsv` at `>= 20` replaces it. |
| 2. The galactoside reversal is unexplained | **Closed as noise.** Raffinose 0.443 and melibiose 0.424 are *inside* their within-family permutation nulls [0.38, 0.62], and most clades agree rather than reverse. Retracts "consistently reversed on ~230 strains each" and its standing as the third refutation of the missing-import hypothesis -- that now rests on the two transporter-KO results alone. |
| 3. Benchmark STRING | **Closed as unreachable by this route.** Normalised product names match only **361 of 9 912 families (3.6%)** against `cog-20.def.tab`. |
| 4. Product names are the family ceiling | **Unchanged, and now merged with 3.** Both need one genome-wide re-annotation: full KOfam is ~26 000 profiles (~50x the 499-profile cost), the eggNOG DB will not fit, so **mmseqs linclust (~4 GB) is the feasible option**. |
| 5. Map each tier-2 committed step to a KO | **Closed.** 79 of 81 have a candidate (D-tagatose and cellulose are genuine universe gaps); the scorer then split 73 into 20 adopt / 53 build. |

#### Open for the next session

1. **The 53 non-adopting functions are the "build a reference" list, and 24 of them are
   the interesting ones** -- they beat their permutation null yet lose to the clade
   baseline, i.e. the sequence signal is real and the phylogeny already knows it. Whether
   a recruited profile can beat the *clade* baseline, rather than chance, is the Stage B
   question and has never been asked that way. The other 29 fail the null outright and
   nothing says a profile would help.
2. **The clade baseline beating the gene rule on the median (0.663 vs 0.596, winning on
   45 of 73) is the headline control result and is unexplained.** It may be real
   (phylogeny carries metabolism) or an artefact of `within_auc` being computed inside
   families while the clade baseline is global -- the two are not symmetric. A matched
   comparison is cheap and should come before any new reference is built.
3. **The cellobiose annotation patch is measured and unapplied**: `6PHBG_2` and `BGLK`
   carry no EC, so the measured best rule K01223 is unproposable; adding it is worth
   **+0.18 within-family AUC** (0.577 -> 0.759). `universe_mods.py` is where it goes.
   Deliberately not automated -- `6PHBG_2` has no name, so inferring its EC is guessing,
   and it is a user call.
4. **The transporter slice of the survey is untested against anything.** 4 858 of the
   23 122 supported pairs tie a transport function to something, which is the form a
   prior for a gene-less transport reaction would take, but no one has checked whether
   co-location with the committed-step enzyme predicts the phenotype better than the
   enzyme alone. `nbhd_clade.py` is the harness; the KOs are already searched.
5. **Robustness of the survey to `W` is unmeasured.** Everything is W=5. W=2 and W=10
   smoke runs are minutes each now that smoke output is separately named.

#### Traps that cost time, so they are not repeated

- **A circular rotation is not a position null.** It maps *(n, n+k)* to *(n+r, n+k+r)* --
  the same label pair -- so every adjacency survives; it read FDR 0.92 with the ribosomal
  superoperon significant in 49 of 51 clades *under the null*. Shuffle, never rotate.
- **A threshold calibrated on a smaller corpus does not transfer** (see the entry above).
- **`pgrep -f <script>.py` matches the wrapper shell's own command line.** It reported a
  scorer as RUNNING for 28 minutes after `timeout 900` had killed the python. Key waiters
  on the pid; and do not wrap a job in a `timeout` shorter than its measured runtime.
- **A `&` wrapper reports success when the wrapper exits**, not the job -- confirm with
  `ps` before believing a "completed" notification. (Already on file; it happened twice
  more this session.)
- The HMM-parse overhead for 499 profiles is **0.58 s**, so a larger chunk size buys
  nothing; the search's throughput drop was CPU contention with the survey.

### 2026-12-23 -- The clade baseline's win, on a matched ruler: real for known clades, reversed for unseen families

Closes the previous handover's open item 2 and re-prices items 1 and 3. `compare/tier2_matched.py` (17 s; `--check`
runs planted cases) -> `reference/bacdive/tier2_matched.tsv`. `tier2_score.py`'s loader moved to `tier2_load.py`
with a score cache; its output is byte-identical to before.

**0.663 vs 0.596 compared two different quantities.** The gene number was same-family pairs over half the families;
the clade number was all pairs over all strains. Here both are out-of-fold predictions on the same strains, scored by
the same global pair AUC, with the KO chosen inside the training fold. 78 functions (the old table dropped 5 with
fewer than 20 same-family pairs), medians:

| test strain | clade | gene | clade + gene | gene > clade |
| --- | --- | --- | --- | --- |
| relatives in training (5-fold) | **0.683** | 0.592 | 0.698 | 30 of 78 |
| whole family unseen | 0.557 | **0.595** | 0.566 | **57 of 78** |

1. **The clade win is real, not an artefact, when relatives are phenotyped** -- and it reverses when they are not.
   The gene rule transfers unchanged (0.592 -> 0.595); the clade rate does not (0.683 -> 0.557). So which one to
   trust depends on whether the genome's family has phenotyped members.
2. **"Gene or clade" was the wrong adoption question; it is what the gene adds to clade.** 19 of 78 functions pass
   BH 0.05 against a null permuting KO rows within family (p sits at its 0.0099 floor), and **13** also have a
   family-bootstrap CI on the added AUC above 0: sucrose +0.132, L-arabinose +0.113, D-xylose +0.106,
   myo-inositol +0.101, raffinose +0.088, L-fucose +0.083, starch +0.080, L-rhamnose +0.080, D-galactose +0.059,
   arbutin +0.058, trehalose +0.057, D-mannitol +0.042, nitrate reduction +0.017.
3. **The 20-function adopt list is superseded.** 10 survive; starch, D-mannitol and nitrate are new. Of the 10
   dropped, 7 have n < 100 (N-acetylglucosamine and L-alanine, both "1.000" held out, among them): that is lack of
   power, not refutation. The other three are L-glutamate degradation (22 positives), 5-ketogluconate (+0.006) and
   salicin (+0.046, CI just touching 0).
4. **Robust to the arbitrary choices**: shrinkage pseudo-count 0.5 / 2 / 8, no genus level, and dropping strains with
   no family give 13-14 adopted each; 11 are in all five sets (only arbutin and D-mannitol drop out of any).

**Cellobiose patch (`6PHBG_2`/`BGLK` -> K01223), re-priced.** Within-family AUC still 0.577 -> 0.759, but over clade
it adds **+0.036** [0.001, 0.081], against +0.009 without it; on unseen families the gene rule goes 0.587 -> 0.689.
Worth applying, mostly for genomes from poorly phenotyped families. Quote +0.036, not +0.18, beside a clade prior.
Still not applied: it assigns an EC to an unnamed reaction, which is a user call.

**What this does not show**: AUC of a KO score, not of a GEM or the posterior; and the BacDive strains are
culture-collection isolates, so "unseen family" here is milder than an uncultured one.

**Usefulness**: gives the prior a rule -- phylogeny where relatives are phenotyped, plus gene evidence on 13
functions; gene evidence first where they are not -- and gives Stage B its bar: a recruited profile must raise
`rand_add` or `fam_gene` in `tier2_matched.py`, not beat chance.

**Next**: (a) the transporter slice through the same harness (item 4); (b) a Stage B build only for a function with
n >= 300, since below about 100 strains the test cannot resolve an improvement.

### 2026-12-23 -- Cellobiose patch applied: `6PHBG_2` carries EC 3.2.1.86, and cellobiose joins the adopt list (14)

Authorised by the user. `universe_mods.py` gains an `ANNOTATE` kind and a `python universe_mods.py annotations` mode
that touches only annotations, so a patch like this needs no rebuild of the bounds and energy fixes.

- **The EC is documented, not only inferred.** MetaNetX gives 6PHBG_2 (MNXR154116) no EC, but gives 3.2.1.86 to the
  same cellobiose 6-phosphate hydrolysis under `CLB6PH`, `BGLA1` and rhea:10772.
- **Nothing else moved**: all 6 002 reactions keep their stoichiometry, bounds, GPR and name; the 15 earlier ledger
  rows are unchanged. The archaeal universe has no `6PHBG_2`.
- **Downstream**: cellobiose's candidates gain K01223 and K01222, and it is the only changed row in `tier2_ko`,
  `tier2_score` and `tier2_matched`. Clade 0.738 -> clade + gene 0.774 (**+0.036** [0.001, 0.081]); unseen
  families 0.551 -> 0.689 for the gene rule. The adopt list is now **14**, cellobiose being the marginal one.
- `BGLK` still has no EC (not part of the approval). **The live prior and the drafts are not rebuilt**, so no GEM or
  posterior number has changed.

**Usefulness**: 316 committed steps still reach no KO. Looking for the same chemistry under a sibling MetaNetX entry
that does carry an EC would find more patches like this one, with a citation for each instead of a guess.

### 2026-12-23 -- The universe dropped ECs that MetaNetX has, and restoring them is worth little

`compare/ec_siblings.py` (-> `reference/bacdive/ec_siblings.tsv`) looks up a citable EC for each committed step that
reaches no KO; `ec_siblings_price.py` prices the result with `tier2_matched.py`. Nothing was applied.

- **89 of 219 distinct unannotated steps have one**, 88 on the reaction's *own* MetaNetX record and 1 on a sibling
  entry. So the cellobiose case (sibling only) was the unusual one. Across the bacterial universe, **515** of 3 572
  non-exchange reactions with no EC have one on their own record.
- **For the phenotype rules it buys nothing measurable.** 35 functions gain candidate KOs; of the 21 that can be priced
  with KOs already searched, only gluconate assimilation moves (added AUC +0.021 -> +0.047, CI from 0.000, best of 21
  tries). The other 14 need 60 KOs searched over 2 761 genomes; at 0 clear gains in 21, not run.
- **For the prior the funnel is steep** (both universes): 571 recoverable, 465 with no Pfam evidence now, 277 would map
  to a family, 72 to a specific one (< 5 ECs), 11 of those on a checkable route, **3** also in a draft (`PEPA`,
  `BGLApp`, `PLPS_1`).
- **Not safe to apply in bulk**: `PEPA` carries seven unrelated ECs, `HEX1_1` six, and `PROD3` (proline
  dehydrogenase) carries 1.5.1.2, which is pyrroline-5-carboxylate reductase.
- The universe's existing ECs agree with MetaNetX on 1 709 of 1 709 reactions. That probably shows a shared source; it
  does not validate the ECs.

**Usefulness**: retires "patch the missing ECs" as a general lever. The list stays as a lookup when a specific
reaction turns out to matter, which is how `6PHBG_2` earned its patch.

### 2026-12-23 -- A neighbouring transporter adds nothing to clade plus the enzyme, and it cannot: it is nearly always there

Closes the previous handover's open item 4. `compare/coloc_pheno.py` (43 s, `--check` on planted data finds a real
transporter effect at p = 0.01 and rejects a junk one at 0.85) -> `reference/bacdive/coloc_pheno.tsv`. For every
candidate KO's passing copies, within +-5 CDS on the same contig: `tr`, any transporter; `sup`, a transporter whose
product family is a **supported** co-location partner of the enzyme's own (`colocation2_supported.tsv`, built with no
phenotypes). Scored as the added global AUC over clade + enzyme score, on `tier2_matched.py`'s folds, against a null
permuting the feature within (family x carrier state).

| 78 functions, added AUC | median | max | p <= 0.05 | survives BH |
| --- | --- | --- | --- | --- |
| any transporter nearby | **-0.0001** | 0.106 | 1 | **0** |
| supported partner nearby | **0.0000** | 0.013 | 2 | **0** |

Same for whole-family hold-out, and **none of the 14 adopted functions gains anything** (-0.003 to +0.007, no p below
0.05 for `tr`). The two nominal hits (D-ribose, starch) do not survive multiple testing, and their effects are +0.003
to +0.022.

**The reason is in the feature's own rate, which cost nothing to read: 60-97% of carriers already have a transporter
within 5 genes** (median 86%, `p_tr`) — catabolic genes live in operons, so "a transporter nearby" is near-constant and
can carry almost no information. The supported-partner version is 10-63% and fares no better.

**Why the 2026-12-22 pilot looked different.** It scored a *sugar-specific* transporter among carriers of one KO on
within-family AUC, with no clade term and no enzyme score in the model (`nbhd_test.py`). That is a different quantity;
this harness asks what the neighbourhood adds to the two predictors already in hand, and the answer is nothing.

**So the survey's 4 858 transporter-pairing supported pairs are not a phenotype prior**, whatever else they are. The
co-location table's remaining use is what it was built for -- a prior for a transport reaction with no gene -- and that
is a GEM-side claim this harness does not test.

**Usefulness**: stops a profile being recruited for a transporter neighbourhood, and gives the rule for the next
feature: read its base rate among carriers before scoring it. A feature present in 86% of carriers has no room.

### 2026-12-23 -- Handover: the gene rule is scored against clade, 14 functions adopt, and gene co-location is dropped

Read this entry, then the two above it (matched ruler, cellobiose patch). Everything below the 2026-12-23 handover
further up is history. **Gene co-location is retired at the user's instruction** (2026-12-23) -- the survey, its
supported table and `coloc_pheno.py` stay on disk, nothing reads them, and no further work goes there. Ignore the
co-location paragraphs in CLAUDE.md's header and in the older entries.

**Where the thread stands.** A candidate gene rule for a metabolic function is now scored the only way that answers
the question the end goal asks: *out-of-fold, on the same strains and pairs as the phylogeny baseline, and judged by
what it **adds** to that baseline*. Of 78 BacDive functions, **14 adopt** (BH 0.05 and a family-bootstrap CI above
zero); 53 are "build" candidates with no KOfam that beats clade; the rest are underpowered. The adopted list, in
order of added AUC: sucrose +0.132, L-arabinose +0.113, D-xylose +0.106, myo-inositol +0.101, raffinose +0.088,
L-fucose +0.083, starch +0.080, L-rhamnose +0.080, D-galactose +0.059, arbutin +0.058, trehalose +0.057, cellobiose
+0.036, D-mannitol +0.042, nitrate reduction +0.017.

**The ruler.** `compare/tier2_matched.py` (17 s, `--check` plants a clade-only decoy that must fail and a
within-family signal that must pass) -> `reference/bacdive/tier2_matched.tsv`, one row per function, columns
`rand_*` (relatives of the test strain phenotyped) and `fam_*` (whole family held out) x
`clade / gene / both / add / add_lo / add_hi / p`. `compare/tier2_load.py` is the shared score loader
(KOfam thresholds + domtbl parse, cached under `reference/tier2ko/scores_*.pkl`, keyed on file sizes and mtimes --
it invalidates itself when the search grows). `compare/tier2_score.py` is the older within-family scorer; its
`auc_clade` column is ~0 by construction and must not be compared with anything.

**What is settled, so nobody re-runs it.** (i) The clade baseline's win is real only when relatives are phenotyped
(0.683 vs 0.592) and reverses on unseen families (0.557 vs 0.595) -- the gene rule transfers, the clade rate does
not; the adoption test is therefore `rand_add`/`fam_add`, never a bare AUC comparison. (ii) Adoption is robust to
the shrinkage pseudo-count (M = 0.5/2/8), to dropping the genus level and to dropping strains with no family:
13-14 adopt in all five settings, 11 in every one. (iii) Restoring enzyme numbers MetaNetX has and the universe
dropped is a weak lever -- 89 of 219 committed steps are recoverable, but only 1 function moved and several patches
would be wrong (`PEPA` carries 7 unrelated ECs, `PROD3` would get the wrong enzyme). `compare/ec_siblings.tsv`
stays as a lookup. (iv) Only `6PHBG_2` has been patched; **`BGLK` still has no EC** and patching it was outside the
user's authorisation.

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo, not version-controlled).
`reference/bacdive/`: `util_truth.tsv` (phenotypes), `tier2_candidates.tsv`, `tier2_ko.tsv`, `tier2_score.tsv`,
`tier2_matched.tsv`, `tier2_unannotated.tsv` (316 committed steps with no EC), `tier2_ko_want.txt`.
`reference/tier2ko/search/` holds the finished KOfam search -- **500 KOs x 2 761 genomes, 139 chunks, completed
2026-12-23 09:59**; `reference/{sugar,sugar2}/` are the earlier 16- and 17-KO sets the loader also reads.
`universe_patched/universe_bacteria.xml` carries the one annotation; `universe_mods.py` records it with kind
ANNOTATE and the user's authorisation, and `python3 universe_mods.py annotations` re-applies annotations alone.

**Not rebuilt, and this is the gap between the table and the models.** The live prior, the draft GEMs and every
posterior number predate the cellobiose patch. Nothing in the adopt list has been carried into a prior or a draft,
so no GEM or cross-feeding number has moved for any of this work. Closing that is a bigger job than any single
measurement here and it is what the end goal actually wants.

**Next, in the order I would take it.** (1) **Stage B**: build one recruited profile for a large adopted sugar
function (sucrose, L-arabinose and D-xylose are the biggest) and score it with `tier2_matched.one` against the
KOfam it would replace -- the bar is `rand_add`/`fam_gene`, not chance, and below ~300 strains the test cannot
resolve an improvement, so restrict to `n >= 300`. (2) Carry the 14 adopted rules into the live prior and re-run a
draft, which is the first step that moves a GEM. (3) The 53 build candidates, of which ~24 have real sequence
signal that phylogeny already captures -- those are the ones where a better profile could add something and the
clade rate is doing the work today.

**Usefulness**: a successor can pick up at Stage B or at the prior without re-deriving the ruler, and knows which
three levers are already measured out.

### 2026-12-23 -- The 14 adopted rules reach the live prior, and the calibration had to be refitted on presence

The handover's item 2, and the first time any of this thread has moved a GEM. `compare/kofam_prior.py`
(2 s, `--check`) -> `reference/bacdive/kofam_prior{,_moves}.tsv`; `tier2_ko.py` gains a `tier2_steps.tsv`
dump of (function, committed reaction, KO), since `tier2_ko.tsv` keeps only the union over a function's
reactions and a union cannot be put back on prior rows. The patch is a post-hoc edit of `prior22.tsv.gz` in
the family of `reference_evidence.py` and `diffusion_evidence.py`; backup `prior22_pre_kofam.tsv.gz`.

**The adopt list is now code, not a copied list.** BH must be the **step-up** form: the permutation p values
sit on their 1/(1+NPERM) = 0.0099 floor, so comparing each row against its own rank rejects 10 of the 19 by
tie-breaking alone and the adopt list reads 4 instead of 14. With ties handled it reproduces the 14 exactly.

**Each rule lands on exactly one committed reaction, and they are the enzymes a person would name**: sucrose
K01193 -> `SUCR`, L-arabinose K01804 -> `ARAI`, D-xylose K01805 -> `XYLI1`, myo-inositol K00010 -> `INS2D`,
raffinose K01193 -> `RAFH`, L-fucose K01818 -> `FCI`, starch K01176 -> `AAMYL_1`, L-rhamnose K01813 -> `RMI`,
D-galactose K00849 -> `GALKr`, arbutin K01223 -> `AB6PGH`, trehalose K01226 -> `TRE6PH`, cellobiose K01223 ->
`6PHBG_2`, D-mannitol K00045 -> `MNLDH2`, nitrate K00367 -> `NAR_syn`.

**Calibrating the score on the phenotype is wrong, and the sign says so immediately.** The first version fitted
`P(active | score)` on the same BacDive strains the rules were adopted on and applied it: **148 of 215 cells
went DOWN and 48 reactions left the 0.5 inclusion threshold**. It is not a bug in the fit -- a KO at its own
KOfam threshold really does give `P(builds acid from sucrose)` 0.08-0.71, because the phenotype carries
regulation, transport and assay penetrance on top of the gene. As a presence prior that is nonsense. The
adopted-14 list answers a ranking question and cannot say what a score means for presence.

**Refitted on the only reaction-presence truth there is** -- the 8 curated genomes x these 14 reactions, 112
cells, 52 present -- and the table also fixes the patch's direction:

| | prior has a homology hit | no homology hit |
| --- | --- | --- |
| KO at or above its threshold | 24/24 present | **8/13 present** |
| KO below | 13/13 present | 7/62 present |

Homology alone is never wrong on these reactions (37/37), so the KO's entire contribution is the one cell
where it fires and homology does not. The patch is therefore an **upward clip to
`P(present | KO >= threshold) = 32/37 = 0.865`** [Wilson 0.720, 0.941], pooled over the 14 (per function there
are 8 cells, which calibrates nothing), and it raises or does nothing by construction. Adding the KO score to
the two homology features lifts leave-one-genome-out AUC 0.850 -> 0.866 on those 112 cells; the KO score alone
is 0.786 against `dmd_bits` 0.856, so this is a gap-filler for homology, not a replacement for it.

**What moved.** The KO fires in **85** (genome, reaction) cells over 12 reactions and 18 genomes; **29 are
raised** (median +0.517), 56 were already above the floor, none lowered -- verified against the backup, with
every other column byte-identical. **15 cross the 0.5 build threshold**, on three reactions: `AAMYL_1`
(alpha-amylase; 6 genomes, *B. theta*, *B. fragilis*, *B. vulgatus*, *S. salivarius*, *S. parasanguinis*,
*C. perfringens*), `RAFH` (4), and **`6PHBG_2` (3) -- the cellobiose EC patch from earlier today reaching a
model for the first time**, three genomes going 0.08 -> 0.865.

**The drafts were rebuilt** (`OUT_SUFFIX=_kofam python3 build_prob.py cur 0.5` -> `prob_cur_0.5_kofam/`,
22/22, ~8 min). Against the previous set: **44 594 -> 44 609 reactions, exactly the 15 predicted crossings and
nothing else**, no reaction lost in any genome, gap-fill additions unchanged at 225, growth still 22/22. That
also discharges the comparability worry -- if anything else had changed in the prior since the old set was
built, the diff would not be exactly the predicted set.

**Two of the 14 rules reach nothing, and the reason is a design limit worth naming.** The chosen KO maximises
within-family AUC over 2 597 culture-collection strains, which need not be the route a gut genome uses:
D-mannitol's winner is K00045 on `MNLDH2` and nitrate's is K00367 (assimilatory) on `NAR_syn`, and neither
fires above threshold in any of the 22 -- while mannitol's *other* committed step `M1PD` carries K00009, the
phosphotransferase route these genomes would use. **The adoption test needs one score per function; the prior
does not.** Crediting every committed reaction from its own KOs is the obvious next version and goes beyond
what was measured, so it was not done here.

**Leakage, sized rather than assumed:** no panel genome is among the 2 597 BacDive strains by accession, and
only 2 of the 22 panel species (3 strains of 2 597) appear at all -- *Dorea formicigenerans* and
*Eggerthella lenta*. The panel is still the contradiction check by the validation rules, not an independent
validation.

**Usefulness**: the prior and the drafts now carry the gene evidence the last three sessions measured, and the
cellobiose EC patch has a model consequence. `kofam_prior.py` is the template for the remaining rules.

### 2026-12-23 -- The patched prior on the carbon block: the right sign, an unresolvable AUC, and a large seed floor

Three matched runs of `carbon_score.py` at 30 samples, identical code and medium, one variable each:
`PRIOR_TSV=prior22_pre_kofam.tsv.gz SEED=0` (control), the patched prior at SEED=0, and the control again at
SEED=1 (`RUN_TAG` writes `carbon_score_{pre,post,pre_s1}.tsv`). ~20 min each.

**The control reproduces the stored `carbon_score.tsv` on all 173 cells to 1e-9**, so the prior had not drifted
since that file was written and the sampler is deterministic at a fixed seed.

| arm | cells moved vs control | median \|d\| | capability AUC | benefit AUC |
| --- | --- | --- | --- | --- |
| control (SEED 0) | - | - | 0.794 | 0.813 |
| **patched prior** | **7** of 173 | 0.100 | **0.804** | **0.818** |
| control at SEED 1 | **138** of 173 | 0.100 | 0.773 | 0.791 |

1. **The AUC gain is not resolvable and must not be quoted as one.** Re-seeding the same prior moves 20x more
   cells and the AUC twice as far (-0.021 against the patch's +0.010). At n = 2 seeds the +0.010 sits inside
   the sampler's own spread. **Any future prior change scored on this block needs several seeds**; no entry in
   this thread has used more than one.
2. **What does separate is the direction.** The patch moves 7 cells and **all 7 go up** (mean +0.105), where
   seed churn is symmetric -- 71 up, 67 down, mean +0.000 on the cells it moves. Under the churn's own up-rate
   of 0.514, P(7 of 7 up) = **0.0095**. So the patch is a systematic signed credit and the seed is zero-mean
   noise, which the AUC cannot tell apart because 7 cells cannot move it past the noise.
3. **It credits positives harder than negatives, but it does credit negatives**: +0.113 mean on observed-positive
   cells against +0.084 on observed-negative, 5 of the 7 being positives (*C. perfringens* raffinose 0.600 ->
   0.767 and lactose 0.567 -> 0.733, *P. merdae* raffinose 0.700 -> 0.767, *S. parasanguinis* raffinose
   0.600 -> 0.700 and lactose 0.600 -> 0.667), against *E. rectale* raffinose 0.367 -> 0.500 and
   *F. nucleatum* lactose 0.033 -> 0.067 on label 0.
4. **Every moved cell is in a genome whose prior this patch raised** -- no cell moved by chain noise alone, and
   a raise that does *not* cross the 0.5 threshold still moves the sampled networks (*P. merdae* and
   *F. nucleatum* gained no reaction in the draft and moved anyway). A sub-threshold credit is not inert.
5. **A third of the change is unscored here**: 6 of the 15 added reactions are `AAMYL_1`, and the block has no
   starch exchange, so alpha-amylase in *B. theta*, *B. fragilis* and four others is invisible to this ruler.
   Lactose is also not an adopted function -- it moves because `RAFH`'s alpha-galactosidase sits on the same
   galactoside route.

**Usefulness**: the first downstream measurement of any gene rule in this thread, and it prices the instrument
as well as the change -- a 173-cell block with a +-0.02 AUC seed floor can show the sign of a 29-cell prior
edit and not its size. Scoring the starch additions needs a block with a starch exchange, which `njc19_panel`
may have and BacDive's `starch hydrolysis` assay certainly does.

### 2026-12-23 -- Handover: the prior and the drafts now carry the gene evidence

Read this, then the two entries above it (the prior patch, and the carbon block that scored it). Everything
below the earlier 2026-12-23 handover is history. Gene co-location stays retired (user, 2026-12-23).

**Where the thread stands.** The 14 adopted rules are in the live prior and in a rebuilt draft set, closing the
gap the last handover called "the gap between the table and the models". The prior patch is
`compare/kofam_prior.py` (2 s, `--check`), an upward clip of the committed step's `P` to **0.865** wherever the
function's validated KO scores at or above its KOfam threshold. It raises 29 of 85 fired cells, lowers none,
and adds **exactly 15 reactions** to the 22 drafts -- `AAMYL_1` x6, `RAFH` x4, `6PHBG_2` x3 -- with nothing
lost, no change to gap-fill, and growth still 22/22.

**The two methodological results, which matter more than the 15 reactions.** (i) **Calibrate on the target's
own truth**: the first version fitted `P(active | score)` on the phenotype labels the rules were adopted on and
*lowered* 148 of 215 cells, because a KO at threshold implies only `P(acid from sucrose)` 0.08-0.71 -- that is
penetrance, not presence. Refitting on the 8 curated genomes' reaction-presence truth gives 0.865 and the
patch becomes one-directional. The adopted-14 list answers a ranking question; it cannot say what a score
means for presence. (ii) **The carbon block has a +-0.02 AUC seed floor**: re-seeding the same prior moves 138
of 173 cells against the patch's 7. The patch is visible only in its *sign* (7 of 7 up, p = 0.0095 against the
churn's own up-rate), never in the AUC. Score any future prior change on several seeds.

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo). New this session:
`compare/kofam_prior.py`; `compare/prior22_pre_kofam.tsv.gz` (the backup -- the live `prior22.tsv.gz` is
patched); `compare/prob_cur_0.5_kofam/` (22 drafts on the patched prior);
`compare/carbon_score_{pre,post,pre_s1}.tsv`; `reference/bacdive/{tier2_steps.tsv, kofam_prior.tsv,
kofam_prior_moves.tsv}`; `reference/adopt22/all22.domtbl` and `reference/adopt8/bench.domtbl` (the 12 chosen
KOs over the 22 panel genomes and the 8 curated ones). `tier2_ko.py` gained the `tier2_steps.tsv` dump;
nothing else changed and its self-check still passes.

**Next, in the order I would take it.**
1. **Credit every committed reaction from its own KOs, not one winner per function.** The chosen KO maximises
   within-family AUC over 2 597 culture-collection strains, which need not be the route a gut genome uses:
   D-mannitol picks K00045 on `MNLDH2` and nitrate K00367 on `NAR_syn`, and neither fires in any of the 22,
   while mannitol's other committed step `M1PD` carries the phosphotransferase K00009. 12 of 14 rules reach
   the prior and 2 reach nothing. This widens the claim past what the adoption test measured, so it needs its
   own presence calibration over the wider KO set (the curated search is cheap -- 12 KOs took one hmmsearch).
2. **A ruler that can see the starch additions.** 6 of the 15 are `AAMYL_1` and the carbon block has no starch
   exchange; BacDive's `starch hydrolysis` assay is the obvious external set, and it is one of the 14.
3. **Stage B**, unchanged from the last handover: build one recruited profile for a function with n >= 300
   whose KOfam adds nothing over clade, scored by `tier2_matched.one` -- not for one of the 14, where GH1 and
   GH29 both say a recruited profile ties the KO that already works.

**Usefulness**: a successor inherits a prior and a draft set that carry the measured gene evidence, the two
rules that kept this patch honest, and a priced instrument for the next one.

### 2026-12-23 -- Work order: finishing the prior patch (for a successor session)

The handover above says what is left; this is how, with the sizes counted so none of it has to be re-derived.
Items are independent -- 1 moves the prior, 2 builds a ruler, 3 is Stage B -- and 1 is the one worth doing
first, being the only one that changes a model.

#### Item 1 -- credit every committed reaction from its own KOs

**Why.** `kofam_prior.py` credits one KO per adopted function, which is what `tier2_matched.py` validated. A
prior does not want one winner: the chosen KO maximises within-family AUC over 2 597 culture-collection
strains, which need not be the route a gut genome uses. D-mannitol's winner K00045 (`MNLDH2`) and nitrate's
K00367 (`NAR_syn`, assimilatory) fire in **none** of the 22, while mannitol's other committed step `M1PD`
carries the phosphotransferase K00009. So 12 of 14 rules reach the prior and 2 reach nothing.

**Size, counted.** The 14 functions' committed steps are **26 reactions carrying 37 KOs** with a KOfam
threshold (35 reached by `kegg.reaction`, 24 by `ec-code`, overlapping). The winners cover 12 KOs on 14
reactions, so this adds **25 KOs and 12 reactions**. Per function: sucrose 11 KOs on 1 reaction, trehalose 8
on 4, L-arabinose and cellobiose 6, raffinose and D-mannitol 5.

**Steps.**
1. KO set: `tier2_steps.tsv` joined to `kofam_prior.adopted(...)`, keeping every row with a KO in `thr`.
2. Fetch profiles. They are split across three files -- `reference/{tier2ko/tier2ko,sugar/sugar,sugar2/sugar2}.hmm`
   -- and **`hmmfetch` needs `--index` per file first**; fetching a KO from the wrong file fails with
   "not found in SSI index", which is how the first attempt died.
3. Search both proteomes: `pfam_evidence/bench.faa` (8 curated genomes, the presence truth) and
   `compare/all22.faa` (the panel). ~1 min each for 12 profiles; budget ~5 min for 37.
4. **Recalibrate, do not reuse 0.865.** Fit `P(present | KO >= threshold)` over the wider (reaction, KO) set
   on the curated cells, with its Wilson interval, and **report the `kegg.reaction` and `ec-code` splits
   separately** -- an EC-only KO identifies a family, not a function (`ko_breadth` in `tier2_ko.tsv` is the
   existing guard), so the two routes may not deserve the same number. If the EC-only arm calibrates much
   lower, credit it lower or not at all rather than pooling.
5. Apply as the same upward clip, per reaction, taking the **max over that reaction's own KOs**. Never lower:
   the 37/37 presence result that justified one-directionality is unchanged.
6. Rebuild: `OUT_SUFFIX=_kofam2 python3 build_prob.py cur 0.5` (~8 min, 22 genomes).
7. Score against **the current patched prior**, not `prior22_pre_kofam.tsv.gz` -- this is incremental.

**Acceptance.** (a) The draft diff equals the predicted set of 0.5 crossings exactly, with nothing lost --
that check is what validated the first patch and it is free. (b) The patch lowers nothing, verified against
the backup with every other column byte-identical. (c) The calibration is quoted with its interval and its
route split. (d) Any carbon-block claim is a **sign** test against the seed churn's own up-rate over **>= 3
seeds**, never an AUC difference.

**Traps already paid for.** BH must be the step-up form or the adopt list reads 4 instead of 14. The archaeal
universe lacks several of these reactions, so `ix.get` returning `None` is normal, not an error. A raise that
stays below 0.5 still changes the sampled networks, so "no reaction was added" does not mean "nothing moved".

#### Item 2 -- a ruler that can see the starch additions

6 of the 15 reactions this session added are `AAMYL_1` and the carbon block has **no starch exchange**, so
alpha-amylase in *B. theta*, *B. fragilis*, *B. vulgatus*, *S. salivarius*, *S. parasanguinis* and
*C. perfringens* is invisible to the only downstream ruler in use. BacDive's `starch hydrolysis` assay is one
of the 14 adopted functions, so the labels exist; what is missing is the join from that assay to an
observable the 20HM panel's networks can be scored on. Extracellular hydrolysis has no exchange by
construction (`tier2_ko.py` already handles this case for the committed-step walk), so the probe is not an
uptake test -- most likely "can the network consume the hydrolysis product while growing", or a direct
presence read as in block `c`.

#### Item 3 -- Stage B, unchanged

Build one recruited profile for a function with **n >= 300** whose KOfam adds nothing over clade, scored with
`tier2_matched.one` against that KOfam; the bar is `rand_add`/`fam_gene`, not chance, and below ~100 strains
the test cannot resolve an improvement. **Not** one of the 14: GH1 and GH29 both measured a recruited profile
tying the KO that already works. Candidates with the most power: D-mannose (n = 597, 10 KOs), trehalose
(645, 8), citrate (616, 9).

**Usefulness**: item 1 is executable from this entry plus `kofam_prior.py` without re-reading the thread, and
its acceptance criteria are the three checks that caught this session's two mistakes.

### 2026-12-23 -- Item 1: crediting every committed reaction splits the KO routes, and refutes its own premise

Work-order item 1, run end to end. `compare/kofam_prior2.py` (`--check`, `--dry`), incremental on the live
`prior22.tsv.gz`; backup `prior22_pre_kofam2.tsv.gz`, drafts in `prob_cur_0.5_kofam2/`. The 14 adopted
functions' committed steps are **24 reactions carrying 37 KOs** with a KOfam threshold (the work order's 26/37
counted two reactions whose KOs have none), searched over both proteomes in **5 s** -- the three-file
`hmmfetch --index` trap is real and is handled by fetching per source file.

**The premise is wrong: widening does not rescue the two dead functions.** The motivation was that D-mannitol's
winner K00045 and nitrate's K00367 fire in none of the 22, while mannitol's other committed step `M1PD` carries
the phosphotransferase K00009. **K00009 does not reach threshold in any of the 22 either**, nor does nitrate's
other route `NITR` (K10534). So the 2 of 14 that reach nothing are not a one-winner-per-function artefact --
no thresholded KO for those routes fires in these genomes at all, and the fix would have to be the profile, not
the choice of KO. Stated as a prediction in the work order, measured here, refuted.

**What the exercise did find is that the two annotation routes are not one channel.** `tier2_ko.py` reaches a
KO from the universe's own `kegg.reaction` annotation or from its `ec-code`; the work order asked for the split
and it decides the patch. P(reaction present | at least one of its own KOs at threshold), 8 curated genomes,
192 cells, fitted on **the same max-over-a-reaction's-own-KOs statistic it is applied as**:

| route | | Wilson 95% | no homology hit |
| --- | --- | --- | --- |
| **`kegg.reaction`** | **28/31 = 0.903** | [0.751, 0.967] | 5/8 |
| `ec-code` | **14/28 = 0.500** | [0.326, 0.674] | 4/18 |
| pooled | 41/58 = 0.707 | [0.580, 0.808] | 9/26 |

**Only the KEGG route is credited.** An upward clip at the EC arm's own calibrated 0.500 would put 28 cells at
*exactly* the 0.5 build threshold -- inclusion decided by a coin flip, with an interval spanning it -- and
pooling would have diluted a good channel with an uninformative one. An EC-only KO identifies a family, not a
function, and here that is a measured 0.40 of calibrated probability rather than an argument. Homology remains
never wrong where it fires (0 absent of 47), so the patch stays an upward clip.

**What moved: 48 cells over 9 reactions and 18 genomes, 11 raised (median +0.038), 0 lowered, and exactly 1
crossing** -- `TRE6PH` in `CP048433.1`, 0.240 -> 0.903. Three reactions are new to any patch (`CEPA`, `TRE6PP`,
`TREH`, the trehalose and cellobiose alternate routes); seven `GALKr` cells and three `CEPA` cells are raises
of 0.038-0.219 that do not cross. Drafts **44 609 -> 44 610 reactions, exactly the predicted crossing, nothing
lost in any genome**, gap-fill unchanged at 225, growth 22/22. Every other prior column byte-identical.

**The tension to name rather than hide: patch 1 credits ec-code-route KOs at 0.865 and this calibration reads
that route at 0.500.** Not a contradiction -- patch 1's EC KOs are the *chosen* ones, each having passed the
out-of-fold matched ranking test, while 0.500 is the *whole* EC-reachable set including family-level KOs the
adoption test never looked at. 6 of patch 1's 12 reactions (`6PHBG_2`, `AAMYL_1`, `AB6PGH`, `ARAI`, `FCI`,
`RAFH`) are EC-route and are therefore **not re-credited here**; they keep 0.865 and nothing is lowered. The
reading is that **the EC route is trustworthy only where the adoption test picked the KO**, and that a widening
over it needs its own validation, not an inherited floor.

Not run: the carbon block. 10 of the 11 raises are sub-threshold and the single crossing is trehalose, so on a
173-cell block with a +-0.02 AUC seed floor this is at or below what three seeds could resolve; the self-check
and the three acceptance criteria are the evidence here.

**Usefulness**: the prior gains a small, verified increment and loses a false lead -- the "one winner per
function" limitation is not what keeps mannitol and nitrate out, and the EC annotation route is now priced
(0.500) rather than assumed to carry the KEGG route's weight.

### 2026-12-23 -- Item 2: there is no starch ruler to build, because the route is severed one step later

Work-order item 2 asked for an observable that can see the 6 `AAMYL_1` additions. It cannot be built as
specified, and the reason is not the ruler. **In the BiGG universe the starch route is a four-link chain**, and
the patch raised exactly one link:

| link | reaction | `p_cur` over the 6 genomes | in the drafts |
| --- | --- | --- | --- |
| uptake | `EX_starch_e` | 0.18-0.27 | yes -- `scaffold()` keeps every boundary reaction regardless of evidence |
| hydrolysis | **`AAMYL_1`** `starch_e -> dextrin_e` | **0.865 (patched)** | **yes** |
| transport | **`DEXTRINt2`** `dextrin_e + h_e -> dextrin_c + h_c` | **0.07-0.12** | **no** |
| degradation | `MLTG6` `dextrin_c + 2 h2o_c -> 2 glc__D_c` | - | no |

`starch_e` has exactly two reactions in the universe (`EX_starch_e`, `AAMYL_1`) and `dextrin_e` three. With
`DEXTRINt2` below the 0.5 threshold in all six drafts, **the hydrolysis product can only leave**: measured on
`prob_cur_0.5_kofam2/`, opening `EX_starch_e` at -10 changes growth by **0.0000 in all 6 genomes** with starch
uptake flux **0.000**, and a forced-uptake probe is feasible only by exporting the dextrin straight back out
(`EX_dextrin_e` = +0.10). **A benefit probe must read zero for these six whatever block it is scored on**, so
the carbon block's silence was never a missing exchange -- it is a missing transporter. Same weak-link shape as
the butyrate and methane failures already on file, which lacked `BUTCT` and transporters.

**And the presence fallback cannot resolve it either.** Blocks b/d hold **one** starch row in total
(*S. parasanguinis*, observed **negative** -- one of the six the patch credited). Block `a` holds 140
starch/dextrin cells for 5 of the 6, but they are **140 of 140 positive** and collapse to ~10 distinct
(genome, exchange) cells once the per-strain and per-tool replicates are removed, so the only available
statement is recall against a base rate on 10 cells, which cannot resolve a 6-cell change. One real mapping
bug found on the way: `agora_to_bigg` sends `EX_strch1(e)` to `EX_strch1_e`, which does not exist here -- the
BiGG id is `EX_starch_e`. Worth fixing, worth nothing on its own, since it buys that single negative row.

**Why the thread's own machinery cannot credit the missing link.** `DEXTRINt2` and `MLTG6` carry **no `ec-code`
and no `kegg.reaction`** in the universe -- MetaNetX ids only -- so both routes `tier2_ko.py` uses to reach a KO
are blind to them. This is the mapping gap already recorded for transport reactions, landing on exactly the two
links that block the ruler, and it is not the weak-acid case: a proton-symported polysaccharide needs a
transporter gene, so no free diffusion credit is available.

**So the next move on starch is the transporter, not the observable**, and the gene evidence for it has to come
from somewhere other than EC or KEGG reaction annotation. Until then `AAMYL_1` is correctly present and
metabolically inert, which is a defensible state for a presence prior and an undefensible one for any
capability claim.

**Usefulness**: kills a planned ruler before it was built, and converts "alpha-amylase is invisible to the
carbon block" into a located, two-reaction weak link with a named reason the KO apparatus cannot reach it.

### 2026-12-23 -- The item-1 increment on the carbon block: right direction, below the instrument's resolution

Acceptance criterion (d), run as specified: a **sign** test against the seed churn's own up-rate over **3
seeds**, never an AUC difference. Six runs of `carbon_score.py` at 30 samples (five new, ~16 min each) --
the live prior at seeds 0/1/2 against `prior22_pre_kofam2.tsv.gz` (the patch-1 prior) at the same three,
with the stored `carbon_score_post.tsv` serving as control seed 0.

| | moved of 173 | up | down | churn up-rate | sign test |
| --- | --- | --- | --- | --- | --- |
| `P_capability` | 1 / 1 / 2 | **4** | 0 | 0.518 (419 cells, 3 control pairs) | **p = 0.072** |
| `P_benefit` | 0 / 1 / 2 | **3** | 0 | 0.478 (393 cells) | p = 0.110 |

**Every move is up, on an observed-positive cell, and every one is +0.033 = 1/30** -- one extra sampled
network of thirty gaining the capability. And they are all in **one genome**: `GCA_000164675.2`
(*S. parasanguinis*), on lactose at all three seeds and raffinose at one. That is the expected route --
the patch's largest group is seven `GALKr` cells at 0.865 -> 0.903, galactokinase sits on the galactoside
route, and lactose is where patch 1 moved too.

**So the direction is right and the statistic is not there.** 4 of 4 up gives p = 0.072 against the churn,
where patch 1's 7 of 7 gave p = 0.0095 -- the same instrument, the same test, three fewer cells. **The block
needs roughly 7 moved cells to resolve a sign at this churn rate**, which prices it better than the previous
entry could.

**The AUC is again the wrong readout, now with a three-seed floor instead of a one-pair guess.** Paired
deltas are **+0.0004 / +0.0005 / +0.0013** (capability) and 0.000 / +0.0004 / +0.0006 (benefit), against a
seed sd of **0.0085** and **0.0157** -- the patch moves the AUC 10-20x less than re-seeding does. The earlier
"+-0.02 seed floor" came from a single pair's 0.021; over three seeds the capability block's sd is 0.0085,
so that figure was pessimistic by ~2x while the conclusion it supported is unchanged.

This is the prediction made when item 1 was written up ("at or below what three seeds could resolve"),
measured rather than asserted. **The item-1 increment is not supported by this block**; it rests on the three
acceptance checks -- the exact predicted draft diff, the verified one-directionality, and the route-split
calibration with its interval.

**Usefulness**: the carbon block now has a resolution threshold expressed in moved cells (~7) rather than a
vague AUC floor, so a future prior edit can be priced against it before 90 minutes of sampling are spent.

### 2026-12-24 -- Stage B on maltose: the recruited profile doubles the added AUC, and the gain is mostly clade

Work-order item 3, built and scored. **Target chosen against the work order's own three.** Trehalose is one
of the adopted 14; of the rest, maltose has the most power among the functions where KOfam adds nothing
(n = 714, 368 positives, 6 thresholded KOs, stored `rand_add` -0.001 at p = 0.36) and, decisively,
**`EX_malt_e` is already an exchange in the carbon block** -- item 2 having just shown that a function whose
metabolite has no scorable observable cannot pay off downstream however good the profile is.

**One structural change from `gh1_profile.py`, and it is the reason this needed a new script.** GH1 is a
single CAZy family, so every recruited protein aligns to one seed. Maltose's six KOs are unrelated folds --
maltose phosphorylase (GH65), 4-alpha-glucanotransferase (GH77), maltose-6'-P glucosidase (GH4), trehalose
synthase (GH13) -- so recruitment runs **per KO against its own KOfam seed** and the genome score is the max
over KOs, mirroring how the baseline takes its max. `--check` asserts the six seeds are distinct, which is
the one way this design can silently revert to the wrong one.

Build: 2 864 family proteins (any of the 6 KOs above threshold) over 1 687 genomes, fetched from NCBI in
~4 min, mmseqs all-vs-all in 89 s, then 5 held-out-order folds x 6 KOs of hmmalign/hmmbuild/hmmsearch.
Family sizes K00705:1427, K05343:842, K00691:310, K01232:246, K22451:39, **K01196:0** -- and K22451
recruited no positives in any fold, so 2 of the 6 KOs contribute nothing.

| scored as the GH1/GH29 pilots score | global AUC | within-family AUC |
| --- | --- | --- |
| KOfam, max over the 6 | 0.617 | 0.591 |
| **recruited profile** | **0.697** | **0.601** |

| on the matched ruler (`tier2_matched.one`, same strains and pairs) | `rand_gene` | `rand_add` | `rand_add_lo` | `rand_p` |
| --- | --- | --- | --- | --- |
| KOfam only | 0.617 | 0.006 | **-0.012** | 0.010 |
| **recruited only** | 0.638 | **0.013** | **-0.011** | 0.040 |
| KOfam + recruited | 0.636 | 0.009 | -0.010 | 0.030 |

**The method works and the function does not adopt.** Recruiting on the phenotype roughly doubles what the
gene evidence adds to the clade baseline (0.006 -> 0.013) and lifts the raw global AUC by **+0.080**, so a
recruited profile is a better instrument than the generic KOfam here -- the first time in this thread that a
recruited profile has beaten the KO it was built against rather than tying it (GH1 and GH29 both tied).
But **`rand_add_lo` is negative in all three arms**, so by the adoption criterion already in code
(BH step-up on `rand_p` *and* a family-bootstrap CI above zero) none of them passes. Two to carry:

1. **Most of the +0.080 is phylogeny.** The within-family AUC moves only **+0.010** against the global
   +0.080, and once the matched ruler strips the clade structure the gain is +0.007 of added AUC. A recruited
   profile recruits on the phenotype, and the phenotype is clade-structured, so it learns some of the clade --
   which is exactly what `tier2_matched.py` was built to see through, and it sees through most of this.
2. **The `kofam only` arm here reads +0.006, not the stored -0.001, and the two are different features.**
   The stored table gives `one()` six separate KO columns; this file max-pools them into one, to be
   comparable with the recruited score, which is also a max. So the recruited-vs-KOfam comparison in the
   table above is like-for-like, and neither row should be read against the stored -0.001.

So Stage B's premise is supported -- a purpose-built profile can beat a generic KO on a function where the
generic KO adds nothing -- and the effect on maltose is ~0.013 of AUC with an interval spanning zero, which
is not a rule anyone should put in a prior. Scaling it would need either functions with more positives per
family or a recruitment that is explicitly decorrelated from clade.

**Usefulness**: the first measured win for a recruited profile over its own KOfam, with the size of the win
honestly split into its clade and within-clade parts; and a per-KO recruitment design that generalises to any
function whose KOs span unrelated folds, which most multi-step functions do.

### 2026-12-24 -- A gene-evidence route for transporters: reachable at 29%, and empty on the one that mattered

Item 2 left the starch route severed at `DEXTRINt2`, with no `ec-code` and no `kegg.reaction`, so this prices
the alternatives (`compare/transport_route.py`, `--check`). First the size of the gap, measured on the
bacteria universe:

| | reactions | `ec-code` | `kegg.reaction` |
| --- | --- | --- | --- |
| metabolic | 3338 | 50% | 37% |
| **transport** | **1987 (33% of the universe)** | **5.4%** | **1 reaction (0.1%)** |

So a third of the universe is near-invisible to both routes `tier2_ko.py` uses. The other xrefs transport
reactions do carry are `metanetx.reaction` 74%, `seed.reaction` 56%, `rhea` 23%, `biocyc` 23% -- but
**`DEXTRINt2`'s own MetaNetX id is cross-referenced only back to BiGG**, so for the reaction that motivated
this, every structured route is a dead end. (Its id in `reac_xref.tsv` is MNXR153320 against the universe's
own MNXR97260 -- two MetaNetX versions, worth knowing before trusting either.)

**The route that needs no download is the substrate name**, since KEGG KO definitions say what a transporter
carries. Matching each transport reaction's transported metabolite (riders -- H+, water, ATP/ADP/Pi, Na+, K+
-- excluded, which is the whole trick) against the 2003 transporter-shaped KO definitions reaches **581 of
1987 (29.2%)**, 5.4x the EC route, **and it reaches `DEXTRINt2`: K10108/K10109/K10110, the malEFG
maltose/maltodextrin ABC transporter**, which is the correct textbook answer.

**A trap that made the first run of this wrong, and would have passed any reach-only check.** BiGG metabolite
names carry the molecular formula -- `Dextrin C12H20O10` -- so the substring test can essentially never fire.
The first run read **26.3%** and matched *nothing* for dextrin or maltose, i.e. it was both an underestimate
and silently empty on the motivating case. Stripping the formula gives 29.2% and the correct malEFG hit; the
self-check now asserts it on `Dextrin C12H20O10` both with and without the `formula` attribute.

**Then the route fails where it counts, and the reason is the model, not the annotation.** Prediction stated
before searching: malEFG in the streptococci and clostridium, SusC/SusD in the three Bacteroides. Searching
the full KOfam profiles (28 039 on disk, no download) over the 22 panel genomes:

| | malEFG K10108/9/10 | ABC ATPase K10111 | Sus K21571/2/3 |
| --- | --- | --- | --- |
| *B. thetaiotaomicron*, *B. fragilis*, *B. vulgatus* | - | - | **all three fire** |
| *S. salivarius*, *S. parasanguinis* | - | - | - |
| *C. perfringens* | - | fires | - |
| all 22 panel genomes | **0 / 0 / 0** | 3 | 4 / 5 / 5 |

**malEFG fires in 0 of 22.** So the name route's answer for `DEXTRINt2` is reachable-but-empty -- the same
shape as item 1's mannitol and nitrate KOs, and the third time in two days that a correctly-identified KO
turns out not to be the route these genomes use. The evidence that *is* there is the starch utilisation
system, in all three Bacteroides, and **it has no reaction to attach to**: `starch_e` participates in exactly
`AAMYL_1` and `EX_starch_e`, so BiGG represents starch use as extracellular hydrolysis followed by dextrin
import, while *Bacteroides* bind starch at the surface and import oligosaccharides through SusC. The Sus
definitions do contain "starch", so the name route would find them -- from a starch *transport* reaction the
universe does not have.

**So the blocker is a representation mismatch, not a missing annotation channel.** Crediting Bacteroides
starch use needs a SusC-type oligosaccharide import reaction in the universe first; until then the gene
evidence is unattachable however it is reached. For the streptococci there is no evidence at either link, and
their one starch row in the panel is observed negative, so nothing is owed there.

**What the name route is good for, stated honestly.** 29.2% reach, but a median of **4 KOs per reaction** and
a matched KO claimed by a median of **8 reactions** (worst: K09477 at 40), so it is a candidate generator
needing the same within-family validation as any other rule, not a credit. `MALTt2` pulls 12 KOs across four
different transport systems. Table on disk: `reference/mapping/transport_name_route.tsv`.

**Usefulness**: prices the transport gap (33% of the universe, 5% reachable), supplies a route that reaches
29% of it with no new data, and -- more valuable -- shows that the specific blocker from item 2 is a universe
representation problem, so no annotation work would have moved it.

### 2026-12-24 -- Handover: the work order is closed, and the starch blocker turned out to be the universe

Read this, then the four entries above it in order (item 1, item 2, the carbon block, Stage B, the transport
routes). Everything below the 2026-12-23 handover is history. Gene co-location stays retired (user,
2026-12-23).

**Where the thread stands.** The 2026-12-23 work order's three items are all closed, two of them by refuting
their own premise, and the net gain to the models is one reaction.

| item | outcome |
| --- | --- |
| 1 -- credit every committed reaction from its own KOs | **done, small.** 48 cells over 9 reactions, 11 raised, **1 crossing** (`TRE6PH` in `CP048433.1`, 0.240 -> 0.903). Drafts 44 609 -> 44 610, exactly the predicted diff, nothing lost, gap-fill unchanged at 225, growth 22/22 |
| 2 -- a ruler that can see the starch additions | **cannot be built, and should not be.** The route is severed at `DEXTRINt2` (P 0.07-0.12), so a benefit probe must read zero on any block |
| 3 -- Stage B | **method validated, function not adopted.** A recruited profile beats its own KOfam for the first time in this thread (`rand_add` 0.006 -> 0.013, global AUC 0.617 -> 0.697) with the CI still spanning zero |

**The three results worth carrying, in order of how much they should change what happens next.**

1. **The `ec-code` annotation route calibrates to 0.500** [0.326, 0.674] against `kegg.reaction`'s **0.903**
   [0.751, 0.967] on the 8 curated genomes. Only the KEGG route is credited in the wider patch. An EC-only KO
   identifies a family, not a function, and that is now a number rather than an argument -- but note the
   distinction that keeps patch 1 standing: 0.500 is the *whole* EC-reachable set, while patch 1's EC KOs are
   the *chosen* ones that passed the out-of-fold matched test. **The EC route is trustworthy only where the
   adoption test picked the KO.**
2. **A correctly-identified KO is routinely empty in these 22 genomes.** Mannitol's K00009, nitrate's K10534
   and now `DEXTRINt2`'s malEFG (K10108/9/10, 0 of 22) all name the right enzyme and fire in nothing. Three
   instances in two days. **Check that a candidate KO fires in the panel before building anything on it** --
   it costs one hmmsearch against the 28 039 KOfam profiles already on disk.
3. **The starch blocker is a representation mismatch, not a missing annotation channel.** `starch_e`
   participates in exactly `AAMYL_1` and `EX_starch_e`, so BiGG writes starch use as extracellular hydrolysis
   then dextrin import, while the three Bacteroides carry the full Sus system (K21571/2/3, all three firing)
   and import oligosaccharides through SusC. The gene evidence exists and has no reaction to attach to. No
   annotation work would have moved this.

**Instrument pricing, which is the reusable half.** The carbon block needs roughly **7 moved cells** to
resolve a sign at its churn rate: patch 1's 7 of 7 up gave p = 0.0095, item 1's 4 of 4 gives p = 0.072. Its
three-seed AUC sd is **0.0085** (capability) and 0.0157 (benefit), so the previously quoted +-0.02 floor was
~2x pessimistic while the conclusion it supported is unchanged. Price a prior edit in moved cells before
spending 90 minutes of sampling.

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo). New this session:
`compare/kofam_prior2.py` (`--check`, `--dry`) and `compare/prior22_pre_kofam2.tsv.gz` (the backup -- the
live `prior22.tsv.gz` carries both patches); `compare/prob_cur_0.5_kofam2/` (22 drafts, growth 22/22);
`compare/carbon_score_k2_s{0,1,2}.tsv` and `carbon_score_k1_s{1,2}.tsv` (the stored `carbon_score_post.tsv`
is control seed 0); `reference/ko37/` (the 37-KO profile set and both searches);
`reference/bacdive/kofam_prior2{,_moves}.tsv`; `compare/maltose_{fetch,profile}.py` and
`reference/maltose/` (2 864 sequences, `ratios.tsv`, six per-KO seeds, mmseqs all-vs-all) plus
`reference/bacdive/maltose_stageb.tsv`; `compare/transport_route.py`,
`reference/mapping/transport_name_route.tsv` and `reference/dextrint/`.

**Next, in the order I would take it.**

1. **The universe patch for SusC-mediated oligosaccharide import -- the only item here that would move a
   model, and it needs the user's go-ahead** because it touches all 22 drafts rather than one prior row.
   Add a SusC-type import for a starch-derived oligosaccharide, credit it from K21572/K21573 where they fire
   (5 of 22 genomes), and only then does item 2's ruler question become answerable. Tracked mechanism already
   exists: `universe_modifications.tsv` under `compare/universe_patched/`. **Check first that the product has
   an intracellular degrader** -- `MLTG6` is the only dextrin consumer and it has no EC and no KEGG reaction
   either, so this may be a two-reaction patch, and a one-reaction version would repeat item 2's dead end.
2. **Scale Stage B, or stop it.** The maltose result says a recruited profile is a better instrument than a
   generic KO (+0.080 global AUC) and that **most of that is clade** (within-family only +0.010, matched
   `rand_add` +0.007). Either pick functions with more positives per family, or make the recruitment
   explicitly decorrelated from clade -- recruiting on a clade-structured phenotype learns the clade, which
   is what the matched ruler is built to strip and mostly does.
3. **The transport name route as a candidate generator**, if anything downstream needs one: 29.2% reach at a
   median of 4 KOs per reaction and a median KO claimed by 8 reactions, so it needs the same within-family
   validation as any other rule. `reference/mapping/transport_name_route.tsv`.

**Traps paid for this session, so they are not paid again.** BiGG metabolite names carry the molecular
formula (`Dextrin C12H20O10`), which made the name route's first run both an underestimate and silently empty
on its motivating case. A RefSeq `WP_` accession can belong to several genomes, so an accession-keyed fetch
dict drops a genome's family member -- 18 of 2 864 here. `kofam_prior.py` only backs up when no backup
exists, so a second patch must take its own. Maltose's six KOs span unrelated folds, so Stage B recruits per
KO against its own seed; one shared seed is the silent wrong answer, and `--check` asserts the six differ.
And `ko_list.gz` has rows whose threshold is `-`, which crashes a naive float parse.

**Usefulness**: a successor inherits a closed work order with two premises refuted rather than carried
forward, a carbon block priced in moved cells, and one clearly-scoped piece of work -- the Sus universe patch
-- that is the only route left to a model consequence for starch.

### 2026-12-24 -- The Sus patch needs no universe change: two existing reactions, and SusC/D is the wrong evidence

Premise check for the handover's item 1. Nothing live was changed (prior, universe and drafts untouched).

**The reactions already exist.** `DEXTRINt2` (`dextrin_e + h_e -> dextrin_c + h_c`) is a proton-coupled dextrin
import, and SusC is TonB-dependent, i.e. driven by the proton gradient, so it is an acceptable lumped SusC. The
degrader `MLTG6` is in the universe and in 10 of 22 drafts. "No reaction to attach to" is therefore **retracted**:
the gap is a missing gene link on both reactions, not a missing reaction.

**In-memory knock-in, all 22 `prob_cur_0.5_kofam2/` drafts** (`compare/starch_knockin.py`, 12 s; supplemented
medium, starch at -10, dextrin export closed):

| arm | drafts whose growth rises on starch |
| --- | --- |
| as is | 0 |
| + `DEXTRINt2` | 2 (*B. thetaiotaomicron*, *E. rectale*: the two that hold both `AAMYL_1` and `MLTG6`) |
| + `MLTG6` | 0 |
| + both | **7 of 7** carrying `AAMYL_1`; 0 of the other 15 |
| + both + `AAMYL_1` | 18 of 22 |

So it is a two-reaction patch, as the handover suspected. The last row says the FBA does not discriminate: whichever
genomes are credited will mostly use starch, so all the specificity has to come from the evidence.

**K21572/K21573 must not be the evidence.** They fire **57-93 (SusD) and 50-77 (SusC) times per genome** in the five
Bacteroidales, so they mark the SusC/D family, not starch. The handover's "5 of 22" counted that. The specific genes are:

| KO | fires in |
| --- | --- |
| K21574 SusB, K21575 SusA, K21571 SusE/F | *B. fragilis*, *B. vulgatus*, *B. thetaiotaomicron*, *B. uniformis* (1-4 copies) |
| none of the three | *P. merdae* (57 SusD, 50 SusC), and all 17 others |

**Proposed rule: SusB + SusA + SusE/F all present credits `DEXTRINt2` and `MLTG6`.** At the 0.5 build threshold that
adds 6 reactions: `DEXTRINt2` in the four, `MLTG6` in *B. fragilis* and *B. vulgatus* (the other two have it).
Starch use follows in the three that have `AAMYL_1`; *B. uniformis* gets the dextrin route only.

**Support, and its limit.** Dextrin uptake is observed positive for *B. fragilis*, *B. vulgatus* and *B. thetaiotaomicron*
(block a), so three known misses would be addressed; *B. uniformis* has no row. There are **no dextrin negatives**, so
specificity cannot be scored. **The rule cannot be calibrated on the curated genomes**: it fires only in *B. theta*,
whose reference lacks `DEXTRINt2`, `MLTG6` and even `AAMYL_1` -- 0 of 1, against an observed positive phenotype. The
assigned P would be a judgement, not a measurement.

**Not covered**: *C. perfringens* and *E. ramosum* are also dextrin-positive but have no Sus genes, so they need a
different importer.

**Usefulness**: replaces a universe-wide patch with 8 prior cells, and removes an evidence choice that would have
credited *P. merdae* from a generic family.

### 2026-12-24 -- Stage B is closed: both legs refuted, and a recruited profile cannot beat a good KO

The handover left Stage B with two ways forward -- "either pick functions with more positives per family, or make
the recruitment explicitly decorrelated from clade". Both ran. **Both fail, and the second is the informative one.**

**Leg 2, decorrelation** (`compare/stageb_decorr.py`, 38 s, 5 workers). `mixed` recruits only from training strains
in families holding **both** outcomes, so a profile cannot separate on family identity alone; `orig` is
`maltose_profile.py` unchanged. Three fold seeds each, pass condition set before running (beat `orig` on
within-family AUC **and** `rand_add_lo > 0`):

| arm | global AUC | within | `rand_gene` | `rand_add` | `rand_add_lo` | `rand_p` |
| --- | --- | --- | --- | --- | --- | --- |
| `orig` | 0.699 | **0.603** | 0.614 | **0.013** | -0.009 | 0.036 |
| `mixed` | 0.691 | 0.596 | 0.584 | 0.006 | -0.014 | 0.089 |

**Worse on every axis.** Restricting to mixed families cuts the recruited positives (K00705 129 -> 84, K05343
32 -> 13) and the profile degrades faster than the clade confound it removes. `orig` seed 0 reproduces the logged
Stage B cell exactly (0.697 / 0.601 / 0.013 / -0.011 / 0.040), so the two runs are the same instrument.

**Leg 1, a better-powered function, at no data cost.** Salicin is the best near-miss among the 64 unadopted
functions -- KOfam `rand_add` **0.051** with `rand_add_lo` -0.005, `max_within` 0.820, 1 703 within-family pairs --
and its family is **already on disk** (3 752 GH1 proteins, `reference/gh1/`), so this needed no NCBI fetch.
The GH1 pilot had scored it on its own AUC and called it a tie; nothing had put it through the matched ruler.
`compare/gh1_matched.py`, 3 fold seeds, 67 s:

| arm | pilot global | pilot within | `rand_gene` | `rand_add` | `rand_add_lo` |
| --- | --- | --- | --- | --- | --- |
| KOfam | 0.765 | 0.820 | **0.765** | **0.051** | **-0.005** |
| recruited | 0.763 | **0.823** | 0.680 | 0.025 | -0.021 |
| KOfam + recruited | - | - | 0.755 | 0.048 | -0.013 |

**The recruited profile halves the added AUC while tying on the pilot's own within-family number** (0.823 vs
0.820), and combining the two is no better than KOfam alone. So the pilot's "tie" verdict was an artefact of the
ruler: an in-sample within-family AUC cannot see the out-of-fold variance a phenotype-fitted feature carries, and
`one()` fits clade + gene out of fold, where a noisier gene feature adds less at equal in-sample separation.

**The synthesis across all three Stage B targets, which is the result to carry.** A recruited profile **rescues a
weak KO partway and degrades a strong one**: maltose's KOfam is 0.617 global and recruitment lifts it to 0.697;
salicin's is 0.765 and recruitment leaves it at 0.763 while losing 0.026 of added AUC. GH29 tied. **Nothing
recruited has ever cleared the clade baseline's CI**, on any function, by any variant. The ceiling is the
phenotype's own within-clade determinacy, not the profile's sharpness -- which is what three functions, two
recruitment designs and two rulers now agree on.

**Decision: stop Stage B.** The method is validated (a purpose-built profile can beat a generic KO where the
generic KO is poor) and it is not a route to an adopted rule. `stageb_decorr.py` and `gh1_matched.py` stay on
disk with the negative results. Three small edits to `gh1_profile.py`: a stale hard-coded scratch path is now
`$SCRATCH`, the driver loop is under `__main__` so `run()` is importable, and it saves `<metabolite>_scores.tsv`.

**Usefulness**: closes the thread's longest-running open method question with a stated pass condition and a
mechanism, at ~2 minutes of compute and no new data, and prices future profile work -- a recruited profile is
worth building only where the generic KO is measurably poor, and even then not as a prior rule.

### 2026-12-24 -- The Sus patch is applied, and it is the largest prior edit this instrument has ever resolved

Applied on the user's go-ahead. `compare/sus_prior.py`, incremental on the live `prior22.tsv.gz`, backup
**`prior22_pre_sus.tsv.gz`** (sha matches the pre-patch file); drafts in `compare/prob_cur_0.5_sus/`.

**The rule.** SusB (K21574) + SusA (K21575) + SusE/F (K21571) all at KOfam threshold credits `DEXTRINt2` and
`MLTG6`. Fires in exactly *B. fragilis*, *B. vulgatus*, *B. thetaiotaomicron* and *B. uniformis* -- asserted in
code as `EXPECT`, so a re-run on different profiles fails loudly rather than silently crediting someone else.
**The floor 0.865 is assumed, not calibrated** (`kofam_prior.py`'s value): the rule fires in one curated genome,
*B. theta*, whose reference model lacks both reactions despite an observed-positive dextrin phenotype, i.e. 0 of 1
against a positive. That is the weakest link in this patch and it is a judgement.

**Three acceptance checks, all met.** 8 cells raised, nothing lowered, every other column byte-identical; drafts
**44 610 -> 44 616**, exactly the predicted diff (`DEXTRINt2` x4, `MLTG6` x2, nothing lost in any genome);
gap-fill **byte-identical** -- the same 25 additions in the same order with mu unchanged to 3 dp -- and growth
22/22.

**The carbon block, 24 runs** (4 genomes x 3 seeds x pre/post, 30 samples, `compare/sus_score.py` adding dextrin
and starch as probes, `compare/sus_report.py`):

| | moved | up | down | churn up-rate | sign test |
| --- | --- | --- | --- | --- | --- |
| `P_capability` | 12 of 12 (4 cells x 3 seeds) | **12** | 0 | 0.457 (151 cells, 3 pairs) | **p = 0.0001** |
| `P_benefit` | 23 | **23** | 0 | 0.421 (140 cells) | **p < 0.0001** |

**This is not the item-1 regime.** Those moves were +0.033 -- one network in thirty -- and needed ~7 cells to
resolve a sign. Dextrin capability goes from **<= 0.233 to 0.567-0.900 with no overlap between the two arms**, on
every genome at every seed. The block's resolution was never the problem; the previous edits were simply small.

**And the starch result confirms item 2's mechanism rather than contradicting it.** Starch **capability is
unchanged to the last digit** -- it was already 0.83-0.93 pre-patch, because a network could take starch up and
dump the dextrin straight back out, which is exactly what item 2 measured. What moves is starch **benefit**,
+0.50 to +0.70 in the three genomes carrying `AAMYL_1` (and +0.07/+0.13 in *B. uniformis*, which has none). So the
patch converts a futile cycle into a usable carbon route, and the two probes separate cause from artefact.

**What the asterisks do and do not mean.** Of the four credited genomes, **three have an observed-positive dextrin
row** in block a (*B. vulgatus*, *B. thetaiotaomicron*, *B. fragilis*) and those misses are now addressed.
*B. uniformis* has no dextrin row, and **no genome here has a starch row** -- the panel's only starch observation
is a negative for a streptococcus, which this patch does not touch. The `observed=1` flag `sus_score.py` attaches
to its two added probes is therefore truth for 9 of the 12 capability cells and an assertion for the rest; it is
used only for reporting and never enters the sampling.

**Still open, and it is a different importer.** *C. perfringens* and *E. ramosum* are dextrin-positive with no Sus
genes, and *C. perfringens* holds `AAMYL_1` at 0.865 with the route still severed below it. The transport name
route's answer there (malEFG) fires in 0 of 22, and the one ABC ATPase that does fire in *C. perfringens* (K10111,
malK) is the nucleotide-binding subunit shared across the whole maltose/maltodextrin family, so it names no
substrate. Crediting those two needs an importer nobody has identified yet.

**Usefulness**: three known dextrin misses fixed and starch use reaching a model for the first time, from 8 prior
cells and no universe change; and the carbon block is re-priced -- it resolves an edit of this size at p = 1e-4,
so "below the instrument's resolution" was a statement about the previous edits, not about the block.

### 2026-12-24 -- Handover: the Sus patch landed, Stage B is closed, and the audit that would have found it

Read this, then the three entries above it in order (the Sus premise check, Stage B's closure, the applied patch).
Everything below the 2026-12-23 handover is history. Gene co-location stays retired (user, 2026-12-23), and
**Stage B is now retired on the same footing** -- do not reopen either without a new argument.

**Where the thread stands.** Yesterday's three next-steps are all resolved: the Sus patch is applied and is the
first edit in weeks to change what a model can do, Stage B is closed with both of its legs refuted, and the
transport name route is still an unused candidate generator.

| item | outcome |
| --- | --- |
| 1 -- the SusC universe patch | **applied, and needed no universe change.** 8 prior cells, +6 reactions, gap-fill byte-identical, growth 22/22; dextrin capability **<= 0.233 -> 0.567-0.900 with no overlap**, 12 of 12 cells up, p = 0.0001 |
| 2 -- scale Stage B or stop | **stopped.** Decorrelated recruitment is worse on every axis; the GH1 profile halves salicin's added AUC on the matched ruler |
| 3 -- the transport name route | **untouched.** `reference/mapping/transport_name_route.tsv`, 29.2% reach, needs within-family validation like any other rule |

**The three results worth carrying, in order of how much they should change what happens next.**

1. **The gain came from a representation mismatch, not from better gene evidence -- and that class is now
   findable in 24 seconds.** `compare/severed_audit.py` lists included reactions whose products can only leave
   the cell, restricted to extracellular processing (substrates outside too). On the patched drafts it returns
   **three** reactions, and `AAMYL_1` is one of them -- in **exactly the four genomes where the route is still
   severed**, the three that got the patch having correctly dropped off. It would have found in seconds the
   blocker that cost two sessions by hand. The substrate restriction is what makes it usable: without it every
   ordinary secretion `x_c -> x_e` qualifies, which was 6 of the first 9 hits.
2. **A recruited profile rescues a weak KO partway and degrades a strong one.** Maltose's KOfam is 0.617 global
   and recruitment lifts it to 0.697; salicin's is 0.765 and recruitment leaves it at 0.763 while losing half the
   added AUC (0.051 -> 0.025). Across three functions and two recruitment designs **nothing recruited has cleared
   the clade baseline's CI.** The ceiling is the phenotype's within-clade determinacy, not profile sharpness.
3. **An in-sample within-family AUC cannot see the cost of fitting on the phenotype.** The GH1 pilot called
   salicin a tie on its own ruler (0.823 vs 0.820) and the matched out-of-fold ruler halves it. That verdict
   stood for two days. Any feature fitted on the target goes through `tier2_matched.one` before it is called a
   tie or a win.

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo). New this session:
`compare/sus_prior.py` (the patch; asserts the four credited genomes, so a profile change fails loudly),
`compare/prior22_pre_sus.tsv.gz` (backup -- the live `prior22.tsv.gz` now carries **three** patches: kofam,
kofam2, sus), `compare/prob_cur_0.5_sus/` (22 drafts, growth 22/22),
`compare/sus_score.py` + `sus_report.py` + 24 `carbon_score_susrun_*.tsv` + `sus_score_runs/*.log`,
`compare/starch_knockin.py` (the in-memory knock-in probe, 12 s over 22 drafts),
`compare/severed_audit.py`, `reference/dextrint/sus9_{all22,bench}.domtbl` (the 9-profile Sus/amylase search);
and for Stage B `compare/stageb_decorr.py`, `compare/gh1_matched.py`,
`reference/bacdive/{stageb_decorr,salicin_stageb}.tsv`, `reference/gh1/salicin_scores.tsv`, plus three small
edits to `gh1_profile.py` (`$SCRATCH` instead of a stale hard-coded path, the driver under `__main__` so `run()`
imports, and it saves `<metabolite>_scores.tsv`).

**Next, in the order I would take it.**

1. **`XYLe`, the audit's one new substantive lead** -- `xylan8_e + h2o_e -> 2 xylan4_e`, dead-ending in
   *P. distasonis*, *B. vulgatus* and *E. rectale*. Same shape as starch and the Bacteroidales carry xylan PULs,
   so the gene evidence probably exists. **Check the two things that decided the starch case first, both free:**
   does `xylan4_e` have an importer in the universe at all (if not, this is a universe ADD and a different
   conversation), and does the candidate KO actually fire in these genomes (one hmmsearch against the 28 039
   local KOfam profiles). The third hit, `FE3DCITexs` (`2 cit_e + fe3_e -> fe3dcit_e`, 13 drafts), is
   siderophore assembly and the dead end is probably correct -- ferric dicitrate needs its own uptake system --
   so price it before working on it.
2. **The dextrin importer for *C. perfringens* and *E. ramosum***, which the Sus rule does not reach. Both are
   dextrin-positive and *C. perfringens* holds `AAMYL_1` at 0.865 with the route severed below it. malEFG fires
   in 0 of 22 and the one ABC ATPase that does fire there (K10111, malK) is the family's shared nucleotide-binding
   subunit and names no substrate. This may be unanswerable without a new reaction; say so rather than forcing it.
3. **Calibrate the 0.865 floor, or state it as assumed every time it is quoted.** The Sus rule fires in exactly
   one curated genome, *B. theta*, whose reference model lacks both reactions despite an observed-positive dextrin
   phenotype -- 0 of 1 against a positive. It is the weakest link in an otherwise well-supported patch, and
   widening the curated set is the only honest fix.
4. **The transport name route as a candidate generator**, unchanged from yesterday's list.

**Traps paid for this session.** The handover's own "5 of 22 genomes carry SusC/D" was a family count, not
evidence: K21572/K21573 fire **50-93 times per genome** in every Bacteroidales here, so crediting from them would
have included *P. merdae*, which has none of the three starch-specific genes. **Count a KO's copies per genome
before using its presence as evidence** -- a hit count in the dozens means a family, not a function. Two probes
are needed where a route can be satisfied futilely: starch *capability* was already 0.83-0.93 pre-patch because a
network could take starch up and re-export the dextrin, so capability alone reads the patch as inert and only
*benefit* shows the +0.50-0.70. And `kofam_prior.py` only backs up when no backup exists, so a third patch must
take its own -- `sus_prior.py` asserts its backup is absent rather than trusting that.

**Usefulness**: the models gain starch use and three fixed dextrin misses; the thread loses its longest-running
open method question; and it gains a 24-second audit for the one failure class that has actually paid off twice
now -- evidence that exists with no route in the model to carry it.

### 2026-12-24 -- Xylan: the importer exists, and the route is cut by our own electron fix

The handover's first next step, run as its two free checks. **Nothing was applied**: no universe, prior or draft changed.
Correction to the handover: the three `XYLe` drafts are *R. intestinalis* (`ABYJ02`), *B. vulgatus* (`CP000139.1`) and
*E. rectale* (`GCA_000209935.1`), not *P. distasonis*.

**1. An importer exists.** `XYLANabc` takes `xylan4_e` into the cell, then `GLCURS1` (`xylan4_c + h2o_c -> glcur_c +
xyl4_c`) and `XYLOS1` (`-> 4 xylose`). So no new reaction is needed.

**2. `GLCURS1` can only run in the synthesis direction in the bacterial universe, and the 2026-12-20 electron fix did it.**
The published universe has it reversible. `electron_guard.py` closes any reaction still charge-unbalanced after the L1
charge correction. `GLCURS1` balances in every element; the residual of -1 is `xylan4` written as C26H41O23 at charge 0,
which has an odd electron count and cannot exist. At -1 (its glucuronate side chain) the reaction balances exactly. L1
blames the reaction because recharging `xylan4` and `xylan8` together costs more.

**3. Three of the fix's closures are this error** (`charge_recharge.py`): `GLCURS1`, `2DDARAA` and `HOPNTAL2`, each one
carboxylate at 0 instead of -1. An odd species alone is not the test: 29 closures contain one, mostly FAD/FADH2, which
cancel. The script also prints `ACOAD30f` and `PALDO2`; both are rejected by hand (an acyl-CoA should be near -4; `PALDO2`
was closed by the separate O2 rule). **Reopening the three is safe** (`guard_reopen_leak.py`): donor-free NADH leak 0,
every product from CO2 without a donor 0, all 15 energy-cycle tests unchanged, rich growth 2.1503 in both.

**4. Knock-in on the 22 drafts** (`xylan_knockin.py`, in memory; benefit = growth with xylan8 minus without):

| genome | as is | importer | GLCURS1 | both | both + XYLOS1 |
| --- | --- | --- | --- | --- | --- |
| *R. intestinalis* | 0 | 0 | 0 | **+1.836** | +1.836 |
| *B. vulgatus* | 0 | 0 | 0 | 0 | **+3.608** |
| *E. rectale* | 0 | 0 | 0 | 0 | 0 |

The other 19 gain nothing without `XYLe` being added too. *E. rectale* gains nothing because its glucuronate has no outlet
(+1.206 once given one).

**5. The gene evidence for the first step is good, for the importer absent.** Endo-xylanase K01181 is at threshold in
exactly the three `XYLe` genomes. NJC19 has three xylan observations here: *R. intestinalis* and *B. vulgatus* positive,
*B. theta* negative, and K01181 agrees with all three (n = 3). Alpha-glucuronidase K01235 fires in *B. vulgatus* and
*B. theta* only; beta-xylosidase K01198 fires in *B. vulgatus* (1.81x threshold) though its prior on `XYLOS1` is 0.103.
The xylobiose importer K17326-8 fires in none. Current priors on `XYLANabc` are 0.315 (*R. intestinalis*) and 0.018
(*B. vulgatus*), so **reopening the bound alone will not make either genome grow on xylan**; the importer would need an
assumed credit, as `DEXTRINt2` did.

**Usefulness**: a false-positive class in the electron fix, with a test for it. Reopening is worth doing for correctness
whatever happens to xylan. Two caveats: the three closures touch almost nothing today (only `GLCURS1` is in any draft, in
two), and xylan has three observations to score against, so a prior patch here could not be validated the way Sus was.

### 2026-12-24 -- The three closures are reopened (user: yes), and the drafts barely change

Applied to the bacterial universe only: `GLCURS1` and `2DDARAA` reversible again, `HOPNTAL2` forward again, and the charges of
`xylan4`, `xylan8`, `2ddara` and `4hoxoh` corrected. The correction lives in `electron_guard.py` (`RECHARGE`, `REOPEN`), ahead of
the closures, so a full `universe_mods.py` rebuild keeps it. `recharge_patch.py` applied it in place and asserts that exactly three
bounds and five charges moved, and that re-applying the guard does not close them again. Ledger row `__RECHARGED_REOPENED__`.
Backup, including the scripts and ledger: `universe_patched_pre_recharge/`.

**Checks on the written file:** donor-free leak 0, nothing made from CO2 without a donor, all 15 energy-cycle tests as before,
rich growth 2.1503. **Drafts:** `prob_cur_0.5_recharge/`, 22 of 22 grow, reaction sets identical to `prob_cur_0.5_sus/`; the only
difference is `GLCURS1`'s bounds in *B. vulgatus* and *B. theta*. Xylan benefit is still 0 in every draft, as predicted: the
importer is missing. The shuffled-annotation nulls and phenotype blocks were not re-run.

**Left alone:** the same mischarge continues upstream (`dxylnt`, `2hchd`, `hmccms`, all at 0 with an odd electron count), so
`DXYLTD` and `OP4ENH2`, which balanced only because both sides were wrong, now show a charge residual of -1. Charges do not enter
the LP and the guard reads a frozen list, so nothing runs differently; but **do not re-run `charge_l1.py` before finishing that
chain**, or it may blame these reactions instead.

**Next**: the dextrin importer for *C. perfringens* and *E. ramosum*.

**Usefulness**: a correctness fix with a guard against its return; no capability gained yet.

### 2026-12-24 -- The dextrin importer: the gene exists for one genome, the ruler cannot test it, and the other needs a reaction BiGG lacks

The handover's second item. **Nothing applied** -- no prior, universe or draft changed. It splits in two, and neither half
clears the gate.

**Leg 1, *C. perfringens*: the textbook importer is there and cannot be validated.** malEFG (K10108-10), the transport
name route's answer, fires in 0 of 22 -- but **mdxEFG (K15770/1/2), the Firmicute maltodextrin ABC transporter, fires as a
three-gene cluster** in `DACTBY01` (consecutive genes `_94/_95/_96`) and in *S. parasanguinis*. All three subunits are each
protein's best-scoring family by bitscore, so this is not the SusC/D trap; across the 22 genomes all three are at threshold
in exactly those two. Knock-in confirms the route needs **both** `DEXTRINt2` and `MLTG6` there (+0.46 on dextrin and starch;
either alone gives 0).

Scored against BacDive by `tier2_matched.one`, the same out-of-fold ruler that decided the 14 adopted rules
(`compare/mdx_rule.py`, search `reference/mdxsearch/` over the 288 genomes these phenotypes cover):

| block | n | pos | clade | gene | add | 95% CI | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dextrin, carbon source | 134 | 120 | 0.693 | 0.417 | **-0.065** | -0.148, 0.023 | 0.52 |
| glycogen, carbon source | 114 | 92 | 0.394 | 0.557 | **+0.138** | -0.087, 0.406 | 0.76 |

**The negative AUC is not a refutation, and reading it as one would be the error here.** All **13 of 13** dextrin carriers
are positive, and **every one of the 7 families carrying both labels contains no carrier at all** -- so no within-family
contrast exists and the pair AUC is computed from sub-threshold score noise among non-carriers. The base rate is what kills
it: at 120 of 134 positive, 13 of 13 is expected 44% of the time (hypergeometric). **A 90%-positive block cannot test a rule
that fires 13 times**, whatever the rule is.

Glycogen is the one nominal signal -- **15 of 15 carriers positive against a base rate of 0.807, p = 0.031** -- but it is a
global test with no clade control, its own clade baseline is *below* chance (0.394), and the matched add spans zero. By the
standing rule that a permutation null is not the baseline and both gates must pass, **it does not adopt**. It is also the
wrong substrate for `DEXTRINt2`. A panel with more informative families is the only thing that would settle it.

**Leg 2, *E. ramosum*: unanswerable, and the reason is the namespace.** It carries no maltodextrin ABC importer -- none of
mdxEFG, none of malEFG; the only ABC gene that fires is the shared ATPase msmX (K10112, 1.06), which names no substrate and
is the same trap as malK. Its dextrin benefit comes from `DEXTRINt2` alone (+0.713, `MLTG6` already included). The route
could instead be extracellular hydrolysis to maltose, which it has genes for (pullulanase K01200 at 1.03x threshold, 1 copy)
and which would bypass polymer import entirely -- **but `dextrin_e` has exactly two reactions in all of BiGG**, `AAMYL_1`
making it and `DEXTRINt2` importing it. The nearest reactions are `MLTG1e` (acts on maltotriose, not dextrin), `AMYe` and
`PULLe` (on `starch1200`/`pullulan1200`, which the gut universe does not contain). So this needs a reaction **that is not in
the reference namespace**, which fails the ledger's own ADD criterion.

**So the item closes without a patch**, as the handover predicted it might. What it leaves behind: `mdx_rule.py` and a
288-genome search, and the measurement that **the dextrin block is untestable at its base rate** -- worth knowing before
anyone scores another dextrin rule on it.

**Usefulness**: one candidate priced out and one proven unreachable, so neither is re-chased; and a base-rate check that
belongs before any rule is scored on a lopsided block.

### 2026-12-24 -- Handover: the audit's lead was our own bug, the dextrin importer is closed, and one block cannot test anything

Read this, then the three entries above it in order (the xylan diagnosis, the applied reopening, the dextrin closure).
Everything below the 2026-12-23 handover is history. Gene co-location and Stage B stay retired -- do not reopen either
without a new argument.

**Where the thread stands.** Both items the previous handover put first are resolved, and neither ended where it looked
like it would. No prior cell changed this session; one universe correction was applied with the user's approval.

| item | outcome |
| --- | --- |
| 1 -- `XYLe` (xylan), the audit's new lead | **not a gene problem: the route was cut by our own 2026-12-20 electron fix.** `GLCURS1` was closed on a metabolite published at charge 0 that cannot exist; three such closures **reopened** (user-approved), leak-free, drafts rebuilt. Xylan use still needs an importer no gene supports |
| 2 -- the dextrin importer | **closed without a patch.** mdxEFG fires as a 3-gene cluster in *C. perfringens* but the dextrin block cannot test it; *E. ramosum* needs a reaction absent from all of BiGG |
| 3 -- the transport name route | **untouched**, unchanged from yesterday: `reference/mapping/transport_name_route.tsv`, 29.2% reach, needs within-family validation like any other rule |

**The three results worth carrying, in order of how much they should change what happens next.**

1. **A lopsided block cannot test a sparse rule, and the AUC will not say so.** The dextrin phenotype is 120 of 134
   positive; mdxEFG fires 13 times, all 13 positive, which is expected **44%** of the time by chance, and **not one of the
   7 families carrying both labels contains a carrier**. The matched ruler returned add = **-0.065** -- read as a
   refutation, that is wrong twice over: there is no within-family contrast to measure, and the pair AUC was computed from
   sub-threshold score noise among non-carriers. **Price the base rate and the carriers-per-informative-family before
   scoring, not after**; one line of hypergeometric arithmetic would have saved the whole search.
2. **A closure derived from a residual can be wrong about the chemistry, and the audit found it as a severed route.**
   `electron_guard.py` closes reactions still charge-unbalanced after the L1 fit; for three of them the fault was a
   carboxylate written at charge 0, not the reaction. `compare/charge_recharge.py` finds that class in seconds (an odd
   electron count alone is **not** the test -- 29 of the closures contain one, mostly FAD/FADH2, which cancel). The
   correction now lives in `electron_guard.py` ahead of the closures, so a rebuild keeps it.
3. **The severed-route audit has now paid off twice and found a bug the second time.** Starch was a missing gene link;
   xylan was our own edit. Both presented identically -- an included reaction whose product can only leave. Run
   `severed_audit.py` (24 s) after any universe or prior change, and treat a hit as "where does this route stop", not
   "which gene is missing".

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo). New this session:
`compare/universe_patched_pre_recharge/` (22 MB backup of the universes **plus** `electron_guard.py`, `universe_mods.py`
and both ledger files as they were), `compare/recharge_patch.py` (the one-off application, with its own assertions),
`compare/prob_cur_0.5_recharge/` (176 MB, 22 drafts, growth 22/22, content-identical to `prob_cur_0.5_sus/` bar
`GLCURS1`'s bounds in two), `compare/charge_recharge.py`, `compare/guard_reopen_leak.py`, `compare/xylan_knockin.py`,
`compare/mdx_rule.py`, and `reference/mdxsearch/` (14 MB, 10 KOs x 288 phenotyped genomes, with `acc.txt` and `mdx.hmm`).
Ledger row `__RECHARGED_REOPENED__`. **Disk is at 21 GiB free.**

**Next, in the order I would take it.**

1. **Finish the charge chain, then and only then re-run `charge_l1.py`.** `dxylnt`, `2hchd` and `hmccms` are still at
   charge 0 with odd electron counts, so `DXYLTD` and `OP4ENH2` -- which balanced only because both sides were wrong --
   now carry a residual of -1. Nothing runs differently (charges do not enter the LP and the guard reads a frozen list),
   but a re-fit before the chain is finished may blame those reactions instead. Free, and it is correctness.
2. **Re-score the two nulls and both phenotype blocks on `prob_cur_0.5_recharge`.** Not done. The drafts' reaction sets
   are identical, so no movement is expected -- which is exactly why it is cheap and worth having measured rather than
   assumed. Re-run `severed_audit.py` in the same pass.
3. **Calibrate the Sus 0.865 floor or keep saying it is assumed**, unchanged from yesterday: the rule fires in one curated
   genome, whose reference lacks both reactions against an observed-positive dextrin phenotype, so 0 of 1. Widening the
   curated set is the only honest fix, and it is now the weakest link in the only patch that changed a capability.
4. **The transport name route as a candidate generator**, unchanged.
5. **The glycogen lead, if a better panel appears.** 15 of 15 mdxEFG carriers are glycogen-positive against a base rate of
   0.807 (p = 0.031), but with no clade control, a clade baseline *below* chance on that block, a matched add whose CI
   spans zero, and the wrong substrate for `DEXTRINt2`. It needs informative families, not more genomes.

**Do not re-chase.** `FE3DCITexs`, the audit's third hit -- siderophore assembly, where the dead end is probably correct.
Xylan via a credited `XYLANabc`: there are three xylan observations in this panel, so it could not be validated the way Sus
was, and the prior is 0.02-0.32. An extracellular dextrin hydrolase for *E. ramosum*: `dextrin_e` has exactly two reactions
in all of BiGG, so there is nothing to add.

**Traps paid for this session.** `zsh` does not word-split an unquoted variable, so a KO list passed to a loop searched one
profile and the result read as a clean negative -- the second table looked plausible and was wrong; **run multi-token shell
loops under `bash`, and sanity-check the profile count against the list length**. Re-charging a metabolite can unbalance its
neighbours, so check the whole chain before editing, not just the reaction in hand. And `universe_modifications.json` stores
bounds as JSON lists, so a ledger rewrite must re-tuple them or every row's bounds change formatting -- `universe_mods.py`
already had that fix for the `annotations` path and the one-off script needed its own.

**Usefulness**: the models are unchanged, and two candidate explanations are permanently off the list -- one because it was
our own bug, one because the only ruler for it cannot resolve anything. The thread gains a base-rate precheck, a detector for
mischarge-driven closures, and a second confirmation that the severed-route audit is where this failure class surfaces.

### 2026-12-24 -- The charge chain is finished, and the reopened bounds move no scored cell

Items 1 and 2 of the handover above. **No bound, prior or draft changed**; seven metabolite charges did.

**1. The chain needed seven corrections, not three.** `dxylnt` (c, p, e), `2hchd` and `hmccms` go to -1, as listed. Doing only
those would have left `HMSD2` and `4OD2` unbalanced: `hmccm` and `2omcm` are dicarboxylates written at 0 and need -2. **The parity
test in `charge_recharge.py` cannot see a dicarboxylate**, because two missing charges leave the electron count even; it is found
by following the residual to the neighbour. With all seven, every non-exchange reaction touching a corrected metabolite balances
in charge and mass. `electron_guard.recharge` now asserts that for the whole chain rather than for the three reopened reactions,
and `recharge_patch.py` is re-runnable (it rebuilds from `universe_patched_pre_recharge/` and replaces its ledger row).

Checks: the bacterial universe is LP-identical to this morning's (all bounds and stoichiometry), ledger still 17 rows with the
other 16 untouched, donor-free leak 0, energy-cycle results as before, rich growth 2.1503. `severed_audit.py` gives the same three
hits on `prob_cur_0.5_sus` and `prob_cur_0.5_recharge` (`FE3DCITexs` 13, `AAMYL_1` 4, `XYLe` 3). The archaeal universe still
carries the old charges; it was left alone because nothing there was closed over them.

**2. Re-running `charge_l1.py` is now safe for this chain, but do not adopt its output.** Refitted in scratch from the pre-guard
universe with the corrected charges: 77 residual reactions become 74. `GLCURS1`, `2DDARAA`, `HOPNTAL2` and `4MCAT23DOX` leave, no
shared residual changes, and `FADE30` enters although it balances as published. That looks like a tie in the fit (it shares
FAD/FADH2 with many mis-set reactions), not a fault in the reaction. The frozen `charge_residual_bacteria.tsv` is kept.

**3. The re-score: zero cells moved** (`run_recharge_score.sh`, `recharge_report.py`; 148 jobs, seed 0, 30 samples, no failures,
no LP timeouts).

| comparison | carbon use (173 cells x 2 probes) | secretion (22 genomes x 9 products) |
| --- | --- | --- |
| live prior, universe before vs after reopening | 0 moved | 0 moved |
| null A, stored vs now | 0 moved | 0 moved |
| null B, stored vs now | 0 moved | 0 moved |
| live prior 2026-12-21 vs now (all gene patches) | **7 up, 0 down**, max +0.167 | 0 moved |

This is not only because the reactions are rarely sampled: the nulls put them at P 0.5-0.98 in many genomes and still nothing
moved. The seven cells in the last row are the KOfam patches, in the same count and direction as measured on 2026-12-23.

| block | real 12-21 | real now | null A | null B | now minus A [95% CI] | now minus B [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| c enzyme | 0.897 | 0.897 | 0.582 | 0.453 | +0.315 [0.180, 0.456] | +0.447 [0.309, 0.584] |
| b+d carbon use | 0.780 | 0.784 | 0.609 | 0.516 | +0.177 [0.020, 0.342] | +0.268 [0.131, 0.400] |
| a secretion | 0.695 | 0.695 | 0.542 | 0.640 | +0.150 [0.033, 0.264] | +0.054 [-0.069, 0.177] |

Read 0.780 -> 0.784 as no change: the seed sd on that block is 0.0085 and this is one seed. The dextrin gain from the Sus patch is
not in this table, since dextrin and starch are not probes in `carbon_score.py`. **Secretion still does not beat null B**, and
none of the gene patches touched it; it remains the weakest block.

**On disk**: `carbon_score_r{G,A,B,P}.tsv`, `vfa_posterior_r{G,A,B,P}.tsv`, `enzyme_score_r{G,A,B}.tsv` (G live, A/B nulls, P live
prior on the pre-reopening universe) and `log/recharge_score/`. `vfa_posterior.py` now takes `PATCH_DIR` and `null_ci.py` takes
`TAGS`. The untagged tables are still the 2026-12-21 ones.

**Next**: the Sus 0.865 floor (needs more curated genomes that carry the genes), then the transport name route as a candidate
generator. Both unchanged from the handover.

**Usefulness**: the reopening is confirmed harmless and inert on everything we can score, and the null tables are current for the
present universe, so the next prior patch can be compared with them directly.

### 2026-12-24 -- The transport name route: validated on two functions, blind to PTS, and inert in the prior

Handover item 3. The route reaches transport reactions by matching the transported metabolite's name against KO
definitions; it had never been validated, only priced. Three results, and the second is the one to carry.

**1. Only 18 of its 582 KOs are already searched, so the validation is 11 functions, not 48.** Validating the rest means
hmmsearching ~560 profiles over the 2761 phenotyped genomes; nothing new was searched here. `compare/transport_pheno.py`
(`--check` plants a system that decides use among enzyme carriers and a scrambled one, and separates them at p = 0.01 /
0.18) scores each function two ways on `tier2_matched.py`'s folds: the transporter **alone** against the shrunk clade
baseline, and what it **adds** to clade + the committed enzyme (`coloc_pheno.one`, whose null permutes within family and
carrier state). Features are fixed in advance, not chosen: `sys` = min over a transport system's subunits, `any` = max
over all its KOs. -> `reference/bacdive/transport_pheno.tsv`.

| function | carriers | carrier pos-rate / base | alone add [CI] | p | adds over clade+enzyme | p |
| --- | --- | --- | --- | --- | --- | --- |
| **trehalose** | 165 | 0.76 / 0.39 | **+0.048 [0.011, 0.087]** | 0.010 | **+0.017** | 0.010 |
| **lactose** | 69 | 0.51 / 0.25 | **+0.024 [0.003, 0.055]** | 0.010 | **+0.022** | 0.010 |
| melibiose | 125 | 0.25 / 0.22 | +0.027 [-0.014, 0.075] | 0.010 | - | - |
| cellobiose | 161 | 0.55 / 0.34 | +0.018 [-0.013, 0.056] | 0.010 | -0.001 | 0.851 |
| D-xylose | 114 | 0.56 / 0.32 | +0.018 [-0.003, 0.043] | 0.010 | -0.001 | 0.564 |
| L-arabinose | 55 | 0.82 / 0.29 | +0.006 [-0.016, 0.030] | 0.020 | +0.002 | 0.109 |
| raffinose, L-rhamnose | 124, 53 | 0.23, 0.70 | +0.003, +0.012, CI spans 0 | 0.010, 0.040 | ~0 | 0.30, 0.65 |
| **D-arabinose** (L-ara KOs) | 47 | **0.13 / 0.12** | -0.011 | 0.554 | -0.005 | 0.584 |
| **L-xylose** (D-xyl KOs) | 108 | **0.05 / 0.04** | -0.045 | 0.564 | -0.006 | 0.673 |
| arabinose / growth | 2 | n = 39 | -0.031 | 0.337 | -0.013 | 0.465 |

**Two adopt** on the standing gate (BH 0.05 on the permutation null *and* a family-bootstrap CI above 0), on both fold
schemes. **The last two rows are free negative controls**: the substring match crosses stereochemistry, pairing D-arabinose
with the L-arabinose transporter and L-xylose with the D-xylose one, and the phenotype says both are empty -- the carrier
positive rate equals the base rate to two decimals. The base-rate precheck predicted that before any scoring, which is the
dextrin lesson applied. **The conjunction hypothesis is not supported**: `sys` and `any` agree to 0.002 wherever anything
is found, so requiring every subunit buys nothing here, unlike SusC/D.

**Lactose is the new thing.** Its *enzyme* route adds **0.002 (p = 0.149, CI spans 0)** and was never adopted; its
*transporter* adds 0.022 over clade plus that enzyme. First function in this thread where the transporter is the
informative gene and the enzyme is not. Trehalose was already adopted on its enzyme (+0.057), and the transporter adds a
further +0.017 on top, so the two are not redundant.

**2. The route could not see a PTS, and that is where both validated answers live.** `transported()` returned base ids
appearing in two compartments, so a system that **modifies its substrate in transit** (`tre_e + pep_c -> tre6p_c + pyr_c`)
has nothing spanning the membrane: **all 48 PTS and all 216 modified-in-transit transport reactions read as unreachable**,
`LACpts` and `TREpts` among them -- the correct targets for the only two functions the route has validated, and the
mechanism these Firmicutes actually use. The route's own answers for lactose and trehalose were the non-PTS symporters.
Fixed by also taking a substrate consumed from outside the cytosol when the reaction puts something into it: reach
**29.2% -> 31.5%** (625 of 1987), **28 of 48 PTS reached**, +44 reactions **all from that class** with the other 581
unchanged, median KOs per reaction still 4. Asserted in `--check` on a planted PTS and on a cytosolic reaction touching a
periplasmic proton.

Two traps it cost. **The `compartment` attribute in these SBML files is `C_c`/`C_e`/`C_p`, not `c`** -- the first fix
tested `== "c"`, never fired, and reported an unchanged 29.2% that looked like a real negative; the rest of the file reads
the compartment off the id suffix, which is why it was immune, and the planted cases now use the SBML spelling so this
cannot regress. And **a reaction id need not contain its substrate's id**: grepping the universe for `lcts` misses
`LACpts` entirely, which is how "lactose has no PTS reaction" was briefly believed this session.

**3. Both rules are unactionable in the prior, for the opposite reason to the earlier failures** (`prior22.tsv.gz`, read
only -- **nothing was patched**):

| reaction | KO fires in | their current prior | a 0.865 floor would |
| --- | --- | --- | --- |
| `TREpts` | 6 of 22 | **0.964-0.986** | raise 0 cells |
| `LACpts` | 3 of 22 | 0.742-0.803 (non-carriers median 0.120) | raise 3, cross the 0.5 threshold on 0 |
| `TREptspp` | 6 | 0.029-0.486 | raise 6, cross on 6 -- but it is the periplasmic leg, wrong for a Gram-positive |
| `LCTSt` | 1 | 0.442 | raise 1, cross on 1 -- one genome, at 1.03x threshold |

**The prior already knows.** Mannitol, nitrate and malEFG failed because a correctly identified KO fires in 0 of these 22
genomes; these fail because it fires and homology has already put the reaction at 0.96-0.99. Both make a rule inert, from
opposite directions. **So read the prior's existing value at the cells a rule would touch before adopting it** -- free, no
search, and it would have priced this in a minute. It is the same shape as reading a feature's base rate first.

**And the floor cannot be calibrated either** (4 profiles x the 8 curated genomes, `hmmsearch`, seconds): `LACpts`'s KOs
fire in **0 of 8**, so there is nothing to fit; `TREpts` is 2 of 2 present (Wilson [0.342, 1.000]) and both are genomes
where the prior's own homology already calls it, which is the cell `kofam_prior.py` says carries the KO's entire
contribution. So a patch here would have needed an assumed floor, exactly the weakest link already flagged for Sus.

**On disk**: `reference/bacdive/transport_pheno.tsv`, `compare/transport_pheno.py`, the rebuilt
`reference/mapping/transport_name_route.tsv` (31.5%), and the two scratch searches (4 profiles x 22 panel genomes, x 8
curated) which are seconds to repeat and were not kept.

**Next**: the Sus floor still needs curated genomes that carry the genes -- and this entry makes that harder, since the
curated 8 cannot calibrate transporters either. The 560-profile search would extend this validation from 11 functions to
48, and the honest expectation after today is that most of what it validates will already be in the prior.

**Usefulness**: the route is validated as a candidate generator on two functions with two clean negative controls, and
fixed where it was structurally blind to the mechanism those two use. The thread gains a precheck -- read the prior at the
cells the rule touches -- that would have closed this, and two earlier items, before any search.

### 2026-12-24 -- Handover: the universe is consistent and re-scored, and the transport route is validated and inert

Read this, then the two entries above it (the charge chain and re-score; the transport name route). Everything below the
2026-12-23 handover is history. **Gene co-location and Stage B stay retired** -- do not reopen either without a new argument.

**Where the thread stands.** All three items from the previous handover are closed. **No prior cell and no draft changed this
session**; seven metabolite charges did, and one script was found to be blind to a mechanism.

| item | outcome |
| --- | --- |
| 1 -- finish the charge chain | **done, and it needed seven corrections, not three.** `hmccm`/`2omcm` are dicarboxylates at charge 0, which the parity test cannot see. LP-identical universe; the guard now asserts the whole chain. A re-fit of `charge_l1.py` is safe for this chain but **must not be adopted** -- it wrongly blames `FADE30` |
| 2 -- re-score the nulls and blocks | **done: 0 cells moved in every arm.** Live prior pre/post universe, null A and null B, over carbon use (173 cells) and secretion (22 x 9). The null tables are now current for this universe |
| 3 -- the transport name route | **validated and inert.** 2 of 11 scorable functions adopt; the route was blind to all 48 PTS reactions, which is where both answers live (fixed, 29.2% -> 31.5%); and the prior already carries both at 0.74-0.99 |

**The three results worth carrying, in order.**

1. **Read the prior's existing value at the cells a rule would touch, before adopting it.** `TREpts` sits at **0.964-0.986**
   in all six genomes where treB fires, and `LACpts` at 0.742-0.803 in all three -- homology already has them, so a floor
   would move nothing and cross no threshold. The earlier failures (mannitol, nitrate, malEFG) were the mirror image: a
   correctly identified KO firing in **0 of 22**. Both make a rule unactionable, from opposite directions, and both are one
   free lookup away. This now joins the base-rate precheck as a thing to do before any search.
2. **A feature extractor can be structurally blind to the mechanism it is meant to find.** `transported()` asked for a
   metabolite appearing in two compartments, so every system that **modifies its substrate in transit** was invisible: 48 PTS
   and 216 modified-in-transit reactions, including `LACpts` and `TREpts` -- the correct targets for the only two functions
   the route has ever validated, and the mechanism these Firmicutes use. Its own answers for them were the non-PTS
   symporters. **Check the representation an extractor assumes against the mechanism you are looking for**, not just its
   headline reach.
3. **Lactose is the first function where the transporter is informative and the enzyme is not** (+0.022 added over clade plus
   the enzyme, whose own route adds 0.002 at p = 0.149 and was never adopted). Trehalose adds +0.017 on top of an already
   adopted enzyme. Both on two fold schemes, with D-arabinose/L-xylose as free negative controls -- the substring match
   crosses stereochemistry and the phenotype says those crossings are empty.

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo). New or changed this session:
`compare/run_recharge_score.sh` + `compare/recharge_report.py` + `carbon_score_r{G,A,B,P}.tsv`,
`vfa_posterior_r{G,A,B,P}.tsv`, `enzyme_score_r{G,A,B}.tsv`, `log/recharge_score/` (G live, A/B nulls, P live prior on the
pre-reopening universe); `compare/transport_pheno.py` + `reference/bacdive/transport_pheno.tsv`; a rebuilt
`reference/mapping/transport_name_route.tsv` (31.5%). Edited: `electron_guard.py` (12 charges, whole-chain assert),
`recharge_patch.py` (re-runnable), `transport_route.py` (PTS, and the compartment read off the id suffix),
`vfa_posterior.py` (`PATCH_DIR`), `null_ci.py` (`TAGS`). The untagged score tables are still the 2026-12-21 ones.
**Disk is at 20 GiB free.**

**Next, in the order I would take it.**

1. **The 560-profile search is the only way to extend the route's validation from 11 functions to 48** -- ~560 KOfam
   profiles over the 2761 phenotyped genomes, which is the thread's largest remaining compute item. After today the honest
   expectation is that most of what it validates will already be in the prior, so **decide it on that expectation, not on
   the two adoptions**: the cheap version is to look up the prior for each candidate function's transport reactions first
   (item 1 above) and search only the ones where it is low.
2. **The Sus 0.865 floor**, unchanged, and now known to be harder: the curated 8 cannot calibrate a transporter either
   (`LACpts`'s KOs fire in 0 of them; `TREpts` is 2 of 2 but both are genomes where homology already calls it). Widening the
   curated set is still the only honest fix.
3. **Secretion remains the weakest block** -- +0.054 over null B with a CI spanning zero [-0.069, 0.177], and none of the
   gene patches has ever touched it. If a block is to be improved next, it is this one, and nothing on the current list aims
   at it.
4. **`TREptspp` and `LCTSt` are the only cells a floor would move across 0.5**, and both are wrong or thin: `TREptspp` is the
   periplasmic leg, wrong for the Gram-positive genomes where treB fires, and `LCTSt` is one genome at 1.03x threshold.

**Do not re-chase.** `FE3DCITexs` (siderophore assembly, the dead end is probably correct). Xylan via a credited `XYLANabc`
(three observations in the panel; prior 0.02-0.32). An extracellular dextrin hydrolase for *E. ramosum* (`dextrin_e` has two
reactions in all of BiGG). A conjunction rule over transporter subunits: `sys` and `any` agree to 0.002 wherever anything is
found, so SusC/D's lesson does not generalise here.

**Traps paid for this session.** A multi-edit script that asserts all its matches and writes once at the end leaves the file
**untouched** when one assert fails -- which is the right atomicity, but the next run then silently used the old code and the
old scratch input and **reproduced the previous numbers, which read as confirmation**. Check the write happened. Relatedly,
`transport_pheno.py` had been reading its work list from a scratch file that a reboot would delete and that the route rebuild
made stale; it now derives it from the route table itself. The `compartment` attribute in these SBML files is `C_c`, not `c`,
so a test against `"c"` never fires and reports an unchanged number that looks like a real negative. And a reaction id need
not contain its substrate's id -- grepping the universe for `lcts` misses `LACpts`.

**Usefulness**: the universe is internally consistent and its null tables are current, so the next prior patch can be compared
against them directly; the transport route is validated as a candidate generator and fixed where it was blind; and the thread
gains a precheck that would have closed this item, and two earlier ones, before any search was run.

### 2026-12-24 -- The 560-profile search, priced: the route's validated rules and its actionable ones are disjoint -- and the outer membrane is a shared gap

Handover item 1's cheap version, which was to look the prior up before spending ~560 hmmsearch profiles over
2761 genomes. It is answered, and on the way it found something bigger than the item.

**The grain is the whole result.** `compare/transport_prior.py` prices the same question three ways (18
searched route KOs x the 22 panel genomes, `reference/troute22/`, 2.5 s of hmmsearch):

| grain | headroom | why it is wrong |
| --- | --- | --- |
| reaction | **175 of 230** firing cells below the 0.5 threshold | a metabolite has ~6 parallel transport reactions here; a second door buys no capability once one is open |
| substrate | **35 of 43** firing pairs already have some route >= 0.5 | the handover's expectation, 22x less headroom -- and still wrong |
| **complete e->c path** | **14 of 43** shut, all openable | `>= 0.5 on a reaction` is not `the substrate can cross` |

**The path grain is the correct one and it moves the answer the other way.** A Gram-negative route is two
legs -- `*tex` (e->p) then `*t2pp`/`*abcpp` (p->c) -- and the prior scores each independently. `ABFX02` has
`MELIBt2pp` at **0.866** and `MELIBtex` at **0.240**: the inner transporter is above threshold, included in
the draft, and **stranded**, because melibiose never reaches the periplasm. Six of the ten melibiose pairs
look settled at the reaction grain (0.77-0.87 on a firing reaction) and are shut at the path grain. So the
precheck adopted last session -- read the prior at the cells a rule would touch -- **reads single cells and
would have called melibiose inert at 0.866, exactly backwards**. Price a transport credit on whether a
complete path to the cytosol is open, never on one reaction's value.

**The item's own answer: the search is not worth it for the reason expected, and the reason is sharper.** All
14 openable pairs are **melibiose (10) and L-rhamnose (4)** -- and those are precisely the two functions whose
phenotype test does *not* support the rule (melibiose +0.027 [-0.014, 0.075]; L-rhamnose +0.012, CI spans 0;
neither adopted). Every substrate that *did* validate is already open on all its pairs: trehalose 6 of 6,
lactose 3 of 3, cellobiose 8 of 8, D-xylose 2 of 2, raffinose 9 of 9. **On the 11 functions already searched,
the validated set and the actionable set are disjoint** -- so the 560-profile search would have to find a
function that both clears the phenotype gate and has a shut door, and the 11 give no example of one. That is a
stronger argument against the spend than "most of it is already in the prior", and it cost one 2.5 s search.

**The shared gap, which is the larger finding.** Asked over every substrate rather than the route's eight:
**734 (genome, substrate) pairs across all 22 genomes have the inner transporter open at >= 0.5, no direct
e->c route, and the outer leg shut** (`compare/tex_blocked.tsv`). It is systematic, not incidental:

| leg | cells | median `p_cur` | frac >= 0.5 | frac with homology |
| --- | --- | --- | --- | --- |
| direct e<->c | 15 860 | 0.146 | 0.238 | 0.211 |
| `pp` (p->c, inner) | 16 292 | 0.145 | 0.191 | 0.166 |
| **`tex` (e<->p, outer)** | **10 386** | 0.147 | **0.086** | **0.047** |

**And the outer leg needs no substrate-specific gene.** In iML1515, **240 of 325 `tex` reactions carry the
same GPR** -- `b0241 or b0929 or b1377 or b2215` = **`phoE or ompF or ompN or ompC`**, the general-diffusion
porins; 21 distinct genes cover all 325, nearly all of them porins (`ompA/C/F/G/L/N`, `phoE`, `lamB`, `tsx`,
`fadL`, `tolC`) plus the Lpt machinery. So BiGG writes outer-membrane crossing as **porin diffusion with a
generic GPR**, and the prior scores it as if it needed specific homology -- which is why only 4.7% of `tex`
cells have a homology hit. **This is the same class as the weak-acid result** (`BUTt2r` is HBut crossing
unaided, so no gene is implied), one compartment out: a genome-level porin credit, not a per-reaction one.
695 of the 734 blocked substrates are under 600 Da, inside the porin exclusion limit.

**Two things that stop this being a patch yet.** The per-genome counts run **23 for every Bacteroidales and
*Parabacteroides*** against **35-51 for the Firmicutes and Actinobacteria** -- the opposite of what a porin
story predicts, because a Gram-positive has no outer membrane and the `tex`/`pp` branch is not its
architecture at all. For those genomes "the outer leg is shut" is correct and the real question is why the
*direct* route is also below threshold; that is a different problem and it carries most of the 734. The
uniform 23 across the five Gram-negatives is the part that looks like a shared ceiling. And Bacteroidetes do
not use OmpF-type porins -- their outer-membrane uptake is SusC-type TonB-dependent transport, the family
already patched for starch -- so whether a porin credit even *fires* in the genomes it would help is
unmeasured and is the next thing to check, not assume.

**On disk** (outside the repo): `compare/transport_prior.py` (the three-grain precheck, with the path test
asserted in `--check`), `compare/tex_blocked.tsv`, `reference/troute22/{want.txt,troute.hmm,all22.domtbl}`,
`reference/bacdive/transport_prior.tsv`. Nothing was patched; `prior22.tsv.gz` is untouched.

**Next.** (1) Does a porin credit fire? One search for the OmpF/OmpC/PhoE families and the Bacteroidetes
equivalents across the 5 Gram-negative panel genomes -- the base-rate precheck, before any credit. (2) If it
fires, `tex` is a genome-invariant credit like diffusion, which the already-measured lesson says cannot create
discrimination but can unmask what a shared bottleneck was hiding -- so it goes in both nulls and is scored on
the carbon block. (3) The Gram-positive half of the 734 is a separate question about direct routes.

**Do not re-chase.** The 560-profile search on the strength of the two adoptions: on the 11 searched functions
nothing that validates has a shut door. Melibiose and L-rhamnose as rules: they have the headroom and fail the
phenotype gate, which is the combination this thread has already refused twice.

**Usefulness**: the thread's largest remaining compute item is priced and declined on a measurement rather than
an expectation; the adopted precheck is corrected at the grain where it was giving the wrong sign; and a
shared, genome-invariant gap in outer-membrane transport is identified with its mechanism (a generic porin
GPR) and its open question (whether that family is the right one for Bacteroidetes).

### 2026-12-24 -- Handover: the search is declined on a measurement, and the outer membrane is the new lead

Read this, then the entry above it (the three-grain pricing). Everything below the previous handover ("the
universe is consistent and re-scored") is history. **Gene co-location and Stage B stay retired.**

**Where the thread stands.** Handover item 1 is closed -- the 560-profile search is **declined on a measurement,
not an expectation**. **No prior cell, no draft and no universe reaction changed this session**; one 2.5 s
hmmsearch was run and one precheck was corrected at the grain where it had been giving the wrong sign.

| item | outcome |
| --- | --- |
| 1 -- price the 560-profile search | **closed, declined.** Honest headroom is **14 of 43** firing (genome, substrate) pairs, and all 14 are melibiose and L-rhamnose -- the two functions the phenotype test does *not* support. Every validated substrate is already open on every pair, so **validated and actionable are disjoint** on the 11 searched functions |
| 2 -- the Sus 0.865 floor | **untouched**, unchanged from the last two handovers |
| 3 -- secretion, the weakest block | **untouched** (+0.054 over null B, CI [-0.069, 0.177]) |
| new -- the outer-membrane gap | **found, measured, not patched.** 734 (genome, substrate) pairs with the inner leg open, no direct route, and the outer leg shut |

**The three results worth carrying, in order.**

1. **Price a transport credit at the grain of a complete e->c path, never at one reaction.** The same question
   gives 175 sub-threshold cells (reaction), 35 of 43 already-open pairs (substrate) and **14 of 43 shut**
   (path), and only the last is actionable: parallel transporters are redundant for capability, two legs of one
   route are not. `ABFX02` has `MELIBt2pp` at **0.866** behind a `MELIBtex` at **0.240** -- in the draft and
   stranded. The precheck adopted last session reads single cells and would have called melibiose inert at
   0.866, **backwards**. This corrects that memory rather than adding to it.
2. **A validated rule and an actionable rule can be disjoint sets.** Nothing that cleared the phenotype gate has
   a shut door, and both things with a shut door fail the gate. That is a stronger argument against a large
   search than "most of it is already in the prior", and it is the third distinct way this thread has found a
   rule unactionable (KO fires in 0 genomes; prior already high; headroom only where the phenotype says no).
3. **The outer membrane is a shared, genome-invariant gap with a known mechanism.** `tex` reactions read
   frac >= 0.5 of **0.086** against 0.19-0.24 for the other legs and carry homology in **4.7%** of cells,
   because BiGG writes outer-membrane crossing as porin diffusion with a *generic* GPR -- **240 of iML1515's
   325 `tex` reactions share `phoE or ompF or ompN or ompC`**, and 21 genes cover all 325. Same class as the
   weak-acid result, one compartment out: a genome-level credit, not a per-reaction one. 695 of the 734 blocked
   substrates are under 600 Da, inside the porin exclusion limit.

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo). New this session:
`compare/transport_prior.py` (the three-grain precheck; `--check` asserts that one leg of two is not a path and
that crediting the outer leg completes it), `compare/tex_blocked.tsv` (the 734 pairs with MW),
`reference/troute22/{want.txt,troute.hmm,all22.domtbl}` (the 18 searched route KOs x the 22 panel genomes, 2.5 s
to rebuild), `reference/bacdive/transport_prior.tsv`. **Nothing was edited and nothing was patched** --
`prior22.tsv.gz` and both universes are byte-identical to the previous handover. **Disk is at 20 GiB free.**

**Next, in the order I would take it.**

1. **Does a porin credit fire?** One hmmsearch for the OmpF/OmpC/PhoE families **and the Bacteroidetes
   equivalents** across the five Gram-negative panel genomes. This is the base-rate precheck and it is the
   thing that decides the whole lead: Bacteroidetes do not use OmpF-type porins -- their outer-membrane uptake
   is SusC-type TonB-dependent transport, the family already patched for starch -- so the credit may not fire
   in the genomes it would help. **Measure before crediting.**
2. **If it fires**, `tex` is a genome-invariant credit like diffusion: it goes in **both nulls** (as
   `diffusion_evidence.py` did, unlike `kofam_prior.py`) and is scored on the carbon block. The
   already-measured lesson says such a credit cannot create discrimination but can unmask what a shared
   bottleneck was hiding. Check growth 22/22 beside export after any universe or bound change.
3. **The Gram-positive half of the 734 is a separate question.** Counts run a uniform **23 per Gram-negative**
   against **35-51 per Gram-positive**, the opposite of what a porin story predicts, because a Gram-positive
   has no outer membrane and the `tex`/`pp` branch is not its architecture at all. For those genomes the real
   question is why the *direct* e->c route is also below threshold. Do not fix it with a porin credit.
4. **The Sus 0.865 floor** and **secretion**, both unchanged and both still the honest weak links.

**Do not re-chase.** The 560-profile search on the strength of the two adoptions (item 1 above). Melibiose and
L-rhamnose as rules -- they have the headroom and fail the phenotype gate, the combination this thread has
already refused twice. `FE3DCITexs`. Xylan via a credited `XYLANabc`. An extracellular dextrin hydrolase for
*E. ramosum*. A conjunction rule over transporter subunits.

**Traps paid for this session.** `T.sub` on a DataFrame is the `sub` **method**, not the `sub` column, and it
fails with `'method' object is not iterable` several lines later -- use `T["sub"]` for any column whose name
collides with pandas. A CarveMe **universe carries no GPRs at all**, so "do `tex` reactions have a gene?" cannot
be asked of it; the answer is in the reference models (iML1515) and in the prior's own `no_gpr_anywhere` column.

**Usefulness**: the thread's largest remaining compute item is closed on a measurement that cost one 2.5 s
search; the adopted precheck is corrected at the grain where it was giving the wrong sign on real cells; and a
shared gap in outer-membrane transport is identified with its mechanism and with the one measurement that
decides whether it is actionable.

### 2026-12-24 -- The outer-membrane lead is closed: no OmpF porin in any genome, and three quarters of the gap has no outer membrane

Handover item 1, the base-rate precheck, plus the pricing of item 3. **Nothing was patched.** One 17 s hmmsearch,
no solves: the whole Pfam 39 beta-barrel clan plus SusD/Plug/OEP/SLH (240 profiles, `--cut_ga`) x the 22 genomes.
Searching the clan rather than a chosen list means an absent porin is not an artefact of the choice.

**1. The credit does not fire.** `PF00267` (OmpF/OmpC/PhoE, the GPR on 240 of iML1515's 325 `tex` reactions) hits
**0 proteins in 22 genomes**. The outer membrane itself separates perfectly: Omp85/BamA (`PF01103`) is in **7 of 7**
diderms and 0 of 15 others.

| family | diderm genomes | note |
| --- | --- | --- |
| OmpF/OmpC/PhoE `PF00267` | **0 of 7** | the family BiGG's generic GPR names |
| Porin_O_P `PF07396` | 5 of 7 | all five Bacteroidales, 3-6 copies; annotated phosphate-selective |
| TonB-dependent barrel `PF00593` / SusD `PF07980` | 7 of 7 / 5 of 7 | 282 / 322 proteins: specific uptake, not general diffusion |
| Porin_5 `PF16930` | 1 of 7 | *V. parvula*, 4 copies |

**2. Even an unconditional credit has nothing to move.** Opening *every* `tex` reaction completes a path at the 0.5
threshold in **0 of 90** scored uptake cells and 1 of 8 secretion cells of the diderms (*F. nucleatum* indole, an
observed positive at capability 0.133). The threshold is not the sampler, so it was also priced as an
independent-draw path probability: making the outer leg certain gains **+0.039 on observed positives against +0.035
on negatives**. No discrimination, as expected of a genome-invariant credit, and below the ~7 cells the block needs.

**3. Two retractions of the previous two entries.**
- **"23 per Gram-negative" is wrong.** The diderms are the five Bacteroidales (23 each) **plus *F. nucleatum* (44)
  and *V. parvula* (35)**. `ABFX02`, also at 23, is *T. ramosa*, a monoderm. The equal 23s are equal counts, not one
  shared list: *P. merdae* shares 15 of its 23 substrates with each of the other four. Only **194 of the 734** pairs
  are in a genome with an outer membrane.
- **`ABFX02`'s `MELIBt2pp` is not stranded behind an outer leg; it has no outer leg.** All **10 of 10** openable
  melibiose pairs are in monoderms. (The 4 L-rhamnose pairs are all Bacteroidales.) The path grain is still right;
  the architecture has to be read before the path.

**4. What the monoderm 540 are: evidence on the periplasmic copy of a reaction.** In a monoderm `MELIBt2pp` is
`MELIBt2`. **295 of 760** `pp` reactions have an exact direct twin (same stoichiometry with `_p` read as `_e`), and
**257 monoderm cells** have the `pp` copy >= 0.5 with its twin below; 113 of the 540 blocked pairs are reached by one.
Moving the evidence across would be correct cell biology, but the scored block would not reward it: letting the
periplasm stand for the outside gains +0.016 on observed uptake positives against **+0.036 on negatives**.

**Caveats.** The scored block covers sugars, nitrate and a few products, so "nothing to move" is about what can be
*measured*, not proof that the 194 crossings are right as they stand. The path probability ignores the
within-network correlation of the sampled networks. Pfam gathering thresholds can miss a diverged porin
(*F. nucleatum*'s major porin matched no porin family here), so point 1 is about the OmpF family, not all porins.

**On disk** (outside the repo): `compare/porin_precheck.py` (`--check`), `compare/porin_ceiling.tsv`,
`compare/monoderm_twin.py` (`--check`), `compare/monoderm_twin.tsv` (the 257 cells),
`reference/porin22/{want.txt,porin.hmm,all22.domtbl}`.

**Next.** (1) **Decision for the user:** move `pp` evidence onto the direct twin in monoderms? It is an architecture
fix that current scores cannot confirm and may slightly penalise; the 257 cells are listed. (2) The Sus 0.865 floor.
(3) Secretion, still the weakest block.

**Do not re-chase.** A porin credit on `tex`, gene-gated or unconditional, on the strength of the carbon block.

**Usefulness**: the lead is closed for the cost of one 17 s search; the panel's outer-membrane status is now
measured rather than assumed; and 257 misplaced cells are identified by name.

### 2026-12-24 -- The monoderm twin patch: a copy, not a move, and the only cells it touches get worse

Applied the architecture fix the previous entry left as an open decision, and measured it the way the Sus patch was
measured. **The measurement says revert**, and the reason is an error in how the edit was framed rather than in the
biology.

**The patch** (`twin_prior.py`, backup `prior22_pre_twin.tsv.gz`): in the 15 genomes with no outer membrane, clip each
direct e<->c transport reaction up to the probability of its periplasmic twin -- same stoichiometry with `_p` read as
`_e`, so in a monoderm they are the same physical step and the same gene. **241 cells over 15 genomes, every one
upward and every one crossing 0.5.** Reactions `diffusion_evidence.py` decides on chemistry are skipped, because it
clips some of these same twins *down* as uncompensated anions (`FORt`) and chemistry outranks this argument.

**Drafts rebuilt** (`prob_cur_0.5_twin/`, 22 of 22 grow, +240 reactions, +11 to +30 per monoderm). The fix costs no
growth, so it is safe in that sense.

**And the carbon block moves the wrong way.** 8 monoderm genomes with probes x {pre, post} x seeds 0/1/2
(`run_twin_score.sh`, `twin_report.py`), sign test against the seed churn's own up-rate:

| | moved cell-seeds | on observed positives | on observed negatives | sign test |
| --- | --- | --- | --- | --- |
| `P_capability` | 10 | **0** | 10 (7 up, mean **+0.207**) | p = 0.294 |
| `P_benefit` | 35 | 10 (4 up, mean -0.010) | 25 (17 up, mean +0.088) | p = 0.124 |

Neither test is significant, and that is not the finding. **Every capability cell the patch moves is an observed
negative**, and the large reproducible move is *Eggerthella lenta* -- **glycerol +0.56 and glucose +0.145 on all three
seeds** -- taking both to `P_capability` **0.967** in an organism the validation table records as **asaccharolytic**.
The mechanism is exact: `GLYCt` 0.239 -> 0.896 and `GLCabc` 0.240 -> 0.827, the two twins of periplasmic reactions
whose homology evidence was already high. The patch does what it says; what it says is wrong here.

**The error, and it is the transferable part: I credited a copy where the argument licensed a move.** The claim is that
a monoderm has *one* door, written twice. Raising the twin without suppressing the `pp` copy leaves **both** open, so
the genome ends up strictly more permissive than before -- which is exactly how a capability probe turns into a false
positive. The `pp` suppression was deliberately left out as the risky half (the periplasm carries flux in these
universes), but the halves are not separable: **a re-attribution done as an upward clip alone is an addition.** The
same shape as the retracted `--gm-repair-local` result -- a local correction paid for by a global one.

**What it also shows:** the twin move propagates whatever the periplasmic evidence says, errors included. *E. lenta*'s
sugar-transport evidence is itself suspect (CarveMe calls glucose too); the patch amplified it rather than creating it.
So the 257 cells are not uniformly wrong -- they are uniformly *unexamined*.

**Recommendation: revert the live prior from `prior22_pre_twin.tsv.gz`** and keep the patch, the drafts and this entry
as the measured negative result. Re-opening it needs the paired version (raise the twin, suppress the `pp` copy, growth
checked 22/22) scored on the same 6 runs, not another upward clip.

**On disk:** `compare/twin_prior.py` (`--dry`), `compare/twin_report.py`, `compare/run_twin_score.sh`,
`compare/prior22_pre_twin.tsv.gz`, `compare/prob_cur_0.5_twin/` (22 drafts, 176 MB),
`compare/carbon_score_twinrun_*.tsv` (48 runs).

**Trap paid for twice in one session:** `nohup cmd &` reported success while its job ran on, and a second copy of the
same scoring run was then started while the first was still alive -- two runs writing the same files. Both were killed
and all nine partial outputs deleted rather than reused. Also `pgrep -c` and `find -newermt` do not exist on macOS, and
the failure of the wrapper holding them killed the run it was watching. **Run a job in the foreground of a background
task, never `nohup &` inside one.**

**Usefulness**: an architecture fix is measured rather than assumed, and the measurement names the condition under
which it would be correct (paired move, not a copy); the instrument that caught it is the same cheap sign test, and the
cost of getting the framing wrong was one rebuild and 48 scoring runs.

### 2026-12-24 -- Handover: the outer-membrane lead is closed, and the twin patch is applied, measured and awaiting a revert

Read this, then the two entries above it (the twin patch, then the outer-membrane closure). Everything below the
previous handover ("the search is declined on a measurement") is history. **Gene co-location and Stage B stay
retired.**

**The one thing to decide first.** `prior22.tsv.gz` **carries the monoderm twin patch, and the measurement says to
revert it** (entry above: every capability cell it moves is an observed negative, and *E. lenta* glycerol reads 0.967
in an asaccharolytic organism). I recommended reverting and the user had not answered when the session ended, so the
live prior is in the state the measurement argues against. One command, nothing to recompute:

    cd ~/Documents/surrogate-mgems_runs/compare && cp prior22_pre_twin.tsv.gz prior22.tsv.gz

`prior22_pre_twin.tsv.gz` is md5 `9884371e...` (the pre-patch file); the patched live prior is `534299fc...`.
The pre-patch drafts are `prob_cur_0.5_recharge/`, untouched. If it is reverted, the live prior carries **three**
patches again (kofam, kofam2, Sus + the charge/electron universe work) and not four.

**Where the thread stands.**

| item | outcome |
| --- | --- |
| the outer-membrane / porin lead | **closed, no patch.** OmpF/OmpC/PhoE hits **0 proteins in 22 genomes**; only **7 genomes have an outer membrane** (Omp85); opening *every* `tex` completes **0 of 90** scored uptake cells there |
| the monoderm twin move | **applied and measured; revert recommended.** 241 upward cells, 15 genomes, drafts 22/22 grow (+240 reactions), and the only cells it moves are observed negatives |
| the Sus 0.865 floor | **untouched**, unchanged for four handovers |
| secretion, the weakest block | **untouched** (+0.054 over null B, CI [-0.069, 0.177]) |

**The three results worth carrying.**

1. **A re-attribution done as an upward clip is an addition, not a move.** The argument was that a monoderm has one
   door written twice; raising the direct twin while leaving the `pp` copy open gives it two, so the genome gets
   strictly more permissive and a capability probe turns into a false positive. The halves are not separable, however
   much safer one of them looks on its own.
2. **Read the architecture before the path.** 540 of the 734 "outer leg shut" pairs are in genomes with no outer
   membrane, and the headline example (`ABFX02`, melibiose) was one of them. Equal per-genome counts (23, 23, 23...)
   looked like one shared mechanism and were not: *P. merdae* shares only 15 of its 23 substrates with each of the
   other Bacteroidales.
3. **Price a credit's ceiling before asking whether its gene fires.** Opening everything `tex` could ever open moved
   0 of 90 cells, which closed the lead for no solves and before any search was designed. The search that *was* run
   (240 profiles, 17 s) then answered the mechanism question too.

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo). New this session:
`compare/porin_precheck.py` and `compare/monoderm_twin.py` (both `--check`, no solves), `compare/porin_ceiling.tsv`,
`compare/monoderm_twin.tsv` (the 257 cells), `reference/porin22/{want.txt,porin.hmm,all22.domtbl}` (the whole Pfam 39
beta-barrel clan plus SusD/Plug/OEP/SLH, 17 s to rebuild), `compare/twin_prior.py`, `compare/twin_report.py`,
`compare/run_twin_score.sh`, `compare/rebuild_twin.sh`, `compare/prior22_pre_twin.tsv.gz`,
`compare/prob_cur_0.5_twin/` (176 MB), `compare/carbon_score_twinrun_*.tsv` (48 runs). Both universes are
byte-identical to the previous handover. **Disk is at 21 GiB free** -- `prob_cur_0.5_twin/` is the first thing to
delete if a rebuild needs room, since `twin_prior.py` plus the backup regenerates it.

**Next, in the order I would take it.**

1. **Revert the live prior** (above), unless the user says otherwise.
2. **The paired twin move, if it is worth re-opening at all:** raise the direct twin *and* suppress the `pp` copy in
   the same edit, growth checked 22/22, scored on the same 6 runs. It is the only form the architecture argument
   licenses. Expect the periplasm to be load-bearing in these universes, so check growth before scoring, and expect
   the carbon block to see almost nothing either way (1 genome of 8 has a probe whose own reactions were touched).
3. **The Sus 0.865 floor** and **secretion**, both still the honest weak links, both untouched for four sessions.
4. The Gram-positive half of the 734 is a separate question about *direct* routes, and the twin result is the first
   evidence on it: those cells are not uniformly wrong, they are uniformly unexamined.

**Do not re-chase.** A porin credit on `tex`, gene-gated or unconditional. The monoderm twin move as an upward clip
alone. The 560-profile search. Melibiose and L-rhamnose as rules. `FE3DCITexs`. Xylan via a credited `XYLANabc`. An
extracellular dextrin hydrolase for *E. ramosum*. A conjunction rule over transporter subunits.

**Traps paid for this session.** `nohup cmd &` inside a backgrounded call reported success while its job ran on, and a
second copy of the same scoring run was then started while the first was alive -- two runs writing the same files;
both were killed and all nine partial outputs deleted rather than reused. `pgrep -c` and `find -newermt` do not exist
on macOS, and the wrapper holding them failed and killed the run it was watching. **Run a long job in the foreground
of a background task.** A CarveMe universe carries no GPRs, so a "does this reaction have a gene?" question must go to
the reference models or the prior's own `no_gpr_anywhere` column.

**Usefulness**: the thread's standing lead is closed on a measurement that cost one 17 s search; an architecture fix is
applied, measured and found to be the wrong *shape* of edit, with the condition for re-opening it stated; and the
panel's outer-membrane status is now a measured fact rather than a Gram-stain assumption.

### 2026-12-24 -- Block a beats its shuffled-annotation null after all: one null draw was not a null

The live prior is **reverted from `prior22_pre_twin.tsv.gz`** (md5 `9884371e...`), as the previous entry
recommended; the patched file is kept as `prior22_twin.tsv.gz` and `run_twin_score.sh` repointed at it, so that
measurement stays reproducible. Four handovers have then listed secretion as the weakest block, on the strength of
"+0.054 over null B, CI [-0.069, 0.177]". **That number is the AUC, which this file retired for block a on
2026-12-20**, and on the metric that replaced it the block reads differently.

**1. On the adopted metric the block beats null A, and the CI excludes zero** (`secretion_metric.py`, live prior and
its current nulls, no solves -- the stored tables are byte-identical to the current-universe re-score):

| arm | mean `P` on observed pairs | perm null | skill | p |
| --- | --- | --- | --- | --- |
| real | 0.884 | 0.818 | **+0.066** | 0.0000 |
| null A (evidence permuted) | 0.739 | 0.729 | +0.011 | 0.2002 |
| null B (all permuted) | 0.732 | 0.680 | **+0.052** | 0.0036 |

real minus null A is **+0.056 [+0.020, +0.095]** over a genome bootstrap. The AUC on the same bootstrap gives
+0.153 [+0.055, +0.250], also above zero -- so the retired statistic agrees once it is resampled over genomes
rather than over cells within item, and the standing "beats neither null" line is specifically *the AUC against
null B*.

**2. And null B's own apparent skill is one unlucky permutation.** The obvious objection to the table above is the
third row: an arm with no evidence-to-reaction link at all reports p = 0.0036, which would mean the test is
miscalibrated for this statistic. Ten independent null B draws decide it (`null_draws.py`, `run_null_draws.sh`,
`null_draw_report.py`; 180 jobs, 44 min, 0 failures, 19 LP timeouts). A draw re-permutes the fitted `p_cur` within
each genome -- never a refit, since importing `prior22.py` would rewrite the live prior -- then takes the same
genome-invariant diffusion credit the shipped nulls carry.

| | skill | p |
| --- | --- | --- |
| ten null B draws | median **+0.004**, range -0.018 to +0.019, sd 0.013 | **0 of 10 below 0.05**, 0 of 10 below 0.01 |
| null B as shipped | +0.052 | 0.0036 -- **above all ten draws**, quantile 1.00 |
| real | **+0.066** | 0 of 10 draws exceed it; **5.0 sd** above the draws' mean, 3.5x their p95 |

So the permutation test is calibrated (a calibrated test would put 0.5 of 10 draws below 0.05, and this puts none),
the statistic is sound, and **the shipped null B is an outlier draw** rather than evidence of a floor with skill.
Read against the ten-draw distribution instead of against that single permutation, the real arm clears null B too
(p <= 0.091 by count, which is the floor at ten draws).

**The transferable part: one null draw is not a null.** Null A and null B are each a single permutation, and every
"real minus null" number in this thread is a difference against an n=1 reference. This file already records that
two runs at one seed are the same computation rather than a replicate; the same holds one level up for a shuffled
arm, and the cost of finding out was 180 jobs of an existing scorer and no new code. The draw-to-draw sd of 0.013
is now the floor that a null-arm difference has to clear, and it is nearly as large as several published gaps in
this thread's tables.

**Not done, and it bounds the claim.** Null A was not re-drawn: `null_draws.py` reproduces null B's construction
(permute the whole row) and null A needs the evidence features permuted and the fitted model re-applied, which is
`shuffle_null.py`'s path and refits. So real minus null A rests on one null A draw, and its CI prices the sampling
of genomes, not of the permutation. If null A's single draw sits low the way null B's sits high, +0.056 is
overstated by up to the same ~0.013.

**On disk**: `null_draws.py`, `run_null_draws.sh`, `null_draw_report.py`, `prior22_nullBd{1..10}.tsv.gz` (2.3 MB
each), `vfa_posterior_nBd{1..10}.tsv` plus their 180 shards, `log/null_draws/`. The live prior, both shipped nulls
and every draft are untouched.

**Usefulness**: the weakest block's standing improves on the metric it is supposed to be read on, and the
instrument that decides it -- the draw-to-draw spread of a shuffled arm -- is now measured, so the next credit can
be judged against a null with a known floor instead of against one permutation.

### 2026-12-24 -- H2: the block's worst product had one lever, and two incomplete evidence routes cover it

Having found block a's standing better than recorded (entry above), the next question was which product is still
bad. It is H2 -- median `P` **0.53** over its 10 observed producers against 1.00 for acetate, formate, lactate and
ethanol -- and it has exactly one lever.

**1. `FNRR3` is the only H2-producing reaction with genome-specific evidence, and its prior is DIAMOND alone.** Six
reactions in the bacterial universe can make `h2_c`; `H2tpp`/`H2td` are the pinned diffusion steps (0.99 in all 22
by the gas credit) and three more sit at 0.05-0.19 in every genome. That leaves `FNRR3` -- which this project
already identified as BiGG `HYDA`, equation similarity 1.000 -- and `P_h2` tracks it almost exactly: the 10 genomes
at `FNRR3` 0.72-0.77 read `P_h2` 0.43-0.80, the 7 at 0.08-0.12 read 0.13-0.30. Its `pfam` column reads **`nofam` in
all 22 genomes**, so the whole split comes from one DIAMOND hit.

**2. The misses carry profile evidence the homology route never saw.** One hmmsearch of the 12 hydrogenase KOfam
profiles against the 22 proteomes, 2 s (`reference/hyd22/`). Three observed producers with no DIAMOND hit --
*Veillonella parvula*, *Collinsella aerofaciens*, *Dorea formicigenerans* -- carry a single 476-603 aa protein
scoring **0.77-0.79** of the KOfam threshold, *above* three credited genomes (*B. vulgatus* 0.66, *B. fragilis*
0.63, *B. uniformis* 0.62 on the same profiles). Plausible genes, the right length for an FeFe catalytic subunit.

**3. The EC spans two enzyme families and only one carries the signal -- which the curated truth says, not a
guess.** `FNRR3` is EC 1.12.7.2, and six KOs carry that EC: four FeFe (`K00532`/`K00533`/`K00534`/`K06441`) and two
membrane-bound NiFe (`K18016`/`K18017`, Mbh). Against the 8 curated genomes' reaction-presence truth -- the only
such truth there is, and `FNRR3` has all 8 rows:

| rule on `max rel >= 0.6` | curated positives caught | curated negatives caught | precision |
| --- | --- | --- | --- |
| all six KOs | 2 of 2 | **2** (*E. coli* 0.78, *S. oneidensis* 1.44) | 0.500 |
| **FeFe only** | 2 of 2 | **1** (*S. oneidensis* 1.44) | **0.667** |
| Mbh only | 1 of 2 | 1 (*E. coli* **0.78, above both positives**) | 0.500 |

The FeFe half gives the two positives 0.80/0.82 against **0.00-0.16 for four of six negatives**; the Mbh half puts
*E. coli* above both positives and splits the truth 1/1. The one surviving false positive is *S. oneidensis*, which
does carry an FeFe hydrogenase and whose reference GEM omits `FNRR3` -- the urease class of reference-GPR error,
**not relabelled**, so 0.667 is used as fitted. Note the all-six precision of **0.500**, which reproduces this
thread's independently-measured `ec-code` calibration (0.500 [0.326, 0.674]) from a different direction; the
subfamily split is what rescues it.

**Without the split the rule also fires on *Eggerthella lenta*** (0.77 on Mbh, **0.20** on FeFe), which is not on
the H2 list -- the same genome whose spurious sugar credit sank the monoderm twin patch. A free negative control,
passed.

**4. Neither route alone is significant; their union is** (`fefe_hydrogenase.tsv`, no solves). Credited vs observed
H2 secretion over the 18 genomes with NJC19 truth, Fisher one-sided:

| route | observed credited | unlisted credited | p |
| --- | --- | --- | --- |
| DIAMOND alone (the live prior) | 7/10 | 3/8 | 0.184 |
| FeFe profile alone | 5/10 | 3/8 | 0.480 |
| **union, either route** | **10/10** | 3/8 | **0.0065** |
| FeFe within the 8 DIAMOND-uncredited | **3/3** | **0/5** | 0.0179 |

The cut is robust over a 3.3x range: among the uncredited the three firing genomes score 0.77-0.79 and the next is
0.23, so any cut in (0.24, 0.77] gives the same three rows. Unlisted is **not** a measured negative (NJC19 is
presence-only), so the 5 are "not on the list", not known non-producers.

**5. The arm passes all four pre-stated tests on both seeds** (`log/fefe/yardstick.txt`, written first;
`fefe_evidence.py` -> `prior22_fefe.tsv.gz`, 3 rows, live prior verified untouched; `run_fefe_arm.sh` 72 jobs /
9 min / 0 failures, matched control re-running the live prior at the same seeds):

| | seed 0 ctl -> arm | seed 1 ctl -> arm |
| --- | --- | --- |
| H2 recall at `P>=0.5` | **6/10 -> 9/10** | **5/10 -> 8/10** |
| H2 median `P` on observed | 0.53 -> 0.65 | 0.55 -> 0.68 |
| overall block a recall | 0.918 -> **0.959** (null 0.856 -> 0.879) | 0.904 -> **0.945** (null 0.846 -> 0.869) |
| its p against the permutation null | 0.0088 -> **0.0005** | 0.0217 -> **0.0013** |
| the 3 moved genomes' `P_h2` | +0.400 / +0.466 / +0.433 | +0.533 / +0.300 / +0.333 |
| **gain on observed vs on unlisted** | **+0.041 vs +0.000** | **+0.041 vs +0.000** |
| every other product's observed median | unchanged to 2 dp | unchanged to 2 dp |

Test 2's moves are 3-5x the seed floor (per-genome `|delta|` p90 ~0.10). Test 3 is the one that matters: the
unlisted rate does not move **at all**, so this is discrimination and not the ceiling raise the gas credit was --
as it must be, the rule firing on three genomes that are all observed producers. Test 4's guard found no redox side
effect on the other eight products, which was not guaranteed: `FNRR3` is reversible and carries ferredoxin, and the
gas credit reached the carbon block through exactly that route.

**The shape of the edit is an addition, so an upward clip is the right form** -- unlike the monoderm twin move,
which claimed a re-attribution and therefore needed a second half it never got. Two credited genomes disagree the
other way (*Roseburia* 0.19, *E. rectale* 0.31 on these profiles, both DIAMOND-credited, both observed producers);
that disagreement is **left alone** rather than used to clip them down, and it is also why the FeFe route is
sufficient and not necessary -- five of the ten observed producers score below the cut and must make H2 another
way.

**Not promoted.** The live prior, both nulls and all 22 drafts are untouched. Promotion is a backup, the 3-row
patch, a 66-job draft rebuild with growth checked 22/22, and a carbon re-score -- **all three moved genomes carry
carbon-block probes** (15 of 22 genomes do), so unlike the twin patch the carbon block *can* move here and the
guard has to be run rather than reasoned about.

**On disk**: `fefe_evidence.py` (`--check` re-runs the calibration, no solves), `run_fefe_arm.sh`,
`fefe_report.py`, `fefe_hydrogenase.tsv`, `prior22_fefe.tsv.gz`, `log/fefe/` (yardstick + 72 logs),
`vfa_posterior_{fefe,ctl}_s{0,1}*.tsv`, `reference/hyd22/` (12 profiles, both domtbls, ~7 s to rebuild from
`kofam/profiles.tar.gz` with a `-T` file list).

**Usefulness**: the secretion block's worst product gains 3 of its 4 missing genomes with no new reference data and
no universe change, and "who can dispose of H2" -- half a cross-feeding question, and the one most relevant to a
methanogen in this panel -- becomes answerable for 10 of 10 observed producers instead of 7. The transferable
result is that **two incomplete evidence routes for one reaction should be unioned, not ranked**: homology and
profile each cover ~half the producers, neither is significant alone, and their union is.

### 2026-12-24 -- Handover: the twin patch is reverted, block a beats its null, and the FeFe credit is measured and awaiting a decision

Read this, then the two entries above it (the FeFe arm, then the null calibration). Everything below the previous
handover ("the outer-membrane lead is closed, and the twin patch is applied, measured and awaiting a revert") is
history. **Gene co-location and Stage B stay retired.**

**The one thing to decide first.** The FeFe-hydrogenase credit for `FNRR3` **passes all four pre-stated tests on
both seeds and is not promoted** -- I asked and the user had not answered when the session ended. Promoting it is:

    cd ~/Documents/surrogate-mgems_runs/compare
    cp prior22.tsv.gz prior22_pre_fefe.tsv.gz        # backup first; the arm's patcher writes prior22_fefe.tsv.gz only
    cp prior22_fefe.tsv.gz prior22.tsv.gz            # 3 rows differ, all upward, all R_FNRR3
    sh rebuild_drafts.sh                             # 66 jobs, ~4 min, then check 22/22 grow
    # then the carbon guard: all three moved genomes carry carbon-block probes, so block b+d CAN move here
    #   (unlike the twin patch) -- score pre/post at seeds 0/1/2 the way run_twin_score.sh does, 3 genomes only

It stays **out of both nulls** (a genome permutation changes it). If it is promoted the live prior carries **four**
gene patches (kofam, kofam2, Sus, FeFe) plus the charge/electron universe work; if not, three.

**The live prior is `9884371e...`, the pre-twin file** -- the revert the last handover recommended is done. The
patched twin prior is kept as `prior22_twin.tsv.gz` (`534299fc...`) and `run_twin_score.sh` repointed at it, so that
negative result stays reproducible.

**Where the thread stands.**

| item | outcome |
| --- | --- |
| the monoderm twin patch | **reverted**, kept on disk with its measurement; re-opening needs the *paired* move (raise the twin AND suppress the `pp` copy), not another upward clip |
| block a's standing | **better than four handovers recorded.** On the metric adopted for it, real - null A = **+0.056 [+0.020, +0.095]**, excluding zero; the "+0.054, CI spans zero" line is the *retired AUC against null B* |
| null B's apparent skill | **one unlucky permutation.** Ten draws: skill median +0.004, sd 0.013, 0 of 10 below p = 0.05; the shipped null B is above all ten, the real arm 5.0 sd above the draw mean |
| the FeFe credit for `FNRR3` | **measured, all tests passed, not promoted.** H2 recall 6/10 -> 9/10 and 5/10 -> 8/10; gain on observed +0.041, on unlisted **+0.000**; other products unchanged |
| the Sus 0.865 floor | **untouched**, unchanged for five handovers |
| secretion's remaining misses | H2 1 of 10 and **succinate 3 of 7** are still below 0.5 at one or both seeds. Succinate is the next product, and it has 55 producing reactions rather than one -- a different and harder shape |

**The four results worth carrying.**

1. **One null draw is not a null.** Every "real minus null" number in this thread is a difference against an n=1
   reference, and the draw-to-draw sd of a shuffled arm is **0.013** -- nearly as large as several published gaps
   here. 180 jobs of an existing scorer measured it. Null A was **not** re-drawn (its construction refits), so
   +0.056 prices the sampling of genomes and not of the permutation, and could be overstated by up to that 0.013.
2. **Read the block on the metric it was re-based onto.** "Secretion beats neither null" survived four handovers
   because the retired AUC was still being quoted; on the mean-`P` statistic, and on the same genome bootstrap, both
   statistics agree the block clears null A.
3. **Two incomplete evidence routes for one reaction should be unioned, not ranked.** DIAMOND 7/10 observed vs 3/8
   unlisted (p = 0.18), FeFe profile 5/10 vs 3/8 (p = 0.48), union **10/10 vs 3/8 (p = 0.0065)**. Neither alone
   would have been adopted.
4. **A single-EC KO set is still not reaction-specific.** EC 1.12.7.2 spans FeFe and membrane-bound NiFe
   hydrogenases; all six of its KOs calibrate to **0.500** on the curated truth -- reproducing the `ec-code` route's
   own number from a different direction -- and the FeFe-only split gives 0.667. The Mbh half puts *E. coli* above
   both curated positives. Split the subfamily, then calibrate.

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo). New this session:
`compare/{null_draws.py,run_null_draws.sh,null_draw_report.py}`, `prior22_nullBd{1..10}.tsv.gz` (22 MB) and
`vfa_posterior_nBd{1..10}.tsv` + 180 shards; `compare/{fefe_evidence.py,run_fefe_arm.sh,fefe_report.py}`,
`fefe_hydrogenase.tsv`, `prior22_fefe.tsv.gz`, `log/fefe/` (yardstick written before scoring + 72 logs),
`vfa_posterior_{fefe,ctl}_s{0,1}*.tsv`, `prior22_twin.tsv.gz`; `reference/hyd22/` (12 hydrogenase profiles, both
domtbls, 6 MB). Both universes are byte-identical to the previous handover. **Disk is at 20 GiB free** --
`prob_cur_0.5_twin/` (176 MB) is still the first thing to delete, since `twin_prior.py` plus the backup regenerates
it.

**Next, in the order I would take it.**

1. **Decide the FeFe promotion** (above). If promoted, the carbon guard is required, not optional.
2. **Succinate**, the one remaining product with observed misses at both seeds (*E. ramosum* 0.43/0.17, *C.
   perfringens* 0.77/0.27, *F. nucleatum* 0.37/0.60). It is not a one-lever product: 55 reactions make `succ_c`, the
   top eight are at 0.6-0.97 in nearly every genome, and the two discriminating ones are **transport**
   (`SUCFUMtpp` 0.64 observed vs 0.24 unlisted, `SUCCt2_3pp` 0.60 vs 0.17). Start by asking whether the misses are
   production- or export-limited before looking for a gene.
3. **Re-draw null A** (10 draws, as null B now has) if any future claim rests on real minus null A. It needs
   `shuffle_null.py`'s path with the live prior protected.
4. **The Sus 0.865 floor**, still assumed, still unchanged.

**Do not re-chase.** The monoderm twin move as an upward clip alone. A porin credit on `tex`. The 560-profile
search. Melibiose and L-rhamnose as rules. Xylan via a credited `XYLANabc`. An extracellular dextrin hydrolase for
*E. ramosum*. The Mbh (`K18016`/`K18017`) half of EC 1.12.7.2. Clipping *Roseburia*'s or *E. rectale*'s `FNRR3`
**down** because the FeFe profile disagrees with their DIAMOND hit -- the route is sufficient, not necessary, and
five of the ten observed producers score below its cut.

**Traps paid for this session.** `rtk grep` intercepted a pattern beginning with `[` and printed its own help, so a
"0 LP timeouts" read was really a mangled search -- check that a grep for a bracketed pattern actually searched.
And a 180-job scoring run saturated all 12 cores for 44 min: the second measurement was held until it finished
rather than run alongside it, which is why both have clean timings.

**Usefulness**: the weakest block's standing is corrected on its own adopted metric, the null it is measured against
now has a known draw-to-draw floor, and its worst product goes from 7 of 10 observed producers credited to 10 of
10 -- with the credit measured, reversible and still out of the live prior pending one decision.

### 2026-12-24 -- Succinate is export-limited in every network, and its export leans on a fumarate leak the suppression list missed

The previous handover named succinate the next product and said to **ask whether the misses are production- or
export-limited before looking for a gene**. Asked, and the answer removes the gene question entirely.

**1. Production is never the constraint. Not once in 1080 networks.** `succ_limit.py` re-samples each genome's
networks with the same prior, seed and sampler as `vfa_posterior.py` -- verified, `max |P_export - P_ctl| = 0.000`
over all 36 (genome, seed) cells, so this is a decomposition of the shipped number and not a new measurement -- then
asks each network two questions at the same growth threshold: can it reach `EX_succ_e`, and can it drain `succ_c`
through a free demand reaction. 18 genomes x 2 seeds x 30 networks:

| | observed producers (7) | unlisted (11) |
| --- | --- | --- |
| `P(can make succ_c)` | **1.000** | **1.000** |
| `P(can export)` = `P_succ` | 0.52-0.64 | 0.50-0.55 |
| export-limited share of networks | **0.357 / 0.476** (seeds 0/1) | 0.447 / 0.504 |
| production-limited share | **0.000** | **0.000** |

So all 55 succinate-producing reactions are irrelevant to the gap: the top eight being at 0.6-0.97 in nearly every
genome is sufficient, and `succ_c` is reachable in **every single network of every genome, archaea included**. The
previous handover's framing -- "55 reactions rather than one, a different and harder shape" -- is retracted: on the
only question that matters it is a *simpler* shape than H2, because one half of it is saturated.

**2. The single-reaction rescue is unanimous and it is the inner-membrane efflux step.** Of the failing networks,
switching on any one of `SUCCt`, `SUCCt1pp` or `SUCCt3pp` rescues **175 of 175** observed-producer failures and
314 of 314 unlisted ones. The first two are in `diffusion_evidence.py`'s suppression list at 0.02 by the charged-
anion argument, so `SUCCt3pp` (`h_p + succ_c --> h_c + succ_p`, prior **0.05-0.06** in all 22) is the only
unsuppressed one -- and it has no sequence evidence of any kind.

**3. The export that does succeed runs on `FUMt1pp`, and that reaction is the suppression list's own blind spot.**
Following the second-ranked rescue (`SUCFUMtpp`, the succinate/fumarate antiporter, prior 0.82-0.84 in the four
*Bacteroides* and 0.77 in *V. parvula*) shows the antiporter is **present in 250 of 300 Bacteroidales networks and
exporting in 181 of them** -- it is the working route. But an antiporter needs fumarate coming back, and in
**69 of 69** networks where it was present and still could not export, the fix was a free `fum_p` supply, with
`FUMt1pp` (`fum_p <=> fum_c`) rescuing all 69 alone. Closing it on the networks that *do* export
(`succ_leak.py`, re-using the saved network matrices, no resampling):

| | networks | exporting | export survives closing `FUMt1pp` |
| --- | --- | --- | --- |
| 5 Bacteroidales | 300 | 196 | **108 (55%)** |
| *V. parvula* | 60 | 49 | 45 (92%) |

**88 of 196 Bacteroidales exports depend on it.** And `FUMt1pp` is the fumarate **dianion** (charge -2, confirmed in
the universe) crossing the inner membrane unaided, with `dmd_bits` 0, `pf_score` 0 and no GPR anywhere -- i.e.
*exactly* the class the 2026-12-20 diffusion work suppressed to 0.02 as "a charge translocation [that] cannot be
unaided". Its own prior is **0.45-0.62**, 25x its suppressed siblings, because `CHARGED` is a hand-written list of
six names -- `ACtr`, `PPAtr`, `LACLt2`, `SUCCt`, `FORt`, `SUCCt1pp` -- drawn up while looking at the VFAs.
Succinate's uniports are on it; fumarate's, which succinate's own antiporter needs, is not.

**The class is ~14 reactions wide, not 6.** Scanning both universes for single-species two-compartment uniports of a
charged metabolite with no sequence evidence: 270 exist, 33 sit at median `p_cur >= 0.3`, and dropping the `*tex`
rows (outer-membrane porin diffusion, which this file credits deliberately and separately) leaves about **14
inner-membrane ones at 0.31-0.89** -- `NH4tpp` 0.89, `TCYNTtpp` 0.73, `CD2tpp` 0.69, `BZt` 0.62, `PPAP_Et` 0.57,
`FUMt1pp` 0.53, `ARBT6Pt` 0.51, then `ASO4t`, `PIMEtr`, `SELTt`, `THMtrbc`, `ASPtpp`, `NMNP`, `MNL1P_Et`. Some of
those have real families behind them (Amt for ammonium is a genuine transporter, so `NH4tpp` is not obviously
wrong); the point is that **which ones got suppressed was decided by what the author was reading that week, not by
the chemistry the argument is made of.**

**4. So there is a gene signal and it is useless, for the fifth time in this thread.** One hmmsearch of nine
C4-dicarboxylate transporter KOfam profiles against the 22 proteomes (`reference/succ22/`, 6 s) gives, at the FeFe
arm's `rel >= 0.6` cut:

| rule | observed | unlisted | p |
| --- | --- | --- | --- |
| **DcuA `K07791` / DcuB `K07792` / SucE `K07085`** (each, identically) | **5/7** | **1/11** | **0.0128** |
| any of the six exporter KOs | 5/7 | 3/11 | 0.0882 |
| `SUCFUMtpp` prior >= 0.5 (the existing homology route) | 5/7 | 1/11 | 0.0128 |

The rule passes tests 1-3 of the yardstick on the gene side and **fails the only test that matters**: the five
observed producers it fires on are the four *Bacteroides* plus *P. merdae*, which already read `P_succ`
**0.48-0.75**, and the two it misses -- *E. ramosum* **0.30** and *C. perfringens* **0.52**, the actual misses --
have `0.00` on every exporter KO. The rule is **identical in coverage to the `SUCFUMtpp` prior the model already
has** (same 5 genomes, same single unlisted hit, *V. parvula*, which carries the full Dcu set and is a genuine
succinate producer not on the NJC19 list). Fifth instance of
[[read-the-prior-before-adopting-a-rule]]: a validated rule whose cells are already open.

**Recommendation, and it is a suppression rather than a credit.** The honest edit here lowers `P_succ` instead of
raising it -- adding `FUMt1pp` (and the other fumarate uniports `FUMtr`/`FUMt3`, already at 0.03-0.08, so inert) to
`CHARGED` would remove the leak that 45% of Bacteroidales exports run on. **Not applied**: it is a downward move on
the live prior while two other decisions are pending, and it would make the block's weakest product weaker on
paper while making the model more correct. The two weak genomes would then need `SUCCt3pp` or `SUCCt2_3pp` credited
on evidence that does not exist for either.

**Not done.** The suppression's effect on the carbon block is unmeasured (fumarate and malate are C4 probes, so
unlike the twin patch this one *can* move block b+d, and `MALtex` 0.41 is in the same scanned class). The other 13
reactions were not individually adjudicated. And the DcuAB signal is confounded with clade -- all five firing
genomes are Bacteroidales, so the matched-ruler test this file requires (`compare/tier2_matched.py`) was not run,
which is a second reason the rule is not adopted.

**On disk**: `succ_limit.py` + `run_succ_limit.sh` (36 jobs, 4.6 min, 0 timeouts), `succ_report.py`, `succ_fum.py`
(12 jobs, 1.9 min; saves the network matrices to `succ_fum/*.npz` so later questions cost no resampling),
`succ_leak.py` (15 s over the saved matrices), `succ_kofam.py`, `reference/succ22/` (9 profiles, domtbl, ~1 MB),
`log/succ/yardstick.txt` written before the search. The live prior, both nulls and all 22 drafts are untouched.

**Usefulness**: the last unexplained product in the secretion block is explained without a patch -- every succinate
miss is one missing efflux step, not a missing pathway -- and the audit turns up a leak in the live prior's own
diffusion argument, which is the kind of error that inflates a capability without ever looking like a credit.

### 2026-12-24 -- Both promoted: the FeFe credit and the fumarate suppression, and the leak was holding up succinate's apparent skill

Both edits from the entries above are in the live prior (md5 **`6f9e49cc...`**; the pre-both file is
`prior22_pre_fefe.tsv.gz`, md5 `9884371e...`). Applied in that order, then one draft rebuild and one carbon guard
over the combined change -- attribution is only needed if the guard moves, and it does not.

**What changed.** The FeFe credit is 3 rows, all upward, all `R_FNRR3`, in *V. parvula* / *C. aerofaciens* /
*D. formicigenerans* (0.091-0.118 -> 0.667). The suppression is 64 rows over 22 genomes and 3 reactions --
`FUMt1pp`, `FUMtr`, `FUMt3` (`FUMt3pp` does not exist in either universe) -- clipped to 0.02, median 0.054 ->
0.020. The suppression went into **both shuffled nulls** as `diffusion_evidence.py` requires, being one
reaction-level chemical fact and genome-invariant; the FeFe credit stays **out** of them. The live prior now
carries four gene patches (kofam, kofam2, Sus, FeFe) plus the charge/electron/diffusion universe work.

**Growth: 22/22**, every genome above its 10% threshold at every prior cut (`log/growth_fefefum_{bacteria,archaea}.txt`).
Drafts rebuilt, 66 jobs, 0 failures, 22/22 in each of the three arms (`prob_{cur,with,no}_0.5_fefefum/`).

**The carbon guard passes, and it had to be run** -- all three FeFe genomes carry block b/d probes, and the
fumarate clip touches all 22, so the guard is over **every one of the 15 probe-carrying genomes**, not the twin
run's 8 monoderms. 90 jobs, 42 min, 0 failures, paired per (genome, metabolite, direction, seed) at seeds 0/1/2:

| | cells | up | down | unmoved | mean delta | sign p |
| --- | --- | --- | --- | --- | --- | --- |
| capability | 519 | 3 | **0** | 516 | +0.0002 | 0.25 |
| benefit | 468 | 4 | 12 | 452 | -0.0013 | 0.077 |

Every moved cell is 0.033-0.100, i.e. at or below the recorded per-genome seed floor (p90 ~0.10), and mean `P` by
observed is unchanged to 3 dp in both probes (capability 0.7495 -> 0.7498 observed, 0.4359 -> 0.4360 unlisted). The
benefit tilt is mostly nitrate in the two FeFe genomes (`D. formicigenerans` -0.100, *V. parvula* -0.078), which is
the ferredoxin route the guard exists to catch, and it is **not a discrimination change**: observed -0.047 against
unlisted -0.033. Block b+d stands.

**Block a, promoted arm against the matched control** (18 genomes, 73 observed pairs, seeds 0/1, control =
`prior22_pre_fefe` at the same seeds and sampler state):

| | seed 0 ctl -> ff | seed 1 ctl -> ff |
| --- | --- | --- |
| H2 recall at `P>=0.5` | **6/10 -> 9/10** | **5/10 -> 8/10** |
| H2 median `P` on observed | 0.53 -> 0.65 | 0.55 -> 0.68 |
| **succinate median on observed** | **0.70 -> 0.37** | **0.60 -> 0.30** |
| succinate cells moved | **16 down / 0 up** of 18 | 13 down / 0 up |
| overall block a recall | 0.918 -> 0.918 | 0.904 -> 0.890 |
| rate on unlisted | 0.775 -> **0.719** | 0.764 -> 0.753 |
| p against the permutation null | 0.0088 -> **0.0008** | 0.0217 -> 0.0437 |
| every other product's observed median | unchanged to 2 dp | unchanged to 2 dp |

The FeFe half reproduces its arm exactly (+0.300 to +0.533 on the three moved genomes). Acetate, propionate,
butyrate, both lactates, formate and ethanol do not move at all, so the suppression is confined to succinate as the
mechanism predicted.

**The result worth carrying: the leak was holding up succinate's apparent discrimination, not just its level.**
Before, succinate read observed 0.70 against unlisted 0.50, a +0.20 separation; after, **0.37 against 0.43, which
is inverted**. The four *Bacteroides* plus *P. merdae* fall hardest (0.80 -> 0.37, 0.73 -> 0.37, 0.70 -> 0.47) --
precisely the genomes that carry the succinate/fumarate antiporter and were therefore the ones using `FUMt1pp` as
its return leg. So the block's skill on this product was partly **the right genomes being right for the wrong
reason**: a dianion crossing the inner membrane unaided, which the project's own 2026-12-20 argument forbids. A
model correction can lower a validation statistic, and this one does; the alternative was to keep a credit the
chemistry does not support because it flattered the number.

Overall block a survives it (recall 0.918 / 0.890, and p against the null *improves* at seed 0 because the unlisted
rate falls further than the observed one), so the promotion is not paid for in the block's standing -- only in
succinate's, and only because that standing was partly unearned.

**No real-minus-null number is quoted for the promoted prior.** Both nulls carry the fumarate clip but were not
re-scored, and after
[[one-null-draw-is-not-a-null]] a single re-scored permutation would not be worth much anyway; the standing
`+0.056 [+0.020, +0.095]` against null A belongs to the pre-promotion prior. Re-stating it needs the null
posteriors re-run -- 44 jobs for the shipped pair, or the 10-draw treatment.

**On disk** (new): `prior22_pre_fefe.tsv.gz` and `prior22{,_nullA,_nullB}_pre_fum.tsv.gz` (backups),
`prob_{cur,with,no}_0.5_fefefum/` (530 MB), `run_fefefum_score.sh` + `ff_report.py` + `ff_score_runs/` + 90
`carbon_score_ffrun_*.tsv`, `run_ff_arm.sh` + `ff_arm_report.py` + 36 `vfa_posterior_ff_s*` shards,
`log/{growth_fefefum_*,ff,ff_score.log,rebuild_fefefum.log}`. `vfa_posterior.tsv` is **refreshed** to the promoted
prior at seed 0 (all 22 genomes; the previous table is `vfa_posterior_pre_fefefum.tsv`), moving `P_succ` -0.127 and
`P_h2` +0.059 on average. `diffusion_evidence.py`'s `CHARGED` list gained the three fumarate reactions with the
reason in a comment. **Disk is at 20 GiB free**; `prob_cur_0.5_twin/` (176 MB) is still the regenerable one, and
`prob_*_0.5_fefefum/` is now the second-largest removable set.

**Usefulness**: the live prior answers "who can dispose of H2" for 10 of 10 observed producers instead of 7, and it
no longer exports succinate through a channel that cannot exist -- so both halves of the cross-feeding question
this panel is for are now answered on evidence the chemistry supports, with the cost of the second half measured
rather than hidden.

### 2026-12-24 -- Handover: both decisions are promoted and guarded, succinate is closed, and there is no open decision

Read this, then the three entries above it (the promotion, the succinate diagnosis, the FeFe arm). Everything below
the previous handover ("the twin patch is reverted, block a beats its null, and the FeFe credit is measured and
awaiting a decision") is history. **Gene co-location and Stage B stay retired.**

**Nothing is awaiting a decision.** Both of the last handover's open items are promoted, guarded and logged.

**The live prior is `6f9e49cc...`.** Backups: `prior22_pre_fefe.tsv.gz` (`9884371e...`, the state the last
handover shipped) and `prior22{,_nullA,_nullB}_pre_fum.tsv.gz`. It carries four gene patches -- kofam, kofam2,
Sus, **FeFe** -- plus the charge/electron/diffusion universe work and now the **fumarate suppression**. Drafts are
`prob_{cur,with,no}_0.5_fefefum/`; `vfa_posterior.tsv` is refreshed to it at seed 0.

**Where the thread stands.**

| item | outcome |
| --- | --- |
| the FeFe credit for `FNRR3` | **promoted.** 3 rows up, out of both nulls. H2 recall 6/10 -> 9/10 and 5/10 -> 8/10 |
| the fumarate suppression | **promoted.** 64 rows clipped to 0.02, **in** both nulls (genome-invariant chemistry). Succinate 0.70 -> 0.37 on observed, 16 of 18 cells down |
| growth and the carbon guard | **both pass.** 22/22 grow; 90-job guard over all 15 probe-carrying genomes is inert (capability 3 up / 0 down of 519, benefit 4/12 of 468, every move <= the 0.10 seed floor) |
| succinate as a gene question | **closed without a patch.** Production is never the limit; the gene signal is real and already covered by the prior |
| block a overall | recall 0.918 / 0.890, null p **0.0088 -> 0.0008** at seed 0. Its standing against the nulls is **unrestated** -- see below |
| the Sus 0.865 floor | **untouched**, unchanged for six handovers |

**The three results worth carrying.**

1. **A correction can lower the metric, and that is not a reason to withhold it.** The fumarate clip inverted
   succinate's discrimination -- observed-minus-unlisted **+0.20 -> -0.06** -- because the antiporter-carrying
   *Bacteroides* were exactly the genomes using `FUMt1pp` as the return leg. The block's apparent skill on that
   product was partly the artefact. Check whether a removed mechanism was load-bearing for the *discrimination*
   and not just the level; if the cells it moves are the observed positives, the skill was unearned.
2. **A named list cannot cover a class.** `CHARGED` was six hand-picked carboxylate uniports and the rule's actual
   predicate -- charged single-species uniport, no sequence evidence -- matches ~14 inner-membrane reactions at
   p >= 0.3. Enumerate a rule's property over the universe and compare it with the names listed. No solves.
3. **Ask which half is limiting before looking for a gene.** Succinate looked like the hard product (55 producing
   reactions against H2's one) and was the easy one: `P(can make succ_c)` = **1.000** in all 1080 networks, so
   every miss is one efflux step. The decomposition cost 36 jobs of a scorer that already existed, and it is the
   reason no reference data was bought for it.

**State on disk** (all under `~/Documents/surrogate-mgems_runs/`, outside the repo). New this session:
`compare/{succ_limit.py,run_succ_limit.sh,succ_report.py,succ_fum.py,succ_leak.py,succ_kofam.py}` with
`succ_limit/` (36 json), `succ_fum/` (12 json + 12 npz network matrices + `leak.txt`) and
`reference/succ22/` (9 KOfam profiles + domtbl, ~1 MB); `compare/{run_fefefum_score.sh,ff_report.py}` +
`ff_score_runs/` + 90 `carbon_score_ffrun_*.tsv`; `compare/{run_ff_arm.sh,ff_arm_report.py}` + 36
`vfa_posterior_ff_s*` shards; `vfa_posterior_pre_fefefum.tsv`; `prob_*_0.5_fefefum/` (530 MB);
`log/{succ,ff,growth_fefefum_*,ff_score.log,ff_arm.log,rebuild_fefefum.log}`. In the repo,
`diffusion_evidence.py`'s `CHARGED` gained the three fumarate reactions with the reason in a comment. Both
universes are byte-identical to the previous handover. **Disk is at 20 GiB free** -- `prob_cur_0.5_twin/`
(176 MB) is still the first regenerable thing to delete, and `prob_*_0.5_fefefum/` (530 MB) is the second-largest
removable set now that its measurement is logged.

**Next, in the order I would take it.**

1. **Re-score both nulls on the promoted prior** (44 jobs) if any claim needs a real-minus-null number. They carry
   the fumarate clip but were not re-run, so `+0.056 [+0.020, +0.095]` against null A belongs to the
   *pre-promotion* prior and should not be quoted for this one. After [[one-null-draw-is-not-a-null]] the
   10-draw treatment is the honest version, and null A's needs `shuffle_null.py`'s refit path with the live prior
   protected.
2. **Adjudicate the rest of the evidence-free uniport class** -- 14 inner-membrane reactions at p 0.31-0.89,
   `NH4tpp` 0.89, `TCYNTtpp` 0.73, `CD2tpp` 0.69, `BZt` 0.62, `PPAP_Et` 0.57, `ARBT6Pt` 0.51, then `ASO4t`,
   `PIMEtr`, `SELTt`, `THMtrbc`, `ASPtpp`, `NMNP`, `MNL1P_Et`. Some have real families (Amt for ammonium), so
   this is one-by-one chemistry, not a sweep. `MALtex` 0.41 and the other `*tex` rows are **not** in scope: outer-
   membrane porin diffusion is credited deliberately.
3. **The Sus 0.865 floor**, still assumed, still unchanged.
4. **Block a has no product with observed misses at both seeds** after this session, so the next question for it
   is the nulls (item 1) rather than another product.

**Do not re-chase.** A succinate exporter gene -- DcuA/DcuB/SucE is real (5/7 vs 1/11, p = 0.0128), fires only on
genomes already at 0.48-0.75, and is identical in coverage to the `SUCFUMtpp` prior. `SUCCt3pp` or `SUCCt2_3pp`
credited on evidence that does not exist. The monoderm twin move as an upward clip alone. A porin credit on `tex`.
The 560-profile search. Melibiose and L-rhamnose as rules. Xylan via a credited `XYLANabc`. An extracellular
dextrin hydrolase for *E. ramosum*. The Mbh half of EC 1.12.7.2. Clipping *Roseburia*'s or *E. rectale*'s `FNRR3`
down because the FeFe profile disagrees with their DIAMOND hit.

**Traps paid for this session.** `genome_growth.py` takes its domain as `sys.argv[1]`, not an env var, so a run
with `DOM=` set exits silently having checked nothing -- the first growth gate read as 0 ok / 0 FAILS and looked
like a pass. And the two scoring runs were deliberately **serialised** rather than overlapped, per the previous
handover's own core-saturation note; `succ_fum.py` saves its network matrices to npz so `succ_leak.py` answered a
follow-up question in 15 s instead of resampling.

**Usefulness**: the live prior now answers both halves of this panel's cross-feeding question on evidence the
chemistry supports -- H2 disposal for 10 of 10 observed producers, and succinate export without a channel that
cannot exist -- and the one remaining instrument question (what the block's standing is against a null that shares
its corrections) is a 44-job re-run rather than new research.

### 2026-12-24 -- The nulls are re-scored on the promoted prior: block a beats both at ten draws each, and half the gap is butyrate

Item 1 of the handover above, done at ten draws per null rather than one. `null_draws_a.py` permutes the evidence
features within each genome and re-applies the fitted model, which is what `shuffle_null.py` does, but executes only
the data-prep half of `prior22.py`, so the live prior cannot be rewritten (md5 `6f9e49cc...` before and after).
Replaying the shipped null A's seed reproduces it to **1e-16** over 128 266 rows. The null B draws are the earlier ten
with the fumarate clip applied. 396 jobs (22 arms x 18 genomes, seed 0, 30 samples), 0 failures.

| | skill (mean `P` on observed minus permuted) | real minus it |
| --- | --- | --- |
| real, promoted prior | **+0.064** (p < 0.0001; was +0.066 before promotion) | |
| null A, ten draws | mean +0.012, sd 0.010, range 0.000 to +0.032 | **+0.052 [+0.019, +0.087]** |
| null B, ten draws | mean +0.005, sd 0.012, range -0.015 to +0.020 | **+0.059 [+0.019, +0.101]** |
| null A, shipped draw | +0.011 | +0.053 [+0.018, +0.093], genomes only |
| null B, shipped draw | +0.048 | +0.016 [-0.027, +0.059], genomes only |

The ten-draw intervals resample genomes **and** draws. No draw of either null reaches the real arm (0 of 10, so
p <= 0.091 by count, the floor at ten draws).

1. **The open caveat on null A is closed.** Its shipped draw is mid-pack (above 5 of 10), so the published +0.056 was
   not inflated by a lucky permutation. Null B's shipped draw is above **all ten** again and should not be used alone.
2. **About half the gap is butyrate.** Dropping its 5 observed pairs of 73 leaves **+0.025 [-0.001, +0.057]** against
   null A and **+0.030 [-0.003, +0.068]** against null B: still above all ten draws, but both intervals touch zero.
   Butyrate alone is +0.42 / +0.46. Dropping any other single product, or any single genome (+0.043 to +0.060 against
   null A), changes nothing. So the supported claim is "the evidence identifies the butyrate producers, and probably
   helps slightly elsewhere", not "it helps on secretion generally". The real arm's `BUTCT` evidence comes from
   `reference_evidence.py`, which the nulls do not get; how much of the butyrate gap is that one credit was not measured.
3. **Succinate now sits below both nulls** (-0.10 / -0.06), consistent with the inversion the promotion entry recorded.
4. **Null A's own skill is slightly positive** (+0.012, 2 of 10 draws at p < 0.05), so permuting evidence within a
   genome leaves a little genome-level signal. Compare against its draws, not against zero.

**Found on the way: the live prior could not have been rebuilt.** `prior22.py` and eight other scripts read
`/tmp/gpr3.tsv`, which had been cleaned up. It is three columns of `all_databases_gpr.csv.gz`; the rebuilt table
matches the stored provenance features on **all 6354** reference reactions (the 6355th, `MVHHDR`, was added by hand).
Now `pfam_evidence/gpr3.tsv.gz`, with all nine scripts repointed. The fit needs `~/miniforge3/bin/python`; the repo
venv has no numpyro.

**On disk**: `null_draws_a.py`, `run_null_draws_f.sh` (resumable), `null_draw_report_f.py`, `null_draw_loo.py`,
`prior22_n{A,B}f{1..10}.tsv.gz`, `vfa_posterior_F*` and `log/null_draws_f/`.

**Next**: the evidence-free uniport class (item 2 of the handover above), starting with `NH4tpp`.

**Usefulness**: a secretion claim for this panel can now be quoted against a null with a measured spread, and it says
where to trust the posterior's cross-feeding calls: butyrate on evidence; for every other product
the evidence's contribution is not separately established (H2 is +0.09, untested on its own).

### 2026-12-24 -- The butyrate gap is not the hand-added BUTCT credit: removing it leaves both nulls beaten

The previous entry left open how much of the butyrate gap is `reference_evidence.py`'s `BUTCT` credit, which the nulls
do not get. The credit touches two scored genomes, `ABYJ02` and `GCA_000209935.1` (`P` 0.21 / 0.18 -> 0.99), both listed
producers. Tested in both directions, 23 jobs, 0 failures; every other genome's prior is unchanged and its shard reused.
The control (live prior re-run on one genome) reproduces the shipped row exactly.

| comparison (ten draws, genomes and draws resampled) | all products | butyrate alone (5 pairs) |
| --- | --- | --- |
| as shipped, minus null A | +0.052 [+0.021, +0.087] | +0.419 [+0.265, +0.578] |
| **credit removed from real**, minus null A | **+0.041 [+0.008, +0.078]** | +0.245 [+0.028, +0.502] |
| credit removed from real, minus null B | +0.048 [+0.010, +0.087] | +0.283 [+0.070, +0.561] |
| credit given to null A too | +0.049 [+0.017, +0.083] | +0.390 [+0.245, +0.537] |

1. **The block's standing does not rest on the credit.** It is worth about 0.011 of the 0.052 overall and about 0.17 of
   the 0.42 on butyrate. Without it both gaps still exclude zero and no draw reaches the real arm, on either column.
2. **The credit works only with the rest of the route in place.** `P(butyrate)` on the two genomes is 1.00 / 0.90 live,
   0.37 / 0.33 with the credit removed, and 0.37 / 0.27 when null A is given the credit but keeps shuffled evidence
   (null A alone: 0.24 / 0.20). Neither half makes butyrate by itself, so the skill is the whole pathway's evidence.
3. **Limits.** Five observed pairs, seed 0, and the other three producers (0.80-0.83) carry the credit-free gap. The
   previous entry's caveat is unchanged: outside butyrate the evidence's contribution is not established.

**On disk**: `butct_arms.py`, `run_butct_arms.sh`, `butct_report.py`, `prior22_{noBUTCT,nAc1..10}.tsv.gz`, `log/butct/`.

**Usefulness**: the butyrate cross-feeding call can be described as annotation-supported rather than hand-credited, and a
single-step credit is shown to need the rest of its route before it moves a phenotype.

### 2026-12-24 -- The evidence-free uniport class: 19 reactions, three load-bearing, and no patch recommended

Item 2 of the 2026-12-24 handover. `uniport_class.py` lists every charged single-species uniport that is not
outer-membrane; **19** have no DIAMOND or Pfam hit in any genome and reach P >= 0.3. Each was closed alone, and all
together, in the 22 drafts (`uniport_ko.py`: growth, and maximum export of the nine scored products at >= 10% growth).
Only **12** are in any draft, and only **three** change anything.

| reaction | effect of closing it | verdict |
| --- | --- | --- |
| `NH4tpp` | 7 drafts lose growth (up to -56%, `CR626927.1`) and/or product export | **keep.** Those 7 are exactly the genomes with no Amt (PF00909) hit, i.e. the ones where `NH4t` is low (0.16-0.24). NH3 crosses unaided at millimolar ammonium, so the prior supplies the diffusion route where the channel is absent |
| `NMNP` | `CP009913.1` and `GCA_000164675.2` stop growing | **keep.** Both carry the PnuC family (PF04973). Any one niacin-type uptake rescues them (`NCAMUP`, `NACt`), so the need is a pyridine source |
| `BZt` | both archaeal drafts stop growing | **keep.** Benzoic acid is a lipophilic weak acid. The draft uses it at a flux of 1e-5 to make benzoyl-CoA, and no neighbouring reaction replaces it |
| the other nine present | none, alone or with the rest | inert |
| `MNL1P_Et`, `ASPtpp`, `TYMte`, `COAt`, `RHA40tpp`, `COBALT2tpp`, `MG2tpp` | in no draft | inert |

1. **"No gene evidence" was not "no mechanism".** The three that matter each have one, which is the opposite of
   fumarate's `FUMt1pp`. Clipping the class as a sweep would have cut growth in the seven Amt-free genomes and killed
   four drafts.
2. **Why `NH4tpp` stays a uniport.** Writing NH3 diffusion exactly (NH4+ in, H+ out) beside the electrogenic `NH4t`
   would let the pair pump protons for free, so the uniport is the safer approximation.
3. **Five are fictions on chemistry**: `PPAP_Et`, `ARBT6Pt`, `MNL1P_Et`, `DRU1Ptex` and `COAt` move phosphorylated
   intermediates or CoA through a membrane with no protein. They are also inert here, so clipping them would mean a new
   prior, both nulls and a full guard for no expected change. **Not applied**; add them to `CHARGED` with the next prior
   edit that has to pay for a guard anyway.

**Limits.** Drafts, not sampled networks, and one medium: a sampled network that lacks the usual route could still use
one of the inert reactions. `FUMt1pp` was found in sampled networks, so this check is weaker than the one that found it.

**Seen in passing, not followed up**: both `NMNP`-dependent drafts make NAD by running `NADDPp_1`, an NAD
pyrophosphatase, backwards (AMP + NMN -> NAD, no ATP). Checked in the next entry: it
hides nothing.

**On disk**: `uniport_{class,alt,ko,why}.py`, `uniport_class.tsv`, `log/uniport/`. The live prior is untouched.

**Usefulness**: closes the class without a patch, and shows the ammonium route is right for a checkable reason in all
22 genomes.

### 2026-12-24 -- `NADDPp_1` is harmless, and the same scan finds `PEPA`: a protease hit that lets *E. lenta* grow on maltose

**`NADDPp_1` hides nothing.** It is in 15 of 22 drafts, reversible. Closing the synthesis direction leaves growth and
all nine scored exports unchanged in all 15 (`naddp_check.py`), because each also has `NMNAT`, which makes NAD from NMN
at the cost of an ATP. The suspicion in the previous entry is withdrawn.

**`PEPA` is wrong.** `naddp_class.py` lists hydrolyses the universe allows to run towards phosphate-bond synthesis with
no energy carrier: 9 in bacteria, 4 in archaea, most at P <= 0.16. `PEPA` (median P 0.60) can run **only** that way:
`malt_c + pi_c --> h2o_c + malt6p_c`, a maltose phosphorylation with no ATP or PEP.

1. **The evidence belongs to another protein.** Its only reference gene is `Rv0125` in one model (iEK1008), a serine
   protease. 19 of 22 genomes hit it at **26-35% identity**, with no Pfam support, and read P = 0.51-0.67. The one
   bacterium with no hit reads 0.08, and both nulls have a median of 0.10.
2. **Two drafts use it** (`freephos_check.py`; the other 17 that carry it are unchanged):

| draft | growth, medium | growth with maltose raised to 10 |
| --- | --- | --- |
| *E. lenta* `CP001726.1` | 0.522 -> 0.469 without `PEPA` | **0.999 -> 0.469** |
| *B. uniformis* `FNPN01` | 0.233 -> 0.221 | 0.729 -> 0.612 |

   Without `PEPA` the *E. lenta* draft gets nothing from the added maltose.
3. **It reaches a scored cell.** *E. lenta* on maltose is an observed **negative** and currently reads capability
   **0.733**, benefit 0.67-0.73. *B. uniformis* on maltose is an observed positive at 0.87-0.93 and keeps another route.

**Proposed, not applied**: clip `PEPA` to 0.02 in the live prior and in both nulls (a reaction-level fact, the same in
every genome), together with the five phosphate/CoA uniport fictions, so one guard pays for all six. Expected before
running: the *E. lenta* maltose cell falls, *B. uniformis* stays positive, growth 22/22. `PTHRP` (P 0.91, reversible)
changes nothing in the 14 drafts that have it and is left alone.

**Limits.** Draft-level effects. How far 0.733 falls in sampled networks is not measured, and *E. lenta* may have a
second maltose route there.

**On disk**: `naddp_{check,class}.py`, `freephos_check.py`, `log/naddp/`. The live prior is untouched.

**Usefulness**: a false carbon-use call traced to one mis-assigned gene, and a scan that finds reactions which
phosphorylate for free.

### 2026-12-24 -- The six-reaction clip fails two of its own checks and is reverted; what it did move is false mannitol uptake

`PEPA` and the five phosphate/CoA uniports were clipped to 0.02 in the live prior and both nulls, then guarded. The
criteria were written into `pepa_report.py` before the run. **Two failed, so the previous prior is restored**
(`6f9e49cc...`, both nulls, and `diffusion_evidence.py`). The edited set is kept as `prior22{,_nullA,_nullB}_pepa.tsv.gz`
(live arm `73d1cb40...`) and `diffusion_evidence_pepa.py`. 87 jobs, 0 failures; both controls reproduce exactly.

| check | result | |
| --- | --- | --- |
| growth 22/22 | unchanged at every prior cut | pass |
| *B. uniformis* maltose stays >= 0.5 | 0.933 / 0.900 / 0.867, unmoved | pass |
| *E. lenta* maltose falls | 0.733 / 0.733 / 0.733 -> 0.733 / 0.733 / **0.700** | **fail** (one network in 90) |
| nothing else moves > 0.10 | six genomes' mannitol capability falls 0.11-0.26 | **fail**, in the right direction |

| | cells | up | down | observed positives | observed negatives |
| --- | --- | --- | --- | --- | --- |
| carbon capability | 519 | 0 | 28 | 0.7498 -> 0.7496 | 0.4360 -> **0.4240** |
| carbon benefit | 468 | 0 | 4 | 0.7111 -> 0.7109 | 0.3849 -> 0.3845 |
| secretion | 324 | 1 cell moved, by 0.10 | | recall 0.918 / 0.890, unchanged | |

1. **The *E. lenta* prediction was wrong because a draft is one network.** `PEPA` was that draft's only maltose route.
   Across sampled networks others replace it: the importer `MALTabc` is at 0.89 (43% identity), and `MTI`, `MLTG1`,
   `AMALT1-4`, `MALTpts` and `MALT` sit at 0.26-0.45 **with no gene hit**. The false positive is an importer plus many
   weak routes, not one bad reaction. The previous entry's headline, that `PEPA` lets *E. lenta* use maltose, holds for
   the draft only.
2. **`MNL1P_Et` was not inert.** The uniport entry called it so because no draft contains it. In sampled networks
   mannitol enters by its PTS (`MNLpts`, 0.97 in *C. perfringens*) and leaves again as mannitol-1-phosphate through this
   uniport, which the capability probe counts as uptake. All eight scored mannitol cells are observed negatives and all
   eight fall (e.g. *C. perfringens* 0.445 -> 0.189). Benefit does not move, as expected for a futile route. No scored
   genome is an observed mannitol user, so a cost to true positives is untested.
3. **A draft knockout cannot show that a reaction is inert.** Both errors come from reading one network as 30. The
   other "inert" verdicts in the uniport entry carry the same doubt.

**Open decision.** On its merits the clip still looks right: 32 carbon cells down, 0 up, and the only observed positive
to move does so by one network. But that is a judgement made after seeing the result, so it is not applied.

**On disk**: `run_pepa_guard.sh`, `pepa_report.py`, `log/pepa/`, `carbon_score_pepa_*`, `vfa_posterior_pepa_*`,
`prob_{cur,with,no}_0.5_pepa/` (about 530 MB, unpromoted, removable if the clip is declined).

**Usefulness**: names a false mannitol route in all eight scored genomes, and shows that a prediction about sampled networks has to
be tested on sampled networks.

### 2026-12-24 -- The six-reaction clip is promoted on the user's decision

The user chose to apply it after seeing the two failed checks above. **Live prior `73d1cb40...`**, both nulls and
`diffusion_evidence.py` updated; the previous set is `prior22{,_nullA,_nullB}_pre_pepa.tsv.gz` (`6f9e49cc...`). Drafts are
`prob_{cur,with,no}_0.5_pepa/`; `vfa_posterior.tsv` is refreshed at seed 0 (previous: `vfa_posterior_pre_pepa.tsv`).
`run_fefefum_score.sh`, `run_ff_arm.sh` and `butct_arms.py` now read the pre-clip prior, so those results stay reproducible.

**Standing caveats.** The guard's two failures stand as recorded. The ten-draw null comparison (+0.052 / +0.059) was
scored before the clip: the real arm's skill is unchanged at seed 0, but the null draws have not been re-scored. *E. lenta*
on maltose is still a false positive at about 0.72, carried by the importer and the ungrounded `AMALT*`/`MTI`/`MLTG1` routes.

### 2026-12-24 -- *E. lenta* on maltose: many weak routes in parallel, one of them a single enzyme drawn four times

Tested in sampled networks this time (`malt_arms.py`, ten arms x seeds 0/1/2, 30 networks each, 30 jobs, 0 failures). The control
equals the guard run in all 9 shared cells. The live prior was not written. *E. lenta* has a gene for the importer
(`MALTabc`, P 0.89) and **no gene hit for any enzyme that breaks maltose down**.

| closed in *E. lenta* | maltose capability | benefit |
| --- | --- | --- |
| nothing (control) | 0.72 | 0.70 |
| `MLTG1/2`; `MAK`+`MPL`+`MLTP1`; `MTI`; `MALTpts`; `MALT` (one group at a time) | 0.63-0.72 | 0.61-0.70 |
| **`AMALT1-4`** | **0.51** | 0.49 |
| all of the above except `MTI` | 0.23 | 0.21 |
| **all of the above** | **0.09** | 0.08 |
| the importer `MALTabc` alone | 0.21 | 0.20 |

1. **The call is a union of guesses.** Each route is at P 0.11-0.53 and none is decisive. Closing all of them removes the
   false positive, which is why closing `PEPA` alone did not.
2. **The largest part is one enzyme counted four times.** `AMALT1-4` are one amylomaltase acting on four chain lengths. At
   0.31-0.36 each, drawn independently, at least one is present in **0.80** of networks where a single draw would give
   about 0.33. In the 8 curated genomes the four are always present or absent together. Drawing them as one would put
   maltose at roughly 0.60 (arithmetic from the arms above, not measured), so this alone does not fix the cell.
3. **The individual values are not badly wrong, so clipping them is not supported.** For reactions with no gene hit and
   the family absent, the curated genomes contain them at 0.33 / 0.41 / 0.46 (200-300 / 300-400 / >400 reference models)
   against a mean P of 0.44 / 0.52 / 0.54 in ours: somewhat high, not fictional.
4. **Reach.** Gene-less `AMALT1-4` occurs only in *E. lenta*, *V. parvula* and the two archaea, so this maltose error is
   local. The mechanism is wider: phospholipid reactions (`PGPP*`, `PAPA*`, `CLPNS*`) share one gene set in the same way.

**How this fits the earlier "correlated sampling would not help".** That was a route needing several steps **in series**,
where independence makes a pathway too rare. Here the routes are **in parallel**, where independence makes a capability
too common. The earlier result does not cover this case.

**Recommendation: no prior edit.** Clipping seven routes in one genome because its answer is known would be fitting the
validation set. The candidate general fix is to draw reactions with an identical gene set as one enzyme, which changes
the sampler and every score, so it needs a pilot and a decision first.

**On disk**: `malt_arms.py`, `log/malt/`, `carbon_score_malt_CP001726.1_*.tsv`.

**Usefulness**: explains a class of false positives (importer present, breakdown guessed) and separates calibrated
single-reaction uncertainty from the over-confidence that comes from drawing one enzyme several times.

### 2026-12-24 -- Grouping an enzyme's reactions: the pilot fails all three criteria, and strict gene-set identity missed the motivating case

`gibbs_networks(..., groups=)` draws reactions sharing a gene set as one unit at the mean of their `P`, so the prior becomes
"this enzyme is present" rather than one draw per reaction it catalyses. Off by default; with every reaction on its own the
chain is bit-identical to before (asserted in `tests/test_cfs_structure.py`). `gene_groups.py` builds the ids from the
reference GPR: **1677 groups over 11 533 reactions**, median size 3, and **a third of all uncertain cells** fall in one.
Pilot on 7 genomes x 3 seeds x 21 metabolites, criteria written to `log/group/criteria.txt` first.

| criterion | result | |
| --- | --- | --- |
| 1. *E. lenta* maltose falls >= 0.10 | 0.722 -> **0.733**; by seed 0.733 -> 0.600, 0.733 -> **0.833**, 0.700 -> **0.767** | **fail** |
| 2. no observed positive crosses below 0.5, mean over positives falls <= 0.05 | **10 positive cells cross below 0.5** (lactose in four genomes, raffinose, cellobiose); mean 0.745 -> 0.745 | **fail** |
| 3. separation does not fall | capability +0.354 -> +0.350, benefit +0.341 -> +0.332 | **fail**, just |

Aggregate: 131 cells up / 129 down of 333, mean +0.002. Every move is <= 0.17 and nearly all within the recorded 0.10 seed
floor. Grouping at the mean lifts a group's weak members and lowers its strong ones, and over a whole panel the two cancel.

1. **Strict gene-set identity is the wrong equivalence, and it broke on the motivating case.** `AMALT2/3/4` are grouped;
   **`AMALT1` is not**, because one reference model of 374 (iJN1463) lists one extra gene for it. So "one enzyme drawn four
   times" became "drawn twice", which is why maltose did not fall. A near-identity rule (say Jaccard >= 0.99) would fix
   that and make criterion 2 worse, since bigger groups are what drop the positives.
2. **The smoke test lied, and it was the same trap as the shuffled nulls.** Seed 0 alone showed maltose 0.733 -> 0.600 and
   read as the mechanism working; the other two seeds go **up**. One seed of a stochastic scorer is not a measurement, and
   this is now the third time in this thread that an n=1 reading pointed the wrong way.
3. **What it does not refute.** Overcounting is real: `AMALT1-4` are present or absent together in all 8 curated genomes,
   and groups agree in 87% of curated (genome, group) cells. Drawing them independently does inflate "at least one
   present". The pilot shows that correcting it **at the group mean** buys nothing on this panel, not that the
   independence assumption is right. A correction that keeps each member's own `P` and only couples the draws (a copula,
   or the group's max rather than its mean) is untested.

**Recommendation: leave it off.** The code stays with the negative result on file, as `--w-prox` and `--gm-temp-final` do.

**On disk**: `gene_groups.py` + `gene_groups.tsv`, `group_pilot.py`, `group_report.py`, `log/group/`,
`carbon_score_grp_s?_*.tsv` (21). The live prior is untouched (`73d1cb40...`).

**Usefulness**: prices the project's biggest remaining structural assumption -- reaction-independent sampling -- at one
pilot, and finds that the obvious correction is a wash on the carbon panel.

### 2026-12-24 -- Handover: the prior carries a six-reaction clip, grouping is retired, and the nulls are one re-run behind

Read this, then the entries above it in order back to the ten-draw nulls ("block a beats both at ten draws each"). Everything
below that is history. **Gene co-location, Stage B and now enzyme grouping are retired.**

**Nothing is awaiting a decision.**

**The live prior is `73d1cb40...`** (`prior22.tsv.gz`), and **both nulls carry the clip**. Backups: `prior22{,_nullA,_nullB}_pre_pepa.tsv.gz`
(`6f9e49cc...`, the state the previous handover shipped) and the identical patched copies `prior22*_pepa.tsv.gz`. Drafts are
**`prob_{cur,with,no}_0.5_pepa/`**; `vfa_posterior.tsv` is at seed 0 on this prior (previous: `vfa_posterior_pre_pepa.tsv`).
Five gene patches (kofam, kofam2, Sus, FeFe, BUTCT) plus the charge/electron/diffusion universe work, the fumarate
suppression and the six-reaction clip. Universes are byte-identical to the previous handover.

**What happened this session.**

| item | outcome |
| --- | --- |
| re-score both nulls on the promoted prior | **done at ten draws each.** real - null A **+0.052 [+0.019, +0.087]**, - null B **+0.059 [+0.019, +0.101]**, 0 of 20 draws reach the real arm |
| is the butyrate gap the hand-added `BUTCT` credit? | **no.** Removed from the real arm the gap is still +0.041 [+0.008, +0.078] |
| the evidence-free uniport class | **19 reactions adjudicated, no patch.** `NH4tpp`, `NMNP`, `BZt` are load-bearing and each has a mechanism |
| `NADDPp_1` running backwards | **harmless.** Closed in all 15 drafts that carry it, nothing moves |
| the six-reaction clip (`PEPA` + five phosphate/CoA uniports) | guarded, **failed two pre-stated checks, reverted, then promoted on the user's decision.** 28 capability cells down, 0 up |
| *E. lenta* x maltose, the false positive the clip was for | **explained, no patch.** A union of seven gene-less routes; closing all of them takes 0.72 -> 0.09, any one group -0.00 to -0.21 |
| drawing an enzyme's reactions as one unit | **built, piloted, retired.** Fails all three criteria; off by default |

**Open, in the order I would take it.**

1. **The ten-draw nulls predate the clip.** The real arm is unchanged at seed 0 (the clip moved 1 secretion cell by 0.10 at
   seed 1), but `prior22_n{A,B}f{1..10}.tsv.gz` do not carry it, so **+0.052 / +0.059 belongs to `6f9e49cc`**. Re-stating it
   on the live prior is 360 jobs (`run_null_draws_f.sh` is resumable; apply `diffusion_evidence.py` to each draw first, as
   `null_draws_a.py` does). Worth it only if a claim needs the number.
2. **The "inert" verdicts in the uniport entry are weaker than they read.** They come from draft knockouts, and
   `MNL1P_Et` was called inert that way and then moved 8 scored cells. `NH4tpp`, `NMNP` and `BZt` were only ever tested in
   drafts too. Re-testing the nine present-but-inert ones in sampled networks is ~30 jobs with `malt_arms.py` as the pattern.
3. **The Sus 0.865 floor**, still assumed, unchanged for eight handovers.
4. **A coupled-draw correction that is not the group mean** (keep each member's own `P`, couple only the draws; or use the
   group's max). The overcounting it targets is real -- `AMALT1-4` co-occur in all 8 curated genomes -- but the carbon panel
   moved 131 up / 129 down under the mean version, so a variant needs a sharper test than this panel, not another pilot on it.

**Do not re-chase.** Anything in the previous handover's list. Clipping *E. lenta*'s maltose routes (fitting the validation
set). A near-identity gene-set rule (it fixes `AMALT1` and makes criterion 2 worse). `PTHRP` (inert in all 14 drafts).
`NADDPp_1`. A single-seed smoke test as evidence of a direction.

**Traps paid for this session.** `/tmp/gpr3.tsv` had been cleaned up, so `prior22.py` and eight other scripts could not run;
the table is three columns of `all_databases_gpr.csv.gz` and is now `pfam_evidence/gpr3.tsv.gz`, verified against the stored
provenance features on all 6354 reference reactions. The prior fit needs `~/miniforge3/bin/python` (the repo venv has no
numpyro). And in zsh an unquoted `$VAR` does not word-split, so a `for g in $G` over a genome list silently ran one job.

**Disk is at 17 GiB free.** `prob_*_0.5_fefefum/` (530 MB) and `prob_cur_0.5_twin/` (176 MB) are the regenerable sets whose
measurements are logged; `prob_*_0.5_pepa/` is the live one and must stay.

**Usefulness**: the panel's secretion claim now rests on a null with a measured spread, its one checkable gene credit is shown
not to carry it, and the prior no longer phosphorylates maltose or imports mannitol phosphate for free -- while the two
remaining false positives are traced to the sampler's independence assumption rather than to any annotation.


### 2026-12-24 -- Ten "inert" uniports are inert in sampled networks; `ASPtpp` is not, and it is succinate's other free return leg

Item 2 of the handover above. The 11 evidence-free uniports called inert from draft knockouts (the class of 19, less `NH4tpp`,
`NMNP`, `BZt` and the five already clipped) were closed together on the live prior and scored in sampled networks against the
`_pepa_` runs at the same seeds: 87 jobs, 0 failures, both controls reproduce exactly. Criteria were written first
(`log/inert/criteria.txt`): inert if no cell's seed-mean moves > 0.10 and the moves are not one-sided.

| all 11 closed | cells | up | down | max seed-mean move | |
| --- | --- | --- | --- | --- | --- |
| carbon capability | 519 | 0 | 0 | 0.000 | inert |
| carbon benefit | 468 | 9 | 10 | 0.023 | inert |
| secretion | 360 | 2 | **23** | 0.084 | **not inert** (sign p < 0.001) |

Split in the 13 genomes where succinate moved (25 genome-seeds): **`ASPtpp` alone reproduces the full arm on 25 of 25**
(22 down, 0 up); the other ten together move no secretion cell. So `ASO4t`, `CD2tpp`, `COBALT2tpp`, `MG2tpp`, `PIMEtr`,
`RHA40tpp`, `SELTt`, `TCYNTtpp`, `THMtrbc` and `TYMte` are inert on this panel.

1. **The likely mechanism is `FUMt1pp`'s, one substrate over.** `SUCASPtpp` exchanges periplasmic aspartate for cytosolic
   succinate, and `ASPtpp` lets the aspartate back out at no cost. It is the only reaction in the bacterial universe that
   couples the two. Read from stoichiometry, not confirmed by closing `SUCASPtpp`.
   `ASPtpp` is an anion uniport with no gene hit in any genome (P 0.28-0.42), and `SUCASPtpp` has a hit in one
   (`CP001820.1`, 55.5% identity, P 0.87) against 0.19-0.32 by prior alone in the rest.
2. **Closing it lowers the validation score.** Succinate on listed producers 0.395 -> 0.357 and 0.319 -> 0.276 (seeds 0, 1);
   on unlisted 0.485 -> 0.452 and 0.442 -> 0.397, so discrimination does not change. One listed cell crosses 0.5 at each
   seed (`CP040530.1`, `AAXE02`, both from exactly 0.50): overall recall 0.918 -> 0.904 and 0.890 -> 0.877.
3. **Draft verdicts: ten of eleven held.** The one that failed is in no draft, like `MNL1P_Et`. "Absent from the drafts" is
   the untested case, not evidence of inertness.

**Open decision, not applied**: clip `ASPtpp` to 0.02 in the live prior and both nulls. For: it is the same chemistry as the
fumarate and succinate uniports already suppressed. Against: it costs about 0.014 recall and buys no discrimination.

**Limits.** `NH4tpp`, `NMNP` and `BZt` were not re-tested; their "keep" verdicts still rest on drafts. Seeds 0-2 for carbon, 0-1
for secretion. A clip was tested, not a patched null.

**On disk**: `inert_prep.py`, `run_inert{,_split}.sh`, `inert{,_split}_report.py`, `log/inert/`, `carbon_score_inert_*`,
`vfa_posterior_inert{,asp,rest}_*`. The live prior is untouched (`73d1cb40...`).

**Usefulness**: clears ten reactions on the right kind of network, and names a second unphysical channel under succinate export.

### 2026-12-26 -- `ASPtpp` is promoted on the user's decision; nothing is awaiting a decision

The user chose to apply the clip proposed above. **Live prior `64527ace...`**, both nulls patched (`c3e23a24...`, `49d46757...`), 20 rows
each, `ASPtpp` only; it is in `CHARGED` in `diffusion_evidence.py`, so a refit keeps it. Previous set: `prior22{,_nullA,_nullB}_pre_asp.tsv.gz`
(`73d1cb40...`). Drafts are **`prob_{cur,with,no}_0.5_asp/`**; `vfa_posterior.tsv` is refreshed at seed 0 (previous: `vfa_posterior_pre_asp.tsv`).
Guard: 126 jobs, 0 failures, criteria first (`log/asp/criteria.txt`), all met. The 25 secretion shards of the `ASPtpp`-only arm are reused, the
promoted `p_cur` being equal to that arm's.

| check | result |
| --- | --- |
| drafts | 22/22 grow in all three arms; reaction sets identical to `_pepa` (no draft held `ASPtpp`) |
| carbon capability / benefit | 0 of 519 cells move / 9 up, 10 down of 468, max seed-mean move 0.023 |
| succinate | 0 up / **23 down** of 40, max seed-mean move 0.084 |
| other products | 2 up / 0 down of 320, max 0.017 |
| secretion recall, seeds 0 / 1 | 0.918 -> **0.904** / 0.890 -> **0.877**; unlisted rate unchanged at 0.719 / 0.753 |

This is a chemistry correction that costs recall, not a score improvement. **The ten-draw nulls now lag by two clips** (`PEPA` + five uniports, and this
one), and this one does move the real arm's secretion, so +0.052 / +0.059 must be quoted with prior `6f9e49cc`.

**Next**, in order: the ten-draw nulls if a claim needs the number (360 jobs); `NH4tpp`, `NMNP`, `BZt` in sampled networks; the Sus 0.865 floor.

**On disk**: `run_asp_guard.sh`, `asp_report.py`, `log/asp/`, `carbon_score_asp_*`, `vfa_posterior_asp_*`. 14 GiB free.

**Usefulness**: succinate export no longer rests on any free anion uniport, in the live prior or the nulls.

### 2026-12-26 -- `NH4tpp`, `NMNP`, `BZt` in sampled networks: no patch, and two of the three draft verdicts were too strong

The last three uniport verdicts that rested on drafts. Each reaction was closed to P = 0.02 inside the sampler (`close_arm.py`; no prior written)
and scored against the `_asp_` runs at the same seeds, with the sampled networks saved. Criteria and predictions first (`log/keep/criteria.txt`). A
reaction is **needed** in a genome if the growth evidence puts it back in >= 0.10 of networks. With nothing closed the wrapper reproduces both scorers exactly.

| reaction | predicted to be needed in | found | scored effect |
| --- | --- | --- | --- |
| `NH4tpp` | the genomes with a weak `NH4t` | **none** (0.00-0.05 everywhere) | capability 1 up / 1 down, benefit 23 / 28, secretion 2 / 1; one cell past 0.10 (`AAXE02` nitrate, an observed negative, 0.40 -> 0.52) |
| `NMNP` | `CP009913.1`, `GCA_000164675.2` | **`CP009913.1` only** (13 of 60); the other 4 of 60, 1.2 expected, below the cut | benefit 10 up / 0 down, max 0.022 |
| `BZt` | both archaea | **`GCA_000151225.1` only** (10 of 60); *M. smithii* 1 of 60 | none |

Secretion recall is unchanged in both arms (0.904 / 0.877).

1. **`NH4tpp` is inert on this panel, and the panel could not have shown otherwise.** With it closed, 65-83% of networks in the seven weak-`NH4t` genomes have
   no direct ammonium importer at all and still pass. The evidence asks only for 10% of the universe's growth, and the scores are thresholds or same-network
   ratios. The likely nitrogen source is the medium's amino acids (not traced). So the draft result, up to -56% growth *rate*, is not contradicted; the claim that those genomes
   *need* the route is. Keep it for its chemistry and for any use that reads a growth rate.
2. **`NMNP` and `BZt` are each needed in one genome, not two**, so both stay, on better evidence than before.
3. **`NMNP`'s one-sided benefit (sign p 0.002) is not evidence.** It trips criterion 2 and splits cleanly to `NMNP`, but 9 of its 10 cells are one genome at one seed,
   i.e. one or two sampled networks seen through nine sugars. The sign test counts cells as independent and they are not.

**No open decision; the live prior is untouched (`64527ace...`).** The uniport class is closed: 19 reactions, 6 clipped, 13 kept.

**Trap.** `xargs -L 1` joins a line with a **trailing blank** to the next one, so 44 control jobs collapsed into 1 and the queue reported "failed: none". `run_keep.sh` now
checks each job's output exists. A failure count is not a completion count. Also match seeds before comparing networks: 4 genomes had one seed in the arms and two in the control,
which read as a drift common to both arms until filled.

**On disk**: `close_arm.py`, `run_keep.sh`, `keep_{report,why}.py`, `log/keep/`, `carbon_score_keep*`, `vfa_posterior_keep*`.

**Usefulness**: closes the uniport class on sampled networks, and states what this panel cannot see: anything that only changes a growth rate.

### 2026-12-26 -- The ten-draw nulls on the live prior: the secretion margin stands, unchanged

Both nulls re-scored under the live rules (`64527ace...`): ten draws each plus the two shipped draws, 18 genomes, seed 0, 30 samples; 396 jobs, 396 outputs,
0 failures. The draws are the stored permutations with only the seven clipped reactions changed. Criteria first (`log/null_draws_g/criteria.txt`): both
intervals exclude 0 and 0 of 10 draws reach the real arm. **Both met.** Intervals resample genomes and draws.

| real arm minus | on `6f9e49cc` | on `64527ace` (live) | live, without butyrate |
| --- | --- | --- | --- |
| null A, ten draws | +0.052 [+0.019, +0.087] | **+0.052 [+0.018, +0.087]**, 0/10 reach | +0.024 [-0.002, +0.057] |
| null B, ten draws | +0.059 [+0.019, +0.101] | **+0.059 [+0.018, +0.100]**, 0/10 reach | +0.030 [-0.004, +0.069] |
| null A, shipped draw (genomes only) | +0.053 [+0.018, +0.093] | +0.053 [+0.017, +0.094] | |
| null B, shipped draw (genomes only) | +0.016 [-0.027, +0.059] | +0.012 [-0.029, +0.055] | |

Real skill +0.0637 -> +0.0629.

1. **The clips cost recall (0.918 -> 0.904) and no measured skill**: the margin over chance did not move.
2. **About half the margin is still butyrate**, 5 of 73 pairs (+0.423 and +0.449 alone). Without it neither interval excludes 0, so this is not a claim about
   secretion in general. No other product, and no single genome, carries it: dropping any other product leaves both intervals above 0, and
   leave-one-genome-out spans +0.042 to +0.059 (A) and +0.047 to +0.067 (B).
3. **Succinate is now below both nulls** (-0.10, -0.06), and dropping it raises the margin to +0.068 / +0.071.
4. The shipped null B draw still sits above all ten of its siblings, so it must not be used alone as the reference.

**Not re-run**: the arm with the hand-added `BUTCT` credit removed (+0.041 [+0.008, +0.078] against null A) still belongs to `6f9e49cc`. Limits: one seed; "0 of 10" bounds p only at 0.091.

**No open decision.** Next, optional: the Sus 0.865 floor.

**On disk**: `null_draws_g.py`, `prior22_n{A,B}g{1..10}.tsv.gz`, `run_null_draws_g.sh`, `log/null_draws_g/`, `vfa_posterior_G*`. Reports: `null_draw_report_f.py`, then
`null_draw_loo.py` (reads the first one's merged files, so not in parallel); `SET=f` gives the old set.

**Usefulness**: the secretion claim can be quoted with the live prior, with its butyrate caveat.
