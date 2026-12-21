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
