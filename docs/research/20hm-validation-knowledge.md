# Testable metabolic knowledge for the 20HM panel

A validation set for the reconstruction and interaction predictions in
[`reaction-parameterised-model.md`](reaction-parameterised-model.md). The point is to have
claims written down **before** looking at what the models say, so a prediction can be scored
rather than rationalised.

## Why this document exists

Today's work produced three confident predictions that were wrong, and each was caught only by
checking against organism physiology, never by any internal metric:

- *M. smithii* reconstructed as an obligate **methylotroph** (needs methanol) when it is
  hydrogenotrophic in culture — caught by reading the genome paper.
- *Veillonella parvula* predicted to secrete **methanol**, via alcohol dehydrogenase run in
  reverse from formaldehyde. Not a known product.
- *Roseburia intestinalis* predicted to export **butyrate in 3% of networks** when it is a
  canonical butyrate producer — the one that led to the whole bounds review.

None of these is detectable from held-out label fit, calibration, or any LP residual. The
automated survey work is good at screening and ranking (see the bounds review: it recovered
every hand-found case once run per genome) and cannot tell a wrong bound from a correct bound
with an inconvenient consequence. **Validation has to come from outside the model.**

## The strain caution was wrong, and the benchmark has a worse defect — 2026-12-20

> **Superseded baseline:** every VFA number in this file came from a posterior older than the patched
> universe. The re-run changes butyrate only; current values are in
> [`fba-methodology-20hm.md`](fba-methodology-20hm.md).

> **Corrected later the same day.** (a) Point 1's retraction is itself withdrawn: the observation is
> species-level and copied across strain rows, so zero disagreement is true by construction and says
> nothing about strain mismatch, which this panel cannot measure. (b) Point 2 holds for the nine
> fermentation products; over the whole secretion block 2 of 142 cells are tested negatives (indole
> and urea at `AAXE02`). (c) Point 3's baseline dropped all 13 L-lactate pairs through an identifier
> mismatch (`lac__L` against `lac_L`). Corrected values, 73 pairs, with a null that permutes genomes
> within each metabolite:
>
> | threshold | recall | null mean [95%] | rate on unlisted pairs |
> | --- | --- | --- | --- |
> | P ≥ 0.5 | 37.0% | 36.1% [30.1, 41.1] | 30.3% |
> | P ≥ 0.25 | 63.0% | 62.3% [56.2, 68.5] | 50.6% |
> | P ≥ 0.1 | 94.5% | 88.2% [83.6, 93.2] | 79.8% |
>
> Recall at the two main thresholds is indistinguishable from the null, so quote it only beside the
> null. Script: `compare/recall_null.py`.

Before tuning FBA methodology against the secretion benchmark, I wanted to know how much of its
0.586 was strain mismatch rather than FBA error. `compare/strain_match.py`, no solves: the observed
phenotype is recoverable from the TP/FN/TN/FP labels, which say what was measured regardless of
which tool is being graded.

**1. The strain concern is void — RETRACTED.** Across **397 multi-strain (genome, exchange) cells,
strains disagree about the observed phenotype in exactly 0.** The reason is structural: NJC19's truth
is recorded per *species* and simply replicated across the AGORA2 strain rows, which inflate the
secretion block **12.8x** (1813 rows → 142 cells). The `agora_strain` column varies because AGORA2
has a model per strain, not because the observation does. So the published 0.586 is **not** inflated
by strain-level truth noise, and "part of that 0.586 is strain mismatch" was wrong.

**2. A larger defect replaces it: the negative class was never measured.** In the Secretion rows
**every cell is observed-positive** — acetate 14/0, propionate 9/0, butyrate 5/0, L-lactate 13/0,
matching the published table's "n obs" column exactly. The "n not" column is therefore *species not
on the observed list*, and `njc19_observed.tsv` carries only `observed_secretion` /`observed_uptake`
lists with no tested-and-negative record anywhere. **NJC19 is presence-only.** A species not listed
as secreting butyrate may simply never have been assayed for it.

Consequences, and they bind harder than the strain issue would have:

- **An AUC against this benchmark has a ceiling that is not a model property.** The unlisted class
  contains true secretors, so correctly predicting an unassayed secretion is scored as a false
  positive.
- **It cannot cleanly reward better secretion prediction**, which is exactly what the FBA thread
  intends to improve — improvements may be invisible or actively penalised.
- This also re-reads "0 of 9 metabolites significant" and the two inverted columns: part of that is
  the construction, not only the model.

**3. The metric presence-only data does support is recall on the observed set**, and it is well
posed: of the secretions actually seen, how many does the model predict? Baseline, over the 60
(genome, metabolite) pairs with a posterior:

| threshold | recall | |
| --- | --- | --- |
| P ≥ 0.5 | **25.0%** | 15/60 |
| P ≥ 0.25 | **55.0%** | 33/60 |
| P ≥ 0.1 | 93.3% | 56/60 |

median P on observed secretions **0.300**.

**4. And it names the targets, which an AUC did not.** The worst observed secretions are
butyrate-dominated — `ABYJ02` 0.033, `GCA_000209935.1` 0.033, `GCA_000007325.1` 0.100 — reproducing
the *Roseburia* failure class on three further genomes, plus H2 at 0.033–0.100 on four. That is a
concrete, organism-level list to fix rather than an aggregate to move.

**Recommendation for the FBA thread: score on recall-at-threshold over observed secretions, not
AUC**, and treat the named butyrate and H2 cells as the targets. The benchmark needs no repair for
that use; it needed repair only for the use it was being put to.

**Usefulness:** removes a blocker I had raised myself (incorrectly), replaces it with a real and
previously unrecorded limit on what the benchmark can measure, and hands the next thread a
well-posed baseline (25% / 55% recall, median P 0.300) with its failing cells named.

## The roster-wide disagreement distribution: 87.3% over 816 reactions — 2026-12-20

> **Corrected later the same day: 89.3%, not 87.3%.** 89 families had no HMM at InterPro's endpoint
> and were dropped from the expected set, so their proteins counted as misses (point 5 said the
> opposite). 88 of them are in the local Pfam 39 release; scanning those gives **817 reactions, 75 770
> assignments, 89.3% pooled, median 0.98**, 50 reactions below 0.50 (was 64), and 90.0% without
> deprecated-EC reactions. No reaction fell. **Point 4's "strongest candidate real finding" was this
> artefact:** the six `R_DASYN*` listed, and `R_DASYN141`, go from 0.00 to 0.99-1.00. Point 5's "lower
> bound" is also too strong: the 0.5% UniProt threshold admits accessory domains, which inflates
> agreement, so the share is an estimate with error in both directions. `R_ALKP` is auditable (its
> bare `3.1.3` is a prefix of its own full ECs) and reads 0.93. Script: `compare/audit_missing.py`.

The hand-curated 14-reaction panel generalised, using `ec2pfam.json` (families derived from each
reaction's own ECs out of UniProt, which knows nothing about this GPR) instead of hand lists. 685
ECs → 1507 families, 1418 with an HMM, one `hmmsearch --cut_ga` pass of all of them over the whole
85 094-protein reference proteome (124 125 hits), then joined per reaction.

**816 reactions, 75 645 sequenced assignments: pooled agreement 87.3%, median per reaction 0.97.**

| share | reactions | assignments |
| --- | --- | --- |
| 0.95–1.00 | **502** | **43 724** |
| 0.75–0.95 | 180 | 19 272 |
| 0.50–0.75 | 70 | 6 821 |
| 0.25–0.50 | 35 | 3 207 |
| 0.00–0.25 | 29 | 2 621 |

**1. It cross-validates the hand panel: 87.3% against 86.1% on 60x the reactions.** The automatic
derivation also recovers all eight hand-curated family sets, GH97 included at its 1.4% — so it would
have caught unaided both errors I had to fix by hand. **~12–13% of checkable assignments carry no
domain their reaction needs**, now measured roster-wide rather than on a panel.

**2. The distribution is strongly bimodal: 62% of reactions are ≥0.95 and 58% of assignments sit in
them.** The problem is concentrated — the low tail (<0.50) is **64 reactions and 5828 assignments,
7.7% of the total** — so a targeted audit is tractable rather than a general reliability worry.

**3. Part of the tail is a deprecated EC, and it is worth knowing before reading any of it as
error.** `R_ZNabcpp`, `R_ZNabc` and `R_CA2tex` score 0.00–0.01 because their annotations use
**EC 3.6.3.x, which was abolished and renumbered to 7.2.2.x**: UniProt holds **278** proteins under
EC 3.6.3.5 against **107 804** under EC 7.2.2.-, so the derived families come from a 278-protein
residue and are the wrong transporter class (`PF00122` P-type ATPase for an ABC transporter). 42
reactions carry only 3.6.3.x ECs; excluding them moves the pooled rate to **88.1%** and accounts for
9 of the 64 low-tail reactions. A small, diagnosable artefact — and the fourth time a low share has
turned out to be the question rather than the answer.

**4. The rest of the tail is a mix, and two classes are already known.** `R_GLYLEUHYDROc` and
`R_GLYPHEHYc` (0.06) are the promiscuous aminopeptidases already declared unscoreable in the enzyme
block. The six `R_DASYN*` acyl-chain variants (0.00 on ~87 assignments each) are different: EC
2.7.7.41 has 31 139 UniProt proteins and yields `PF01148` (CDS), a plausible family, so those
assignments genuinely lack it — the strongest candidate real finding in the tail, and unverified.

**5. Shares remain lower bounds, for the reason established twice already.** An automatic family
list is more complete than a hand one, not provably complete; 89 of the 1507 families had no HMM at
InterPro and are counted and reported rather than scored as absent.

**Usefulness:** the annotation-suitability question is now answered at roster scale — the reference
GPR is ~87–88% consistent with Pfam where the EC pins a family, concentrated such that 62% of
reactions are essentially clean and 64 carry the doubt. `audit_all.tsv` ranks every reaction, so a
specific call's annotation basis can be checked before it is trusted or reported. This is the
measurement the FBA-methodology thread needed before it could treat annotation as settled.

## Can the mucin/glucuronide activities be added? Nothing is lacking but the universe — 2026-12-20

The four unexpressible enzyme activities are one capability class (mucin and glucuronide foraging),
so this asks what each would need. Four resources, checked one at a time.

**1. Gene evidence: present, abundant, and in exactly the right organisms.** `hmmsearch --cut_ga`
over the panel's 73 060 proteins:

| family | activity | proteins | genomes |
| --- | --- | --- | --- |
| `PF01120` Alpha_L_fucos (GH29) | α-L-fucosidase | 41 | 10/22 |
| `PF00728` Glyco_hydro_20 | β-N-acetylhexosaminidase | 60 | 9/22 |
| `PF02838` Glyco_hydro_20b | (GH20 accessory) | 69 | 8/22 |
| `PF00703`/`PF02836` Glyco_hydro_2 | β-glucuronidase, β-mannosidase | 151 / 142 | 16/22 |

**All three *Bacteroides* — *B. thetaiotaomicron*, *B. fragilis*, *B. uniformis* — carry both GH29
and GH20.** Those are precisely the organisms whose α-fucosidase column reads TP 0 / FN 6. So the
capability is detectable from sequence; nothing about the genomes is missing.

**2. Hydrolase reactions: in BiGG, but human.** Searching BiGG by *name* rather than EC — the EC
search returns 0 for fucosidase and 6 by name, the same one-field mistake as the carbon sources —
gives 6 α-fucosidase reactions (`FUCASEe`, `FUCASE2e`), 82 hexosaminidase (`AHEXASE3`), 35
mannosidase (`B_MANNASEly`) and 141 glucuronidase. Most are Recon-derived and sit in lysosomal or
hepatic compartments, so they need re-compartmentalising to bacterial extracellular/periplasm, not
inventing.

**3. Substrates: in BiGG, and zero here.** Fucosylated glycans 9, HMO cores 10, mucin glycans 16
(`core2_g` among them), glucuronide conjugates 158 — **all absent from this universe**. This is the
actual gap, and it is the same gap as `core2` appearing in the exchange panel's absent-from-both
list.

**4. Downstream monomers: already here.** L-fucose, N-acetyl-D-glucosamine, D-glucuronate and
D-mannose all have exchanges and catabolic routes, so a hydrolase would deliver its product
somewhere useful rather than into a dead end.

### So nothing essential is lacking — and the cost is not the curation

Every piece exists; the work is assembling them. Two real difficulties, neither a missing resource:

- **The substrate is a class, not a molecule.** Mucin O-glycans are heterogeneous, so representing
  them means choosing representatives — the same judgement as starch's structure indices, where
  `strch1`, `strch2` and generic `starch` coexist. A model answer about "mucin foraging" is only as
  meaningful as that choice.
- **Adding an exchange invalidates the frozen index, and that is the dominant cost.** The index is
  **444 exchanges (365 shared / 79 private)** built from the carved GEMs, and every label root,
  both heads and every number in the design spec are keyed to it. Because the gene evidence *is*
  present, CarveMe would place these reactions in the GEMs, so the index would move and all 21
  organisms would need relabelling (~1 h/organism/root). The curation is a day; the relabel is the
  bill.

**Priority, if it is spent:** β-glucuronidase has 158 substrates waiting in BiGG and bears directly
on drug deconjugation; α-fucosidase and GH20 are the *Bacteroides* mucin axis and have the cleanest
gene evidence (all three carry both). Bile acids remain the larger gap at 567 panel rows and need no
new chemistry beyond import.

**Usefulness:** converts "the universe cannot express this" from a dead end into a costed task, with
the gene evidence verified present rather than assumed, and names the real blocker — the frozen
index, not the curation.

## State of play: the predictions capture capability, not phenotype — 2026-12-20

Pulling every validation on this panel into one answer to "do the predictions capture well-established
metabolic behaviour of the 20HM organisms". **They capture what enzymes a genome carries well, and
what the organism does poorly**, and the two are separated by about 0.3 AUC on the same posterior.

| what is being asked | instrument | n | result | beats a shuffled annotation? |
| --- | --- | --- | --- | --- |
| is this reaction in the GEM | reaction presence | — | **AUC 0.90** | — |
| does this organism have this enzyme activity | block `c`, BacDive | 111 cells | **AUC 0.897** | **yes, +0.32 / +0.45** |
| can it use this carbon source | blocks `b`+`d` | 173 cells | AUC 0.755 | beats chance, **not the prior** |
| does it secrete this metabolite | block `a`, NJC19 | listed vs unlisted | **AUC 0.587** | **neither null** |
| does it export this fermentation product | VFA posterior | 18 genomes | **AUC 0.586** | — |

**1. At the capability level the predictions are good, and the annotation is doing the work.**
Enzyme activity reaches 0.897 and beats the CarveMe draft it came from on every metric (accuracy
0.791 vs 0.687, sensitivity 0.825 vs 0.596). The shuffled-annotation null confirms it is not the
prevalence prior: permuting the evidence within genome costs 0.316 AUC and permuting the row costs
0.447, both with CIs clear of zero. This is the one block where the sequence evidence is
demonstrably load-bearing.

**2. At the phenotype level they are close to uninformative, and this is the honest headline.**
Secretion scores 0.587 and beats *neither* null — its chance-level permutation landed *above* its
real value. Fermentation-product export is 0.586 n-weighted with **not one of nine metabolites
reaching significance** (all p ≥ 0.11) and two inverted: ethanol 0.27, L-lactate 0.42. A posterior
over reaction presence composed through an FBA loses most of what it knew.

**3. The canonical behaviours that failed are the ones a gut microbiologist would check first, and
none was caught by any internal metric.**

| organism | established behaviour | prediction |
| --- | --- | --- |
| *Roseburia intestinalis* | **canonical butyrate producer** | exports butyrate in **3% of networks** |
| *M. smithii* | hydrogenotrophic methanogen | reconstructed as an obligate **methylotroph** |
| *V. parvula* | lactate-utilising propionate producer | predicted to secrete **methanol** |
| 13 panel organisms | **no urease** | mean P(urease) **0.63** |

The butyrate column as a whole: observed producers average P 0.12 against non-producers' 0.09. Held-
out fit, calibration and LP residuals are all blind to this — every case was found by reading
organism physiology. **Validation has to come from outside the model.**

**4. Part of the failure is not predictable at all, because the universe cannot express it.** Four
assayed activities — α-fucosidase, N-acetyl-β-glucosaminidase, generic β-glucuronidase,
β-mannosidase — have **no representing reaction**, and curated AGORA2 misses exactly the same ones.
Those are mucin and glucuronide foraging, i.e. *Bacteroides* fucose scavenging and GUS-mediated
deconjugation: one coherent capability class, not six scattered misses. Add to that **nine bile-acid
exchanges absent entirely** (567 panel rows), covering deconjugation and 7α-dehydroxylation. So the
most distinctive chemistry of the gut community is partly outside what any model over this universe
can say.

**5. And part of it is the reference annotation rather than the prediction.** ~15% of checkable
reference GPR assignments carry no domain their reaction needs, and urease is the worked case: the
three *Bacteroides* called positive have **no urease gene at all**, their 93–98% identity hits
landing on ~295 aa proteins with zero hits to any of nine urease families. A false positive
inherited from the reference is not a modelling error, and it is not fixable by better inference.

### What this means for the GCMM aim

- **Usable now:** screening and ranking which organisms carry which enzymatic capability. 0.897 with
  a validated annotation contribution is a real result, and it is the input a community model needs
  for *who can do what*.
- **Not usable now:** predicting what a member secretes, which is exactly what community
  cross-feeding is built from. 0.586–0.587 with no significant metabolite means interaction
  structure predicted this way is not supported by this validation.
- **The gap is the composition, not the annotation** — presence 0.90 → uptake 0.755 → secretion
  0.587 on one posterior. That locates the work in the FBA/bounds layer rather than in more
  sequence evidence, which is consistent with the bounds review being what moved *Roseburia*.
- **Two structural debts** bound what any of it can reach: the mucin/glucuronide capability class and
  the bile acids. Both are content, not method.

## Can the missing carbon sources be added? Three were never missing — 2026-12-20

Applying the audit's lesson — resolve by identity, not by a string rule — to the exchange side.
`carbon_score.agora_to_bigg()` implements exactly one rule, `_D` → `__D`, so any identifier AGORA2
spells differently from BiGG silently became "no representing reaction". `compare/resolve_ex.py`
replaces it with three passes (id variants, then the molecule's BiGG name matched against this
universe's species names, then BiGG-only), adjudicated by the local `bigg_universe.xml`.

**Of the five carbon sources reported as having no representing reaction, three are representable
now, with complete catabolic routes, and need no universe edit at all:**

| AGORA2 id | this universe has | route to central metabolism |
| --- | --- | --- |
| `tagat_D` | **`EX_tag__D_e`** | tagatose-6-P → tagatose-1,6-bisP → glycolysis |
| `strch1` | **`EX_starch_e`** | `AAMYL_1` → dextrin → `DEXTRINt2` → `MLTG6` → glucose |
| `glygn2` | **`EX_glygn4_e`/`glygn5_e`** | `O16G1e`: glycogen + H2O → glucose + glygn5 |

Tagatose is an exact synonym and a pure harness bug. Starch and glycogen are the same polymers under
different structure indices — `strch1` is "Starch, structure 1", the universe carries generic
`starch` and `strch2` — so mapping across is a modelling judgement rather than an identity, but the
*phenotype* "grows on starch" is expressible and was scored as unexpressible. **Only inulin and
pullulan are genuine gaps.** The claim "five of the 30 carbon sources have no representing reaction"
is **retracted**.

### What is actually missing, roster-wide

Over all 5962 exchange-bearing panel rows (blocks a, b, d), 125 distinct exchanges:

| resolution | exchanges | rows | what it means |
| --- | --- | --- | --- |
| exact / id variant | 86 | 4328 | scoreable |
| **in BiGG, absent here** | **19** | **941** | **addable mechanically** |
| absent from both | 20 | 693 | needs de novo curation |

**1. Bile acids are the biggest addressable gap, and they dominate it: 9 of those 19 exchanges and
567 rows** — cholate, chenodeoxycholate, deoxycholate, lithocholate, and the tauro- and
glyco-conjugates. Deconjugation (bile salt hydrolase) and 7α-dehydroxylation are *the* canonical
gut-microbial transformations, and every one of these metabolites is in `bigg_universe.xml` already.
The rest of the 19 are adenosylcobalamin (79), pectin (80), dimethylamine (47) and valerate (36).

**2. The 20 absent from both are mostly dietary polysaccharides** — inulin, xylan, mannan,
arabinogalactan, galactan, arabinan, kestopentaose, xylo-oligosaccharide — plus mucin `core2` and
chondroitin degradation products. Each needs a metabolite, an exchange and one hydrolase, and the
downstream monomer already exists here (fructose, xylose, mannose, galactose), so each is ~3
reactions.

**3. The reaction is the cheap half. GPR evidence is the expensive half.** A reaction with no gene
association cannot be predicted from a genome by CarveMe or by this posterior — adding
`EX_inulin_e` plus an inulinase would let the *model* grow on inulin and would not let the
*predictor* decide which genome does. Each addition needs a family basis (GH32 inulinase, GH10/GH11
xylanase, GH26 mannanase, BSH for bile salts), which is the same instrument as the Pfam audit and
the same ~15% reliability.

**4. "Absent from both" is a lower bound, for the reason the Pfam shares were.** The resolver can
only name a molecule whose id BiGG recognises; for an id BiGG does not know, there is no name to
match, so it cannot tell "genuinely novel" from "spelled differently here too". Tagatose was caught
only because BiGG knew `tag__D`. Entries like `isobut`, `isoval`, `ethrtl`, `psics_D` and `12ethd`
are small molecules that plausibly sit here under other identifiers and were not checked.

**Usefulness:** three carbon-source columns become scoreable with a mapping change rather than a
universe edit (14 panel cells, 3 observed-positive — correct, but too few to move the carbon AUC);
a ranked, evidence-backed list of what to add, with bile acids at the top at 567 rows; and
`exchange_resolution.tsv`, a reusable AGORA2 → universe resolution table.

## Widening the two stragglers: `R_MALT` was my error, `R_ALKP` is an ill-posed question — 2026-12-20

I argued the audit's two low reactions (`R_ALKP` 0.49, `R_MALT` 0.32) were incomplete family lists
rather than bad annotation. Tested by widening in **nested tiers** — tier 0 the list in use, tier 1
the families that specifically carry that reaction's EC, tier 2 tier 1 **plus the entire function
class** enumerated from InterPro (178 glycosyl-hydrolase and 126 phosphatase families; 149 and 81
of them have an HMM). Tier 2 is deliberately over-broad, so it is an upper bound.
`compare/widen_audit.py` also prints each family's contribution, so the gain can be judged family by
family rather than taken on the total.

| reaction | tier 0 | tier 1 (its own EC) | tier 2 (whole class) | saturated? |
| --- | --- | --- | --- | --- |
| `R_MALT` α-glucosidase | 0.32 | **0.91** | 0.95 | **yes, at tier 1** |
| `R_ALKP` phosphatase | 0.49 | 0.73 | **0.83** | **no** |

**1. `R_MALT`'s 0.32 was entirely my error, and one family explains it.** EC 3.2.1.20 is carried by
GH13, GH31, GH63, GH97 or GH122; I had tested GH13 and GH31's TIM barrel only. **GH97 (`PF10566`)
alone covers 196 of the 329 assignments** — it is the *Bacteroides* α-glucosidase clan, exactly the
organisms this panel is made of. At tier 1 the reaction reads **0.91**, in line with the rest.
Tier 2's extra +0.04 is **GH38 α-mannosidase**, which is *not* an α-glucosidase, so that increment
is the over-broad part behaving as designed. **0.91 is the answer; `R_MALT` now joins the core
panel.**

**2. `R_ALKP` does not saturate, and that is the result rather than a missing family.** 0.49 → 0.73
→ 0.83 and still climbing, with the tier-2 gain coming from calcineurin-like phosphoesterase
(`PF00149`, 35) and others. The cause is in the reaction's own annotation: it carries EC 3.1.3.1 and
3.1.3.2 **and a bare `3.1.3`** — phosphoric monoester hydrolases, an entire EC sub-subclass spanning
hundreds of families. "The expected family" is not well defined for it, so **0.83 is a lower bound
on agreement, not an error rate**, and it stays out of the core panel. That was the original reason
for excluding it and the widening confirms it.

**Core panel is now 2104 of 2443 = 86.1%** over nine reactions (EC-grounded, n ≥ 10, excluding
`R_ALKP`), median 0.86 — up from 85.3% once `R_MALT` is scored against a defensible list. The
~15%-disagreement headline is unchanged.

**3. Two self-inflicted errors in getting here, both caught by an invariant rather than by the
numbers looking wrong.** The first tier design was **not nested** — InterPro's text search does not
return every family I had named by hand, so `R_ALKP` reported tier 2 (0.62) *below* tier 1 (0.73),
which is impossible for a saturation curve; tier 2 is now the union. And `gpr_pfam_audit.py` passed
missing HMM files straight to `hmmsearch`: InterPro has no HMM for 74 of the 304 class accessions,
and a silently skipped family deflates a share, so missing files are now counted and reported
(`R_ALKP` 2, `R_MALT` 1).

**Usefulness:** one of the two stragglers is closed at 0.91 and the other is reclassified from
"suspicious" to "unanswerable as posed", which is worth more than a number — a reaction annotated
with a bare EC sub-subclass cannot be audited this way at all, and `R_ALKP` is not the only such
reaction in the universe. The tiered harness generalises to any reaction whose share looks low.

## How often reference GPR assignments disagree with Pfam: ~15%, on all 14 assays — 2026-12-20

Urease showed one wrong reference assignment. This measures the rate.
`compare/gpr_pfam_audit.py`: for nine reactions whose Pfam families can be stated unambiguously,
take every assigned reference protein that **has a sequence** (only 75 of the GPR's 650 models do),
`hmmsearch --cut_ga` against that reaction's families, and report the share carrying at least one.

| reaction | assay | sequenced | carries the domain | share | models |
| --- | --- | --- | --- | --- | --- |
| `R_CAT` | catalase | 26 | 26 | **1.00** | 16 |
| `R_GLUDC` | glutamate decarboxylase | 64 | 59 | **0.92** | 249 |
| `R_BGLA` | β-glucosidase | 426 | 376 | **0.88** | 352 |
| `R_LACZ` | β-galactosidase | 1113 | 959 | **0.86** | 370 |
| **`R_UREA`** | urease | 81 | 70 | **0.86** | 164 |
| `R_GALS3` | α-galactosidase | 199 | 156 | **0.78** | 303 |
| `R_RAFGH` | raffinose galactohydrolase | 188 | 147 | **0.78** | 295 |
| `R_ACP1_FMN` | acid phosphatase | 17 | 10 | 0.59 | 11 |
| `R_ALKP` ‡ | alkaline phosphatase | 494 | 362 | 0.73 | 277 |
| `R_MALT` | α-glucosidase | 329 | 301 | **0.91** | 400 |
| `R_TRPAS2` / `R_ARGDI` / `R_CYOO2pp` | tryptophanase / Arg deiminase / cyt-c oxidase | 7 / 1 / 4 | 7 / 1 / 3 | 1.00 / 1.00 / 0.75 | 5 / 1 / 1 |
| `R_6PGALSZ_1` ^ / `R_ABFA` ^ / `R_LAAF` ^ | 6-P-β-gal / α-arabinosidase | 1 / 1 / 2 | all | 1.00 | 1 each |
| `R_6PGALSZ` | 6-P-β-galactosidase | **0 assigned, anywhere** | — | — | **0** |

^ = family list from the reaction *name*; these four carry no EC annotation in the universe, a
weaker basis than the rest. ‡ = bare EC `3.1.3`, so no family list can be complete — a lower bound.
All 14 assays of `enzyme_score.MAP` are now covered.

**Core panel** — EC-grounded, n ≥ 10, excluding `R_ALKP` alone (its bare EC `3.1.3` makes the
question ill-posed; see the widening section above): **2104 of 2443 = 86.1% carry an expected
domain, median 0.86**, range 0.59–1.00. `R_MALT` reads **0.91** here, not the 0.32 first reported —
that was a missing GH97.

**1. On the core panel the agreement is 85.3%**, i.e. roughly **15% of checkable assignments carry
no domain the reaction needs** — eight reactions spanning 0.59–1.00, median 0.86. Not a systemic
collapse, and not negligible either. Adding the five remaining assays moved the median 0.88 → 0.86
and contributed α-galactosidase at **0.78 on n≈190**, the only new mid-sized cell; the other four
are n ≤ 17 and carry nothing.

**2. The method independently finds the urease culprits.** All six subjects that carry the
*Bacteroides* urease evidence (`B. faecis_MAJ27.57` and the rest) are among `R_UREA`'s **11
non-hitters out of 81** — flagged blind, by a different route than the one that proved them wrong.
That is the check that makes the rest of the table worth reading.

**3. A low share means my family list is incomplete at least as readily as a wrong assignment, and
catalase proves it.** `R_CAT` scored **0.58** on `PF00199` alone and **1.00** once `PF00141`
(catalase-**peroxidase**, a peroxidase fold) and `PF05067` (Mn-catalase) were added — because the
reaction itself carries EC 1.11.1.6 *and* 1.11.1.21, two unrelated enzyme classes. The same applies
to the two stragglers: `R_ALKP` carries EC 3.1.3.1 **and** 3.1.3.2 (alkaline *and* acid
phosphatase, plus a generic "3.1.3"), and `R_MALT` is α-glucosidase, GH13 *or* GH31. Widening those
moved them 0.20 → 0.49 and 0.06 → 0.32 and they are still the two with the broadest EC scope, so
**read their shares as lower bounds on agreement, not as error rates.** The pooled 72.6% is
dominated by them and should not be quoted as the headline.

**4. `R_6PGALSZ` has no gene assignment in any of the 650 models**, and `R_6PGALSZ_1` has exactly
one. That is the reaction behind an open-cell false positive — *C. aerofaciens* at P 0.65, prior-only
0.034, so **+0.62 of it is a 58%-identity hit to a single reference protein in a single model**. That
protein does carry GH1, so the assignment is defensible and the posterior is behaving as its
training data says it should (50–70% identity with 1–2 reference genes → true rate 0.909). The thin
support is the point, not an error.

**5. The panel is small on purpose, and that is the binding constraint.** Automatic reaction → Pfam
mapping does not work: a name search returns `Glyco_hydro_42` for "β-galactosidase" when `R_LACZ`
is GH2, and nothing at all for α-glucosidase or glutamate decarboxylase. Every family list here was
curated by hand and each HMM validated against its accession by its own `NAME` line. Scaling this
needs an EC → Pfam mapping, which InterPro does not expose directly.

### The sequence-coherence screen, and why it cannot replace the above

`compare/gpr_coherence.py` asks the question that needs no external truth and covers every
reaction: are a reaction's assigned proteins homologous to **each other**? Over 8522 reactions with
3–2000 sequenced assignments (pid ≥ 30, aln ≥ 100, from `refs_allvall.tsv`): **28.6% form one
homology group**, 17.1% two, 54.3% three or more, median largest-group share 0.750. `R_UREA` gives
81 proteins → **16 groups, largest 0.47** — the predicted signature.

**It conflates wrong assignments with genuine multi-subunit complexes**, and urease is exactly that
case: α, β and γ are three unrelated families, so several groups are *correct* there. Without a
per-reaction expected-subunit count the screen cannot be turned into a rate, so it stays a
**ranking** for picking audit targets, not a measurement. Its `largest_frac` is the usable column.

**One input-coverage trap, the second in two analyses.** The first run scored 749 groups for
urease's 814 proteins and 76.5% of reactions as having singletons — because I fed it all GPR sids
when **only 75 of the 650 models have sequences in `refs.faa`**, so every protein from the other 575
was a forced singleton. Restricting to sequenced proteins moved "coherent" 17.9% → 28.6% and
urease's groups 749 → 16. Same lesson as [[group-by-the-key-that-is-unique]], one layer out: **check
what fraction of your keys the lookup table actually covers before reading an aggregate.**

**Usefulness:** a rate for the one FP class the model cannot be defended on — ~15% of checkable
reference assignments lack the needed domain — plus a reusable audit (`gpr_pfam_audit.py`, add a
reaction and its families) and a free screen for choosing what to audit next. The limit is that only
2541 of this panel's ~9000 assignments are checkable at all, because the reference GPR spans 650
models and the sequences cover 75.

## Urease resolved: the three *Bacteroides* have no urease gene at all — 2026-12-20

The open question was whether the three *Bacteroides* carry urease **structural** subunits without
the **UreDEFG** activation complex — apo-enzyme would make the posterior right about the gene and
the assay right about the phenotype. `hmmsearch --cut_ga` of nine Pfam families
(`compare/ure_accessory.py`, HMMs fetched from InterPro and self-validated by their `NAME` line)
against 21 panel genomes and 14 reference proteomes whose models assert `R_UREA`:

| genome | kind | α | β | γ | UreD | UreF | UreE_N | UreE_C | HypA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **B. thetaiotaomicron** | test | **0** | **0** | **0** | 0 | 0 | 0 | 0 | 0 |
| **B. fragilis** | test | **0** | **0** | **0** | 0 | 0 | 0 | 0 | 0 |
| **B. uniformis** | test | **0** | **0** | **0** | 0 | 0 | 0 | 0 | 0 |
| iIT341 (*H. pylori*) | control | 1 | 1 | 1 | **1** | **1** | **1** | **1** | 0 |
| iJN1463 / iYS854 | control | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |
| iEK1008 (*M. tuberculosis*) | control | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 |
| iCN718 / iYL1228 / iYO844 | control | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 6 reference *Bacteroides* asserting `R_UREA` | control | **0** | **0** | **0** | 0 | 0 | 0 | 0 | 0 |
| the other 18 panel genomes | background | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0–2 |

**The apo-enzyme hypothesis is refuted, and the real answer is stronger.** There are no structural
subunits to activate: all three have **zero hits to any of the nine families**. The controls show
the search works — *H. pylori* returns the textbook αβγ + UreD/UreF/UreE_N/UreE_C.

### The 93–98% identity hits are to proteins that are not ureases

Traced through `hits22.tsv`. Each of the three hits six reference subjects — `B. faecis_MAJ27.57`
at 98.0%, `B. fluxus_YIT_12057.365` at 96.6%, `B. oleiciplenus.115`, `B. clarus.396`,
`B. nordii.135`, `B. salyersiae.142` — and **zero hits to any reference protein that is a real
urease**. Pulling those six sequences out of `refs.faa`: they are **294–296 aa and score 0 against
all nine families** (urease α alone is ~570 aa).

So the chain is: six *Bacteroides* reference reconstructions assign a real ~294 aa protein to
`R_UREA`; the three query genomes hit that protein at 93–98% because they are close relatives that
share it; they inherit a urease call for a protein that is not a urease; and they assay negative,
**correctly**.

**This retracts the earlier reading.** The urease section below said these were "genuine 93–98%
identity hits to real *Bacteroides* ureases" and treated them as the posterior being right about
the gene. The hits are genuine; the proteins are not ureases. **The posterior is wrong about the
gene here, not merely mis-read as a phenotype** — so urease is the "reference GPR correctness"
class after all, not the prevalence class, and it is the one FP class where the model has no
defence.

### Retraction: the "placeholder gene id" finding was a pooling artefact

The dig that produced it is withdrawn. `G_195` is **not** a non-gene spanning 1673 reactions:
**619 of the 650 reference models name their genes by a model-local protein index** (`G_<n>` = the
n-th protein of *that* model), and only 30 use locus tags. I pooled `groupby("gene")` **across
models**, so one id denoted a different protein in each of 524 models and its reaction counts were
summed. Per `(model, gene)` — the correct unit — `G_195`'s median is **1 reaction**, and the
global median is 1 with p99 27.

| claim | status |
| --- | --- |
| "96.7% of GPR rows are placeholder rows / not genes" | **wrong** — they are genes under a numeric naming convention |
| "`R_UREA`'s 574 genes is 75 real + 499 placeholders" | **wrong** — it is **814 distinct (model, gene) pairs over 164 models**; the 75 are just the 8 locus-tag models' share |
| "`G_195` carries hexokinase, acetoacetyl-CoA transferase and fatty-acyl-CoA ligase at once" | **wrong** — three different proteins in three different models |
| "placeholder share predicts FPs (0.050 vs 0.351)" | **withdrawn** — it was re-measuring prevalence under a mislabelled variable |
| the real-locus-tag refit is a null | **stands**, and the reason is now clear: `nunique(gene)` collapses ids across models, so `log_genes` reads 574 where the honest count is 814 — a mild undercount, r=0.93 with `log_models`, hence inert |

Numbering integrity checked directly: `B. faecis_MAJ27`'s ids run 2–901 and it has exactly **901
proteins in `refs.faa`**, so the index is sound and the hit→reaction join is **not** a mis-join.
`G_57` maps to `R_UREA` and nothing else in that model. The defect is the assignment itself.

**What survives, and it is the useful part:** 80% of the panel's hit→reaction links, and **99.2% of
those at ≥90% identity**, run through numerically-named genes, which cannot be audited by name —
you have to check the protein. For urease that check fails. **How often it fails in general is now
measured: ~15% of checkable assignments on a core panel of eight reactions** — see the
section above.

**Usefulness:** the urease FP is fully explained, and it is a reference-annotation error rather
than anything about the prior — the one class the model cannot be defended on. The cost was a
self-inflicted detour: a `groupby` on a non-unique key produced a confident, quantified, wrong
finding that survived two commits because every follow-up measurement was consistent *with itself*.
See [[group-by-the-key-that-is-unique]].

## The real-locus-tag refit is a null, and `log_genes` should be deleted rather than fixed — 2026-12-20

The placeholder finding left one testable modelling question: does the prior improve if its
prevalence feature counts real locus tags instead of 96.7%-placeholder rows? Refit and measured
(`compare/refit_realgenes.py`). **`log_models` deliberately untouched** — a placeholder row still
legitimately says "this model contains this reaction", so the model count is sound and only the
gene count was mislabelled.

**Scored on the model's own target, not the panel.** `prior22` ships with **no held-out evaluation
of any kind**, so this adds leave-one-curated-genome-out over the 8 training genomes, target "is
this reaction in the curated GEM", 12 000 SVI steps per fold. Choosing a feature on the validation
panel would be fitting to the test set — the discipline the three refuted fixes earned.

| arm | mean AUROC | mean Brier | vs baseline |
| --- | --- | --- | --- |
| baseline (as shipped) | **0.8829** | **0.1088** | — |
| real locus tags only | 0.8824 | 0.1090 | AUROC −0.0005, better on 4/8 folds |
| **drop `log_genes` entirely** | 0.8827 | **0.1088** | AUROC −0.0002; Brier **better on 6/8** |

**1. The refit is a null** — every per-fold delta is ≤0.0024, a coin flip on both metrics.

**2. And it is not a trivial null, which is what makes it worth having run.** Collinearity over
17 766 reactions: `log_models` vs `log_genes` **Pearson 0.933**, `log_models` vs the real-gene count
**0.394**, `log_genes` vs real **0.456**. So the swap replaced a near-duplicate of `log_models`
with **genuinely different information** and held-out accuracy did not move. The real-gene count
carries nothing about GEM membership beyond model prevalence — sensible, since a curated GEM holds
a reaction because other curated GEMs do, and whether locus tags were recorded is bookkeeping in
the source databases rather than biology.

**3. So the feature should be deleted, not recomputed.** Zeroing `log_genes` outright costs AUROC
0.0002 and nothing on Brier (better on 6 of 8 folds). It is redundant with `log_models` at r=0.93
and mislabelled besides. **Not applied**: changing the shipped posterior would force regenerating
`prior22.tsv.gz`, both null tables and all three scored blocks for a 0.0002 AUROC change, which is
not worth it. Recorded as the correct simplification whenever that file is next rebuilt.

**4. This closes the placeholder question as a description error.** The prior's prevalence signal
lives in `log_models`, which is correctly named and does its job; `log_genes` was a redundant
mislabelled copy. Nothing about [[prevalence-prior-overrides-absent-evidence]] changes — urease is
still carried by prevalence, the prevalence is just counted by the other feature.

**Usefulness:** the fourth proposed model fix in this validation effort, and the fourth refuted —
but the first refuted by a *held-out* measurement rather than by reading the training data. The
durable by-products are the leave-one-genome-out harness (`prior22` had none, so its headline
numbers had never been held out at all) and a concrete deletion to make at the next rebuild.

## The six open cells are two known classes, and the reference "gene counts" are 97% not genes — 2026-12-20

> **Its second half is RETRACTED (2026-12-20): the placeholder finding was a cross-model
> `groupby` artefact.** The six-cell decomposition stands; everything about "placeholder gene
> ids" does not. See "Urease resolved" above.

The triage left six enzyme-assay false positives at 40–70% identity that neither the prevalence
prior nor the weak-homology band explained. Dug in. **They are not one class and not a new
mechanism — and the dig turned up a reference-side defect that matters more than the six.**

### They split by where their probability comes from

`compare/open_cells.py` re-applies the *same* fitted model with each cell's evidence features
zeroed, so `P_prior` is what the posterior would say knowing only which reaction this is. No
refit, no solves.

| assay | organism | reaction | P real | P prior-only | evidence | id% |
| --- | --- | --- | --- | --- | --- | --- |
| 6-phospho-β-galactosidase | *Collinsella aerofaciens* | `R_6PGALSZ_1` | 0.653 | 0.034 | **+0.619** | 58% |
| β-glucosidase | *Collinsella aerofaciens* | `R_BG_CELLB` | 0.813 | 0.077 | **+0.736** | 53% |
| Catalase | *Veillonella parvula* | `R_CAT` | 0.896 | 0.138 | **+0.758** | 68% |
| Alkaline phosphatase | *Collinsella aerofaciens* | `R_ALKP` | 0.939 | **0.454** | +0.485 | 51% |
| Glutamate decarboxylase | *Clostridium perfringens* | `R_GLUDC` | 0.988 | **0.430** | +0.558 | 70% |
| β-galactosidase | *Eggerthella lenta* | `R_LACZ` | 0.735 | **0.152** | +0.583 | 42% |
| *contrast:* urease ×3 (*Bacteroides*) | | `R_UREA` | 0.98 | **0.55** | +0.43 | 93–98% |

**Two mechanisms, both already on file.** The first three have near-zero prior (0.03–0.14) and
tiny but *genuine* reference support (1, 2 and 25 real genes), so a mid-identity hit carries them
— the weak-homology class at higher identity. The last three carry 0.15–0.45 from the prior
alone — the prevalence class, same as urease (0.55). **So "40–70% unexplained" was an artefact of
my own band boundaries**: the triage tested `pid ≤ 40` for weak homology and `pid > 70` for GPR
correctness and left a gap with no mechanism in it. Six cells closed, nothing new.

**And the model is right in both, against its own training target.** Interacting identity with
reference gene count on the 50 832 training rows: at **50–70% identity with 1–2 reference genes
the true rate is 0.909** (n=243), where the model said 0.65 and 0.81 — *conservative*. The
interaction is real but mild (at 40–50% identity: 0.622 with 1–2 genes, 0.942 with >300), and it
never rescues these cells, because the target is GEM membership and the panel measures activity.
Third independent confirmation of [[prevalence-prior-overrides-absent-evidence]].

### `G_195` is not a gene, and 96.7% of the GPR's rows are like it

Chasing whether promiscuous reference genes collect spurious hits found something else
(`compare/gpr_placeholders.py`, no solves). Reference gene ids of the form `G_<digits>` are
placeholders, not locus tags: **`G_195` appears in 524 of the 650 models** and carries hexokinase,
acetoacetyl-CoA transferase and fatty-acyl-CoA ligase simultaneously.

| reaction | "genes" as counted | real locus tags | placeholder | % not a gene |
| --- | --- | --- | --- | --- |
| `R_UREA` | 574 | **75** | 499 | **87%** |
| `R_LACZ` | 812 | **29** | 783 | **96%** |
| `R_GLUDC` | 294 | **17** | 277 | **94%** |
| `R_ALKP` | 718 | **357** | 361 | 50% |
| `R_CAT` | 26 | **25** | 1 | 4% |
| `R_6PGALSZ_1` / `R_BG_CELLB` | 1 / 2 | **1 / 2** | 0 | 0% |

**96.7% of all GPR rows are placeholder rows, and 28% of reactions have gene counts that are
entirely placeholders.** So **this file's own "`R_UREA` has 574 genes across 164 reference models,
the 97.5th percentile" is wrong as stated** — it is 75 real genes and 499 placeholders. Corrected
in place above.

**It is a description error, not necessarily a modelling one.** A placeholder row means "this model
contains this reaction, gene unknown", so the count is a legitimate **model-prevalence** proxy —
which is exactly how the prior behaves. But it must not be called a gene count, and the two cannot
be told apart in the feature as built. Across the observed-negative enzyme cells the placeholder
share predicts the false positive directly: **FP rate 0.050 at <20% placeholder support against
0.351 at >80%** (Spearman 0.669, p=7e-12, n=82) — though that is largely re-measuring prevalence,
which was already known to drive FPs.

~~**Untested, and the one thing that would make this a modelling finding:**~~ **DONE — see the
section above. It is a null**, and so is deleting the feature outright, so the placeholder problem
is confirmed as a description error: prevalence is carried by `log_models`, and `log_genes` was a
redundant mislabelled copy (r=0.93) that should be removed at the next rebuild.

**Usefulness:** six open cells closed without a new mechanism, which is the cheap outcome; and a
reference-side defect that makes every "N genes support this reaction" statement in this project
wrong by 4–96%. The placeholder share is a free per-reaction flag for how much of a reaction's
support is real.

## The shuffled-annotation null: the enzyme result is real, the other two are mostly prior — 2026-12-20

Every AUC in this file answered "better than chance?" with chance never measured. Now measured.
`compare/shuffle_null.py` refits nothing differently — same training data, same seed, same betas,
same reaction effects, **and the refit reproduces the shipped posterior at r = 1.0000** — it
permutes *which reaction each genome's evidence attaches to* and re-applies the model:

- **null A** permutes the evidence block (DIAMOND, Pfam, curated channel) within a genome across
  reactions. Reaction identity, reaction-level provenance and the genome's total evidence budget
  all survive; only the pairing is destroyed. **This is the informative arm** — it separates
  "the evidence points at the right reaction" from "this reaction is usually present".
- **null B** permutes the whole row including reaction identity. Chance.

| block | real | null A | null B | **real − null A** | 95% CI | real − null B | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c enzyme activity | 0.897 | 0.582 | 0.453 | **+0.316** | **[+0.18, +0.46]** | **+0.447** | **[+0.31, +0.58]** |
| b+d carbon-source use | 0.755 | 0.632 | 0.459 | +0.123 | [−0.03, +0.29] | **+0.299** | **[+0.16, +0.44]** |
| a exchange secretion | 0.587 | 0.549 | **0.642** | +0.038 | [−0.11, +0.18] | −0.057 | [−0.21, +0.09] |

(n-weighted, the grouping the published figures use. Pooled: 0.821 / 0.607 / 0.589,
0.782 / 0.641 / 0.590, 0.589 / 0.570 / 0.654. Enzyme accuracy at 0.5 falls 0.791 → 0.560 → 0.537.
CIs: `compare/null_ci.py`, 2000 resamples of cells **within item**, paired across arms.)

**The CIs are not decoration — without them two of the three rows read backwards.** Per-item n is
6–18, so a bare gap is unreadable at this scale: the exchange block's null B came out at **0.642,
*above* its real posterior of 0.587**, which inverts the expected ordering outright. Driven by
three of nine metabolites (ethanol 0.27 → 0.69, L-lactate 0.42 → 0.83, succinate 0.70 → 0.82)
while h2 and formate move the other way — i.e. noise, as the CI confirms.

**1. Only the enzyme block shows the annotation contributing.** +0.316 over the prior-only null
with the CI clear of zero, and +0.447 over chance. Of the 0.44 it sits above chance, **+0.13 is
the reaction prior and +0.32 is a genome's own evidence landing on the right reaction.** Nothing
else here has that margin.

**2. Carbon-source use beats chance and NOT the prior.** +0.299 over null B (CI excludes zero), but
+0.123 over null A with a CI of **[−0.03, +0.29]** that straddles it. So the block is real
information about *which reactions are usually present* and, at this n, carries no demonstrable
genome-specific signal.

**3. Exchange secretion beats neither null.** Both CIs contain zero and `real − null B` is mildly
negative. Not "mostly prior" — **no detectable signal at all**, prior included.

**4. So the earlier "+0.32 / +0.12 / +0.04, an eight-fold spread" over-read two of three
numbers.** Stated honestly there are not three points on a curve but **one block where the
annotation demonstrably works, one where only the prior does, and one where nothing does.** That
is a more useful result than a smooth decline, and it is the opposite of what the raw AUCs
(0.90 / 0.76 / 0.59) suggest — they imply a gentle gradient where there is a cliff.

**5. Run the null *and* its CI before quoting any future AUC.** `shuffle_null.py` writes
`prior22_null{A,B}.tsv.gz`; both scorers take `PRIOR_TSV` and `RUN_TAG`, so a null arm can never
overwrite a baseline. Re-scoring the enzyme block is seconds; the FBA-backed blocks cost one
re-sample each; the CI costs nothing.

### The LP time limit, and the hang

Null B first hung on both FBA-backed blocks — **99% CPU, frozen log, 7 h**, each on the genome
after its last logged one, where every preceding genome took 90–117 s. That is the GLPK
degenerate-cycling failure `CLAUDE.md` records, and a fully scrambled annotation provokes it.
`LP_TIMEOUT` (seconds, 0 = off) now caps every solve via a single `_slim()` wrapper in
`carbon_score.py` and `vfa_posterior.py`; at 10 s both blocks completed and **the cap never fired
once**, so nothing in the table above is truncated and the earlier hang remains unexplained
rather than fixed.

Two traps in adding it, both silent. The counter first tested `solver.status == "time_limit"` —
**optlang's GLPK map only emits optimal/feasible/infeasible/unbounded/undefined**, so a capped
solve would have been counted as nothing and a truncated run would have looked clean; it now
counts any status outside `optimal`/`infeasible`. And `vfa_posterior.py` has no `main()`, so the
helper-insert anchor missed and wrote call sites without definitions — valid syntax, `NameError`
at runtime, caught by an import-time assert rather than by the run.

**Usefulness:** the one number this validation effort lacked, and it narrowed the method's
supported claim to one block. The enzyme arm is validated against a measured floor; the other two
are not distinguishable from their priors. Reusable on any future block for one re-sample.

## The two fixes are refuted, and the posterior was never miscalibrated — 2026-12-19

Asked to implement them. The precondition check — what does the model's **own training data**
say — refutes both, and it should have been the first thing run.

`prior22.py` fits on the 8 curated genomes with the label **"is this reaction in the curated
GEM"**, n = 50 832. Against *that* target:

| training behaviour | true rate |
| --- | --- |
| no evidence at all (no DIAMOND hit, no Pfam) | 0.161 |
| ...of those, reaction rare in reference (≤30 genes) | 0.160 |
| ...of those, reaction **common** (>300 genes) | **0.398** |
| DIAMOND hit at **≤30% identity** | **0.695** |
| DIAMOND hit at >70% identity | 0.950 |

**Both "defects" are correct behaviour.** A widespread reaction with no evidence really is in the
curated GEM 40% of the time, and a 30%-identity hit really does predict membership at 0.70. The
posterior giving 0.346 and 0.768 for those cases is **well fitted**. The panel's 0.105 and 0.000
are a **target mismatch**, not a calibration error: the training label is *reaction membership in
a curated reconstruction*, the panel label is *a measured phenotype*, and a curated GEM carries
reactions for network and biomass reasons that the organism does not display.

**So implementing either fix would have been tuning the prior on the validation set.** Neither is
implemented, and the previous turn's "one-parameter fix identified" is withdrawn. (One caveat
that cuts the other way and cannot be resolved here: the curated GEMs' own gene–reaction
assignments came from homology search, so "≤30% identity predicts membership at 0.70" is
partly circular — the label is not independent of the feature. That weakens the *training*
number without rescuing the proposed fix.)

### What was implemented instead, and what survived

A monotone recalibration from one target to the other — the move `cfs.surrogate.calibrate`
already makes for Head A. `compare/phenotype_calibrate.py`, over all 475 scored validation cells.
**AUC is invariant under a monotone map and cannot score this**; read Brier, log-loss and the
calibration gap.

| | n | observed rate | mean P |
| --- | --- | --- | --- |
| block `a` exchange | 162 | 0.451 | **0.354** — *under*-predicts |
| blocks `b`+`d` carbon | 173 | 0.347 | **0.542** — over-predicts |
| block `c` enzyme | 140 | 0.414 | **0.529** — over-predicts |

**1. A global recalibration fails, because the blocks need opposite shifts.** Fitted on two
blocks and tested on the third, pooled: Brier 0.231 → **0.245**, log-loss 0.839 → **0.906**,
gap 0.136 → **0.179** — worse than shipping it raw. The exchange task under-predicts (a whole
flux route has to work out) while the presence-like tasks over-predict (prevalence prior plus
homology transfer), so no monotone map serves both. **The sign of the target mismatch is
task-dependent**, which is a stronger statement than the mismatch itself.

**2. A per-task one-parameter shift works**, holding out the whole metabolite or assay so no cell
is scored on a map fitted to it:

| | Brier | log-loss | \|mean P − rate\| | accuracy @0.5 |
| --- | --- | --- | --- | --- |
| as shipped | 0.231 | 0.839 | 0.136 | 0.673 |
| **per-task shift (1 parameter)** | **0.211** | **0.762** | **0.000** | **0.700** |
| per-task shift + slope (2 parameters) | 0.302 | 3.596 | 0.198 | 0.685 |
| global shift, fitted on other blocks | 0.245 | 0.906 | 0.179 | 0.679 |

It improves every block individually (Brier 0.288 → 0.280, 0.225 → 0.189, 0.180 → 0.165) and
adds 2.7 accuracy points. **Two parameters overfit at this n** — log-loss 0.50 on the enzyme
block and 4.23 on carbon, a fivefold spread — so the slope term is refuted alongside the rest.

### What this means

**The posterior is not miscalibrated; it answers a different question.** It estimates
P(reaction ∈ a curated reconstruction of this genome), which is what it was fitted on and what
it is good at. Reading it as P(phenotype) is the error, and the error's *direction* depends on
how far the phenotype sits from reaction membership — over-predicting for presence-like
observables, under-predicting for ones that need a flux route.

That is a second, independent route to [[score-the-posterior-s-own-quantity]], and it separates
cleanly from the discrimination result: the AUC curve (presence 0.90 → uptake 0.73 → secretion
0.59) is about **ranking** and is a genuine composition effect; this is about **level**, and it is
task-signed rather than monotone. The two are different failures with different remedies.

**Practical rule, now measured: report the posterior as P(reaction present) with no calibration,
or fit a one-parameter shift per task against that task's own labels. Never calibrate globally,
and never fit a slope at this sample size.**

Three candidate fixes refuted in one pass, two of them before any code was changed, by reading
the training data instead of the validation data. The useful by-product is the pooled
475-cell validation table and a cross-task harness that will refute the next such proposal in
seconds.

## What is left to compare, and the answer is "almost nothing" — 2026-12-19

Asked directly: is there a list of disagreements to resolve, or are more comparisons needed?
Triaging every disagreement already on disk (`prevalence_prior.py` section 2b/2c) says **neither
is the bottleneck**, because the disagreements have one shape.

**The error direction is set by the reference set, not by the organism.** Binning the 140 enzyme
cells by how many genes the binding reaction has in the reference GPR set:

| the reaction in the reference | n | observed rate | **false-negative rate** | **false-positive rate** |
| --- | --- | --- | --- | --- |
| rare, ≤30 genes | 57 | 0.28 | **0.500** | 0.073 |
| mid, 31–300 | 17 | 0.41 | 0.000 | 0.100 |
| common, >300 | 66 | 0.53 | 0.057 | **0.484** |

A near-perfect flip: a reaction the reference barely represents is missed half the time, a
reaction it represents heavily is asserted wrongly half the time. **Urease, the saturated
phosphatase and sugar columns, and the ten enzyme false negatives are all this one bias**, seen
from its two ends. It is not a per-organism or per-pathway phenomenon and no amount of further
literature comparison will change the diagnosis.

All 29 enzyme-block disagreements:

| cause | n | status |
| --- | --- | --- |
| FP, weak homology ≤40% identity | 8 | correct for GEM membership, wrong as phenotype |
| FN, no sequence hit, reaction rare in reference (≤30 genes) | 8 | reference coverage — the search had nothing to find |
| FP, unexplained, 40–70% identity | 6 | **genuinely open** |
| FP, strong hit >70% identity | 4 | reference GPR correctness — unresolvable from inside |
| FN, no sequence hit, reaction common in reference | 2 | search sensitivity, not coverage |
| FP, prevalence prior with no evidence at all | 1 | same — correct for its own target |

So **9 of 29 are the target mismatch, 10 more are the reference set's composition, and 6 are
open.** More comparisons would add n to a conclusion already reached;
resolving disagreements one at a time would mostly re-derive the same bias.

### What to do instead, in order

1. ~~**Implement the two identified fixes and re-score.**~~ **DONE AND REFUTED — see the
   section above.** Both behaviours are correct against the model's own training target, so
   changing either would have been tuning the prior on the validation set. What replaced them:
   a per-task one-parameter recalibration, which is implemented and validated; a global one is
   refuted because the blocks need opposite shifts.
2. ~~**The six open cells, which is the whole useful disagreement list.**~~ **DONE 2026-12-20 —
   see the section above.** They are two known classes, not one new one: three are carried by a
   mid-identity hit over a near-zero prior, three by the prevalence prior, and the "40–70%
   unexplained" bucket was an artefact of the triage's own band boundaries. The model is
   conservative against its own training target in the first group. The dig's real finding is
   elsewhere — **96.7% of the reference GPR's gene rows are placeholder ids.** The organism labels
   in the original version of this item were also wrong (they came from a mis-joined species map):
   the cells are on *C. aerofaciens*, *E. lenta*, *V. parvula* and *C. perfringens*.
3. **The three *Bacteroides* ureases need a genome check, not literature.** Europe PMC has
   nothing either way. The question is whether `ureDEFG` and a nickel transporter are present —
   structural subunits without the activation machinery give apo-enzyme, which would make the
   posterior right about the gene and the assay right about the activity. One `hmmsearch` over
   three proteomes.
4. ~~**A shuffled-annotation control, which nothing here has.**~~ **DONE 2026-12-20 — see the
   section above.** Both arms on all three blocks, with bootstrap CIs. It repriced the whole
   comparison: the annotation demonstrably contributes **only on the enzyme block** (+0.32, CI
   clear of zero); carbon-source use beats chance but not the reaction prior, and exchange
   secretion beats neither.
5. **More comparison, last and narrowly.** The one gap worth filling is *balance*, not volume:
   8 of the 10 assays with both classes have n ≤ 13, and the folate column (8 producers vs 13
   non-producers) is still the best-balanced untested split in the census. But a monoculture VFA
   panel on the modelled mGAM remains worth more than any further table-mining, because it
   matches the medium exactly.

**What this says about the method, which is what was asked:** the comparison framework has done
its job — it localised the gap and then, when asked to fix it, refuted its own prescription by
checking the training data. **Revised reading: there is no calibration defect to fix**; there is
a target mismatch whose sign depends on the task, plus a reference-composition bias that is
correct behaviour for the target the model was fitted on. The framework's remaining weakness is
~~**no null model** (item 4)~~ — now run, and it was worth more than any of the
comparisons it priced — and small per-cell n. Neither is fixed by more literature.

## Carbon-source use (blocks b + d): AUC 0.76, between the other two — 2026-12-19

> **Corrected 2026-12-19, and the correction is a process failure worth more than the numbers.**
> Every figure in this section was first published from the **8-sample pilot**, not the
> 30-sample run, because the 30-sample job was launched with `nohup … &` — the wrapper exited
> immediately, fired a completion notification, and the real work ran on while I scored the
> file still on disk. Caught by the shuffled-annotation null, when `carbon_report.py` run on
> the same path gave different per-metabolite AUCs than it had printed. A tagged regeneration
> is **bit-identical on all 173 cells** to the file now on disk, so the file was never corrupt
> and the *published* numbers were wrong. The headline moves 0.725 → **0.755** and one
> conclusion is withdrawn (sucrose). See [[a-background-wrapper-is-not-the-job]].

**Correction to the note below: block `b` is not the same exchange task as block `a`.** It is
almost entirely *uptake* of sugars — the classic "acid from X" / "grows on X" panel, which
BacDive assays in a rich basal medium — plus indole and acetoin secretion. Block `d` (Madin,
10 rows) is the same thing. 25 of their 30 metabolites map into the bacterial universe.

Two probes per (genome, metabolite), both on networks sampled from the annotation posterior by
`gibbs_networks` exactly as `vfa_posterior.py` samples them (30 samples, `p_cur`, patched
universe, viability a sampled property). `compare/carbon_score.py`, scored by
`compare/carbon_report.py`:

- **capability** — with X supplied and the rest of the medium intact, can the network take X up
  (secrete it, for the secretion rows) while growing? The analogue of the VFA export test.
- **benefit** — does opening X raise growth above the same medium without it? `handover_census.py`'s
  recipient test.

| metabolite | n obs | n not | mean P obs | mean P not | AUC |
| --- | --- | --- | --- | --- | --- |
| L-arabinose | 2 | 7 | 0.90 | 0.15 | **1.00** |
| lactose | 5 | 4 | 0.58 | 0.17 | **1.00** |
| trehalose | 4 | 4 | 0.89 | 0.53 | **1.00** |
| D-xylose | 3 | 4 | 1.00 | 0.33 | **1.00** |
| rhamnose | 1 | 6 | 0.53 | 0.16 | 0.92 |
| raffinose | 7 | 7 | 0.61 | 0.32 | 0.86 |
| indole (secretion) | 3 | 11 | 0.69 | 0.37 | 0.83 |
| maltose | 6 | 3 | 0.80 | 0.53 | 0.78 |
| nitrate | 2 | 12 | 0.80 | 0.65 | 0.77 |
| sucrose | 6 | 3 | 0.82 | 0.73 | 0.72 |
| cellobiose | 2 | 4 | 0.45 | 0.48 | 0.50 |
| mannose | 7 | 7 | 0.78 | 0.80 | **0.46** |
| D-glucose | 4 | 3 | 0.88 | 0.90 | **0.42** |
| salicin | 2 | 5 | 0.07 | 0.13 | **0.20** |
| glycerol / mannitol / sorbitol | 0 | 6 / 8 / 9 | — | 0.75 / 0.33 / 0.47 | degenerate |

**n-weighted mean AUC 0.755** over the 134 two-class cells, pooled 0.782 over all 173. As a
classifier on the 162 cells where the draft also has a call:

| | accuracy | sensitivity | specificity |
| --- | --- | --- | --- |
| posterior capability, threshold 0.5 | **0.679** | 0.911 | 0.557 |
| posterior capability, threshold 0.7 | 0.667 | 0.589 | 0.708 |
| **CarveMe draft** (same cells) | 0.512 | 0.750 | 0.387 |

1. **It lands between the other two blocks, and that is the point.** Reaction presence 0.90,
   carbon-source uptake **0.76**, exchange secretion 0.59 — on the same posterior, scored the
   same day. Uptake is presence plus a transporter and a catabolic route; secretion is presence
   plus a whole flux distribution and its direction. **Accuracy decays monotonically with how
   far the scored observable sits from the fitted quantity**, which is a sharper version of the
   block `c` finding than block `c` alone could give.
2. **It beats the draft again** (+0.16 accuracy, +0.16 sensitivity, +0.16 specificity — all
   three this time), so the block `c` result was not a property of enzyme assays.
3. **Three inversions, all common sugars, and they are saturated rather than wrong.** Glucose
   0.88 vs 0.90, mannose 0.78 vs 0.80, salicin 0.07 vs 0.13 — the first two have both classes
   high, so the AUC reads below 0.5 on a few cells' noise. Every network can take up glucose; the
   assay nonetheless records strains that do not ferment it. (**Sucrose was listed here from the
   pilot at 0.33 and is withdrawn** — it reads 0.72 on the full run. Cellobiose is exactly 0.50,
   i.e. no information, not an inversion.) **A metabolite whose P is high in both
   classes should be reported and not concluded from** — the same rule the acetate column and
   alkaline phosphatase already earned, now with a third instance and a shared cause (next
   section).
4. **Sorbitol is a second urease**: 0 of 9 organisms use it, mean P 0.47, invisible to AUC.
   Glycerol likewise at 0.75 on 6.
5. **The benefit probe ranks as well and cannot be thresholded.** AUC 0.771 / pooled 0.788,
   indistinguishable from capability — but mean P is 0.19 against 0.05, so sensitivity collapses
   to 0.151 at a 0.3 threshold and 0.057 at 0.5. On a rich medium almost nothing raises growth.
   **Changing the probe moved the calibration and not the ranking**, which is the same split as
   the butyrate column: these numbers are usable as scores and not as probabilities.

### Five more activities the universe cannot express

Glycogen (`glygn2`), inulin, pullulan and starch (`strch1`) have **no exchange in the bacterial
universe**, plus D-tagatose. Four of the five are polysaccharides — which is *Bacteroides*'
defining capability, the polysaccharide utilisation loci being the reason the genus dominates
the gut. Together with the α-fucosidase / NAG-ase / β-glucuronidase gap from the enzyme block,
**every one of the universe's blind spots found so far is in extracellular polymer and glycan
foraging.** That is one coherent gap rather than six scattered ones, and it is the capability
class this panel's most abundant organisms are selected for.

## Why urease is called: a prevalence prior and twilight-zone homology — 2026-12-19

Urease scored mean P 0.63 on 13 organisms none of which show the activity. Tracing it needed no
solves (`compare/prevalence_prior.py`) and splits into three mechanisms, two of which generalise
far past urease.

| genome | DIAMOND | p_cur |
| --- | --- | --- |
| 16 genomes with no DIAMOND hit and no Pfam | — | **0.38–0.55** |
| *F. nucleatum* | 54 bits, **26.2%** id | 0.857 |
| *C. aerofaciens* | 50 bits, **27.6%** id | 0.859 |
| *C. saccharolyticum* | 47 bits, **29.9%** id | 0.902 |
| *B. fragilis* | 573 bits, 92.9% id | 0.981 |
| *B. uniformis* | 598 bits, 96.6% id | 0.980 |
| *B. thetaiotaomicron* | 594 bits, 98.0% id | 0.983 |

**1. A prevalence prior overrides absence of evidence.** With no sequence evidence at all the
posterior should fall back to a base rate; measured on the enzyme cells it mostly does — for
reactions with ≤20 genes in the reference GPR set, mean P **0.110** against an observed rate of
**0.143**, which is good calibration. But P tracks reference prevalence instead of the base rate:

| reference genes for the reaction | n cells | observed rate | mean P |
| --- | --- | --- | --- |
| ≤ 20 | 42 | 0.143 | **0.110** |
| 21–100 | 4 | 0.500 | 0.172 |
| 101–400 | 9 | 0.000 | **0.342** |
| > 400 | 19 | 0.105 | **0.346** |

**R_UREA has 574 genes across 164 reference models — the 97.5th percentile of all reactions.**
(**Corrected twice, 2026-12-20.** An intermediate note claiming 499 of these are "placeholders" is
itself retracted; the honest count is **814 distinct (model, gene) pairs over 164 models**, since
`nunique(gene)` collapses model-local ids. The percentile stands.)
So a widespread reaction with zero evidence in *this* genome lands near 0.35–0.45 where the
*phenotype* base rate is ~0.10, and that is most of urease's 13 organisms. **The training data
says 0.398 for that band**, so this too is the posterior correctly reporting GEM membership and
being read as a phenotype. The other reactions in the >400 band
are `R_ALKP`, `R_LACZ`, `R_GALS3` and `R_BGLA` — **the saturated assays from the block `c`
table and the saturated sugars from the carbon table are the same reactions**, so one mechanism
explains three separate "high in both classes" observations. *(The obvious suspect, a GPR
parsing artefact inflating the gene count, was checked and refuted: `M. populi`'s 483 urease
rows are gene × protein pairs, 20 unique genes, which is a plausible operon plus paralogues.)*

**2. Twilight-zone homology is priced like real homology.** Across every DIAMOND-supported call
in the panel, P barely moves with identity while precision moves a great deal:

| identity | n calls | median p_cur | precision of calls at P ≥ 0.5 (enzyme cells) |
| --- | --- | --- | --- |
| ≤ 30% | 2887 | 0.768 | **0.000** (n = 4) |
| 30–40% | 7085 | 0.833 | 0.667 (n = 12) |
| 40–50% | 5364 | 0.893 | 0.833 (n = 6) |
| 50–70% | 7787 | 0.945 | 0.706 (n = 17) |
| > 70% | 4212 | 0.987 | **0.852** (n = 27) |

A 27% identity hit is twilight-zone — no evidence of shared function — and it carries median P
**0.77**, which is where urease's *F. nucleatum*, *C. aerofaciens* and *C. saccharolyticum*
calls come from. The validation n in the weak bands is small (4 and 12 cells) and cannot carry
the claim alone; **the exposure is what matters — 2887 reaction calls in the panel sit at ≤30%
identity with median P 0.77.** ~~a one-parameter fix: make the DIAMOND channel depend on
identity.~~ **REFUTED the same day** — in the model's own training data a ≤30% identity hit
predicts curated-GEM membership at a true rate of **0.695**, so the channel is correctly fitted
and only mis-*read*. See "The two fixes are refuted" above.

**3. The three *Bacteroides* are a different problem and may not be an error at all.** 93–98%
identity, 573–598 bits — the gene really is there. The reference set contains nine
*Bacteroides*/*Parabacteroides* models asserting urease, **including *Bacteroides ureolyticus***,
named for exactly this activity. So the homology is to a genuine *Bacteroides* urease and the
posterior is reporting it correctly; BacDive measures no activity. Three readings are open and
this document cannot choose between them: the reference GPRs transferred an annotation nobody
measured, or the structural genes are present without the nickel accessory machinery that
activates them, or the assay conditions do not elicit it. **A literature pass found nothing
either way** — Europe PMC has no paper addressing urease presence or activity in *B. fragilis*,
*B. thetaiotaomicron* or *B. uniformis* (searched 2026-12-19; the hits are all *H. pylori*).
**What is certain is the limit: no posterior over a reference set can tell a correct reference
GPR from a wrong one.** That is the same ceiling the exchange scoring found, reached from the
sequence side instead of the simulation side.

## Scored on reaction presence instead: AUC 0.90, and it beats the draft it came from — 2026-12-19

Block `c` of the same AGORA2 table is **BacDive enzyme activities** — chromogenic whole-cell
assays for 21 enzymes across 13 of the panel's genomes, 430 rows. It is a better test of this
project's quantity than block `a` was, because an enzyme assay asks whether the organism *has*
the reaction, which is exactly what `prior22`'s per-(genome, reaction) posterior models. No FBA,
no medium, no flux, no composition. Assays mapped to universe reactions by EC with a name
fallback (`compare/enzyme_map.py`), the mapping curated **before** any probability or
observed value was read; scored by `compare/enzyme_score.py` into `compare/enzyme_score.tsv`.
Truth is recoverable from the TP/FN/TN/FP labels, which agree across all six tools on every
one of the 430 rows.

P(reaction present), `p_cur` arm (the one `vfa_posterior.py` uses), max over the mapped set:

| assay | n obs | n not | mean P obs | mean P not | AUC |
| --- | --- | --- | --- | --- | --- |
| alpha-glucosidase | 8 | 3 | 0.96 | 0.36 | **1.00** |
| alpha-galactosidase | 7 | 6 | 0.97 | 0.55 | **1.00** |
| beta-galactosidase | 9 | 4 | 0.83 | 0.52 | **1.00** |
| arginine dihydrolase | 4 | 7 | 0.57 | 0.08 | **1.00** |
| glutamate decarboxylase | 4 | 7 | 0.99 | 0.43 | 0.96 |
| alpha-arabinosidase | 3 | 8 | 0.39 | 0.12 | 0.96 |
| tryptophanase | 3 | 9 | 0.41 | 0.13 | 0.93 |
| beta-glucosidase | 8 | 4 | 0.72 | 0.34 | 0.84 |
| alkaline phosphatase | 7 | 5 | 0.95 | 0.86 | 0.63 |
| catalase | 2 | 3 | 0.20 | 0.40 | **0.33** |

**n-weighted mean AUC 0.897 over 111 scored cells, against 0.586 for the same posterior on
exchange.** As a classifier on the 134 cells where the CarveMe draft also has a call:

| | accuracy | sensitivity | specificity |
| --- | --- | --- | --- |
| posterior, threshold 0.3 | 0.657 | 0.842 | 0.519 |
| **posterior, threshold 0.5** | **0.791** | **0.825** | 0.766 |
| posterior, threshold 0.6 | 0.799 | 0.825 | 0.779 |
| **CarveMe draft** (AGORA2's own labels, same cells) | 0.687 | 0.596 | 0.753 |

1. **The exchange failure was in the composition, not in the posterior.** Same panel, same
   posterior, same day: 0.59 going through presence → FBA → flux → exchange, 0.90 read off
   presence directly. So the earlier ceiling statement needs narrowing — it is a ceiling on
   *predicting exchange phenotypes by simulating a draft network*, not on the reaction-presence
   posterior, which is the thing this project actually fits.
2. **It beats the draft it was built from, and the gain is sensitivity** — 0.825 against 0.596
   at equal specificity, i.e. it recovers capabilities CarveMe dropped. On the 44 cells where
   the two disagree the posterior is right **29 to 15**, spread over 8 of 13 assays rather than
   carried by one; the largest single block is beta-galactosidase (9–2), where the draft calls
   lactose utilisation absent in nine organisms that demonstrably have it. **This is the first
   measurement in the project showing the posterior adds information to the draft rather than
   smoothing it.**
3. **Robust on all three axes that could have faked it.** Prior arm: `p_with` 0.872, `p_no`
   0.891, `p_cur` 0.897. Leave-one-assay-out: 0.877–0.917, so no assay carries it. Threshold:
   accuracy is flat 0.76–0.80 from 0.5 to 0.9 and peaks at 0.6, so 0.5 is not a chosen operating
   point.
4. **Urease is the false positive the AUC table cannot show, and it is the haem finding again.**
   Zero of 13 organisms show urease activity, mean P **0.63**, three at 0.99 — invisible above
   because with no positive class there is no AUC. The CarveMe draft over-calls it too (5 FP),
   so this is inherited rather than introduced. **A degenerate assay needs its own one-sided
   report**; `enzyme_score.py` now prints one. **Traced — see the urease section above**: a
   prevalence prior plus twilight-zone homology, and the same mechanism explains why alkaline
   phosphatase is saturated here and glucose/sucrose/mannose are saturated in the carbon table.
5. **Catalase inverts (AUC 0.33) on n = 2 vs 3.** Noted, not interpreted.

### Four activities the universe cannot express at all

β-glucuronidase (generic GUS — the universe has only α-glucuronidase and a 1-O-methyl-β
variant), α-fucosidase, β-mannosidase and N-acetyl-β-glucosaminidase (only the peptidoglycan
anhydro-MurNAc hydrolyses) have **no representing reaction**, so no posterior over this universe
can score them. AGORA2's own labels confirm the consequence and extend it:

| | CarveMe | AGORA2 (curated) |
| --- | --- | --- |
| α-fucosidase | FN 6, TN 18, **TP 0** | FN 6, TN 18, **TP 0** |
| N-acetyl-β-glucosaminidase | FN 8, TN 14 | FN 8, TN 15 |
| β-glucuronidase | TN 23, FN 1 | TN 21, FN 1, FP 3 |

**Manual curation does not fix it either** — AGORA2 misses every observed fucosidase and every
observed NAG-ase in the panel, identically to CarveMe. These are the mucin- and
glucuronide-foraging activities that structure gut ecology (*Bacteroides* fucose scavenging,
GUS-mediated glucuronide deconjugation), so this is a shared blind spot of the whole
reconstruction literature, not a CarveMe defect. **It is a universe-content gap, and it is the
one class of error more sampling and better curation both leave untouched.** It belongs with the
`adocbl_c` absence as something to fix in the universe or declare out of scope.

The three arylamidase assays (leucine, alanine, leucyl-glycine) are **unscoreable** rather than
wrong: the universe carries ~35 substrate-specific dipeptidases but no generic exopeptidase
activity, so mapping them makes max-P ~1 for everything. Corroboration that this was the right
call: CarveMe scores **19 FP of 24** on leucine arylamidase and AGORA2 18 of 24 — the only thing
both tools do there is over-call.

## Scored on exchange phenotypes: mean AUC 0.59 — 2026-12-19

AGORA2's Supplementary Table S4c is the comparator this document asked for, and it is better
than the AGORA2 models themselves: it lists, per strain and per exchange, the **experimentally
observed** uptake and secretion from three curated datasets (NJC19, BacDive, Madin), together
with how AGORA2, KBase, BiGG, **CarveMe**, gapseq and MAGMA each scored on it. Extracted to
`compare/njc19_panel.tsv` (6392 rows) and `compare/njc19_observed.tsv`; scored by
`compare/njc19_score.py`. **18 of the 21 panel species are covered** (missing: *E. bolteae*,
*L. saccharolyticum*, *B. gnavus*), across 1–26 AGORA2 strains each — so this is a
species-level, different-strain comparison, not a matched one.

P(export) from `compare/vfa_posterior.tsv` against NJC19 observed secretion, 18 genomes:

| metabolite | n obs | n not | mean P obs | mean P not | AUC | p |
| --- | --- | --- | --- | --- | --- | --- |
| propionate | 9 | 9 | 0.49 | 0.36 | **0.72** | 0.12 |
| H2 | 10 | 8 | 0.27 | 0.15 | 0.71 | 0.15 |
| succinate | 7 | 11 | 0.64 | 0.59 | 0.70 | 0.17 |
| butyrate | 5 | 13 | 0.12 | 0.09 | 0.66 | 0.31 |
| acetate | 14 | 4 | 0.26 | 0.19 | 0.64 | 0.42 |
| formate | 8 | 10 | 0.20 | 0.21 | 0.57 | 0.62 |
| L-lactate | 13 | 5 | 0.69 | 0.71 | **0.42** | 0.66 |
| ethanol | 7 | 11 | 0.31 | 0.50 | **0.27** | 0.11 |
| D-lactate | 0 | 18 | — | — | degenerate | — |

**n-weighted mean AUC 0.586**, and **not one metabolite reaches significance** (all p >= 0.11).
Two are inverted — ethanol at 0.27 is the nearest thing in the table to a significant result
and it points the wrong way. The ordering is the same one the literature pass found: propionate
best, butyrate weak, and the succinate/propionate pair (the widely annotated
methylmalonyl-CoA route) carrying what signal there is.

As a classifier over the same 8 exchanges x 18 genomes (144 calls), against AGORA2's own
published numbers on the full NJC19 dataset:

| | accuracy | sensitivity | specificity | n |
| --- | --- | --- | --- | --- |
| this posterior, threshold 0.3 | 0.56 | 0.60 | 0.51 | 144 calls |
| this posterior, threshold 0.5 | 0.52 | 0.37 | 0.68 | 144 calls |
| **CarveMe** (AGORA2's evaluation) | 0.577 | 0.583 | 0.278 | 5308 models |
| **AGORA2** (manually curated) | **0.821** | **0.829** | 0.438 | 5319 models |

**The posterior lands on CarveMe's accuracy, which is where it should land** — it is built from
the CarveMe universe, so this is a consistency check passing rather than a disappointment. It
does buy specificity (0.51 against 0.278), which is the one thing sampling over
annotation-consistent networks ought to buy: it declines to assert capabilities the annotation
does not support. **What it cannot buy is the 0.25 accuracy points between any draft
reconstruction and the curated one.** Sampling over networks consistent with an annotation
cannot add knowledge the annotation does not contain, and that gap is the project's real
ceiling on this task, independent of how the posterior is built. **Read "this task" strictly:**
the block `c` section above scores the same posterior at AUC 0.90 on reaction presence, so the
ceiling is on predicting exchange phenotypes by simulating a draft network, not on the posterior.

Caveats, because the comparison is indicative and not matched: 144 calls against their
thousands; different strains of the same species; a different medium; and the AUCs rest on
n_obs of 5–14, which is why nothing is significant. **The ceiling statement does not depend on
any of that** — it is read off their two rows, not ours.

### CarveMe's recall on these very species

The same table gives CarveMe's recall of observed exchanges per panel species — the fraction of
experimentally observed uptakes and secretions its reconstruction reproduces:

| | recall | | recall |
| --- | --- | --- | --- |
| *F. nucleatum* | 0.84 | *C. aerofaciens* | 0.54 |
| *S. parasanguinis* | 0.71 | *E. rectale* | 0.46 |
| *S. salivarius* | 0.61 | *R. intestinalis* | 0.45 |
| *C. comes* | 0.58 | *M. smithii* | 0.44 |
| *E. ramosum*, *D. formicigenerans* | 0.57 | *V. parvula* | 0.43 |
| *B. uniformis*, *B. vulgatus*, *B. theta* | 0.40–0.41 | *P. merdae* | 0.35 |
| *C. perfringens* | 0.37 | *B. fragilis* | 0.25 |
| | | ***E. lenta*** | **0.00** (0 of 25) |

Median ~0.45. **CarveMe misses more than half of the observed exchange phenotypes of the panel's
own organisms, and all of *E. lenta*'s.** That is published, independent, and it is the same
failure mode as the butyrate result: false negatives on things the organism demonstrably does.
It is also the strongest available argument that the reconstruction, not the posterior over it,
is where the error budget sits.

## The butyrate posterior: weakly ranked, badly calibrated — 2026-12-19

The literature column below was filled in and the pre-stated scoring rule applied. Spearman
rank correlation between P(export) and the literature ordinal (0 = not a product, 1 = minor,
2 = major), across the 21-genome panel:

| metabolite | rho | p | mean P on major producers | mean P on non-producers |
| --- | --- | --- | --- | --- |
| butyrate | **+0.21** | 0.37 | **0.12** (n=5) | **0.13** (n=16) |
| propionate | **+0.48** | **0.029** | 0.55 (n=5) | 0.36 (n=14) |
| acetate | +0.39 | 0.084 | 0.32 (n=14) | 0.24 (n=4) |

**RETRACTED within the same day, and the retraction is the useful part.** This table first read
as "the butyrate posterior carries no information": the five organisms whose major product is
butyrate (*R. intestinalis*, *E. rectale*, *C. comes*, *C. perfringens*, *F. nucleatum*) average
P = 0.12 against P = 0.13 for the sixteen that do not. The independent NJC19 scoring above picks
out **exactly the same five organisms** as observed butyrate secretors — so the literature column
is corroborated — and gives butyrate AUC **0.66**, i.e. the *ranking* is weakly correct, with
mean P 0.12 against 0.09. The two measurements agree; "no information" overstated them.

The accurate statement is **the probabilities are not calibrated, and n = 5 cannot support more
than that**. A canonical butyrate producer scores 0.12, so no threshold separates the classes
usefully, and the ordering that does exist is not significant (p = 0.31). An export probability
that is right in rank and an order of magnitude low in level is not a probability — it is a
score, and it should be reported as one until something calibrates it.

**Both directions still fail, and that part stands.** The single highest P(butyrate) in the
panel, **0.77 for *Enterocloster bolteae***, is on an organism whose species description gives
acetate and lactate and no butyrate at all — and *E. bolteae* is one of the three species NJC19
does not cover, so nothing independent contradicts the species description here.

**Propionate is the one axis that ranks correctly** (rho p = 0.029 against the literature
ordinal; AUC 0.72 against NJC19, the best of the nine there too), and it is carried by the
four *Bacteroides* plus *V. parvula* — organisms whose propionate route (succinate
decarboxylation, methylmalonyl-CoA) is widespread in the universe and well annotated. Note the
two scorings disagree on *where* its errors are: the literature ordinal scores *R. intestinalis*
and *E. rectale* as propionate non-producers, and NJC19 records propionate secretion for both.
**Where two curated sources disagree, the prediction is unscoreable, not correct** — treat those
two cells as missing rather than as hits. The
butyrate route is the one that depends on a handful of reactions (`BUTCT`, `BUTKr`, the
butyryl-CoA dehydrogenase/Etf complex) whose direction and presence the bounds review has
already shown to be fragile.

**Acetate is a near-constant ordinal** (14 of 21 major) and its rho should not be read as
evidence either way. The informative acetate claim is the *sign*: three panel members are net
acetate **consumers** (*R. intestinalis*, *E. rectale*, *M. smithii*) and a fourth
(*E. lenta*) uses acetate as a carbon source. P(export) cannot express that, which is a
representational gap, not an accuracy one — see "What the P(export) framing cannot say" below.
**NJC19 confirms the sign independently**: it records acetate as an observed *uptake* for
*R. intestinalis* and *M. smithii*, and no acetate secretion at all for *E. lenta* (whose only
observed secretion in the whole dataset is menaquinone-8).

## The panel, with predictions scored against the literature

P(export) from the posterior over networks consistent with each genome's annotation
(`compare/vfa_posterior.tsv`, 30 samples, patched universe, no gap-fill). **Capability
probabilities under annotation uncertainty, not predicted fluxes.**

Ordinal: **2** = major product, **1** = minor/variable, **0** = not a product. Confidence:
**[A]** species description or dedicated paper, **[B]** genus-level authority applied to the
species, **[C]** inferred, needs checking.

| genome | species | P(but) | P(prop) | P(ace) | known products | but | prop | ace |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CP001726.1 | *Eggerthella lenta* | 0.03 | 0.27 | 0.40 | **asaccharolytic**; arginine -> ornithine + citrulline + NH3 for ATP; **consumes acetate as C source** [A] | 0 | 0 | 0 |
| CP048433.1 | *Collinsella aerofaciens* | 0.00 | 0.13 | 0.07 | H2, ethanol, formate, lactate from glucose; little acetate [A] | 0 | 0 | 1 |
| AAXE02 | *Parabacteroides merdae* | 0.00 | 0.63 | 0.30 | acetate + succinate major; propionate variable [B] | 0 | 1 | 2 |
| CP000139.1 | *Bacteroides vulgatus* | 0.20 | 0.40 | 0.40 | acetate, propionate, succinate [B] | 0 | 2 | 2 |
| CP040530.1 | *Bacteroides thetaiotaomicron* | 0.33 | 0.67 | 0.37 | acetate, propionate, succinate [A] | 0 | 2 | 2 |
| CR626927.1 | *Bacteroides fragilis* | 0.20 | 0.53 | 0.23 | acetate, propionate, succinate [B] | 0 | 2 | 2 |
| FNPN01 | *Bacteroides uniformis* | 0.37 | 0.43 | 0.40 | acetate, propionate, succinate [B] | 0 | 2 | 2 |
| GCA_000151225.1 | *Methanobrevibacter smithii* | 0.00 | 0.10 | 0.07 | **CH4 from H2+CO2**, also formate; **needs acetate as C source**; lacks CODH [A] | 0 | 0 | 0 |
| ABCC02 | *Enterocloster bolteae* | **0.77** | 0.63 | 0.57 | **acetate + lactate** from glucose; **no butyrate** — highest P(but) in panel, FAILS [A] | **0** | 0 | 2 |
| ABFX02 | *Thomasclavelia ramosa* (*E. ramosum*) | 0.00 | 0.37 | 0.27 | acetate, formate, lactate [B] | 0 | 0 | 2 |
| ABYJ02 | *Roseburia intestinalis* | **0.03** | 0.53 | 0.23 | **butyrate** major (via `BUTCT`, no butyrate kinase); **net acetate consumer** — FAILS [A] | **2** | 0 | 0 |
| CP001820.1 | *Veillonella parvula* | 0.03 | **0.73** | 0.57 | lactate -> propionate + acetate + CO2 + H2; **cannot ferment sugars** [A] | 0 | 2 | 2 |
| CP002109.1 | *Lachnoclostridium saccharolyticum* | 0.07 | 0.30 | 0.30 | acetate, ethanol, lactate, H2, CO2 from carbohydrate [B] | 0 | 0 | 2 |
| CP009913.1 | *Streptococcus salivarius* | 0.00 | 0.17 | 0.03 | **lactate** (homolactic on excess glucose); formate + acetate + ethanol when C-limited [A] | 0 | 0 | 1 |
| CP027002.1 | *Blautia gnavus* (*R. gnavus*) | 0.00 | 0.30 | 0.27 | acetate, formate, lactate, ethanol, succinate [B] | 0 | 0 | 2 |
| CP070062.1 | *Coprococcus comes* | 0.30 | 0.37 | 0.20 | **butyrate** + acetate, formate; propionate variable [B] | **2** | 1 | 2 |
| DACTBY01 | *Clostridium perfringens* | 0.13 | 0.30 | 0.13 | **butyrate** + acetate + lactate, H2, CO2 [A] | **2** | 0 | 2 |
| GCA_000164675.2 | *Streptococcus parasanguinis* | 0.00 | 0.27 | 0.10 | **lactate**; H2O2; mixed acid when C-limited [B] | 0 | 0 | 1 |
| GCA_000169235.1 | *Dorea formicigenerans* | 0.07 | 0.50 | 0.23 | **formate** (named for it) + acetate, lactate, ethanol, H2 [A] | 0 | 0 | 2 |
| GCA_000209935.1 | *Agathobacter rectalis* (*E. rectale*) | 0.03 | 0.43 | 0.27 | **butyrate** major; **net acetate consumer** — FAILS [A] | **2** | 0 | 0 |
| GCA_000007325.1 | *Fusobacterium nucleatum* | 0.10 | **0.77** | 0.17 | **butyrate** major, from glutamate/lysine; also acetate, formate, lactate. **Propionate not a product** — the 0.77 is a false positive [A] | **2** | **0** | 2 |

Note `GCA_000151225.1` **is** *M. smithii* — the panel contains the archaeon, and it was
annotated against the bacterial universe until 2026-12-19 (`_domains.py` now fixes this).

### The four clean failures, in order of how much they should be chased

1. ***E. bolteae* P(butyrate) = 0.77 on a non-producer.** The only large false positive in the
   butyrate column, and the opposite error to *Roseburia*: whatever route the posterior opens
   here is open in 23 of 30 sampled networks. A single-genome trace of which reactions carry
   butyryl-CoA to butyrate in those networks is the cheapest next step, and it tests the same
   `BUTCT` direction question from the other side. **A bounds error that creates a capability
   is as informative as one that removes it, and far easier to localise** — there is a specific
   flux path to read off.
2. ***R. intestinalis* 0.03 and *E. rectale* 0.03 on canonical producers.** Already traced to
   `BUTCT`. The remaining question is why the fix did not move the posterior.
3. ***F. nucleatum* P(propionate) = 0.77 on an organism with no propionate route.** Second
   largest false positive in the panel. *Fusobacterium* is proteolytic — butyrate from
   glutamate via 2-hydroxyglutarate, and from lysine — so a propionate capability is most
   likely a reversed or mis-bounded methylmalonyl-CoA/succinate step reachable from its amino
   acid catabolism.
4. ***E. lenta* P(acetate) = 0.40 with the sign inverted.** It is asaccharolytic and uses
   acetate as a carbon source (Noecker et al. 2023). A model that can export acetate here is
   not wrong about a flux magnitude, it is wrong about the direction of the organism's niche.

### What the P(export) framing cannot say

Four of the 21 (*R. intestinalis*, *E. rectale*, *M. smithii*, *E. lenta*) are net acetate
**consumers**, and in the first two that consumption is mechanistically coupled to butyrate
export through `BUTCT` — acetate in, butyrate out, one reaction. A per-metabolite P(export)
cannot represent that coupling at all, so the acetate column is structurally unable to score
on the organisms where acetate matters most. **A capability probability on a single exchange is
the wrong observable for a coupled transfer**; the honest unit is the pair. The handover
ranking (`compare/handover_ranked.tsv`) already has the right shape for this and should be the
thing scored for cross-feeding, not the marginal export table.

## Other predictions awaiting validation

- **Vitamin producers** (`compare/vitamins.tsv`) — **now scored, and the cofactor calls split
  cleanly by direction.** Re-read from the file (dropping the duplicate `M_smithii` row):
  B3/B6 20 producers, B1 19, B2 15, B5 14, folate 8, **menaquinone 2** (*V. parvula*,
  *M. smithii*), **haem 3** (*V. parvula*, *B. theta*, *B. fragilis*), **biotin 0** (though the
  universe is capable), **cobalamin 0** (`adocbl_c` absent from the bacterial universe).

  NJC19 records six cofactor observations for panel species, and the model tests the identical
  metabolite IDs (`mqn8_c`/`EX_mqn8_e`, so this is like-for-like and not a chain-length
  artefact):

  | observation | organisms | model says | verdict |
  | --- | --- | --- | --- |
  | menaquinone-8 **secreted** | *B. vulgatus*, *B. fragilis*, *B. theta*, *E. lenta* | all four cannot | **0/4 — false negative** |
  | pantothenate **taken up** | *S. salivarius*, *S. parasanguinis*, *C. perfringens* | all three cannot make | **3/3 correct** |
  | biotin **taken up** | *S. salivarius*, *C. perfringens* | cannot make | **2/2 correct** |
  | thiamine **taken up** | *V. parvula*, *S. salivarius* | *V. parvula* **can** make | **1/2** |
  | riboflavin **taken up** | *S. salivarius* | cannot make | **correct** |
  | cobalamin **taken up** | *B. vulgatus*, *B. theta*, *B. fragilis*, *C. aerofaciens* | cannot make | correct, **but unfalsifiable** — `adocbl_c` is absent from the universe, so every organism is a non-producer by construction |

  **The model is reliable when it says an organism cannot make something (8 of 9) and
  unreliable when it says it can.** That is the same asymmetry as the butyrate column, and it
  is the expected signature of a draft reconstruction: a pathway is called absent because a
  gene was not annotated, which is usually right, and called present because the reactions are
  individually present, which does not establish the route carries flux.

  **Haem is the clean false positive and it is not in NJC19, so it rests on the literature.**
  *B. fragilis* does not synthesise protoporphyrin IX and **requires exogenous haem or PpIX for
  growth** — a 1977 defined-medium result, confirmed by a 2020 `ΔuroS` study showing it
  scavenges host haem. The model predicts *B. fragilis* and *B. theta* as haem **producers**.
  That is a false positive on the best-documented auxotrophy in the panel, and it matters
  beyond scoring: a community model in which *Bacteroides* make their own haem cannot express
  the haem competition that structures real *Bacteroides* ecology.

  **Menaquinone is the matching false negative.** *B. fragilis* makes a quinone pool of MK-8 to
  MK-11 with MK-10 predominant, and NJC19 records MK-8 secretion for three *Bacteroides* plus
  *E. lenta*. The model says none of them can. **Two independent cofactor pathways call
  *Bacteroides* wrong in opposite directions** — haem producible when it is the clade's defining
  auxotrophy, menaquinone not producible when it is measured leaving the cell — which points at
  the clade's universe coverage rather than at per-pathway noise.

  **Folate is NOT a third case and was nearly written up as one.** All four *Bacteroides* plus
  *P. merdae* are predicted folate non-producers, and the intuition that Bacteroidetes are the
  gut's folate producers is a genus-level review claim, not a species result: *B. fragilis* has
  `folP` but pathway completeness across the pterin branch is unresolved, and NJC19 records no
  folate uptake or secretion for any panel organism. So the folate column is **unscoreable**,
  not wrong. Settling it needs per-strain pathway completeness or an assay, and it is the single
  most informative vitamin cell to settle — 8 producers against 13 non-producers is the only
  split in the census with enough balance to score at all.
- **Nucleobase cross-feeding** (`compare/handover_ranked.tsv`): uracil 20 donors x 18
  recipients, guanine 17x13, thymine/inosine/adenine 17x10. Purine/pyrimidine salvage is
  well documented in gut anaerobes; this should be checkable against the literature. The
  near-universal donor counts are suspicious — a 20-of-21 donor rate for uracil is closer to
  "every network can run the degradation reaction" than to a differentiating prediction, and
  should be compared against the same count on a *shuffled* annotation before being believed.
- **H2 producers** (`compare/pair_posterior.tsv`): 21 of 22 non-zero, *B. theta* highest at
  0.60. *Bacteroides*-*Methanobrevibacter* syntrophy is documented (see below). But note
  *V. parvula* and *C. aerofaciens* are both well-attested H2 producers and *S. salivarius*
  and the *Streptococcus* generally are not, so the panel does admit a real ordinal here —
  fill it in and score it the same way as the VFA table.

## Resources to mine

### Already in this repo / on this machine
- `~/Documents/mimicc/core_metabolism_notebooks/docs/literature_review_medium_richness_and_minimal_media.md`
  — medium richness and interaction masking, with references.
- `~/Documents/mimicc/20hm-genome-collection/literature/basile2026-carveme-gutmicrobes/`
  — `paper.md`, `critique.md`, `references.md` for the reconstruction method.
- `~/Documents/mimicc/core_metabolism_notebooks/metadata/20hm_genome_metadata.csv`
  — taxonomy per genome. Note it carries current names (*Enterocloster bolteae*,
  *Agathobacter rectalis*, *Blautia gnavus*) where the table above also gives the older
  names the literature is indexed under; search both.
- `~/Documents/mimicc/core_metabolism_notebooks/metadata/carveme_custom_medium*.csv`
  — the modelled mGAM, 50 and 69 components. **Note: `EX_h2_e` enabled at -100, "2% H2
  headspace in anaerobic chamber" — the chamber supplies H2, which masks H2 syntrophy
  regardless of medium.** No acetate, no formate, no methanol; ribose is the single missing
  component for *M. smithii* viability. **The absent acetate is now a second, independent
  problem:** four panel members consume acetate and two of them (*R. intestinalis*,
  *E. rectale*) need it to make butyrate at all, so a medium with no acetate cannot express
  the panel's main butyrate route except by cross-feeding. Check whether the real mGAM
  contains acetate and the model medium simply omits it.
- `~/Documents/mimicc/fermentor-run-reports/` — **checked 2026-12-19: amplicon profiling only,
  no VFA measurements.** The in-house quantitative test below does not exist yet.

### External, to consult
- **Bergey's Manual** / **The Prokaryotes** — fermentation products and growth requirements per
  genus. The primary source for the [B] rows above; promoting those to [A] is the main
  outstanding literature job.
- **AGORA2** (Heinken et al. 2023) — **done 2026-12-19, and the models were not what was
  needed.** The 7,302 reconstructions are behind a form at `vmh.life/reconstructionDownload`
  (the GitHub repo is a README pointing there, and no Zenodo mirror carries the base release),
  but the *useful* part is the paper's supplement, which Europe PMC serves openly:
  `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10497413/supplementaryFiles` — a 17 MB
  zip whose `Supplemental_Tables.xlsx` is 22 MB and 21 sheets. **Table S4c** is the one that
  matters: experimentally observed uptake and secretion per strain from NJC19, BacDive and
  Madin, scored for six reconstruction tools including CarveMe. **Downloading the models would
  have produced another model to compare against; the supplement produces the experiment.**
  Prefer a paper's curated validation table to its artefact whenever the question is "is this
  true" rather than "does this agree with that".
  Extracted for the panel in `compare/njc19_panel.tsv` (block `a` = NJC19 metabolite exchange,
  `b` = BacDive exchange, `c` = BacDive enzyme activity, `d` = Madin uptake).
  **All four blocks are now mined**: `a` exchange (AUC 0.59), `b` + `d` carbon-source use
  (0.73), `c` enzyme activity (0.90). The guess recorded here that `b` was "the same exchange
  task as `a` on an independent curation" was **wrong** — it is sugar uptake, a third task, and
  reading its `direction` column first would have shown that.
- **VMH / Virtual Metabolic Human** — hosts AGORA, with per-organism metabolite profiles.
- **Jennie et al. 2022, "Metabolic Synergy between Human Symbionts Bacteroides and
  Methanobrevibacter"** — directly relevant to the *Bacteroides*/*M. smithii* syntrophy this
  system predicts.
- **Samuel et al. 2007 PNAS**, "Genomic and metabolic adaptations of *Methanobrevibacter
  smithii* to the human gut" — substrate use, formate cluster, CODH absence, and the alcohol
  pathways that are upregulated in vivo but unused in culture.
- **Louis & Flint** reviews on butyrate-producing gut bacteria — the authority for the
  *Roseburia* / *E. rectale* / *Coprococcus* butyrate predictions, and for which route
  (butyryl-CoA:acetate CoA-transferase vs butyrate kinase) each uses. **Duncan et al. 2002**
  is the specific measurement: *Roseburia* and *F. prausnitzii* have butyryl-CoA:acetate-CoA
  transferase and **no detectable butyrate kinase**, while a *Coprococcus* sp. has both. So
  `BUTCT` is the route to get right and `BUTKr` is the one that should mostly be absent —
  check which of the two the posterior is using in the *E. bolteae* false positive.
- **Reichardt et al. 2014**, on propionate and butyrate pathways across gut genera. Directly
  supplies the propionate ordinals above at [A] confidence; the succinate route for
  *Bacteroides* and the lactate/acrylate route for *Veillonella*.
- **Noecker et al. 2023 PLoS Biology** — *E. lenta* systems biology, the arginine and acetate
  result above, and a published GEM to compare against.
- **Rey et al. 2010 / 2013** — *M. smithii* in gnotobiotic co-culture, formate and H2.
- **Holdeman, Cato & Moore, *Anaerobe Laboratory Manual*** — the source the older species
  descriptions (*C. ramosum*, *D. formicigenerans*, *C. comes*) trace back to, for the [B] rows.

### Data that would make this quantitative
- A monoculture VFA panel on the modelled mGAM. There is no such measurement in-house
  (checked above), and it is the single thing that would convert this document from ordinals
  to numbers. 21 monocultures x one HPLC/GC run is small, and because the medium would match
  the model exactly it beats any literature value.

## How to score a prediction

Stated in advance and now applied once (see the headline section); keep it fixed, or the
comparison will drift:

- **Export predictions** are capability probabilities. Score by rank correlation between
  P(export) and the literature ordinal (0 = not a product, 1 = minor, 2 = major), per
  metabolite across the panel. Do **not** score a probability against a yes/no as if it were a
  point prediction. **Report the mean P on major producers against the mean P on
  non-producers alongside rho** — for butyrate those are 0.12 and 0.13, which says the thing
  rho's p-value of 0.37 only hints at.
- **Do not score a near-constant ordinal.** Acetate is major in 14 of 21, so its rho is mostly
  a statement about the four exceptions. Report the column, do not conclude from it.
- **Auxotrophy predictions** are binary and can be scored directly, but note the model's
  "can synthesise" is a network property on a defined medium, not a growth phenotype.
- **Score reaction presence against reaction presence.** An enzyme assay tests the posterior's
  own quantity; an exchange flux tests presence *composed through* an FBA. The two differ by
  0.3 AUC on the same posterior, so a result must say which it measured.
- **Report one-sided assays separately.** An assay with no positive class has no AUC and can
  still be a mass false positive — urease scored mean P 0.63 on 13 organisms that all lack it,
  invisible in the AUC table.
- **Check what the universe can express before scoring a miss.** Four of the 21 enzyme assays
  and five of the 30 carbon sources have no representing reaction, so a false negative there is
  a universe gap and not a prediction error. Curated AGORA2 misses the same ones. **Partly
  retracted 2026-12-20: three of those five carbon sources ARE representable (starch, glycogen,
  D-tagatose, all with complete catabolic routes) and were lost to a one-rule identifier
  translation. Check with a resolver, not a regex, before calling a gap.**
- **Read a column's direction before choosing a probe.** Block `b` was recorded here as an
  exchange task and is a sugar-uptake task; one look at its `direction` column settles it.
- **Do not conclude from a metabolite whose P is high in both classes.** Glucose 0.81/0.88,
  sucrose 0.81/0.88, alkaline phosphatase 0.95/0.86 — the AUC then reads below 0.5 on noise.
  These share one cause (the prevalence prior), so treat saturation as a known artefact rather
  than as evidence about that metabolite.
- **Score a coupled transfer as a pair, not as two marginals.** `BUTCT` consumes acetate and
  exports butyrate in one step; two independent P(export) numbers cannot be right or wrong
  about it together.
- Record failures prominently. The *Roseburia* butyrate miss produced the single most useful
  finding of 2026-12-19 (`BUTCT` written in the consuming direction, and the whole bounds
  review that followed) — and filling this table in turned that one miss into a panel-level
  result, which is worth more than the fix was. A wrong prediction that is traced is worth
  more than a right one.

## Usefulness

Four passes, and each corrected the one before — which is the argument for doing all of them.

The **literature column** cost a handful of searches and produced the panel-level reading of
the *Roseburia* miss, two localisable targets (*E. bolteae*'s false-positive butyrate path,
*F. nucleatum*'s false-positive propionate path) that a flux trace can settle in minutes, and
one representational finding (a marginal P(export) cannot express an acetate-in/butyrate-out
transfer) that reaches the handover ranking and the interaction work generally.

The **AGORA2 supplement** then scored the same predictions against a published experimental
dataset and changed three things. It **corroborated** the literature column exactly where it
mattered — NJC19's butyrate secretors are the same five organisms — which is the best available
evidence that the hand-filled ordinals are usable. It **retracted** the headline: butyrate AUC
is 0.66, so the posterior ranks weakly rather than carrying no information, and the real defect
is calibration (0.12 on a canonical producer). And it supplied the **ceiling**, which is the
durable result: the posterior sits at CarveMe's accuracy with better specificity, 0.25 accuracy
points below manually curated AGORA2, and no amount of sampling over annotation-consistent
networks closes that, because sampling cannot add knowledge the annotation does not contain.

The **enzyme-activity block** then corrected the correction, and it is the most useful of the
three. Scored on reaction presence — the posterior's own quantity, with no FBA in the way — the
same posterior reaches **AUC 0.897** and beats the CarveMe draft it was built from on identical
cells (accuracy 0.791 vs 0.687, sensitivity 0.825 vs 0.596, right on 29 of 44 disagreements).
That is the project's first direct evidence that sampling over annotation-consistent networks
**adds** information rather than smoothing the draft, and it relocates the whole error budget:
the 0.59 on exchange and the 0.90 on presence are the same model, so what fails is the
composition presence → FBA → flux → exchange. It also found the one error class that neither
sampling nor curation touches — four assayed activities (α-fucosidase, NAG-ase, generic
β-glucuronidase, β-mannosidase) that **no reaction in the universe expresses**, which curated
AGORA2 misses identically. Fix the universe or declare them out of scope; nothing else will.

The **carbon-source and urease passes** then turned two readings into one curve and one cause.
Scoring blocks `b` + `d` put carbon-source uptake at **AUC 0.76**, between reaction presence
(0.90) and exchange secretion (0.59) — so accuracy decays monotonically with how far the scored
observable sits from the fitted quantity, which no single block could have shown. And tracing
urease found **why** the positive direction is unreliable: with no sequence evidence the
posterior falls back to the reaction's *reference prevalence* rather than to a base rate (574
genes over 164 models for urease, the 97.5th percentile, giving P 0.38–0.55 where the measured
rate is ~0.10), and a DIAMOND hit at ≤30% identity — 2887 calls in this panel — is priced at
median P 0.77 like a hit at 90%. **One mechanism, three symptoms**: urease, the saturated
alkaline phosphatase assay, and the saturated glucose/sucrose/mannose columns are the same
over-prevalent reactions. It is also the first defect found here with a concrete one-parameter
fix — make the DIAMOND channel depend on identity, not on hit/no-hit.

For GCMM construction specifically: **the error budget is split, and the split is now measured.**
Reaction presence is in decent shape (0.90, better than the draft). What is not: the composition
to an exchange phenotype, the positive direction of any "can make" claim (urease mean P 0.63 on
13 organisms that lack it; haem on the *Bacteroides*), and universe content.
Previously stated here and now narrowed: **the error budget is in the reconstruction, not in the
posterior over it.** And the universe's blind spots have turned out to be one coherent class
rather than scattered: α-fucosidase, N-acetyl-β-glucosaminidase, generic β-glucuronidase,
glycogen, inulin, pullulan, starch — **extracellular polymer and glycan foraging**, which is the
capability the panel's most abundant genus is selected for. CarveMe recovers a median 0.45 of these organisms' observed exchange
phenotypes and 0.00 of *E. lenta*'s, and the model's cofactor calls are reliable in the negative
direction (8 of 9) and unreliable in the positive one. So the useful direction is curation-like
evidence applied per clade — the *Bacteroides* haem/menaquinone pair is one concrete instance —
rather than more sampling or a better-calibrated head over the same universe — true of the
exchange task, and **not** of reaction presence, where sampling is measurably earning its keep.
By-products kept even though the butyrate headline did not survive: a reusable NJC19 extraction
for the panel, an EC-based assay→reaction map (`compare/enzyme_map.py`) reusable for any BacDive
panel, a sampled carbon-source utilisation probe (`compare/carbon_score.py`) that works for any
genome and medium, a feature-level tracer for any suspicious call (`compare/prevalence_prior.py`,
no solves), a scoring rule that has now caught three of its own overstatements, and the knowledge
that the comparator worth having was a supplementary table and not 7,302 models.

Sources added 2026-12-19:
[Heinken et al. 2023, AGORA2 (Table S4c is the comparator)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10497413) ·
[Rocha et al. 2020, *B. fragilis* haem/PpIX auxotrophy](https://pmc.ncbi.nlm.nih.gov/articles/PMC7375757) ·
[*B. fragilis* quinone pool MK-8–MK-11](https://pmc.ncbi.nlm.nih.gov/articles/PMC9879120) ·
[Magnúsdóttir et al. 2015, B-vitamin genome assessment](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4403557/) ·
[Noecker et al. 2023, *E. lenta*](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10234575/) ·
[Kageyama & Benno 1999, *Collinsella*](https://pubmed.ncbi.nlm.nih.gov/10319476/) ·
[Song et al. 2003, *C. bolteae*](https://pubmed.ncbi.nlm.nih.gov/12747414/) ·
[Taras et al. 2002, *Dorea*](https://pubmed.ncbi.nlm.nih.gov/11931151/) ·
[Duncan et al. 2002, butyrate routes](https://pmc.ncbi.nlm.nih.gov/articles/PMC126392) ·
[LPSN *Thomasclavelia ramosa*](https://lpsn.dsmz.de/species/erysipelatoclostridium-ramosum)
