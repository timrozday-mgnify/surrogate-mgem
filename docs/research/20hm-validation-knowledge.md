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

## Headline result: the butyrate posterior carries no information — 2026-12-19

The literature column below was filled in and the pre-stated scoring rule applied. Spearman
rank correlation between P(export) and the literature ordinal (0 = not a product, 1 = minor,
2 = major), across the 21-genome panel:

| metabolite | rho | p | mean P on major producers | mean P on non-producers |
| --- | --- | --- | --- | --- |
| butyrate | **+0.21** | 0.37 | **0.12** (n=5) | **0.13** (n=16) |
| propionate | **+0.48** | **0.029** | 0.55 (n=5) | 0.36 (n=14) |
| acetate | +0.39 | 0.084 | 0.32 (n=14) | 0.24 (n=4) |

**The butyrate prediction is not merely wrong on *Roseburia* — it is uninformative on the
whole panel.** The five organisms whose major product is butyrate (*R. intestinalis*,
*E. rectale*, *C. comes*, *C. perfringens*, *F. nucleatum*) average P = 0.12, and the sixteen
that do not make butyrate average P = 0.13. The single highest P(butyrate) in the panel,
**0.77 for *Enterocloster bolteae***, is on an organism whose species description gives acetate
and lactate and no butyrate at all. So the *Roseburia* miss was not an anecdote; it generalises,
and in both directions.

**Propionate is the one axis that ranks correctly** (p = 0.029), and it is carried by the
four *Bacteroides* plus *V. parvula* — organisms whose propionate route (succinate
decarboxylation, methylmalonyl-CoA) is widespread in the universe and well annotated. The
butyrate route is the one that depends on a handful of reactions (`BUTCT`, `BUTKr`, the
butyryl-CoA dehydrogenase/Etf complex) whose direction and presence the bounds review has
already shown to be fragile.

**Acetate is a near-constant ordinal** (14 of 21 major) and its rho should not be read as
evidence either way. The informative acetate claim is the *sign*: three panel members are net
acetate **consumers** (*R. intestinalis*, *E. rectale*, *M. smithii*) and a fourth
(*E. lenta*) uses acetate as a carbon source. P(export) cannot express that, which is a
representational gap, not an accuracy one — see "What the P(export) framing cannot say" below.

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

- **Vitamin producers** (`compare/vitamins.tsv`): B3/B6 21 producers, B1 20, B2 16, B5 15,
  folate 9, menaquinone 3, haem 3, **biotin 0** (though the universe is capable), cobalamin 0
  (`adocbl_c` absent from the bacterial universe). The folate/menaquinone/haem splits are the
  informative ones and none is tested. **Two are checkable immediately against known
  physiology:** *B. fragilis* and the other *Bacteroides* require **haem** (or protoporphyrin IX)
  for growth and are classic haem auxotrophs, so a model predicting them as haem producers is
  wrong; and *Bacteroides* synthesise menaquinone, so the 3-producer menaquinone split should
  contain them. Check which three.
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
- **AGORA2** (Heinken et al. 2023) — curated GEMs with manually assigned fermentation products
  and auxotrophies for most of these species. The most efficient single source, and
  independent of CarveMe-GutMicrobes, so a fair comparator. **Not downloaded.** Worth doing:
  it would give auxotrophy and product calls for ~19 of the 21 in one pass, which is the
  whole of items 2 and 5.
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
- **Score a coupled transfer as a pair, not as two marginals.** `BUTCT` consumes acetate and
  exports butyrate in one step; two independent P(export) numbers cannot be right or wrong
  about it together.
- Record failures prominently. The *Roseburia* butyrate miss produced the single most useful
  finding of 2026-12-19 (`BUTCT` written in the consuming direction, and the whole bounds
  review that followed) — and filling this table in turned that one miss into a panel-level
  result, which is worth more than the fix was. A wrong prediction that is traced is worth
  more than a right one.

## Usefulness

The literature column was the cheap half and it paid for itself immediately: the butyrate
posterior is **identically uninformative** (0.12 vs 0.13) rather than wrong on one organism,
and that is a statement about GCMM construction — the butyrate route's reactions are where
annotation uncertainty is not being resolved — not about this panel. It also produced two
specific, localisable targets (*E. bolteae*'s false-positive butyrate path, *F. nucleatum*'s
false-positive propionate path) that a flux trace can settle in minutes, and one
representational finding (a marginal P(export) cannot express an acetate-in/butyrate-out
transfer) that reaches the handover ranking and the interaction work generally. The scoring
rule is now exercised rather than merely written down.

Sources for the literature calls added 2026-12-19:
[Noecker et al. 2023, *E. lenta*](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10234575/) ·
[Kageyama & Benno 1999, *Collinsella*](https://pubmed.ncbi.nlm.nih.gov/10319476/) ·
[Song et al. 2003, *C. bolteae*](https://pubmed.ncbi.nlm.nih.gov/12747414/) ·
[Taras et al. 2002, *Dorea*](https://pubmed.ncbi.nlm.nih.gov/11931151/) ·
[Duncan et al. 2002, butyrate routes](https://pmc.ncbi.nlm.nih.gov/articles/PMC126392) ·
[LPSN *Thomasclavelia ramosa*](https://lpsn.dsmz.de/species/erysipelatoclostridium-ramosum)
