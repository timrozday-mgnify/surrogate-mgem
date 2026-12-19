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

## Status: what to fill in

Each organism needs, at minimum:

1. **Fermentation end products** — which acids and gases, and ideally relative amounts. This is
   the most directly testable thing the models predict.
2. **Auxotrophies** — amino acids, B vitamins, haem, menaquinone. The vitamin census predicts
   producers/non-producers per compound and is entirely untested.
3. **Substrate range** — what it grows on. Tests the uptake side.
4. **Known cross-feeding partners / documented interactions.**
5. **Special requirements** — haem for *Bacteroides*, acetate for *M. smithii*, CO2, etc.

Nothing below is filled in yet beyond what came up incidentally today. **Do not treat the
predictions column as validated.**

## The panel, with current predictions to be scored against

P(export) from the posterior over networks consistent with each genome's annotation
(`compare/vfa_posterior.tsv`, 30 samples, patched universe, no gap-fill). **Capability
probabilities under annotation uncertainty, not predicted fluxes.**

| genome | species | phylum | P(butyrate) | P(propionate) | P(acetate) | known products? |
| --- | --- | --- | --- | --- | --- | --- |
| CP001726.1 | *Eggerthella lenta* | Actinobacteria | 0.03 | 0.27 | 0.40 | _to fill_ |
| CP048433.1 | *Collinsella aerofaciens* | Actinobacteria | 0.00 | 0.13 | 0.07 | _to fill_ |
| AAXE02 | *Parabacteroides merdae* | Bacteroidetes | 0.00 | 0.63 | 0.30 | _to fill_ |
| CP000139.1 | *Bacteroides vulgatus* | Bacteroidetes | 0.20 | 0.40 | 0.40 | _to fill_ |
| CP040530.1 | *Bacteroides thetaiotaomicron* | Bacteroidetes | 0.33 | 0.67 | 0.37 | acetate, propionate, succinate |
| CR626927.1 | *Bacteroides fragilis* | Bacteroidetes | 0.20 | 0.53 | 0.23 | _to fill_ |
| FNPN01 | *Bacteroides uniformis* | Bacteroidetes | 0.37 | 0.43 | 0.40 | _to fill_ |
| GCA_000151225.1 | *Methanobrevibacter smithii* | Euryarchaeota | 0.00 | 0.10 | 0.07 | **CH4 from H2+CO2, also formate; needs acetate as C source; lacks CODH** |
| ABCC02 | *[Clostridium] bolteae* | Firmicutes | **0.77** | 0.63 | 0.57 | _to fill_ |
| ABFX02 | *Erysipelatoclostridium ramosum* | Firmicutes | 0.00 | 0.37 | 0.27 | _to fill_ |
| ABYJ02 | *Roseburia intestinalis* | Firmicutes | **0.03** | 0.53 | 0.23 | **butyrate (known producer) — PREDICTION FAILS** |
| CP001820.1 | *Veillonella parvula* | Firmicutes | 0.03 | **0.73** | 0.57 | lactate -> propionate + acetate + CO2 + H2 |
| CP002109.1 | *[Clostridium] saccharolyticum* | Firmicutes | 0.07 | 0.30 | 0.30 | _to fill_ |
| CP009913.1 | *Streptococcus salivarius* | Firmicutes | 0.00 | 0.17 | 0.03 | _to fill_ |
| CP027002.1 | *[Ruminococcus] gnavus* | Firmicutes | 0.00 | 0.30 | 0.27 | _to fill_ |
| CP070062.1 | *Coprococcus comes* | Firmicutes | 0.30 | 0.37 | 0.20 | _to fill_ |
| DACTBY01 | *Clostridium perfringens* | Firmicutes | 0.13 | 0.30 | 0.13 | _to fill_ |
| GCA_000164675.2 | *Streptococcus parasanguinis* | Firmicutes | 0.00 | 0.27 | 0.10 | _to fill_ |
| GCA_000169235.1 | *Dorea formicigenerans* | Firmicutes | 0.07 | 0.50 | 0.23 | _to fill_ |
| GCA_000209935.1 | *[Eubacterium] rectale* | Firmicutes | 0.03 | 0.43 | 0.27 | **butyrate (known producer) — likely fails** |
| GCA_000007325.1 | *Fusobacterium nucleatum* | Fusobacteria | 0.10 | **0.77** | 0.17 | butyrate from glutamate/lysine _to confirm_ |

Note `GCA_000151225.1` **is** *M. smithii* — the panel contains the archaeon, and it was
annotated against the bacterial universe until 2026-12-19 (`_domains.py` now fixes this).

## Other predictions awaiting validation

- **Vitamin producers** (`compare/vitamins.tsv`): B3/B6 21 producers, B1 20, B2 16, B5 15,
  folate 9, menaquinone 3, haem 3, **biotin 0** (though the universe is capable), cobalamin 0
  (`adocbl_c` absent from the bacterial universe). The folate/menaquinone/haem splits are the
  informative ones and none is tested.
- **Nucleobase cross-feeding** (`compare/handover_ranked.tsv`): uracil 20 donors x 18
  recipients, guanine 17x13, thymine/inosine/adenine 17x10. Purine/pyrimidine salvage is
  well documented in gut anaerobes; this should be checkable against the literature.
- **H2 producers** (`compare/pair_posterior.tsv`): 21 of 22 non-zero, *B. theta* highest at
  0.60. *Bacteroides*-*Methanobrevibacter* syntrophy is documented (see below).

## Resources to mine

### Already in this repo / on this machine
- `~/Documents/mimicc/core_metabolism_notebooks/docs/literature_review_medium_richness_and_minimal_media.md`
  — medium richness and interaction masking, with references.
- `~/Documents/mimicc/20hm-genome-collection/literature/basile2026-carveme-gutmicrobes/`
  — `paper.md`, `critique.md`, `references.md` for the reconstruction method.
- `~/Documents/mimicc/core_metabolism_notebooks/metadata/20hm_genome_metadata.csv`
  — taxonomy per genome.
- `~/Documents/mimicc/core_metabolism_notebooks/metadata/carveme_custom_medium*.csv`
  — the modelled mGAM, 50 and 69 components. **Note: `EX_h2_e` enabled at -100, "2% H2
  headspace in anaerobic chamber" — the chamber supplies H2, which masks H2 syntrophy
  regardless of medium.** No acetate, no formate, no methanol; ribose is the single missing
  component for *M. smithii* viability.

### External, to consult
- **Bergey's Manual** / **The Prokaryotes** — fermentation products and growth requirements per
  genus. The primary source for items 1, 3 and 5 above.
- **AGORA2** (Heinken et al. 2023) — curated GEMs with manually assigned fermentation products
  and auxotrophies for most of these species. The most efficient single source, and
  independent of CarveMe-GutMicrobes, so a fair comparator.
- **VMH / Virtual Metabolic Human** — hosts AGORA, with per-organism metabolite profiles.
- **Jennie et al. 2022, "Metabolic Synergy between Human Symbionts Bacteroides and
  Methanobrevibacter"** (found 2026-12-19) — directly relevant to the *Bacteroides*/*M. smithii*
  syntrophy this system predicts.
- **Samuel et al. 2007 PNAS**, "Genomic and metabolic adaptations of *Methanobrevibacter
  smithii* to the human gut" — substrate use, formate cluster, CODH absence, and the alcohol
  pathways that are upregulated in vivo but unused in culture.
- **Louis & Flint** reviews on butyrate-producing gut bacteria — the authority for the
  *Roseburia* / *E. rectale* / *Coprococcus* butyrate predictions, and for which route
  (butyryl-CoA:acetate CoA-transferase vs butyrate kinase) each uses. Directly tests the
  `BUTCT` finding.
- **Reichardt et al. 2014**, on propionate and butyrate pathways across gut genera.
- **Rey et al. 2010 / 2013** — *M. smithii* in gnotobiotic co-culture, formate and H2.

### Data that would make this quantitative
- Your own fermentor runs (`~/Documents/mimicc/fermentor-run-reports_rendered/`) — if these
  include VFA measurements per monoculture, they are a direct, in-house test of the
  P(export) table above and are better than any literature value because the medium matches.

## How to score a prediction

Keep it simple and stated in advance, or the comparison will drift:

- **Export predictions** are capability probabilities. A sensible scoring rule is rank
  correlation between P(export) and a literature-derived ordinal (0 = not a product, 1 =
  minor, 2 = major), per metabolite across the panel. Do **not** score a probability against a
  yes/no as if it were a point prediction.
- **Auxotrophy predictions** are binary and can be scored directly, but note the model's
  "can synthesise" is a network property on a defined medium, not a growth phenotype.
- Record failures prominently. The *Roseburia* butyrate miss produced the single most useful
  finding of 2026-12-19 (`BUTCT` written in the consuming direction, and the whole bounds
  review that followed). A wrong prediction that is traced is worth more than a right one.
