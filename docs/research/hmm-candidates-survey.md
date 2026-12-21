# Profile-HMM candidates: reactions whose prior is vague and undiscriminating

Survey run 2026-12-21, for the next session. Method to apply is the one that produced
`butct_r3.hmm` (`docs/research/butct-phenotype-reference.md`): a deliberately loose reference, loose
threshold, matches sought in genomes of organisms with an **established** phenotype, and the
phenotype — not the sequence identity — as the confirmation, iterated over two or three rounds.

No solves. Scripts: `20hm_bands/../compare/{annot_survey.py,annot_rank.py}`, outputs
`annot_survey_all.tsv` (all 6355 reactions) and `annot_candidates.tsv` (the shortlist).

## What was screened for

A reaction is a candidate when all of these hold:

| criterion | column | why |
| --- | --- | --- |
| **vague** | `width` = mean `pcur_hi - pcur_lo` | the prior's own credible interval says it does not know |
| **undiscriminating** | `p_sd < 0.12` over the 22 genomes, `p_mean` in 0.15-0.85 | a reaction at ~0.5 in every genome separates none of them |
| **poorly annotated** | `cls` | see the classes below |
| **in play** | `in_drafts >= 1` | present in a promoted draft, so it is actually sampled |
| **phenotype-reachable** | `on_route` | touches an NJC19 product or a carbon-block metabolite |

**The `pfam` column of `prior22.tsv.gz` is a status, not a family** — `nofam` / `absent` / `call` —
which is why an earlier attempt to join it against `pfam_ec_breadth.tsv` returned nothing. The family
per reaction has to be built as reaction -> EC (`bare_ec.tsv`, 1765 reactions) -> Pfam
(`ec2pfam.json`, 685 ECs) -> EC count (`pfam_ec_breadth.tsv`).

Classes, over all 6355 reactions: **A no EC at all 4590**, **B promiscuous family (>= 5 ECs) 803**,
**C family mapped but absent in every genome 320**, D adequately annotated 642.

## Tier 1 — build an HMM, and the phenotype is already in hand

These have **balanced** phenotype data in the carbon block, which is what the BUTCT method needs: it
confirms a loose profile by requiring positives to clear negatives, so a one-class truth set cannot
confirm anything. Counts are (observed, not observed) over the carbon genomes.

| reaction | drafts | `p_mean` | `p_sd` | `width` | annotation | phenotype anchor |
| --- | --- | --- | --- | --- | --- | --- |
| **`RAFFINt2`** | **22** | 0.619 | 0.050 | 0.538 | no EC, `nofam` in 22/22, no DIAMOND hit | **raffinose (7, 7)** — the only perfectly balanced anchor in the set |
| **`LCTSt`** | 2 | 0.442 | 0.053 | 0.586 | no EC, `nofam` 22/22 | **lactose (5, 4)** |
| **`LCTStpp`** | 1 | 0.216 | 0.107 | 0.490 | no EC, `nofam` 22/22 | lactose (5, 4) |
| `NO3t` | 1 | 0.158 | 0.110 | 0.427 | no EC, `nofam` 22/22 | nitrate (2, 12) — skewed but two-class |

`RAFFINt2` is the one to do first: in **every** draft, zero evidence from either channel, and a 7/7
phenotype split. Raffinose and lactose fermentation are also standard biochemical-panel entries, so
published phenotypes outside this roster are plentiful if more positives are wanted — which the BUTCT
build needed (it reached 74 sequences over three rounds from 11 phenotyped proteomes).

**These are transporters, and that is the systematic gap, not bad luck**: the EC -> Pfam route cannot
reach a reaction with no EC, and transport reactions mostly have none
(`docs/research/hmm-targets-20hm.md`). A profile for these must be seeded from characterised
transporter families (TCDB/Pfam sugar-porter and PTS seeds), not from an EC.

## Tier 2 — a chemistry credit, not an HMM, and it is free

| reaction | drafts | `width` | note |
| --- | --- | --- | --- |
| `INDOLEtex` | 16 | **0.694** | the outer-membrane porin step for indole, a **small neutral aromatic** |

This is the same class as `ETOHtex` / `H2tex`, promoted 2026-12-21: the outer membrane is porous to
small neutral solutes, so the step needs no gene. Indole also has carbon-block data (3, 11) and
indole production is a classical diagnostic test, so the credit is checkable immediately. **Do this
before building anything** — it costs one line in `diffusion_evidence.py`'s `PORIN` list, and the
gas-arm precedent says to score it against the genome-permutation null with the yardstick written
first.

## Tier 3 — sub-family profiles, where family presence cannot identify the function

The PF13336 case generalised. Ranked by how hopeless presence alone is:

| reaction | drafts | family | ECs in family | EC | note |
| --- | --- | --- | --- | --- | --- |
| `EAR161x` | 20 | PF13561 | **97** | 1.3.1.9 | SDR superfamily — presence is near-meaningless |
| `MMSAD1` | 15 | **PF00171** | **60** | 1.2.1.27 | the `Aldedh` family already ruled unusable for `ALDD4`; propionate route |
| `NTP1` | 22 | PF00005 | **56** | 3.6.1.15 + 68 more | ABC ATPase; the most promiscuous domain in the set |
| `EDA` | 22 | PF00701 | 13 | 4.1.2.14 | |
| `PHYCBOXL` | 16 | PF00282 | 13 | 4.1.1.28 | |
| `GLYPHEHYc` | 20 | PF01433 | 12 | 3.4.11.2 | |
| `ALAALAr` | 22 | PF07478 | 6 | 6.3.2.4 | |
| `URIH` | 22 | PF01156 | 5 | 3.2.2.3 | ribose anchor is **(0, 3)** — no positives, so unconfirmable here |

**None of these has a usable phenotype anchor in the current truth set**, which is the binding
constraint rather than the profile work. `MMSAD1` is the most interesting (propionate), and
`docs/research/hmm-targets-20hm.md` already records PF00171 at 60 ECs as beyond what a family-level
call can do.

## Tier 4 — a cutoff question, not a missing profile

Family mapped, searched, **absent in every one of the 22 genomes**, yet the reaction is in 4-21
drafts:

| reaction | drafts | `width` | EC | |
| --- | --- | --- | --- | --- |
| `MCITD` | 16 | **0.730** | 4.2.1.79 | methylcitrate dehydratase — **propionate catabolism** |
| `HBZOPT` | 13 | 0.582 | 2.5.1.39 | |
| `SARCOX` | 21 | 0.562 | 1.5.3.1 | |
| `PPPGO` | 20 | 0.505 | 1.3.3.4 | |
| `GLXCL` | 4 | 0.514 | 4.1.1.47 | |

Absent in all 22 is either true or a threshold artefact, and the two are separable without building
anything: re-search at a relaxed cutoff and see whether hits appear with a sane score distribution.
**Cheaper than a profile and it must come first** — a new HMM for a family that is simply not there
would be wasted.

## Explicitly not worth doing

- **Exchange reactions.** They dominated the first ranking (`EX_meoh_e`, `EX_xyl__D_e`,
  `EX_glc__D_e`, …, `width` up to 0.61, `nofam` 100%) and have **no gene by definition**. Excluded.
- **`URIH`, and any Tier 3 entry, until it has a two-class anchor.** A loose profile with no phenotype
  to confirm it is the circularity the BUTCT method exists to break.
- **The already-credited diffusion set** (31 reactions) — chemistry, not annotation.

## Caveats on this survey

1. **`on_route` is direct-metabolite-touch only.** A reaction one step from a product is missed, so
   15 candidates is a floor. The broader enzyme tier (>= 3 drafts, no route requirement) is **63**.
2. **Low `p_sd` plus a mid mean is an operational definition of undiscriminating**, not proof the
   reaction matters to any prediction. Tier 1's claim rests on the phenotype anchors, not on the
   score.
3. **The score `width x (1 - p_sd/0.12) x log1p(in_drafts)` is a sorting heuristic**, not a
   calibrated quantity; read the columns, not the rank.
4. Carbon-block counts are over the 15 carbon genomes, not all 22.
