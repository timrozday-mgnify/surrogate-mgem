# Feedback for the CarveMe / CarveMe-GutMicrobes authors

Reconstruction of 21 human gut bacteria plus *Methanobrevibacter smithii* against
CarveMe-GutMicrobes 0.4.8 (2025 data, Zenodo 14882984), using an independent
annotation-probability pipeline rather than CarveMe's own MILP. Everything below was
found while trying to represent interspecies hydrogen transfer to the methanogen.

Each item states what we changed, why, and the evidence. Where a problem turned out to be
**ours**, it is listed as such — three of our four initial hypotheses were wrong, and we
think the negative results are as useful to you as the positive one.

## 1. `FNRR3` is irreversible, which makes syntrophic H2 production unrepresentable

**Reaction.** `FNRR3: fdxo_2_2_c + h2_c --> fdxrd_c + 2 h_c`, bounds `(0, 1000)` in
`universe_bacteria.xml.gz`. This is ferredoxin hydrogenase (EC 1.12.7.2); its equation is
identical to BiGG `R_HYDA` at MetaNetX metabolite level (IDF-weighted similarity 1.000).

**Issue.** The enzyme is reversible in vivo, and its reversibility *is* the mechanism of
interspecies hydrogen transfer: at the low H2 partial pressure maintained by a
hydrogenotrophic partner it runs toward H2 production. Locked at `(0, 1000)` the universe
can only consume H2. No gut bacterium reconstructed from it can produce H2, for any
genome, at any annotation confidence — the limitation is structural, not evidential.

**Evidence that the panel has the machinery.** PF02906 (FeFe hydrogenase H-cluster, HydA)
in **16 of 21** bacterial genomes; PF02773 (pyruvate:ferredoxin oxidoreductase) in **20 of
21**; PF01855 (POR_N) in 19; PF00037 (4Fe-4S ferredoxin) in 19. `FNRR3` itself scores
posterior 0.77-0.81 with DIAMOND support in our drafts, and `POR_syn` (PFOR) is present in
the universe and selected.

**Effect of relaxing it to `(-1000, 1000)`.** Members that also carry `H2tex` go from
max `EX_h2_e` = 0 to 1000 (4 of 21 in our drafts; the rest are limited by our own
threshold on `H2tex`, not by the universe). Before the change, 0 of 21.

**We note this overrides a deliberate decision, not an unset default.** We checked:
`bigg_universe.xml` is **100%** `(-1000, 1000)` across all 25,348 reactions, while
`universe_bacteria` is 63% irreversible — so directionality is assigned by your build.
A systematic comparison finds **6,399** reactions one-way in the domain universes and
bidirectional in the source (3,762 bacteria / 2,571 archaea losing the reverse direction).
We have changed **only `FNRR3`**, on enzyme-specific grounds, and make no claim about the
other 6,398. Our question is simply whether ferredoxin hydrogenase should be among them.

## 2. Things that looked like gaps and were not — our errors, recorded

We initially proposed adding four reactions. All four were wrong, and we think the pattern
is worth passing on because each failure mode is one a user of the universe could repeat.

| proposed | why it was wrong |
| --- | --- |
| pyruvate:ferredoxin oxidoreductase | already present as `POR_syn` |
| Mch methenyl-H4MPT cyclohydrolase | already present as `R_MTSPC`; we searched for the id `MTSPCT`, which does not exist |
| Fmd/Fwd formylmethanofuran dehydrogenase | no BiGG reaction exists for EC 1.2.99.5 and no Pfam family reaches it; adding it would have been writing chemistry from scratch |
| ferredoxin hydrogenase | already present — it *is* `FNRR3`, see item 1 |

**Method note that generalises:** we found these only after switching from "does reaction
id X exist" to "is this *chemistry* present", tested by equation similarity at MetaNetX
metabolite level. An id-level search reported 885 missing reactions, of which the top
ranks were entirely eukaryotic compartment duplicates reachable in the wider BiGG
namespace (`PGKm`, `ENO_h`, `CYTK1n`) and human-model reactions (`RE2034C`, `HMR_2457`,
thiopurine metabolism). Those are not in your universes; they were contamination in our
candidate space. A chemistry-level test cut it to 227 reactions.

## 3. Not defects, for completeness

- `H2tex` (`h2_e <=> h2_p`) is present and correctly bidirectional. It is missing from our
  drafts because our inclusion threshold is 0.5 and its posterior is 0.413. Ours, not yours.
- `FMFTSPFT_b` in `universe_archaea` is present with 357-bit homology support in
  *M. smithii* at posterior 0.499 — it misses our threshold by 0.001. Ours, not yours.
- *M. smithii*'s Wolfe-cycle core (`FMFTSPFT_b`, `MTSPCMMT`, `F4MTSPD`, `F4MTSPR`, `MCR`,
  `HDR`) is all present in `universe_archaea` with DIAMOND support (192-677 bits). We
  wrongly reported it as absent before checking.

## 4. One open question we could not resolve

With the archaeal universe as published, our *M. smithii* reconstruction can only reach
methane **methylotrophically** (methanol -> MCMMT -> MCR), requiring methanol and H2; on an
inorganic medium, H2 plus acetate, formate, glucose, ethanol, lactate or succinate all give
zero methane. *M. smithii* is hydrogenotrophic in culture (H2 + CO2, and formate), so we
expected CO2 reduction to be the reachable route. We do not know whether this is a gap in
the archaeal universe, a consequence of our thresholds, or correct behaviour we have
misread — and we did not want to add reactions to force the expected answer.

## 5. Systematic review of reaction bounds (added after items 1-4)

Items 1-2 were each found by chasing one wrong prediction. A sweep finds more, and two of its
criteria need no judgement about biochemistry at all.

### 5.1 Transport is import-biased

Survey of all 583 exchangeable metabolites in `universe_bacteria`, testing pure transport
capability (metabolite supplied artificially in the cytosol, then its exchange maximised):

| | count |
| --- | --- |
| can export and import | 333 |
| **import only** | **250** |
| export only | **0** |
| neither | 0 |

Zero export-only is itself informative: the asymmetry is entirely one-directional. 67 of the 250
have no diffusion reaction at all. **Butyrate, propionate and D-lactate are import-only** -- two
of the three major gut short-chain fatty acids cannot be excreted by any model built from this
universe, whatever its annotation.

### 5.2 The identifiers contradict the bounds (C1)

In BiGG the trailing `r` in `*t2r`, `*t2rpp`, `*tr`, `*trpp` denotes a reversible transporter.
**129 of the 141 reactions so named in `universe_bacteria` are set `(0, 1000)` -- 91% disagree
with their own identifier.** Relaxing all 129 makes 38 of the 250 import-only metabolites
exportable (butyrate, propionate, hexanoate, beta-alanine, asparagine, chorismate, glutarate,
pimelate, twelve peptides) and worsens no thermodynamic probe: with every exchange closed,
biomass and `atp_c, nadh_c, nadph_c, accoa_c, pyr_c, glu__L_c, f6p_c, but_c, ppa_c, ac_c,
lac__D_c` are all zero before and after.

This is the quantification of the lossy ModelSEED -> BiGG mapping your own critique notes
("lossy (compartments, directionality, lumped reactions)... the paper does not quantify it").
Transport is 1,618 of 6,001 reactions and is exactly what that mapping produced.

### 5.3 Identical chemistry, disagreeing bounds (C2) -- strongest item here

Grouping reactions by their MetaNetX equation: **157 reactions, in 140 groups, are chemically
identical to a reversible sibling in the same universe and are themselves irreversible.** No
biochemical judgement is involved -- the universe contains the same reaction twice with
different bounds. List in `bounds_review.tsv`.

### 5.4 One enzyme-level case, in case the pattern is not transport-only

`BUTCT` (butyryl-CoA:acetate CoA-transferase), `accoa_c + but_c --> ac_c + btcoa_c`,
`(0, 1000)`. This is the dominant butyrate-FORMING route in gut bacteria, and as written
butyrate is a substrate with no reverse, so the universe can only consume butyrate by it. The
alternative route to the same product in the same universe, `BUTKr` (butyrate kinase), IS
reversible. We relaxed it; the effect was small (R. intestinalis butyrate export 0.03 -> 0.07
of sampled networks), because that organism's limit is transporter annotation, not this bound.

### 5.5 Correction to our own earlier claim

We previously said this universe "generates ATP from nothing". That was wrong and is withdrawn.
With all exchanges closed, `atp_c` is 0 and so are biomass and every other probe; what reaches
1000 is `h_p`, the periplasmic proton pool, which supports ATPM flux without net ATP synthesis.
Present before any of our modifications and unchanged by all of them. Your critique notes that
energy-generating-cycle removal is "mentioned without method or result" -- this is a result:
ATP is clean, the proton pool is not.

### 5.6 What we did not do

C4, ranking candidates by what their irreversibility costs, works for export but misses both
`FNRR3` and `BUTCT` because it probes only one consequence. We have not added production or
growth probes, so the 526-reaction union in `bounds_review.tsv` should be read as C1 + C2 + a
partial impact ranking, not as a complete review.

---
Machine-readable ledger: `universe_modifications.tsv` / `.json`.
Patched universes are written alongside the originals; originals are never edited.
