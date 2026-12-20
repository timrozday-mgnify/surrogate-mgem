# Where sequence evidence is missing, and what would fix it — 2026-12-20

Built from where the network sampler actually gets stuck, not from where the annotation looks thin:
`compare/hmm_targets.py` (no solves) reads every `route_gap` single-reaction rescue and completion set,
the product transporters whose activation changes the answer, and the methanogenesis core, then joins the
annotation prior, `gpr_coherence.tsv`, `bare_ec.tsv` and Pfam 39. Table: [`hmm-targets-20hm.tsv`](hmm-targets-20hm.tsv).

**101 reactions block an observed phenotype in at least one genome; 80 are not already called.**

## The headline: most of this is a mapping gap, not a missing family

The route from annotation to reaction is **EC number -> Pfam family** (`ec2pfam.py`, counted over UniProt).
**A reaction with no EC number therefore gets no family, whatever its proteins look like.** Every transport
reaction is in that class — `bare_ec.tsv` gives all of them 0 reference proteins — and so are BiGG entries
like `POR2`, `POR3`, `CODHr` and `DHORD7`, which have no EC recorded even though the enzymes have one.

Pfam 39 already holds the carboxylate-transporter families, and **all 22 genomes have hits**:

| family | | hits in |
| --- | --- | --- |
| PF02667 `SCFA_trans` | short-chain fatty acid transporter | 4 genomes |
| PF01226 `Form_Nir_trans` | formate/nitrite transporter | 13 |
| PF02652 `Lactate_perm` | L-lactate permease | 8 |
| PF03605 `DcuA_DcuB`, PF03606 `DcuC`, PF00375 `SDF` | C4-dicarboxylate | 7 / 15 / 17 |
| PF00474 `SSF` | sodium:solute symporter | 16 |
| PF01184 `Gpr1_Fun34_YaaH` | acetate/succinate uptake | 2 |

So for the 50 transport reactions at the top of the ranking the missing piece is **a substrate -> family
table**, not an HMM. That is also why they are the top: they sit at p 0.10-0.24 in *all 22 genomes* at once.

## What to do, by class

| recommendation | reactions | note |
| --- | --- | --- |
| map an existing Pfam family by substrate | **50** | acetate 8 ids, succinate 11, formate 5, propionate 5, ethanol 3, D-lactate 3, L-lactate 5, butyrate 4, H2 3 |
| none: family searched, genuinely absent | 11 | correct as it stands — *R. intestinalis* really has no butyrate kinase |
| **build an HMM** | **10** | below |
| pin open: it diffuses | 6 | `ETOHt`, `ETOHtex`, `ETOHtrpp`, `H2td`, `H2tex`, `H2tpp` |
| drop: no such carrier | 3 | `ETOHt2r`, `ETOHt2rpp`, `ETOHt3` — proton-coupled ethanol symport is not a real transporter |

**Ethanol and H2 need no protein at all.** Small neutral molecules cross the bilayer unaided, so the fix is to
pin the uncoupled diffusion reaction open and delete the invented symporters — free, and it affects 21 and 16
genomes. `CH4t` and `H2td` were set this way for the two archaea today.

## The genuine HMM jobs

Two kinds. **The second is the one worth your sequence collections.**

**(a) No family describes the function** — 10 reactions, but check each for a missing EC first, since several
would be fixed by mapping instead:

| reaction | enzyme | blocks | genomes | p | has a gene hit |
| --- | --- | --- | --- | --- | --- |
| `CODHr` | CO dehydrogenase/acetyl-CoA synthase | methane | 2 | 0.04 | no |
| `ALDD4` | aldehyde dehydrogenase (butanal) | butyrate | 2 | 0.22 | no |
| `DHORD7` | dihydroorotate dehydrogenase (F420) | methane | 2 | 0.44 | **yes** |
| `POR2`, `POR3` | 2-oxoacid:ferredoxin oxidoreductase | methane | 2 | 0.48, 0.54 | **yes** |
| `HBRCH` | (R)-hydroxyacyl-CoA thioesterase | butyrate | 1 | 0.35 | no |
| `BDH` | 3-hydroxybutyrate dehydrogenase | butyrate | 1 | 0.40 | no |
| `PFK_3`, `PPAKr`, `MAL6PG` | — | methane | 1-2 | 0.47-0.54 | no |

`CdhC`/`CdhD`/`CO_dh`, `DHO_dh`, `IOR_mid` and `Aldedh` all exist in Pfam, so for `CODHr`, `DHORD7`, `POR2/3`
and `ALDD4` the first move is to record the EC, not to build anything.

**(b) A family exists but spans several functions — presence cannot identify the reaction.** This is the
`BUTCT` case and it is the real HMM problem: **PF13336 carries four distinct EC numbers**
(2.8.3.18, 2.8.3.27, 2.3.1.315 and 3.1.2.1 — succinyl-CoA:acetate, propanoyl-CoA:succinate,
succinyl-CoA:CHC and acetyl-CoA hydrolase), so five *Bacteroides* genomes carry the family and none of them
makes butyrate. Mapping the family to `BUTCT` would credit the wrong genomes; only a sub-family HMM separates
them. `compare/pfam_ec_breadth.tsv` ranks all 6905 families by how many ECs they carry — the worst are
PF00067 (238), PF01397 (146), PF03936 (142) — and is the list to screen any new EC -> family mapping against.

## Where the cut-off should come from

For `BUTCT` today I took it from UniProt reference proteins only: the least similar pair of butyryl-CoA:acetate
CoA-transferases (54.1%) against the closest relative with another function (41.8%), cut at 48.0%. **Five
producers in this panel cannot both set a threshold and test it** — so a sequence collection per function,
assembled outside the panel, is the right basis, which is what makes your approach preferable to mine.

## What a collection needs, per family

1. **Positives with experimental evidence**, several genera apart — `G2SYC0` (*Roseburia hominis*),
   `B0MC58` (*Anaerostipes caccae*) and `Q0AVM5` (*Syntrophomonas wolfei*) were enough to set a floor at 54%.
2. **Near negatives**, the sister functions in the same family, which set the ceiling. Without these a family
   HMM re-creates the promiscuity it was meant to resolve.
3. **A held-out positive** from a genus in neither set, since a threshold fitted to the positives is not tested
   by them.
