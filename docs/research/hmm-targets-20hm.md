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

## The collections actually needed — counted against what is on disk, 2026-12-20

`reference/uniprot_coa_transferases/` holds 79 proteins from
`((ec:2.8.3.8) OR (ec:2.8.3.18) OR (ec:2.8.3.27) OR (ec:3.1.2.1) OR (ec:2.8.3.9) OR (ec:2.8.3.1)
OR (xref:pfam-PF13336)) AND ((reviewed:true) OR (existence:1))` (release 2026_04). Three asks come out of it,
and only the first is load-bearing.

### 1. Butyryl-CoA:acetate CoA-transferase positives — this one decides the headline

**`BUTCT` is now the only genome-specific step left in the butyrate route**, and `reference_evidence.py`'s whole
positive class is **three proteins**: `G2SYC0` (*Roseburia hominis*), `B0MC58` (*Anaerostipes caccae*),
`Q0AVM5` (*Syntrophomonas wolfei*). All three carry the incomplete EC **2.8.3.-**, which is why the UniProt query
cannot find them by EC — the seven entries that *are* annotated 2.8.3.8 are the *E. coli* `atoDA` / *H. influenzae*
short-chain acyl-CoA transferases, a different enzyme, and 2.8.3.9 is butyrate-acetoacetate CoA-transferase
(`ctfAB`). **Search by gene (`but`) and by homology to the three, not by EC.**

The cut-off rests on three pairwise identities:

| | identity |
| --- | --- |
| least similar positive pair (`B0MC58`-`Q0AVM5`) | **54.1%** |
| other two pairs | 74.4%, 55.0% |
| closest other-function relative (`G2SYC0`-`P38942`) | **41.8%** |
| cut, the midpoint | **48.0%** |

A 12-point window set by three proteins, and `reference_evidence.py` additionally requires a genome's *best* hit
to be one of those three, so the collection decides which genomes are credited.

**Wanted:** ≥10 positives, one or two per genus, from the gut butyrate producers the panel is about —
*Faecalibacterium*, *Eubacterium* (`rectale`, `hallii`), *Coprococcus*, *Anaerobutyricum*, *Butyrivibrio*,
*Roseburia* beyond `hominis*`, *Clostridium* cluster IV/XIVa — plus **≥2 held-out positives** from genera in
neither the training set nor this panel, since a threshold fitted to the positives is not tested by them.
Negatives need nothing: 39 acetyl-CoA hydrolases (3.1.2.1) and relatives already put the ceiling at 41.8%.

### 2. PF13336 sub-families — three of the four are too thin to cluster

31 of the 79 are PF13336, but split by function they are **3.1.2.1 ×10, 2.8.3.18 ×3, 2.8.3.27 ×2, 2.3.1.315 ×1**,
and 12 carry no EC at all. The validated recipe is cluster at 30% identity -> check purity -> one profile per
cluster, and it worked on `SDF` (179/162) and `SSF` (61/25) because those had members. **Wanted:** ≥10 reviewed
members each for **2.8.3.18** (succinyl-CoA:acetate), **2.8.3.27** (propanoyl-CoA:succinate) and **2.3.1.315**
(succinyl-CoA:CHC). This is what stops the family being mapped to `BUTCT` and crediting the five *Bacteroides*
that carry it and make no butyrate.

### 3. The remaining BUILD AN HMM rows — low value, and two need an EC not a collection

`ALDD4` blocks butyrate in both producers at p 0.22 but `Aldedh` is already in Pfam, so **record the EC first**;
same for `CODHr`, `DHORD7`, `POR2/3` on the methane side. That leaves `HBRCH` and `BDH`, one genome each. Only
worth a collection if steps 1 and 2 are done and butyrate still fails in that genome.

## Point 1 is done — the collection is built (2026-12-20)

`reference/butct_phenotype/`, method recorded in
[`butct-phenotype-reference.md`](butct-phenotype-reference.md). Summary of what replaced the ask
above: rather than >= 10 positives found by homology to the three, the collection is built by
**loose search then a phenotype gate**, iterated over three rounds, with the phenotype — measured
butyrate by GC plus assayed CoA-transferase activity in 38 isolates (Louis et al. 2004) — as the only
thing that admits a sequence. The shipped profile `butct_r3.hmm` has 74 sequences over 14 genera and
`GA/TC/NC = 553 / 698.3 / 407.7`, a **291-bit** separation against negative controls chosen to carry
the confusable enzymes. On the held-out 22-genome panel it credits exactly the two observed butyrate
producers that use this route and no Bacteroidetes.

## Point 3, checked rather than built: a stand-in EC fixes the mapping and not the identification

The six BUILD-AN-HMM reactions with no EC (`CODHr`, `ALDD4`, `DHORD7`, `POR2`, `POR3`, `HBRCH`) all
read `pfam = nofam` in `features22.tsv.gz` for every genome, so the Pfam channel contributes nothing
and the prior rests on the DIAMOND and level channels alone. A stand-in EC would route them to a
family. **Screening the candidate families against `pfam_ec_breadth.tsv` first — which is the rule
this file already states — splits them in two:**

| reaction | stand-in family | ECs that family carries | verdict |
| --- | --- | --- | --- |
| `CODHr` | PF02882 `THF_DHG_CYH_C` | 4 | mappable |
| `DHORD7` | PF01180 `DHO_dh` | 5 | mappable |
| `POR2`, `POR3` | PF01558 `POR` / PF01855 `POR_N` | 9 | marginal |
| `HBRCH` | PF00903 `Glyoxalase` | 13 | marginal |
| **`ALDD4`** | **PF00171 `Aldedh`** | **60** | **not usable** |

**The one that matters is the one that cannot be done this way.** `ALDD4` is the only butyrate-side
reaction in the set and blocks the phenotype in both producers at p 0.22, and `Aldedh` is the
third-broadest family in the whole screen — mapping to it would credit nearly every genome, which is
[[family-presence-cannot-identify-a-function]] and the PF13336 failure again, one reaction over.

So: `CODHr` and `DHORD7` are worth a stand-in EC, and both are methane-side, where methane already
reaches 77-82 of 90 sampled networks — the cheapest change with the least to gain. `ALDD4` needs a
sub-family profile built the same way `BUTCT` just was, with butanal-dehydrogenase activity as the
gate. Not built: changing the Pfam channel moves the live prior and costs a 126-job re-score of every
block, which is not worth spending on the marginal half of this table.
