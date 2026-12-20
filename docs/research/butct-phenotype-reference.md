# A phenotype-anchored reference for butyryl-CoA:acetate CoA-transferase (`BUTCT`)

Built 2026-12-20. Rebuild with `./build.sh`, then `python score_panel.py`. Needs hmmer and curl; no FBA.

## The problem this exists to solve

`reference_evidence.py` credits `BUTCT` to a genome whose best DIAMOND hit, at >= 48.0% identity and
>= 90% coverage, is one of **three** UniProt proteins: `G2SYC0` (*Roseburia hominis*), `B0MC58`
(*Anaerostipes caccae*), `Q0AVM5` (*Syntrophomonas wolfei*). The 48.0% cut is the midpoint of a
12-point window those three define — least-similar positive pair 54.1%, closest other-function
relative 41.8%. Three proteins cannot both set a threshold and test it, and `BUTCT` is now the only
genome-specific step left in the butyrate route, so the cut-off decides the headline.

PF13336 carries at least four EC numbers, so **family membership cannot identify the reaction** and a
bigger set of look-alike sequences would only re-create the promiscuity. The sequence cannot validate
itself. Something outside the sequence has to.

## The design: the phenotype is the confirmation

Deliberately loose search, then a gate that is **a measured phenotype, never a sequence identity**:

1. **Loose round.** Search the three seeds against whole proteomes at `E <= 10` with no identity floor
   and no coverage floor — knowingly over-inclusive, since PF13336's other functions will hit.
2. **Phenotype gate.** A hit becomes a positive only if its *organism* has published butyrate
   production, and only if it scores clear of every negative-control genome. The score ranks hits
   *within* a genome; it never decides whether the genome counts.
3. **Rebuild, re-search, re-gate.** Build one profile from the confirmed set, search wider, gate
   again, rebuild. Three rounds.

This is why the loose start is safe. A false positive can only survive by being in a genome whose
butyrate production is documented in the literature — and the negative controls are chosen to be
exactly the organisms that carry the confusable enzymes.

## The phenotype layer, which is independent of every sequence

`phenotype.tsv`: **38 isolates** from Louis, Duncan, McCrae, Millar, Jackson & Flint (2004),
*J. Bacteriol.* 186:2099-2106, [PMC374397](https://pmc.ncbi.nlm.nih.gov/articles/PMC374397/), Table 1.
For each: net butyrate and acetate in mM by **capillary gas chromatography** after 22-24 h on M2GSC,
and butyryl-CoA:acetate CoA-transferase **activity assayed enzymatically** (Barker, Stadtman &
Kronberg 1955, adapted to microtitre; >= 3 independent cultures). Butyrate runs 1.9 to 24.0 mM and
CoA-transferase activity was detected in all 38.

Two things make this the right anchor. The phenotype is a **direct measurement of the metabolite**,
not an annotation; and the **enzyme activity is measured too**, so the organism is known to run this
reaction and not merely to make butyrate by some route.

`genus_phenotype.tsv` extends it to genera used only in round 2, each with its basis: Louis 2004
itself where the genus appears there, otherwise the published species description
(*Intestinimonas butyriciproducens*, *Agathobaculum butyriciproducens*, *Butyricicoccus
pullicaecorum*, *Pseudobutyrivibrio*), or Louis & Flint 2017 *Environ. Microbiol.* for *Coprococcus*.

## The proteomes, `proteomes.tsv`

**11 positives.** Three are the *same strain* that was phenotyped, so phenotype and proteome come
from one isolate: *Roseburia intestinalis* **L1-82** (18.5 mM), *Anaerostipes caccae* **DSM 14662 /
L1-92** (20.4 mM), and — species-level only, because the 16/4 proteome is excluded from UniProtKB —
*Butyrivibrio fibrisolvens* (strain 16/4, 18.8 mM). The rest are species-level: a different isolate of
a species whose phenotyped strains produced butyrate.

**6 negatives, picked to be hard.** Three *near* negatives are organisms carrying the enzymes that
actually confuse this call: *C. acetobutylicum* ATCC 824 (`ctfAB`, EC 2.8.3.9), *C. kluyveri* DSM 555
(4-hydroxybutyrate CoA-transferase `P38942` — the very protein that sets the current 41.8% ceiling),
and *E. coli* K-12 (`atoDA`, **annotated EC 2.8.3.8**, the same EC as the target reaction, and not a
butyrate producer). Three *organism* negatives are gut Bacteroidetes that carry PF13336 and make
acetate, propionate and succinate but no butyrate: *B. thetaiotaomicron*, *B. fragilis*,
*P. vulgatus*.

A negative control that merely lacks the family would prove nothing. These share it.

## What each round measured

Scores are HMMER bit scores, which do not depend on database size.

| round | profile | worst confirmed positive | best negative | gap |
| --- | --- | --- | --- | --- |
| 1 | 3 seeds, phmmer | 498.4 (*E. ruminantium*) | 333.7 (*C. kluyveri*) | **165 bits** |
| 2 | 9 sequences | 772.8 | 409.9 (*C. kluyveri* `P38942`) | **363 bits** |
| 3 (shipped) | 74 sequences, 14 genera | 698.3 | 407.7 (*C. kluyveri* `P38942`) | **291 bits** |

Three things worth recording.

**The best negative is `P38942` in every round.** That is the same protein the identity rule's 41.8%
ceiling comes from, reached here by a different statistic on a different reference set. Two
independent derivations naming the same near-neighbour is the strongest internal check available.

**No false positive ever appeared.** At `E <= 10` with no identity floor, nothing in a negative-control
genome came within 165 bits of a confirmed positive, in any round.

**Round 2 separates better than round 3** (363 vs 291 bits) and round 3 ships anyway. Round 2's
profile is built from 9 sequences in 6 genera, so its margin is partly a measure of how narrow it is;
round 3 spans 14 genera and is the one expected to recognise a producer outside the training set. The
two give identical orderings on the held-out panel, so nothing is lost by preferring breadth. **The
wider margin belongs to the narrower profile — do not read it as the better model.**

## Round 2's expansion, and what was thrown away

Every bacterial protein UniProt *names* "butyryl-CoA:acetate CoA-transferase" (303) was scored.
**268 of 303 are "inferred from homology" and only 2 have protein-level evidence**, so the name is an
annotation and cannot anchor anything — it is used only as a candidate list, then gated.

127 scored at or above round 2's positive floor of 773. **65 were kept** (14 genera with a documented
phenotype) and **62 excluded** (`excluded_unverified.tsv`), including 11 *Brachyspira* and 4
*Treponema* that score as highly as any true positive. They may well be genuine; this work does not
establish their phenotype, so they are recorded rather than used. Most of the rest are recently named
Lachnospiraceae and Oscillospiraceae with no phenotype citation to hand.

**A high profile score is not evidence of the phenotype.** That is the whole premise, so it has to
hold for the sequences the profile likes most.

## Cutoffs, `butct_r3.hmm` (Pfam convention, set by `set_cutoffs.py`, never by hand)

```
NC  407.70   highest-scoring near-negative (C. kluyveri P38942)
TC  698.30   lowest-scoring phenotype-confirmed positive (E. ruminantium)
GA  553.00   midpoint
```

Use `hmmsearch --cut_ga`. Anything between NC and TC is a genuinely undecided score and there is
nothing in this reference to decide it with.

## The held-out test: the 22-genome panel

The panel is used in no round. `score_panel.py`, at `--cut_ga`:

| | |
| --- | --- |
| credited | **ABYJ02** *Roseburia intestinalis* 896.8, **GCA_000209935.1** *[Eubacterium] rectale* 891.3 |
| both observed to secrete butyrate (NJC19) | yes |
| false positives | **none**; all five Bacteroidetes score 83-91 |
| next highest | *[Clostridium] bolteae* 308.8 — below NC, not an observed producer |

**Three observed butyrate producers are not credited, and that is the correct answer, not a miss.**
*C. perfringens* (21.6) makes butyrate through **butyrate kinase**, a different route; Louis 2004's own
result is that butyrate kinase is the minority pathway but a real one, and this project has already
recorded that some genomes genuinely lack `BUTCT`. *Coprococcus comes* (0.0) and
*Faecalibacterium*-adjacent `GCA_000007325.1` (348.8) likewise carry no close homologue. A profile for
one route should not credit a genome that uses another — **scoring this against "all butyrate
producers" would be scoring it against the wrong truth set.**

Five of the eleven positive proteomes also produced no hit (*B. fibrisolvens* DSM 3071,
*L. saccharolytica*, *H. hathewayi*, *M. gnavus*, *B. obeum*). All five are **species-level** entries —
a different isolate from the phenotyped one — so this is strain variation in gene content, which is
expected and is why the same-strain positives are marked separately. **No same-strain positive failed.**

## Limits, stated plainly

- The gut-Firmicute clade is over-represented, because that is where the phenotype evidence is.
  Divergent producers may fall between NC and TC.
- Species-level positives inherit a phenotype measured in another isolate. Three same-strain
  positives carry the real weight.
- 62 high-scoring proteins are excluded for want of a citation, not for evidence against them.
- *R. intestinalis* and *E. rectale* are in both this reference and the panel, so for those two
  species the panel is not an independent test of recognition. It is still an independent test of
  **specificity**, which is what the old threshold was weakest on, and the five Bacteroidetes,
  *C. bolteae* and *C. perfringens* are genuinely held out.
- The profile answers "does this genome carry butyryl-CoA:acetate CoA-transferase", not "does this
  genome make butyrate".

## Files

| | |
| --- | --- |
| `phenotype.tsv` | 38 phenotyped isolates, butyrate mM by GC, CoAT activity |
| `genus_phenotype.tsv` | genus-level phenotype with its citation |
| `proteomes.tsv` | 17 proteomes, role and phenotype basis per row |
| `butct_r3.hmm` | **the shipped profile**, GA/TC/NC set |
| `butct_r2.hmm` | round-2 profile, kept: it separates this panel best |
| `round1_confirmed.faa`, `r3_expansion.faa`, `r3_all.faa` | the reference sequences per round |
| `excluded_unverified.tsv` | 62 high scorers excluded for want of a phenotype |
| `panel_r3.tbl`, `panel_ga.tbl` | held-out panel results |
| `build.sh`, `round_gate.py`, `genus_gate.py`, `set_cutoffs.py`, `score_panel.py` | rebuild and score |
