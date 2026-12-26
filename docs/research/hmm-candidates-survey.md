# Profile-HMM candidates: reactions whose prior is vague and undiscriminating

Survey run 2026-12-21, for the next session. **Superseded as the plan by `reaction-profile-references.md`** (purpose-built references per function, requirements 1-9); this file remains the candidate list and the method's origin. Method to apply is the one that produced
`butct_r3.hmm` (`docs/research/butct-phenotype-reference.md`): a deliberately loose reference, loose
threshold, matches sought in genomes of organisms with an **established** phenotype, and the
phenotype — not the sequence identity — as the confirmation, iterated over two or three rounds.

No solves. Scripts: `20hm_bands/../compare/{annot_survey.py,annot_rank.py}`, outputs
`annot_survey_all.tsv` (all 6355 reactions) and `annot_candidates.tsv` (the shortlist).

## Method for building a profile (the BUTCT method, generalised)

Source: `docs/research/butct-phenotype-reference.md`, code in `~/Documents/surrogate-mgems_runs/reference/butct_phenotype/`
(`build.sh`, `round_gate.py`, `genus_gate.py`, `set_cutoffs.py`, `score_panel.py`). Steps, in order:

0. **Route pre-check, before choosing the target (added 2026-12-21, no solves).** Line up the prior of *every* step on the
   metabolite's route (each transporter variant and the first catabolic step) against the phenotype, genome by genome. Target
   the step that is undiscriminating **and** on the route the positives actually use. A phenotype is often reached by several
   routes in different clades; a profile for one route must be scored against the organisms that use that route, never
   against "everything with the phenotype" (BUTCT vs butyrate kinase).
1. **Phenotype layer first, independent of any sequence.** A table of isolates with a *measured* phenotype (metabolite by
   GC/HPLC, growth/acid on substrate), with citation and strain. Same-strain proteome + phenotype pairs carry the weight;
   species-level entries are marked as such.
   **Breadth (amended 2026-12-21, at the user's request; qualified the same day).** Aim for as many genera, families and phyla
   as the evidence allows. A citable trait database spanning many phyla (Madin et al. 2020 *Sci Data* condensed traits, which
   already supplies truth block `d`; BacDive) is the *first* place to look, but **check its coverage of the species you already
   have before planning around it** — for raffinose it is NaN on every well-studied species and populated for obscure ones, so
   the usable set was Madin plus hand-picked papers. Record species excluded for conflicting or absent phenotype, with the
   reason. Same-strain gene-level positives
   still carry the most weight; database phenotypes are species-level. Report each round's spread (genera / families / phyla)
   beside its bit-score gap — BUTCT's 14 genera from one clade is the limit this amendment exists to push.
2. **Proteome panel.** Positives from step 1; **hard negatives**: organisms that carry the confusable family (the
   other-function relatives) but lack the phenotype. A negative that merely lacks the family proves nothing.
3. **Loose round 1.** Search a few characterised seeds (Swiss-Prot / TCDB, protein-level evidence) against the panel at
   `E <= 10`, no identity or coverage floor.
4. **Phenotype gate.** A hit counts as positive only if its organism has the phenotype *and* it scores clear of every
   negative-control hit. The score ranks hits within a genome; it never decides whether the genome counts.
5. **Rebuild and widen, 2-3 rounds.** Gate expansion candidates by the *species'* phenotype in the trait database (a genus gate is
   too coarse for sugar use, which varies within genera), and recruit positive and negative proteomes from as many phyla as carry
   the family. If the round-1 seeds fall into separate clades that cannot share one profile and still clear the negatives, build
   one profile per clade rather than one loose profile. Profile from the confirmed set; candidate list from UniProt names (an annotation, used only
   as a list — almost all are inferred from homology); re-gate by genus-level phenotype with citations; record unverified high
   scorers in `excluded_unverified.tsv` rather than using them.
6. **Cutoffs by script, never by hand.** NC = best near-negative, TC = worst confirmed positive, GA = midpoint; ship with
   `--cut_ga`. Report the gap per round, and do not prefer the narrower profile for its wider gap.
7. **Validate the evidence *class* once, on an external phenotype set, with no FBA (amended 2026-12-21 after review).**
   Two questions were being answered by one gate: *is this kind of evidence valid* (does "a PUL with an alpha-galactosidase"
   predict raffinose use?) and *should this genome be credited*. The 14-cell panel cannot answer the first: an evidence type
   that only exists in one clade (SusCD PULs: Bacteroidales only) is perfectly confounded with phylogeny whenever that clade's
   panel members share the phenotype -- all 5 panel Bacteroidales are raffinose users, so "0 non-users at every window" was
   guaranteed before the test ran. So: score the evidence call itself (present/absent, no posterior, no solve) against a
   trait database over **as many sequenced genomes as it covers** (Madin, BacDive; `reference/raff_abc_phenotype/madin/`),
   with a null that **permutes within clade** (family or order), and report sensitivity and specificity *within* the clades
   where the evidence can occur. A class that clears this is validated for every genome; one that cannot be tested this way
   (no within-clade negatives anywhere) is **unvalidated, not refuted**.
   **Independence check before scoring:** list which inputs the evidence shares with the reaction's existing prior and with
   the route's other steps. The PUL test requires an alpha-galactosidase -- the same families that set `RAFGH` -- so a
   transport credit from it is partly hydrolase evidence counted twice, and `P(transport) x P(RAFGH)` stops being a product
   of independent terms.
8. **Credit wherever a validated class fires.** No per-credit phenotype gate. The 22-genome panel becomes a
   **contradiction check** (does any credited genome have an observed negative phenotype?), used in no round, not a test the
   credit must beat.
9. **Gate feasibility, before any run.** For any null over credit assignments, write down `C(G,k)` and **enumerate if it is
   small** (2002 for 5 of 14; a sampled null cannot establish strict exceedance). Then compute the best `p` the panel can
   give at all -- with 7 users / 7 non-users and `k = 5`, all-user assignments are 21/2002 = 0.0105 -- and drop any pass
   condition the maximally favourable assignment could not meet.
10. **FBA only where the network composition can change the answer.** For an uptake-capability credit the composed
    posterior moved `P` the same way on all 14 genomes, so it reduced to the credit assignment and ~2,300 solves added no
    information. Keep the FBA arm for secretion, cross-feeding and other observables where routes interact, and confirm by
    a no-solve test (does the credit move `P` non-monotonically for any genome?) before spending one.

## Gene neighbourhood as annotation evidence (a sibling method to the profile)

Recorded 2026-12-21, after the PUL arm. **Before building a profile, ask whether co-location answers the
question instead** — for a reaction whose gene sits in an operon or a utilisation locus it often does, it is
exact rather than learned, and in this project it was **free**: the Pfam scans of all 21 genomes were already on
disk under the 20HM+ pipeline results, and protein ids are prodigal-ordered (`<contig>_<n>`), so gene distance
is a subtraction. The worked case is `reference/raff_pul/pul_scan.py`.

**When it beats a profile.** A profile scores one protein against one family; it cannot say *which* paralog does
*which* job. Bacteroidales carry **93-140 SusC and 59-102 SusD paralogs per genome**, so no SusC profile can be
discriminating at any threshold — but a susC/susD pair **within 10 genes of the alpha-galactosidase** picks out
one locus. That is the general shape: where substrate specificity is carried by the *locus* rather than by the
*sequence*, neighbourhood is the identifying evidence and homology is not
([[family-presence-is-the-wrong-grain]]). The same logic covers polysaccharide utilisation loci generally, PTS
and ABC operons, and any transporter sitting beside the hydrolase or kinase for its own substrate.

**Why it suits this survey's own gap.** Tier 1's candidates are transporters with **no EC**, so the EC -> Pfam
route cannot reach them at all (`hmm-targets-20hm.md`), and Tier 3's are families carrying 5-97 ECs where
presence is near-meaningless. Both are exactly the case where "what are its neighbours" is informative and
"what family is it in" is not. It is also the cheapest way to use an annotation already computed: no new HMM, no
new search, no phenotype round.

**What it does and does not establish.** It reports **gene content, not phenotype** — the same ceiling the
profile has. Measured limits, both from the raffinose run:

| failure | case | lesson |
| --- | --- | --- |
| false positive | *T. forsythia* has an alpha-galactosidase 5 genes from a susC/susD pair and is **asaccharolytic** | a complete-looking locus in an organism that ferments nothing is still a complete-looking locus |
| false negative | *P. merdae*, an observed user, has its only alpha-galactosidase 18 genes from a susC and **no susD on that contig**, across a 22-contig draft | **co-location is lost to assembly fragmentation**, so a draft genome is penalised for its assembly, not its biology |

So it needs the same phenotype gate a profile needs, and the negative controls must sit **inside the clade** —
the raffinose panel's seven non-users are all Gram-positives with zero SusD, which makes the test look perfect
while only showing "is a Bacteroidetes". Report the window sensitivity (here: stable over 3-40 genes) and the
per-genome paralog counts, because a window wide enough to catch a real operon on a fragmented assembly is also
wide enough to pair unrelated genes in a dense genome.

**Combining the two, as specified 2026-12-21: co-location selects the seeds, the profile does the annotating,
and absence of co-location must never veto a call.** The design is right and its first half is **refuted for this
family**, measured the same day (`pul_seeds.py`, `logo_test.py`, no new data).

Co-location names the handful of paralogs worth seeding from -- 2-4 co-located susC and 2-3 susD per genome
against 94-138 and 60-100 paralogs. Leave-one-genome-out, building the profile from three genomes' co-located
seeds and scoring the fourth's seeds against **that same genome's** paralogs:

| profile | held-out co-located (bits) | that genome's top paralogs | best held-out - best paralog |
| --- | --- | --- | --- |
| susC, 4 folds | 816/674/564 ... 727/704/76 | 897, 881, 831, 852 | **-81, -166, -141, -125** |
| susD, 4 folds | 311/83/63 ... 135/132 | 229, 304, 258, 307 | +82, -197, -126, -173 |

**The true held-out seeds score BELOW that genome's own non-co-located paralogs in 7 of 8 folds.** So
co-location-selected seeds do **not** carry a sequence signal that generalises: SusC/SusD are conserved
transport machinery whose substrate specificity lives in the locus and the surface loops, not in the global
fold, and ~100 paralogs per genome are indistinguishable to a profile at any threshold. **No profile follows
from this co-location evidence** -- the seeding step works and the annotation step cannot. (Bit scores favour
longer proteins and the alignment is built from 7-10 sequences, so the exact margins are soft; the direction is
not, since there is no threshold separating the two sets at all.)

**This makes the second half of the design the load-bearing half.** Because no profile is available, the
annotation evidence for Bacteroidales raffinose transport *is* the co-location, so it must be used as the design
says: **soft evidence that raises confidence, never a requirement**. Gene order genuinely varies -- a PUL can be
rearranged, split across a contig boundary, or simply ordered differently -- so a genome with the hydrolase and
no detectable neighbourhood should still be callable on the other evidence. *P. merdae* is exactly that case and
is the reason the rule matters: its susD is missing from a 22-contig draft, and under a co-location *gate* it is
a false negative, while under co-location *as a bonus* it keeps whatever its sequence and clade already support.
Concretely: raise the transport prior where a PUL is found; **do not lower it where one is not**. The raffinose
arm already follows this (`raff_evidence.py` credits 5 genomes and suppresses nothing), and the two-term model
says suppression would score the same AUC by wrecking two observed users.

**Where the combination should still work.** The refutation is about a family whose paralogs are
indistinguishable. For a reaction whose gene has few look-alikes in its own genome -- Tier 1's transporters with
no EC, or Tier 3's sub-family cases -- co-location picking the seeds and a profile generalising from them is
untested and remains the better design. Test it the same way before trusting it: **leave one genome out and
score the held-out seeds against that genome's own paralogs**, which costs no new data and takes minutes.

**Practical notes.** Distance must be computed per contig, never across the whole id space. Drafts need a
same-contig check before a distance check, or a missing partner reads as "far away" rather than "absent". And
UniProt's own Pfam cross-references plus ordered locus tags give the same test for an external genome with no
HMM run at all — that is how *P. gingivalis* and *T. forsythia* were scored here — but a proteome with no
ordered locus tags (*B. ovatus*: 180 susC, 140 susD) cannot be tested that way at all.

## Tier 1 pre-check, raffinose and lactose (2026-12-21, step 0 applied)

Priors (`p_cur`) per genome against the carbon-block phenotype:

| step | raffinose positives (7) | raffinose negatives (7) |
| --- | --- | --- |
| `RAFFINt2` (H+ symport) | 0.56-0.68 | 0.53-0.67 |
| `RAFFabc` | 0.03-0.05, *C. perfringens* 0.42 | 0.03-0.04, *R. intestinalis* 0.31 |
| `RAFGH` (alpha-galactosidase, EC 3.2.1.22) | **0.96-0.99** | **0.27-0.51**, *R. intestinalis* 0.96 |

1. **The catabolic step already discriminates; the transporter only caps the level.** AUC is 0.86 now, with *R. intestinalis*
   the one false call, and it comes from `RAFGH`. A raffinose transporter profile can only add skill if it separates
   genomes; if it credits everyone it is a ceiling raise (useful for calibration, not for ranking).
2. **The positives are three clades, so three routes.** Five Bacteroidales, *C. perfringens*, *S. parasanguinis*. Streptococci
   take raffinose by the MsmEFGK ABC system (CUT1 family), not by the RafB H+ symport that `RAFFINt2` encodes; Bacteroidales
   have no PTS and use their own systems. `RAFFINt2` as a single target would be the wrong-route mistake step 0 exists for.
   The negatives include *R. intestinalis* and *E. rectale*, which carry CUT1 ABC systems for other oligosaccharides — the
   hard-negative class for the ABC route.
3. **Lactose is already at AUC 1.00** (`LACZ` and `LCTSabc` carry it), so `LCTSt`/`LCTStpp` profiles would buy level, not
   rank. Lower priority than the survey implied.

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

## Method for a Tier 4 cutoff question (drafted 2026-12-21, premise checked, unrun)

Tier 4 asks whether a family is **present but under the bar**, not whether a profile is missing. Four premise
checks were run before drafting, and two of them changed the design.

**1. The premise holds: all five are `absent`, not `nofam`.** In `features22.tsv.gz` the classification over 22
genomes is `GLXCL` 22 absent, `HBZOPT` 22, `SARCOX` 22, `PPPGO` 20, `MCITD` **20 absent / 2 called** (level `pf`,
`pf_score` 204-214). `absent` means the reaction *is* in `callable_rx` -- some reference family predicts it --
and no protein in that genome carried that family. So this is genuinely a threshold question and **not** the
Tier 1 mapping gap.

**2. The sub-threshold hits are not in the data, so this needs a re-scan, not a re-read.** Every query domtbl was
produced with `hmmsearch ... --cut_ga` (checked in the file headers), so a protein scoring just below a family's
gathering threshold is absent from the annotation entirely. This is the whole mechanism by which a present
family reads as `absent`.

**3. It is cheap, because only a handful of profiles are needed.** A full Pfam-A re-scan of 22 genomes is hours;
`hmmfetch` of the few families that predict these five reactions, searched at `-E 1000`, is seconds per genome.
`reference/pfam39/Pfam-A.hmm.gz` and `hmmfetch` are both already local.

**4. Derive the families from `tabs`, never by hand.** `annotate22.py` learns `tabs[clan|pf|arch]` by grouping
**reference** proteins and keeping families whose reaction labels are pure, so the family that predicts a
reaction is already in the code. Do not substitute a hand-written family list: `ec2pfam.py`'s own docstring
records that hand-curated lists are what failed, and **none of these five ECs is in `ec2pfam.json`** (4.2.1.79,
2.5.1.39, 1.5.3.1, 1.3.3.4, 4.1.1.47 all absent), so a memory-derived mapping would be unchecked.

**The method.**
1. Read the predicting families per reaction out of `tabs` (one run of the training half of `annotate22.py`).
2. `hmmfetch` those profiles from `pfam39/Pfam-A.hmm.gz`.
3. `hmmsearch -E 1000 --domtblout` against all 22 proteomes -- no cutoff.
4. Per (genome, reaction) take the best domain score and read the family's own **GA / TC / NC** from the HMM
   header (`hmmstat`, or the `GA`/`TC`/`NC` lines).
5. Classify: **`call`** (>= GA, already found), **`near-miss`** (NC <= score < GA) -- the Tier 4 target --
   and **`far`** (< NC), genuinely absent. Report the score *relative to GA*, never the raw bits, so families
   with different thresholds are comparable.
6. Promote a near-miss only against a confirmation (below). Record the margin to GA for every cell.

**The validation is different from a profile's, and that is why Tier 4 is worth doing despite having no
phenotype anchors.** None of the five has one -- `MCITD` is propionate *catabolism* while the VFA truth set is
propionate *production*; `SARCOX`, `PPPGO`, `HBZOPT` and `GLXCL` have none at all -- so on the Tier 1/3 standard
all five would be unconfirmable. But a Tier 4 call is not a new capability proposed from sequence: it is a
reference-derived call lost to a threshold, so the available confirmation is **agreement with the reference
GPR**, which is independently measured at 89.3% Pfam-consistent over 817 reactions. Ask whether the near-miss
protein is the reference's own ortholog for that reaction, by DIAMOND identity to the labelled reference
proteins -- the `sub` level the ladder already implements. That costs no phenotype data and no posterior run.

**Three traps, all paid for elsewhere in this project.**
- **Pfam's GA thresholds are curated per family to keep false positives out.** Relaxing one is a deliberate
  trade, so a near-miss is *weaker* evidence than a GA-passing hit and must not be credited at the same
  probability. Set a lower `P_CRED` for near-misses than the 0.99 the raffinose arm used.
- **Do not score a Tier 4 credit on the carbon/VFA posterior without first computing its power.** With 7 users
  and 7 non-users at 30 samples the margin's seed noise is ~0.07; these reactions have no anchor at all, so the
  question does not even arise in that form. The confirmation above is the point.
- **A family in all 22 genomes is near-meaningless** ([[family-presence-is-the-wrong-grain]]). Check each
  recovered family's EC breadth in `pfam_ec_breadth.tsv` before believing a near-miss identifies the function.

**RUN, 2026-12-21: the cutoff hypothesis is refuted for both candidates where it was testable, and Tier 4
splits three ways.** ~20 minutes of compute, no profile built, no posterior run, no null needed -- which is the
case for doing the cheap tier first. `reference/tier4/{tier4_families,tier4_sub,fetch_hmms,report,arch_check}.py`.

**Only 2 of the 5 have a Pfam family at all.** From the trained ladder: `MCITD` is callable at `pf` (PF03972,
plus PF19305 in its arch), `SARCOX` at `arch` only, and **`HBZOPT`, `PPPGO` and `GLXCL` are callable solely via
`sub`** -- DIAMOND identity clusters at pid >= 50 / 30 / 50 -- so no Pfam family predicts them and **a GA
re-scan is the wrong instrument for those three**. Their threshold question is the DIAMOND pid, not Pfam GA.

**1. `MCITD`: refuted, and not marginally.** PF03972 searched at `-E 1000` against all 22 proteomes, GA 32.1:

| | genomes | best domain score |
| --- | --- | --- |
| annotated `call` | 2 (`GCA_000151225.1`, `M_smithii`) | **204.1** (GA +172.0) |
| annotated `absent`, some hit | 12 | 9.7-24.4 (GA -22.4 to **-7.7**) |
| annotated `absent`, no hit at any E | 10 | -- |

The distribution is **bimodal with a 180-bit gap** and every sub-GA hit is also below NC, i.e. noise by Pfam's
own definition. Nothing clusters just under the bar. The family genuinely is not there, so no threshold change
recovers it -- the pre-stated alternative outcome, landing on the alternative.

**2. `SARCOX`: not a cutoff question at all, and the mechanism is new.** The domains are abundant -- PF01266
hits in **22/22** genomes (21 above GA 27.9), PF01593 in **22/22** (18 above GA 19.8), and **172 proteins across
all 22 genomes carry both** -- while `SARCOX` reads `absent` in 22/22. The reference key is the exact string
`PF01266~PF01593`, and **0 of those 172 proteins match it**: they read `PF13450~PF01593~PF03275`,
`PF01266~PF00890~PF12831~PF13450`, `PF13450~PF01593` and so on. **The `arch` level is exact string equality on
the full ordered architecture, so one extra domain -- commonly the NAD(P)-binding Rossmann PF13450 -- breaks the
match, and no score threshold can fix it.** (The 172 is itself mostly noise: PF01266 and PF01593 are broad
flavoprotein families, so carrying both is weak evidence -- [[family-presence-is-the-wrong-grain]] again.)

**3. Amendment to step 5 above: the NC window is degenerate for these families.** All four profiles have
**GA and NC 0.1 bits apart** (PF01266 27.9/27.8, PF01593 19.8/19.7, PF03972 and PF19305 32.1/32.0), so
"NC <= score < GA" is a 0.1-bit band and classifies nothing. **Report the score as a margin to GA and read the
distribution**; do not define a near-miss class from NC.

**The DIAMOND arm, run 2026-12-21: the `sub` gate cannot fire for any of the three, and the reason is the hits
table, not a threshold.** `reference/tier4/{diamond_scan,sub_refs}.py`.

The `sub` gate has three conditions and all must hold: the query protein's **best** DIAMOND hit is a reference
protein in `tabs["sub"]`; the hits table is pre-filtered to hits where the reference's arch **equals** the
query's; and pid >= the cluster threshold (50 / 30 / 50 here). Measured: **0 of 22 genomes have any hit in
`hits22.tsv` to any of the 20 reference proteins** that make these three callable -- so condition one fails and
**the pid threshold is never reached**. Changing it cannot do anything.

**That is not the same as having no homolog, and a sensitive search proves it.** phmmer of those 20 reference
proteins at `-E 1000` against all 22 proteomes (404 hits):

| reaction | genomes with a hit | best bits | note |
| --- | --- | --- | --- |
| `GLXCL` | **20/22** | **349.6** (E = 5e-105) | unambiguous homologs, all 20 at E < 1e-3 |
| `PPPGO` | 15/22 | 65.8 | 7 at E < 1e-3 |
| `HBZOPT` | 9/22 | 61.8 | 5 at E < 1e-3 |

**So `GLXCL` has a strong homolog in nearly every genome and still reads `absent` in 22/22.** The two things are
reconciled by the hits table: `GCA_000151225.1|ABYV02000006.1_166`, phmmer's 349.6-bit match to the `GLXCL`
reference `STM_v1_0.STM0517`, has exactly **one** row in `hits22.tsv` -- to `iAF692.Mbar_A0218` at **610 bits /
57.2% pid**, a different labelled reference with a different reaction. Same for `CP009913.1|CP009913.1_1864`
(one row, `iNF517.LLMG_RS06485`, 721 bits). These are TPP-dependent enzymes, a large paralogous family, so a
350-bit hit to glyoxylate carboligase is **family-level homology to a better-matched relative**, not evidence of
the ortholog -- [[family-presence-is-the-wrong-grain]] at the sequence level this time.

**RESOLVED, 2026-12-21, and it resolves in the ladder's favour.** `hits22.tsv` was built with DIAMOND's
**`--top 10`** -- keep every hit within 10% of the best bit score -- read off the file itself: the per-query
`min(bits)/max(bits)` has a hard floor at **0.893** with p1 = 0.900, which also explains 1 row for a query with
one dominant match and 117 for one with many near-equal paralogs.

Re-querying the protein against `refs.dmnd` at `-k 0` settles the biology. **The `GLXCL` references are in the
database and DIAMOND does find them** -- all 7 at **rank 76-82 of 194, 34.1% identity / 327 bits** -- while the
query's top hits are `iML1515.b0077`, `sp|P00893|ILVI_ECOLI`, `iYO844.BSU28310` and `iEK1008.Rv3003c` at
**57.2% / 611 bits**. The protein is an **acetohydroxyacid synthase (`ilvI`)**, not a glyoxylate carboligase;
both are TPP-dependent enzymes, which is exactly why phmmer scored it 349.6 against a `GLXCL` reference. So
**`absent` is the correct call**, and the 350-bit signal was superfamily homology to a better-matched relative.

**`--top 10` cannot change the `sub` gate, by construction** -- a top-P filter always keeps the best hit, and
the gate reads only that. (A re-run at `--very-sensitive -k 0` disagrees with the stored file's best hit on 67
of 1114 queries, 6%; since truncation cannot cause that, it is a sensitivity/version difference between the two
searches and a separate, smaller question.)

**Where `--top 10` does bite is the `diamond` feature, and removing it would be wrong.** On `GCA_000151225.1`,
dropping to `-k 0 -e 0.001` takes reactions with DIAMOND support from **861 to 2515 (+1654**, every one of them
currently `diamond=False`; 429 `absent`, 609 `nofam`). But that is 131 177 hits for 1114 queries -- **118 per
query** -- and `features()` takes the union of every hit's labels, so a reaction would count as supported
because some rank-100 hit at 25% identity carries it. `--top 10` is a deliberate and sensible precision choice,
not an oversight; it is simply undocumented, and the `diamond` column should be read as "supported by a hit
within 10% of this protein's best match", which is a much stronger claim than "has any homolog".

**Tier 4 is closed, and all five fail for a reason that is not a cutoff.** `MCITD`: the family genuinely is
not there (180-bit bimodal gap). `SARCOX`: exact architecture-string equality, 0 of 172 both-domain proteins
matching the key. `HBZOPT`/`PPPGO`/`GLXCL`: the `sub` gate cannot fire, because their reference proteins are
absent from the hits table. **No annotation change follows from any of the five**, and the whole tier cost ~30
minutes of compute against five profile builds -- which is the case for the cheap tier first, even though, and
partly because, it returned nothing. The hits-table question that arm raised is now
answered: `hits22.tsv` is a `--top 10` table, which cannot affect the `sub` gate and is a deliberate precision
choice in the `diamond` feature. **So no annotation defect was found anywhere in Tier 4** -- the five candidates
are correctly called, and the tier is closed on the evidence rather than on budget.

**Expected outcome, stated before running.** `MCITD` is the informative case: a family that already calls in 2 of
22 at `pf_score` ~209 gives a measured in-set score to compare a near-miss against. If the other 20 genomes
cluster just under GA, the cutoff hypothesis is confirmed and the fix is a threshold, not a profile. If they sit
below NC, Tier 4 collapses into "genuinely absent" and the five candidates are closed cheaply -- which is itself
the point of doing the cheap tier first.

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

## Raffinose ABC route, rounds 1-2 (2026-12-21, in progress)

Directory `~/Documents/surrogate-mgems_runs/reference/raff_abc_phenotype/` (`proteomes.tsv`, `negatives_protein.tsv`, seeds,
hit tables). Positives with gene-level evidence, same strain: *S. mutans* UA159 (msmE mutants lose raffinose; Russell 1992, Webb
2007), *S. pneumoniae* TIGR4 (RafE; Rosenow 1999), *B. subtilis* 168 (MelE binds raffinose; Morabbi Heravi 2019). Organism
negatives: *E. coli* K-12 (raf operon plasmid-borne), *E. faecalis* V583 (species-typical negative, strain untested).
**Protein-level negatives** (added to the method): characterised CUT1 binding proteins for other sugars inside the positive
genomes — MalX x2, MdxE, GanS, AraN. *L. acidophilus* NCFM's msm system is fructo-oligosaccharide, so it is not a positive.

1. **Raffinose binding is two clades in this family.** MsmE vs RafE 572 bits; MelE vs either 45-57, *below* *E. faecalis*'s best
   (64.6) and *B. subtilis*'s own YurO paralog (94). One profile cannot hold both and clear the negatives, so the streptococcal
   MsmE/RafE clade is built first and MelE is a second lineage.
2. **Round 2 (2 sequences)**: positives 892 / 891, best negative 73.1. Gap ~817 bits — and *useless*: the four divergent true
   positives round 3 later confirmed score **77.7-187** under it, *Nonomuraea coxensis* at 77.7 against that 73.1. Round 2 could
   not recognise a raffinose user outside *Streptococcus*.
3. **Round 3, shipped: `raff_strep_r3.hmm` (7 seqs, 5 genera / 4 families / 2 phyla, gap +290) and `raff_mele_r3.hmm`
   (3 seqs, gap +552).** The same divergent sequences now score 405.9-532.8 against a negative at 116.2. **The narrower profile
   has the wider gap and the worse recall** — the BUTCT build's conclusion, here with the mechanism visible.
4. **Madin is empty for every well-studied species in this build** (`carbon_substrates` NaN for *S. mutans*, *S. pneumoniae*,
   *B. subtilis*, *E. coli*, *E. faecalis*) while carrying raffinose for four obscure ones. **So the breadth amendment's
   "use a trait database, not hand-picked papers" is too strong**: the final set is Madin *plus* papers, and three candidate
   species were excluded for conflicting or absent phenotype (*Globicatella*, *S. equinus*, *C. acetobutylicum*).
5. **Held-out panel: 1 confident call, no false positive, and the five Bacteroidales users score 0.0** — they import
   oligosaccharides by SusCD/TonB systems, a different family. That is the BUTCT wrong-truth-set result again: the profile
   answers "does this genome carry a CUT1 raffinose ABC binding protein", not "can this genome use raffinose".
6. **The one concrete prediction, not yet tested:** credit `RAFFabc` for *S. parasanguinis* (prior **0.027**, hydrolase 0.97,
   observed user, `P_capability` 0.600). Needs a yardstick written first and the genome-permutation null.

## Bacteroidales raffinose uptake: a PUL co-location test, not a profile (2026-12-21)

`~/Documents/surrogate-mgems_runs/reference/raff_pul/` (`pul_scan.py`, `METHOD.md`). Built because the CUT1 arm
scores the five Bacteroidales raffinose users at 0.0. **No solves and no searches** — the Pfam scans of all 21
genomes were already on disk under the 20HM+ pipeline results.

1. **An HMM is the wrong tool here and the survey's own rule says so.** These genomes carry **93-140 SusC and
   59-102 SusD paralogs each**, so family presence is near-meaningless. The discriminating unit is the **PUL** —
   a susC/susD pair beside the glycoside hydrolase for the substrate — i.e. genomic co-location, which is exact
   structural evidence rather than a learned score, and picks one locus where a profile hits a hundred.
2. **The pre-check moved the target twice more, and both moves were free.** Both importers are direct `e->c`, so
   `RAFFtex` feeds nothing; and the probe force-opens the exchange, so **`EX_raffin_e`'s prior never reaches it** —
   which matters because that prior is 0.49-0.52 in the Bacteroidales against 0.91-0.97 elsewhere *with every
   covariate identical*, a per-genome prevalence baseline that looks exactly like a bottleneck and is not one.
3. **The posterior reduces to two terms**: `P(capability) ~= P(transport) x P(RAFGH)`, correlation **0.939** over
   the 14 cells. AUC of `RAFGH` alone **0.98**, transport alone 0.796, combined 0.878 — **the transport term
   dilutes the hydrolase**, and the one false positive (*R. intestinalis*, a non-user) has the *highest* transport
   term in the set. That is the quantity to make genome-specific, and the two-term model prices any prior change
   for free, before a run.
4. **The test separates on this panel**: PUL present in **4 of 7 users and 0 of 7 non-users**, stable over windows
   of 3-40 genes.
5. **Within-clade specificity is 1 of 2 — the honest headline.** All seven panel non-users are Gram-positives with
   zero SusD, so the panel alone cannot distinguish "carries a raffinose PUL" from "is a Bacteroidetes".
   *P. gingivalis* (asaccharolytic) is correctly negative; ***T. forsythia* is a false positive** — it has the locus
   5 genes apart and cannot ferment sugars at all. Co-location reports **gene content, not phenotype**.
6. **Predicted effect, not measured: AUC 0.878 -> 0.980** crediting transport where there is evidence (a PUL, or a
   CUT1 score above TC). **Credit only, never suppress** — suppression scores the identical AUC by wrecking two
   users (*P. merdae* 0.646 -> 0.049, *C. perfringens* 0.754 -> 0.048) while removing the one false positive, so
   AUC alone would read it as a win.
7. **Two known misses, both instructive.** *P. merdae* (a user) has its only alpha-galactosidase 18 genes from a
   SusC with **no SusD on that contig at all** across a 22-contig draft — co-location is lost to assembly
   fragmentation, a systematic weakness for drafts. *C. perfringens* (a user) is credited by neither arm.
