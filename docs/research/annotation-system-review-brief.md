# Review brief: the annotation-improvement system (written 2026-12-21, amended the same day)

Written by the session that built it, for a later session asked to review it. **Bias warning: I chose the
claims, the statistics and the nulls below, so treat my confidence as evidence about me, not about the work.**
Where I already distrust something I say so; those are starting points, not the boundary of what is wrong.

**The one-line state: the system has produced zero promoted annotation changes.** It has produced two profile
HMMs, a co-location test, a credit script, four generations of null and ~2,300 solver jobs. Nothing is in the
live prior. A review should therefore ask whether the framework is sound *and* whether it is capable of
delivering, which are different questions.

**Amendment, same day.** The n=300 paired run was stopped at 25 of 60 permutation sets, because the null turned
out to be **enumerable exactly** from data already written (C4, C11), and the exact null **fails two of the three
pre-stated conditions** while passing the first decisively (`p = 0.0025`). Worse for the framework: the credit
moves `P` in the same direction on all 14 genomes, so the arm reduces to a hypergeometric statement about the
credit assignment and **the FBA composition adds no discriminating information at all** (C12). C4 is closed;
C11 and C12 are new and both outrank most of what is above them. The fourth log entry in
`fba-methodology-20hm.md` has the numbers.

Primary sources, in the order a reviewer should read them: `docs/research/hmm-candidates-survey.md` (the method
and all four tiers), `docs/research/fba-methodology-20hm.md` (the raffinose arm's two log entries),
`docs/research/butct-phenotype-reference.md` (the method this generalises),
`~/Documents/surrogate-mgems_runs/compare/log/raff_arm_yardstick.txt` (three dated addenda, each written before
its run).

## 1. What the system is

Five stages. Only stages 1-4 have ever been exercised end to end, on one candidate.

| stage | what it does | where |
| --- | --- | --- |
| 0. route pre-check | line up the prior of *every* step on a metabolite's route against the phenotype before picking a target | survey, "Method ... step 0" |
| 1. candidate survey | 18 candidates in 4 tiers, scored by draft count, `p_mean`, `width`, annotation state | survey, Tier 1-4 tables |
| 2. evidence build | a profile HMM by the BUTCT method, **or** gene co-location, **or** a chemistry credit | `reference/{raff_abc_phenotype,raff_pul,tier4}/` |
| 3. credit application | clip `p_with`/`p_no`/`p_cur` to `P_CRED` for named (genome, reaction) pairs | `compare/raff_evidence.py` |
| 4. validation | re-score the posterior, compare against a null, decide promote/not | `compare/run_raff_{arm,perm}.sh`, `raff_*report.py` |

## 2. The claims, ranked by how much weight they carry against how fragile they are

Check these in order. Each has a cheap test; none needs the 4-hour solve.

**C1. The truth set is reconstructed, not read.** `carbon_score.load_truth` builds `observed` from
`njc19_panel.tsv` blocks b and d by reading **other tools' TP/FN/TN/FP labels** and inverting them
(`TP|FN -> present`, `TN|FP -> absent`), taking the first tool with a non-blank call. Everything downstream --
every AUC, every margin, every null -- rests on this. *Check:* do any cells disagree across `TOOLS` about the
implied truth, and how many of the 14 raffinose cells come from a single tool's column? A panel built to score
tools is not the same object as a phenotype measurement, and I never questioned it.

**C2. The power bound, which now gates all future work.** I claim an effect below ~0.07 in the margin cannot be
resolved at 30 samples, from `SE(M) = sqrt(2 x 0.25/n/7)`. It assumes `p = 0.5` per genome (worst case) and
**independence across genomes**. *Check:* the observed seed move was 0.062 against 0.069 predicted -- one data
point, and a 10% agreement from a worst-case bound is suspiciously good. Recompute with the actual per-genome
`p` values, and test independence: the posterior samples share a prior and a universe, so genome errors may be
correlated, which would make the bound optimistic.

**C3. The statistic was chosen after seeing it work.** `M` separated in the n=30 data; I then pre-stated it in
addendum 2 and tested it against a larger null. That is the right repair, but the n=300 run is testing a
statistic selected on the same data it is being tested against. *Check:* is there a pre-registered statistic
that was never looked at? If not, the honest framing is exploratory throughout.

**C4. Exact pairing -- CLOSED, and it holds in a stronger form than claimed.** The n=300 design re-solves only
5 genomes per arm because uncredited genomes are claimed bit-identical to the baseline. Confirmed at n=300 on a
test the n=30 check could not run: a credited genome's `P_capability` is **bit-identical across every permutation
set it appears in** (14 genomes, 4-14 sets each, max spread 0.0000000000). So `P` is a function of
`(genome, credited?)` alone and the other four genomes in an arm are irrelevant. *Residual check:* seed 1 is
unverified, and determinism within a seed is not insensitivity to it -- see [[determinism-is-not-insensitivity]]
and the seed move of 0.017 that this very arm turns on.

**C5. `--top 10`.** I read DIAMOND's filter off the per-query `min(bits)/max(bits)` floor at 0.893, never from a
command. *Check:* 0.893 is below 0.90, so either the floor is not exactly 10% or bitscore rounding explains it.
Find the actual build command if it exists anywhere; the conclusion "the `diamond` column means *within 10% of
the best match*" changes how `prevalence_prior.py`'s split should be read.

**C6. `MCITD` is genuinely absent.** Rests on one family, PF03972, being the only thing that predicts it at the
`pf` level. *Check:* could the reaction be carried by a family that failed the ladder's **purity** test and so
never entered `tabs`? `pure()` needs posterior share >= 0.8; a promiscuous-but-correct family is excluded by
construction, and that exclusion is invisible to my scan.

**C7. `SARCOX` fails on architecture-string equality.** 172 proteins carry both domains, 0 match the key
`PF01266~PF01593`. *Check:* is the reference key itself right -- i.e. do the reference sarcosine oxidases really
have a bare two-domain architecture while every query homolog has extras? If so, that is a reference-set
artefact worth more than the reaction. Also: are any of the 172 actually sarcosine oxidase? I did not check one.

**C8. The co-location-seeded profile is refuted for SusC/SusD.** Leave-one-genome-out, held-out seeds score
below that genome's own paralogs in 7 of 8 folds. *Check:* the profile is built from 7-10 sequences via a single
`phmmer` query, bit scores favour longer proteins, and I never length-normalised. The direction is probably
safe; the margins are not. A reviewer who wants to overturn this should align the seeds properly and re-score.

**C9. The CUT1 profile scores all five Bacteroidales at exactly 0.0.** An exact zero across five genomes is the
signature of a lookup failure as often as a biological result. *Check:* confirm those genomes were actually
searched and that ID formats matched, before accepting that the profile is simply blind to them.

**C10. The two-term model.** `P(capability) ~= P(transport) x P(RAFGH)` at r = 0.939 over 14 cells, used to
price the arm in advance and matching the measured 0.9796 to 3 dp. *Check:* 14 points, and the agreement may be
arithmetic rather than predictive -- if the credit saturates the transport term to ~1, the product reduces to
`P(RAFGH)` and the "prediction" is nearly tautological.

**C11. The null was enumerable all along, and I sampled it.** A credit arm assigns `k` of `G` genomes, so the
null has `C(G,k)` members -- here `C(14,5) = 2002`, enumerable in seconds once C4 holds. I ran 60 Monte-Carlo
draws instead, twice (n=30 and n=300), for ~840 and ~190 jobs. The exact null puts the real assignment **5th of
2002**: `p = 0.0025`, but **4 assignments beat it**, so the pre-stated strict-exceedance condition fails and the
25 sampled sets were on course to pass it by luck (those 4 are 0.2% of the space). *Check:* I enumerated using
credited `P` harvested from permutation outputs -- re-derive the 28 numbers independently (14 genomes x
credited/uncredited, one solve each, 28 jobs) rather than trusting my harvest, and confirm the real arm's own 5
match. **A sampled null cannot establish strict exceedance; enumerate or drop the condition.**

**C12. The FBA composition is inert for this arm, and this is the finding that bears on question 5.** The credit
raises `P_capability` on **every one of the 14 genomes** (+0.087 to +0.347, users and non-users alike), so the
paired statistic `D` is a monotone function of how many true users were credited. The arm therefore reduces to
"5 users drawn from 7 of 14", `21/2002 = 0.0105`, against the composed `0.0025` -- agreeing to a factor of 4.
**~2,300 LP-solve jobs were an expensive way to ask which genomes received the annotation.** *Check:* this is my
own strongest claim against my own work, so test it rather than accept it -- does any credit in this block move
`P` non-monotonically for some genome, and is there an observable (secretion, a cross-feeding link, a community
solve) where the composition *does* discriminate? If not, the validation stage should be a hypergeometric test
on the credit assignment and the solver should be removed from the loop.

## 3. What I most expect to be wrong

In order. These are my own suspicions, not findings.

1. **That the raffinose phenotype truth (7 users, 7 non-users) is solid enough to adjudicate anything** -- see
   C1. It is the best-powered anchor in the survey and I never audited it.
2. **That more samples is the right axis -- now largely confirmed as wrong, for a third reason I did not
   anticipate.** The power bound says n=300 fixes the resolution; correlated genome errors (C2) or truth-set
   label noise (C1) would not be cured by sampling harder. Neither was what killed it: the statistic's null was
   enumerable and the composition was inert (C11, C12), so **no sample count was ever going to settle this arm**.
   I spent ~14 hours of solver time before asking whether the question needed a solver.
3. **That "absent" calls in Tier 4 are correct rather than conveniently negative.** Three refutations in one
   session, all closing candidates cheaply, is the pattern a motivated reasoner produces when a tier is
   expensive to pursue. C6 and C7 are where to attack.
4. **That the session's process failures did not touch a result.** I believe they did not -- see section 4 --
   but I am the wrong person to certify that.

## 4. Process failures, and whether any result is contaminated

Recorded so a reviewer can judge rather than rediscover.

- **Four failed launches of the permutation null**, three of them the same error: the status I read belonged to
  a wrapper, not the work (a `| head` sending SIGPIPE; `nohup &` inside the harness's own background mode; a
  redirect opened before the `mkdir` that creates its directory). I also reported a **disk-full cause that was
  wrong**. No result came from those runs -- they produced no output at all, which is how they were caught.
- **I edited `run_raff_perm.sh` while it was executing.** Shells read scripts incrementally. Restored
  byte-for-byte and verified; the loop body was already parsed. *Check:* `git`-less file, so a reviewer cannot
  diff it -- compare the 60 permutation sets' recorded genome lists against a fresh `raff_permute.py --one k`
  for several `k` to confirm nothing was corrupted mid-run.
- **A partial permutation set was deleted rather than resumed**, per the project's own partial-shard rule.
- **One stale background job** from an earlier arm ran for much of the session and was stopped. It wrote to
  `vfa_posterior` outputs, not to anything used here.

## 5. Inventory

Reproducible: everything under `reference/{raff_abc_phenotype,raff_pul,tier4}/` (profiles, cutoffs, hit tables,
`METHOD.md` in the first two), `compare/raff_evidence.py` + both runners + the three report scripts, and the
yardstick. The permutation sets are seeded, so any set `k` regenerates exactly -- verified for `k = 7`.

Not reproducible without a re-run: the n=30 permutation results (280 files) and the n=300 run in flight. Both
are intermediate; the numbers are in the two log entries.

Gone and not recoverable: nothing from this work. (Note for context: `20hm_bands/` and the CarveMe models were
deleted earlier and much of `CLAUDE.md` rests on them alone -- that is a separate, larger exposure.)

## 6. Questions the review should answer

1. Is the `njc19_panel.tsv`-derived truth fit to adjudicate a per-genome capability credit? (C1)
2. Is the power bound right, and is its independence assumption defensible? (C2)
3. Could the pre-stated strict-exceedance condition ever have been met -- 21 of 2002 assignments are all-user
   and mutually indistinguishable -- and what should replace it: a margin over the best null assignment, or
   nothing? (C11) Pairing itself is answered: yes, exactly. (C4)
4. Are the Tier 4 refutations sound, or did the ladder's purity filter hide the family? (C6, C7)
5. Given all of the above, **is this system capable of promoting a credit at all with the data available** --
   and if not, what is the smallest change that would make it capable: a different observable, a different truth
   set, or more phenotype data? **C12 sharpens this into a concrete sub-question: is the FBA composition load-
   bearing for any credit arm, or should the validation stage be a hypergeometric test on the assignment with no
   solver in the loop?**
6. Was any committed number affected by the process failures in section 4?

Question 5 is the one that matters. The framework is good at saying no; nothing yet shows it can say yes --
and C12 raises the possibility that most of its machinery is not what is doing the saying.

## 7. First-pass review (2026-12-21, a later session)

Checked: C1, C2, C3, C4, C10, C11, C12, and the raffinose evidence builds. Not yet checked: C5-C9, section 4.

**The finding the brief omits: the raffinose arm tested phylogeny, not the annotation method.** The PUL test can only fire in
Bacteroidales, and all 5 panel Bacteroidales are raffinose users; no panel non-user carries SusD at all (*V. parvula* and
*F. nucleatum* have 8 and 6 SusC, no SusD). So "0 non-users at every window" was guaranteed by construction, 4 of the 5
credits are the clade signal, and the exact `p = 0.0025` measures "Bacteroidales use raffinose". The credit-permutation null
treats every genome as able to receive the evidence and cannot see this. `hmm-candidates-survey.md` (PUL section, point 5)
had already recorded the confound and the *T. forsythia* false positive; the arm's null and this brief dropped it.
**Second:** the PUL test requires an alpha-galactosidase, the families that set `RAFGH`, so the transport credit counts the
hydrolase twice -- which is also why C10 looks tautological.

| claim | verdict |
| --- | --- |
| C1 | Tools never disagree on implied truth (0 of 265 block b/d rows), so first-tool-wins is moot. The labels are AGORA **reference-strain** phenotypes joined to our genomes by species name and OR-merged across up to 8 strains (one conflict anywhere: *S. parasanguinis* trehalose). Audit *R. intestinalis* = non-user first: all 4 baseline mis-ranked pairs involve it. |
| C2 | Independence holds for Monte Carlo error (per-genome seeded chains; the shared prior is fixed, not resampled). 0.062 vs 0.069 is one draw of a difference, expected ~0.8 sigma, so unremarkable. Moot now; the bound never covered between-genome sampling, which is the real uncertainty at 14 genomes. |
| C3 | True, so exploratory; matters little since `D` is monotone in users credited. |
| C4 | Correct, and follows from per-genome seeding in the code -- derivable by reading it. |
| C10 | Near-tautological: credit pins transport at 0.99, so `P ~ P(RAFGH)` on credited genomes, compounded by the double count. |
| C11 | Correct; condition (b) was infeasible by construction (21 all-user assignments). |
| C12 | Correct, and too lenient: the hypergeometric that replaces it is itself clade-confounded. |

**Answer to question 5, provisional:** not with this gate. The gate merges "is the evidence class valid" with "credit this
genome", and asks a clade-confounded 14-genome panel to answer the first. Amended method (survey, steps 7-10): validate each
evidence class once on an external trait set with a within-clade null and no FBA; credit wherever a validated class fires;
the panel becomes a contradiction check; check gate feasibility and enumerate small nulls before running; keep FBA for
observables where composition matters. The CUT1 profile already nearly meets this (external positives, panel used in no
round); the PUL test does not (built after seeing the panel, window settled with labels in the same table).
