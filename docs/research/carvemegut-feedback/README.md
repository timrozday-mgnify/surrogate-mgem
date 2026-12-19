# CarveMe-GutMicrobes universe: tracked modifications and feedback

Working artefacts from the 2026-12-19 bounds investigation, copied here from
`~/Documents/surrogate-mgems_runs/compare/` so they are under version control. The scripts
that produce them live in that run directory and are not tracked.

| file | what it is |
| --- | --- |
| `universe_feedback.md` | the report for the CarveMe / CarveMe-GutMicrobes authors |
| `universe_modifications.tsv` / `.json` | every change we made, with evidence, and whether it overrides a curated decision |
| `transport_survey.tsv` | export/import capability for all 583 exchangeable metabolites |
| `bounds_review.tsv` | C1-C4 universe-level screen (526 reactions) |
| `c4_per_genome_direct.tsv` | per-genome consequence ranking, relatedness-filtered (276 reactions) |

**Read `universe_feedback.md` first.** It states which findings are the authors' and which are
ours: of four initially proposed universe additions, all four were wrong, and two of the three
"gaps" turned out to be our own inclusion threshold.

**Status of the modifications.** Applied and safety-checked (no new production from nothing with
all exchanges closed): `FNRR3`, 129 name-mismatched transporters, 10 SCFA symporters, `BUTCT`.
Every one overrides a deliberate curation decision -- the paper states the universe was curated
for directionality -- so they are overrides, not bug fixes, and the ledger says so per row.

**Not done:** the ABC/PTS subset (128 of the 276 per-genome candidates) is energy-coupled and
therefore legitimately unidirectional; those need an exporter added rather than a bound relaxed,
and we did not attempt it.
