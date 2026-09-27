# Day 3, submission 1: v8_fr (2026-09-27), public LB 0.978

**Public leaderboard: 0.978** (previous best 0.974; v2 0.971).

Files to submit (gunzip first): `candidate_pairs.tsv.gz`, `matching_results.tsv.gz` (= work/submission_v8_fr).

## Model
v8 = v7 (two-stage LightGBM, groups C + B, sibling features, pruner th:0.01:12, seeds 0+1 = 800k training S1)
+ group CE v2: a multilingual-e5-small cross-encoder (MIT, fine-tuned on Kaggle GPU, out-of-fold on train) with
ce_score, ce_rank, ce_gap, ce_rev_gap, has_ce. France rules on top: clean-vocabulary sibling conflict (fr_sib --clean)
and acronym conflict (fr_acro). `matching_results_v8_no_france_rules.tsv.gz` is plain v8 (same candidates).
`models_v8.pkl` holds the models (pruner, stage 1, stage 2, calibration).

## Validation
- CV macro-F0.5 0.9845 (India 0.9832, US 0.9858); v7 0.9815.
- LOCO US->India 0.9811, India->US 0.9837 (v7 0.9413 / 0.9678). The cross-encoder saw both countries' labels, so
  the LOCO gain overstates transfer to France.
- validate_submission.py --check-ids: PASS for v8 and v8_fr; matches are a subset of the candidates (0 violations).

| v8_fr | France | India | US |
|---|---|---|---|
| matches/S1 | 2.99 | 3.30 | 3.35 |
| empty % | 6.56 | 5.96 | 5.83 |
| cands/S1 | 7.62 | 7.50 | 7.28 |

Code: this branch = pipeline-v2 at the time of the submission.
