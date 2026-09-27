# Day 3, submission 2: v9_fr (2026-09-27), public LB 0.9834

Files to submit (gunzip first): `candidate_pairs.tsv.gz`, `matching_results.tsv.gz` (= work/submission_v9_fr).
**Public leaderboard: 0.9834** (previous best 0.978 = v8_fr; CV 0.9882 -> LB 0.9834, gap 0.0048).

## Model
v9 = v8 (two-stage LightGBM, groups C + B + CE (e5-small cross-encoder), sibling features) plus a dense retrieval
channel.
- **Dense channel:** multilingual-e5-small bi-encoder on Kaggle 2 x T4. Every S1's dense top-5 and every S2/S3
  record's dense top-1 S1 join the TF-IDF blocking candidates.
- **Pruner:** it now also sees the dense cosine and ranks (th:0.002:16).
- **Group DI:** dense cosine, dense ranks, is-dense-new and a non-Latin-name flag, as model features.
- **Training data:** train_pairs_*_1[01] = seeds 0 + 1 (800k S1) with the dense-new pairs added.
- **France rules on top:** fr_sib --clean (sibling conflict) and fr_acro (acronym conflict).

`matching_results_v9_no_france_rules.tsv.gz` is plain v9 (same candidates). `models_v9.pkl` holds the pruner,
stage 1, stage 2 and the calibration.

## Validation (800k sampled train S1, 4-fold GroupKFold by S1)

| | v9 | v8 |
|---|---|---|
| CV India / US / all | 0.9880 / 0.9884 / **0.9882** | 0.9832 / 0.9858 / 0.9845 |
| LOCO US->India / India->US | 0.9837 / 0.9855 | 0.9811 / 0.9837 |
| candidate recall after pruning India / US (train) | 0.9831 / 0.9896 | 0.9653 / 0.9793 |
| kept cands/S1 (train) | 8.55 | 6.48 |
| pair precision / recall (CV) | 0.9980 / 0.9680 | 0.9982 / 0.9568 |

Dense retrieval raises blocking recall from 0.9760 to 0.9863 (India) and from 0.9833 to 0.9908 (US), at +1.65 /
+1.03 cands/S1 (dense_eval.log).

validate_submission.py --check-ids: PASS for v9 and v9_fr. check_subset: 0 violations.

| v9_fr (test) | France | India | US |
|---|---|---|---|
| matches/S1 | 3.154 | 3.349 | 3.378 |
| empty % | 5.97 | 5.81 | 5.76 |
| cands/S1 | 9.39 | 9.75 | 9.12 |

Code: this branch = pipeline-v2 at the time of the submission.
