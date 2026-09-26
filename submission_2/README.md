# Submission 2 (v2) -- public leaderboard 0.971

Code: this branch is the repository at commit 841229e ("Phase 6: final v2 model"), i.e. exactly the code that
produced these files (`code/business_entity_resolution/src/`, run with `predict.py --rescore --models models_final.pkl`).

| file | content |
|---|---|
| `matching_results.tsv.gz` | submitted matches (gunzip -> matching_results.tsv, 94.7 MB) |
| `candidate_pairs.tsv.gz` | submitted candidate set = the pairs the final model scored (gunzip -> 152.5 MB) |
| `models_v2.pkl` | stage-1 / stage-2 LightGBM, isotonic calibrator, pruner (th:0.03:8), feature list, groups C,B + siblings |
| `train_final_v2.log` | final training run (CV macro-F0.5 0.9788: India 0.9751, US 0.9824) |
| `train_pr_CBA.log` | CV + leave-country-out of the same configuration (LOCO US->India 0.9421, India->US 0.9676) |
| `prune_eval_baseline.log`, `prune_choice.json` | candidate-pruning study and the adopted setting |
| `predict_final_v2.log` | test scoring run (France / India / US cands per S1 5.84 / 5.75 / 5.92) |

Pipeline: normalization -> TF-IDF top-k blocking in both directions + per-region name blocker -> LightGBM pruner on
blocking scores (1..8 candidates per S1) -> two-stage LightGBM (pair, EDA, difference-token and sibling features)
-> isotonic calibration -> one S1 per candidate -> expected-F0.5 set decoding.
validate_submission.py: PASS with and without --check-ids. Dataset files are not included.
