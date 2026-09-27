# Business Entity Resolution: reproduction guide

This folder regenerates `output/matching_results.tsv` and `output/candidate_pairs.tsv` from the challenge data.
Everything runs on one laptop (CPU; 16 cores, 15 GB RAM) except two GPU steps. Those are Kaggle script kernels
(2 x T4): a cross-encoder and a dense bi-encoder, both built on `intfloat/multilingual-e5-small`
(MIT licence, 117.7M parameters). No external data or API is used. Every table (states, French regions and
departments, abbreviations, legal forms) is hand-written code in `src/normalize.py`.

The times below were measured on this laptop and on Kaggle during the challenge. The final model is **v9 +
per-source caps**.

## 0. Setup

```
pip install -r requirements.txt            # Python 3.12
```

Layout (paths are set in `src/paths.py` and can be overridden with ER_DATA_DIR / ER_WORK_DIR / ER_OUT_DIR):
- `dataset/train/*.tsv`, `dataset/test/*.tsv`: challenge data (tab-separated).
- `work/`: caches, models and logs (created).
- `output/`: final files (created).

Run every command from `code/business_entity_resolution/src/`.

Caches are keyed by a hash of `blocking.py`, `normalize.py` and `translit.py`. Editing one of those files
invalidates every cache.

## 1. Normalisation (about 6 min per split)

```
python prep.py train                        # work/train_{s1,s23}.parquet
python learn_translit.py                    # work/translit_dict.json: Indic -> Latin tokens learned from train links
python prep.py train                        # again, now with the learned dictionary
python prep.py test                         # work/test_{s1,s23}.parquet
```

## 2. Training pairs: blocking, pair features, labels

```
python build_pairs.py India 100000 0                     # 9.5 min, peak 4.9 GB, recall 0.9756
python build_pairs.py US    100000 0                     # 24 min, peak 6.7 GB, recall 0.9830
python build_pairs.py India 300000 1 --exclude-seed 0    # 12 min, recall 0.9761
python build_pairs.py US    300000 1 --exclude-seed 0    # 29 min, peak 6.7 GB, recall 0.9834
```

Each run writes `work/train_pairs_<country>_<seed>.parquet`, plus `..._s1.parquet`, which lists every sampled S1
with its number of true links.

Blocking runs per country:
- **Reverse:** every S2/S3 record queries its top-3 S1 by full text and top-1 by address.
- **Forward:** every sampled S1 queries its top-30 S2/S3 by full text and top-5 by address.
- **Name within area:** a name top-1 within the same state, or the same region for France.

## 3. Test candidates (blocking and base features, about 45 min)

```
python predict.py --models ../../../work/models_<tag>.pkl --out ../../../output
```

The first run blocks the test set and caches `work/test_cands_<country>.parquet` and
`work/test_feats_<country>.parquet`. It then stops and asks for the appended feature groups (step 4).

## 4. Appended feature groups (sidecar parquets, row-aligned to the pair caches)

```
python append_features.py C train;  python append_features.py C test     # train ~11 min, test ~22 min
python append_features.py B train;  python append_features.py B test
```

Group CE needs the cross-encoder scores from step 5:

```
python append_features.py CE train; python append_features.py CE test    # < 1 min each
```

## 5. GPU steps on Kaggle (private datasets and kernels; the `kaggle` CLI pushes them)

### 5a. Cross-encoder

Export the inputs:

```
python ../kaggle_ce/export_ce_data.py
```

This writes `work/kaggle_ce/data/`:
- `records.parquet`: raw name and address of every record used;
- `train_pairs.parquet`: the kept train pairs, with the train.py fold and the label;
- `test_pairs.parquet`: the kept test pairs.

Upload that folder as a private Kaggle dataset. Then run `kaggle_ce/ce_train_score.py` as a GPU kernel with that
dataset attached:
- **Measured:** 4.82 h on 2 x T4.
- **Protocol:** model A trains on folds {0,1} and scores folds {2,3}; model B does the reverse. Test scores are
  the mean of A and B.
- **Checkpoints:** every 30 min; the kernel resumes if restarted.
- **Outputs:** `ce_e5s_train_oof.parquet` and `ce_e5s_test.parquet`. Download both to `work/kaggle_ce/out/`.

### 5b. Dense retrieval

Export the inputs:

```
python ../kaggle_ce/export_dense_data.py
```

This writes `work/dense/data/` (1.23 GB; peak 0.5 GB RAM): all raw records, the sampled train S1, and the kept
pairs. Upload it as a private dataset and run `kaggle_ce/dense_retrieve.py` as a GPU kernel:
- **Measured:** 84.6 min on 2 x T4.
- **Outputs:** `dense_pairs_{train,test}.parquet` and `dense_cos_existing_{train,test}.parquet`. Download both to
  `work/dense/out/`.

A second, search-only pass for names without a Latin letter (`dense_retrieve.py --nonlatin`) was measured and
rejected (+0.012 pt recall). It is not part of the final pipeline.

The recall evaluation is `python ../kaggle_ce/dense_eval.py` (under 2 GB RAM).

## 6. Dense-augmented candidates

```
python build_dense.py train <country> <seed> --fwd 5 --rev 1   # -> train_pairs_<c>_1{0,1}
python build_dense.py test  <country>        --fwd 5 --rev 1   # -> test_cands/feats_<c>_d
```

Then append C, B and CE to the new caches (`append_features.py <g> train`, `append_features.py <g> test --suffix _d`).

## 7. Final model

```
python train.py --final --prune th:0.01:12 --groups C,B,CE --sib \
    --pattern "../../../work/train_pairs_*_[01].parquet" --tag v8                            # 24 min, peak 9.1 GB
```

Final model (v9, 33 min, peak 8.9 GB):

```
python train.py --final --prune th:0.002:16 --prune-dense --groups C,B,CE,DI --sib \n    --pattern "../../../work/train_pairs_*_1[01].parquet" --tag v9
```

Test sidecars for the dense caches:

```
python append_features.py C test --suffix _d --keep-from ../../../work/models_v9.pkl --prune th:0.002:16
python append_features.py B test --suffix _d --keep-from ../../../work/models_v9.pkl --prune th:0.002:16
python append_features.py CE test --suffix _d
```

The v8 command above (sparse candidates only) is kept for reference.

`train.py --cv --loco` with the same arguments reproduces the validation numbers: CV plus LOCO takes 40 min.

## 8. Scoring and France rules

```
python predict.py --rescore --models ../../../work/models_<tag>.pkl --out ../../../work/submission_<tag>   # 7.3 min
python fr_sib.py submission_<tag> --clean --out sub_fr_sib_<tag>                                        # 1 min
python fr_acro.py --base submission_<tag> --sib-sub sub_fr_sib_<tag> --out submission_<tag>_fr          # 1 min
python ../../../utils/validate_submission.py -m .../matching_results.tsv -c .../candidate_pairs.tsv --check-ids
python check_subset.py ../../../work/submission_<tag>_fr
```

Per-source caps (final step, decoding only):

```
python caps.py v9 submission_v9_fr --out sub_v9_caps   # at most 5 S2 and 6 S3 matches per S1
```

Copy `work/sub_v9_caps/*.tsv` to `output/`. `candidate_pairs.tsv` is exactly the set of pairs the model
scored.

## 9. Package

```
python ../packaging/make_zip.py --sub work/submission_<tag>_fr --base-sub work/submission_<tag> \
    --models work/models_<tag>.pkl --scored-tag <tag> --team <team>
```

Back up `work/test_scored_<country>.parquet` to `..._<tag>.parquet` right after the rescore. `make_zip.py` uses
those backups to check that the candidate file and the models come from the same run.

## Source map (`src/`)

| file | role |
|---|---|
| `paths.py`, `cache.py` | paths; cache validity (code hash) and sidecar paths |
| `translit.py`, `normalize.py`, `prep.py`, `learn_translit.py` | Indic transliteration, name / address normalisation, record cache |
| `blocking.py` | pyarrow / numpy TF-IDF (identical to sklearn), reverse / forward / per-area top-k blockers |
| `build_pairs.py`, `build_dense.py` | labelled training pairs; dense-augmented caches |
| `features.py` | 57 pair features and the appended groups C, B, CE, DI (and the rejected F / Cr / DENSE) |
| `pruner.py`, `model.py`, `siblings.py`, `train.py` | pruner, two-stage LightGBM, stage-2 sibling features, CV / LOCO / final |
| `metric.py` | exact macro-F0.5 and the expected-F0.5 decoder |
| `predict.py` | test scoring from caches; one S1 per candidate; decoder; output files |
| `fr_sib.py`, `fr_acro.py`, `dec.py` | France sibling-conflict and acronym-conflict rules (decoding only) |
| `append_features.py`, `check_subset.py`, `oofeval.py` | feature sidecars; subset check; OOF evaluation / ensemble |
| `kaggle_ce/` | Kaggle exports and kernels (cross-encoder, dense retrieval), dense recall evaluation |
| `analysis/`, `tests/` | EDA noise-operator report; normalisation tests (`python tests/test_normalize.py`) |
