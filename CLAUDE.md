# Amazon ML Challenge 2026: Business Entity Resolution

## Goal and scoring
For every Source-1 (S1) record, output the matching S2/S3 records. Score is macro-averaged F0.5 per S1
entity; singletons count (an empty prediction on a singleton scores 1.0). Deliverables: `output/matching_results.tsv`,
`output/candidate_pairs.tsv` (final candidate set fed to the model), plus a zip with code, README,
requirements and the filled `Documentation_template.md`. Validate with `utils/validate_submission.py`.

## Rules (disqualification risk)
- No external data, APIs, geocoding or downloaded datasets. Every table (states, French regions, abbreviations) is hand-written code.
- Final model: MIT/Apache-2.0 licensed, <= 8B parameters. unidecode (GPL) was replaced by anyascii (ISC).
- Country is an open set. The test set adds **France** (no training data). Never one-hot or hard-code {US, India}.

## Machine
Windows 11, Python 3.12, 16 CPUs, 15 GB RAM (often only 2-5 GB free), no GPU. Shell: Git Bash or PowerShell.

## Paths
- Root: `C:/amazon ml/student_resource`; data in `dataset/{train,test}/*.tsv` (read with `sep="\t"`, `quoting=3`, `keep_default_na=False`)
- Code: `code/business_entity_resolution/src/`; analysis scripts: `code/business_entity_resolution/analysis/`
- Cache and logs: `work/`; outputs: `output/`

## Locked EDA facts (train)
- S1 2.21M, S2 5.03M, S3 5.29M. Test: S1 1.73M (India 810k, US 663k, France 259k), S2+S3 9.97M.
- Each S2/S3 record matches <= 1 S1 (verified), so enforce one S1 per candidate when decoding.
- Zero cross-country matches, so blocking runs per country.
- 5.6% of S1 are singletons; mean 3.46 matches per S1; about 26% of S2/S3 records are unmatched distractors.
- India S2/S3 names: 23% (S2) / 13% (S3) in native Indic scripts; S1 is always Latin.
- Noise operators (full table and examples: `work/noise_operators.md`):
  - Addresses, India: truncated (S2 53%, S3 35%), components reordered (~30%), house number changed (20%),
    extra number added (15%), "H.no/#/Door No" prefix (11%), state in native script (22%), S3 abbreviates the state (64%).
  - Addresses, US: street words abbreviated (44%), S2 upper-case (88%), S3 spells out the state (90%). Empty address 4-5% everywhere.
  - Names: legal suffix dropped (19-25%) or moved (9-14%); core token dropped (9-19%); word appended (9-12%;
    center/services/service/partners = 71%); honorific added (India only, 8%); domain-style `.com` (4-5%).
  - Aliases occur in S3 only (3-4%): "<pseudo-word> dba|aka|t/a|d/b/a|trading as|formerly (known as)|fka|née <real name>".
    The pseudo-words come from a morpheme set (vera, riza, tavo, pyra, halo, belo, lyra, orbi ...). The same generator
    replaces whole names (1-3%, e.g. "Orbivantage"). Plain "nee" is a surname, not an alias keyword.
- **Distractor-only vocabulary**: US `midtown`, `northside`, `greater`, `eastgate` (~19k unmatched train records each,
  never in a match or S1, same rate in test); India: 71 transliterated shop words (medikals, bekari, pharnichar ...).
  Together about 4.5% of distractors. This is a generator artefact and unknown for France; treat it as a feature, not a rule.

## Pipeline state (src/)
- `paths.py`: DATA_DIR / WORK_DIR / OUT_DIR (env-overridable).
- `translit.py`: rule-based Indic->Latin for 9 scripts; strips ZWJ/ZWNJ; Om symbols -> "om"; learned dictionary, then FIXUPS.
- `normalize.py`: `norm_name_ex` (aliases, ID tags, edge junk, M/s, 0/1/5 lookalikes, l->i via S1 vocabulary,
  suffix typos at JW>=0.90, honorific keep-rule), `norm_addr(raw, country)` (country-specific abbreviation tables,
  US/IN states, French regions and departments, house number / aux numbers, directionals), `phon_key`, `phon_key2`.
- `prep.py`: normalises all records (multiprocessing) -> `work/{train,test}_{s1,s23}.parquet`. It builds the per-split S1 name vocabulary.
- `learn_translit.py`: learns `work/translit_dict.json` (541 mappings) from train ground truth; excludes the block_eval sample.
- `blocking.py`: per country, `CONFIG = {rev_full: 3, rev_addr: 1, stname: 1, fwd_full: 30, fwd_addr: 5}`.
  rev_* = every S2/S3 record queries its top-R S1 over an index of ALL S1 (reverse direction); fwd_* = every S1
  queries its top-K S2/S3 (the old direction); stname = name TF-IDF top-R within the query's admin area
  (addr_state, or addr_region for France, which has no states). Also implemented but OFF (failed the marginal rule):
  rev_name pairs, fwd_name, hnum (hnum_digits + admin area), phcity (phon token + admin area + city-like token),
  key cap 200. Reverse full/name top-2 always run for the rev1/rev2 features. TF-IDF is pyarrow/numpy
  (identical to the sklearn vectorizer, checked by `bench_blocking.py --check`; 37 s for all of India vs ~4 min).
  `load_country()` reads row group by row group (a filtered read_parquet peaks at 3x RAM). Output columns as before:
  hit_full/name/addr (found by that vectorizer, either direction) + hit_<blocker>, sc_*, rk_*, rev1_*/rev2_*.
- `block_eval.py <country> <n> [seed]`: honest evaluation (see recall tables below). Saves the pooled pairs of all
  blockers at generous cut-offs to `work/block_pool_<country>_<n>[_s<seed>].parquet`.
- `block_select.py India,US 20000 [budget | --search | cfg]`: greedy cut-off frontier, exhaustive search, and the
  marginal table (backward elimination) of a configuration, from the saved pools, no re-blocking.
- `block_sanity.py <split> <country> [n]`: label-free candidate statistics with CONFIG on n sampled S1 (exact lists).
- `bench_blocking.py`: time split of the old blocker / `--check` new TF-IDF vs sklearn.
- `bench_features.py [country] [n_pairs]`: new vs old features, equality per column + pairs/s.
- `metric.py`: exact macro-F0.5 and the expected-F0.5 set decoder (verified against Monte Carlo).
- `features.py`: vectorised (rapidfuzz cpdist workers=-1 for string scores; numpy token-set keys; 100k-pair chunks,
  4 threads, no processes). Same FEATURE_NAMES/order; equal to the old per-pair version with max diff 0.0 on 1M real
  pairs (India and US). 160-175k pairs/s vs 79k for the old 15-process version.
- `features.py` st_a/st_b/st_eq/st_conf compare the admin area (addr_state, or addr_region when empty; FIELDS now
  includes addr_region). India/US values unchanged; test France obvious matches (sc_full >= 0.9) st_eq 0.665, st_conf 0.001.
- `build_pairs.py <country> <n> [seed] [--smoke]`: CONFIG blocking (reverse over all S2/S3, forward for sampled S1),
  two-phase loading, vectorised labels, pair + group features; writes `work/train_pairs_<country>_<seed>.parquet`
  and `..._s1.parquet` (every sampled S1 with n_truth). 100k S1: India 3.98M pairs, recall 0.9756, 9.5 min,
  peak 4.9 GB; US 4.07M pairs, recall 0.9830, 24 min, peak 6.7 GB.
- `model.py`: BLOCK_FEATS without hit_name; STAGE2_EXTRA without p1_cmax/p1_cgap (cross-S1: train samples miss most
  competing S1, and predict chunks would need a second pass; rev1_*/revgap_* cover it). `decode` = one S1 per
  candidate (highest p) first, then expected-F0.5 per S1 on candidates with p >= 1e-3.
- `cache.py`: cache validity = hash of blocking.py + normalize.py + translit.py in `<file>.meta.json`; feature groups are
  row-aligned sidecar parquets (`train_pairs_<c>_0.<group>.parquet`, `test_feats_<c>.<group>.parquet`).
  **Editing blocking.py / normalize.py / translit.py invalidates every cache (re-block ~1 h test + ~35 min train).**
- `train.py [--cv] [--loco] [--final] [--prune S] [--groups C,B] [--sib] [--tag T]`: one GroupKFold (4 folds, by S1)
  assignment on all pairs; pruning decided first (OOF pruner on those folds), then features read for kept rows only;
  stage-1 OOF -> stage 2 on OOF p1 -> isotonic fitted on the other folds; LOCO = train one country (OOF inside it),
  score the other. Fixed rounds R1=750 / R2=100 at lr 0.1. Datasets with free_raw_data=True (False made subset()
  copy the raw matrix per fold). Writes work/oof_<tag>.parquet, train_results_<tag>.json, models_<tag>.pkl (--final
  stores feats, groups, prune setting, a pruner fitted on all pairs, sib flag). Pruned CV+LOCO ~11 min, peak 4.9 GB.
- `predict.py [--rescore] [--models PKL] [--extra-miss-rate 0.02]`: caches `test_cands_<c>.parquet` (blocking columns,
  one row group per 50k S1) and `test_feats_<c>.parquet`; per row group: block-group features on the full list ->
  pruner (models' setting) -> kept pairs only: string group features, stage 1, stage 2 (+ siblings), calibration;
  then one-S1-per-candidate + decoder per country. `--rescore` never blocks or featurises (v1 models: byte-identical
  to submission v1, 852 s, 4.1 GB; final v2 models on pruned pairs: 652 s, 3.5 GB). Saves `test_scored_<c>.parquet`.
- `append_features.py <group> <train|test>`: appends a features.GROUPS group; `pruner.py` (blocking-column LightGBM
  pruner, settings top:K | th:T:KMAX | cfg:...); `prune_eval.py <oof tag>` (Option A/B table, auto-adopts the
  smallest setting within 0.002 -> work/prune_choice.json); `siblings.py` (stage-2 sibling support);
  `ce_export.py` (cross-encoder export); `vocab_report.py` (distractor / pseudo-word vocabularies).
- Feature groups (features.py): **C** a_in_b, b_in_a (address containment both ways), hd_eq / hd_contain / hd_edit1
  (hnum_digits), ph_max (max phon_key / phon_key2 ratio), alias_a/b, dom_a/b, dist_b (candidate name has a token with
  S2/S3 doc-freq >= 100 and 0 in S1, per split+country, unlabeled), pw_a/b (all core tokens pseudo-words: endings learned
  from S3 alias prefixes, unlabeled). **B** difference tokens by type: nd_{gen,num,leg,pw,oth}_{a,b}, ad_{num,word}_{a,b}.
  **A** (stage 2, siblings = other candidates with p1 >= 0.7): sib_n, sib_maxp1, sib_name_max/mean (token_set_ratio),
  sib_addr_max, sib_hn, sib_src_diff. (Address-empty = a_has_a/b and S2/S3 = src already existed.)

### Model v1 (first submission): trained on 100k S1 per country (India + US), 57 pair features + blocking + group features
| inner-OOF (isotonic on OOF, optimistic) | macro-F0.5 | predicted/S1 (true 3.46) | empty (singletons) | pair P | pair R |
|---|---|---|---|---|---|
| stage 1 uncalibrated, India / US / all | 0.9690 / 0.9788 / 0.9739 | 3.25 / 3.30 | 5.52% / 5.62% (5.52 / 5.64) | 0.991 / 0.995 | 0.931 / 0.949 |
| **final (stage 2)**, India / US / all | **0.9709 / 0.9794 / 0.9752** | 3.26 / 3.31 | 5.83% / 5.81% (5.52 / 5.64) | 0.992 / 0.994 | 0.934 / 0.951 |
**Submission v1 (2026-09-26)**: `predict.py --chunk 50000`, 54 min total, peak RSS 6.5 GB (India blocking union phase
6.3, India chunks 6.5; over the ~6 GB target -> use 25-40k chunks or free blocking memory earlier next time).
validate_submission.py PASS with and without --check-ids; 3 S1 without candidates.
| test | S1 | cands/S1 | predicted/S1 | empty predictions | time |
|---|---|---|---|---|---|
| France | 259,452 | 45.5 | 3.20 | 5.69% | 4 min |
| India | 809,986 | 42.8 | 3.28 | 5.78% | 29 min |
| US | 663,106 | 42.4 | 3.35 | 5.73% | 20.5 min |
Stage-2 gain: p1 94%, p1_rank 1.9%, p1_gap 1.7%, revgap_full 0.9%. Recall gap: blocking 0.976 / 0.983 vs pair recall
0.934 / 0.951 -- the decoder is precision-first (F0.5); most lost F comes from recall.

### Model v2 (2026-09-26): honest CV, pruning, feature round (all on the cached 100k-S1 India + US pairs)
| step | CV India | CV US | CV all | LOCO US->India | LOCO India->US | pred/S1 | pair P | pair R |
|---|---|---|---|---|---|---|---|---|
| Phase 2 baseline (all ~40 cands, v1 features) | 0.9711 | 0.9795 | 0.9753 | 0.9000 | 0.9439 | 3.28 | 0.993 | 0.941 |
| same, restricted to pruner th:0.03:8 (no retrain) | 0.9683 | 0.9786 | 0.9735 | | | 3.26 | | |
| pruned + retrained (base) | 0.9683 | 0.9787 | 0.9735 | 0.9017 | 0.9465 | 3.26 | 0.994 | 0.935 |
| + C | 0.9713 | 0.9805 | 0.9759 | 0.9019 | 0.9613 | 3.27 | 0.995 | 0.940 |
| + C + B | 0.9733 | 0.9814 | 0.9773 | 0.9352 | 0.9636 | 3.28 | 0.995 | 0.943 |
| **+ C + B + A (final v2)** | **0.9751** | **0.9824** | **0.9788** | **0.9421** | **0.9676** | 3.29 | 0.996 | 0.946 |

Rule: keep a step if CV +0.001 and LOCO not worse by > 0.002 -- all three kept. miss_rate 0.02 decoder: CV 0.9788 (same).
Stage-2 gain (final): p1 69.5%, p1_gap 22.4%, p1_n05 1.7%, p1_n09 1.3%, p1_max 1.1%, sib_hn 1.0%, b_in_a 0.2%.
**The LOCO gap is the France risk**: cross-country precision drops (0.93-0.97 vs 0.996); C+B+A closed about half of it.
Pruning (Phase 3, work/prune_eval_baseline.log): pruner th:0.03:8 = score >= 0.03, at least 1, at most 8 per S1;
-0.0018 vs the Phase 2 baseline; OOF pruner recall@8 India 0.965 / US 0.977. Option A (tighter blocking cut-offs) is
dominated: <=10 cands costs -0.0020, <=25 costs -0.0006.
Vocabularies (vocab_report.py): the unlabeled distractor rule recovers 100% of the EDA's known tokens (India top-40
listed, US 5) plus digit-lookalike typos (6lobal, 8alaji); test France: farmacie, maisondesant, authority, svcs, sys
(+ lp/pc/sa/se/e). Cross-encoder export: work/ce_export.parquet, 499,997 rows (409,200 pos + 90,797 hard neg with
0.02 < OOF p < 0.98; whole S1 groups, 116k of 192k S1), folds = train.py folds, 34.5 MB.

### v3 attempt (2026-09-26): learned appended-word vocabulary in group B -- REJECTED by the LOCO gate
- appended_vocab.py / features.appended_words: name_full tokens with (df23/n23) / (df1/n1 + 1e-6) >= R, df23 >= 100,
  not digits; R = 1.2 = largest R containing center/services/service/partners on train India AND US (ratios 1.6-12.6)
  and all 9 expected French words on test France (france 1.2, fils 1.5). Lists: India 243, US 322, France 191 tokens.
- group B version 2: nd_gen uses the learned list, nd_leg also counts FR_LEGAL (ei, eirl, cie, sarl, sas, sasu, eurl,
  sci, snc, sa). CV 0.9785 (v2 0.9788, -0.0003 ok) but LOCO US->India 0.9341 (v2 0.9421, -0.0080, gate fails);
  India->US 0.9679 (+0.0003). Not trained --final, not deployed.
- Cause: the lists are dominated by tokens that never occur in S1 (digit typos 6roup/8alaji, pseudo-words
  avivera/deltakor, India distractor shop words bekari/hardaveyar), which move out of nd_pw/nd_oth into nd_gen with a
  country-specific mix. Next try: require df1 >= ~20 (real S1 words only) and give pw/leg precedence over gen.
- **State**: the B sidecars (train + test) are now version 2 (cache.group_valid / GROUPS["B"]["version"]); models record
  group_versions and models without it are treated as v1, so the v2 models (work/submission_v2/models_v2.pkl) can no
  longer be rescored until B v1 is recomputed. The v2 submission is saved in work/submission_v2/ and is still output/.

### v3b attempt (2026-09-26): filtered appended vocabulary + precedence -- REJECTED by the LOCO gate
- Group B version 3 (features.appended_exclusion, `append_features.py B <split> --version 3`): learned R=1.2
  candidates minus digits / learned pseudo-words and endings / distractor tokens / HONORIFIC / length <= 2 /
  FR_LEGAL or legal-suffix-like / alias keywords; precedence num > leg > pw > distractor (nd_oth) > gen > oth.
  Kept: train India 58 of 243, train US 45 of 322, test France 28 of 191; all expected words survive
  (center/services/service/partners; holding, participations, groupe, developpement, international, distribution,
  associes, france, fils). work/appended_vocab_v3b.log.
- CV 0.9786 (India 0.9746, US 0.9825; gate >= 0.9783 ok); LOCO US->India 0.9346 (gate >= 0.9401, FAIL), India->US
  0.9672 (ok). v3 and v3b both land at ~0.934 on US->India vs v2 0.9421: the learned-vocabulary B hurts the US->India
  transfer whichever way the list is cleaned (the US list keeps location words southside/riverside/westgate).
- Restored: group B default version back to 1 (models v2), B v1 sidecars recomputed for train + test; v2 rescore
  verified against work/submission_v2 (see below). output/ is v2.

### 2026-09-26 evening: group F, looser pruner, more training data
- Group F (features.py: name/address explainability via one-to-one token alignment, house-number relation code,
  name uniqueness counts, IDF-weighted overlap; worker pool): CV 0.9797 (+0.0009) but LOCO US->India 0.9402 (v2
  0.9421): rejected by the gate. Sidecars exist for train (train_pairs_*_0.F.parquet); not computed for test.
- Pruner th:0.01:12 (v2 features): CV 0.9800 (th:0.02:10 0.9794), 6.49 cands/S1 on train, 99.25% of positives kept.
- v6 = v2 features + th:0.01:12 (models_v6.pkl). v7 = same settings trained on train_pairs_*_[01] (seed 0: 100k S1,
  seed 1: 300k disjoint S1 per country; build_pairs --exclude-seed 0; recall India 0.9761, US 0.9834):
  *CV 0.9815 (India 0.9791, US 0.9839) over 800k sampled S1 (not the same evaluation set as v6's 200k).
  Both validated (--check-ids PASS, 0 subset violations). v7 --final peak RSS 8.7 GB (32M-pair pruner matrix kept
  for the final pruner refit); build_pairs US seed 1 peak 6.7 GB.
- train.py now offsets ids per country (consistent across sample files); build_pairs writes features in chunks.

### 2026-09-27: Kaggle GPU cross-encoder (kaggle_ce/)
- `kaggle_ce/export_ce_data.py` -> work/kaggle_ce/data/: train_pairs (5,180,137 kept v7 train pairs, fold = train.py
  fold), test_pairs (12,884,741 kept v7 test pairs), records (16.3M raw name/address). PRIVATE Kaggle dataset
  `asithasrithar/amazon-ml-ce-data`.
- `kaggle_ce/ce_train_score.py`: multilingual-e5-small (MIT) pair classifier, "name | address", max_len 96, fp16,
  batch 256, 1 epoch lr 2e-5, negatives 3:1 per S1; model A trains on folds {0,1} and scores {2,3}, model B the
  reverse; test = mean of A and B. Resumable (ckpt/state.json, 30 min checkpoints; also resumes from an attached
  /kaggle/input/**/ckpt). Outputs ce_e5s_train_oof.parquet, ce_e5s_test.parquet (s1_id, cand_id, score).
- Kernel `asithasrithar/amazon-ml-ce-e5s` (private, T4 GPU, internet on); kernel folders in work/kaggle_ce/kernel_*.
  CPU smoke run (kernel amazon-ml-ce-smoke, CE_SMOKE=300) completed all phases. The CLI cannot read a running
  kernel's log (look in the notebook UI); a GPU push can sit QUEUED for a long time.
- Feature group CE (features.py; `CE_TAG` env, default e5s): ce_score (NaN if the pair was not scored) + has_ce, from
  work/kaggle_ce/out/ce_<tag>_{train_oof,test}.parquet. Use: download the outputs there, then
  `append_features.py CE` for train and test, then `train.py --groups ...,CE`. Not trained yet.

### 2026-09-27: dense retrieval integration (v9)
- Kernel amazon-ml-dense (dense_retrieve.py, e5-small bi-encoder, 2 x T4, 84.6 min). dense_eval.py (train, 800k S1):
  blocking recall India 0.9760 / US 0.9833; + dense fwd<=5 rev<=1: 0.9863 / 0.9908 (+1.03 / +0.76 pt) at +1.65 / +1.03
  cands/S1; fwd<=10 rev<=3: +1.24 / +0.88 pt at +12.7 / +11.0. GO (rule: +0.8 pt India or +0.5 pt US).
- Rejected: non-Latin rank-50 pass (nl_eval.py: +0.012 pt at +0.71 cands/S1), empty-address name channel
  (empty_channel.py: +0.19 pt pooled at +3-5 cands/S1), house-number decode shift (+0.00000).
- build_dense.py -> train_pairs_<c>_1{0,1} (dense-new: India 164k + 495k, US 102k + 311k; new positives 3,671 /
  10,571 / 2,643 / 7,819) and test_cands/feats_<c>_d (dense-new France 588k +2.26/S1, India 1.22M +1.51, US 492k +0.74).
  Dense columns in the cache (group DI); pruner with dense features (train.py --prune-dense).
- prune_dense_eval.py: th:0.002:16 = 8.55 cands/S1, positives kept 0.9978, recall after pruning India 0.9831 / US 0.9896
  (v8 at th:0.01:12: 0.9653 / 0.9793). Pruner gain: dense_rank_rev 71%.
- CE-lite (kernel amazon-ml-ce-lite, export_celite.py: 1.07M dense-new train pairs + 1.2M kept sample, v9 folds;
  2.30M dense-new test pairs): CE scores for the dense-new pairs -> group CEL (e5s + lite) for v10.
- Stopping a background chain with TaskStop leaves the inner script running: kill leftover PIDs (ps -ef).
- **v9 = v8 + dense** (train_pairs_*_1[01], --prune th:0.002:16 --prune-dense, groups C,B,CE,DI, --sib): CV 0.9882
  (India 0.9880, US 0.9884; v8 0.9845), LOCO US->India 0.9837 / India->US 0.9855 (v8 0.9811 / 0.9837): gate PASS.
  pair P 0.9980 R 0.9680 (v8 0.9982 / 0.9568); predicted/S1 3.36. train_results_<tag>.json is rewritten by --final
  (CV only): LOCO is kept in train_results_v9_cvloco.json / restored for v8 from its log.

### Submission log
| version | date | model | cands/S1 (Fr / In / US) | pred/S1 (Fr / In / US) | empty % (Fr / In / US) | files | CV | public LB |
|---|---|---|---|---|---|---|---|---|
| v1 | 2026-09-26 | two-stage, 57 feats, no pruning | 45.5 / 42.8 / 42.4 | 3.20 / 3.28 / 3.35 | 5.69 / 5.78 / 5.73 | cp 983 MB, mr 96 MB | 0.9753 | **0.966** |
| v2 | 2026-09-26 | + pruner th:0.03:8, C+B+A | 5.84 / 5.75 / 5.92 | 2.94 / 3.25 / 3.33 | 6.77 / 6.04 / 5.81 | cp 152 MB, mr 95 MB | 0.9788 | **0.971** |
| v3b A/B candidate (work/submission_v3b) | 2026-09-26 | v2 + group B v3 (learned appended words) | same as v2 | 3.01 / 3.21 / 3.28 | 6.57 / 6.13 / 5.92 | same sizes | 0.9786 | |
| v6 candidate (work/submission_v6) | 2026-09-26 | v2 features + pruner th:0.01:12 | 7.50 / 7.56 / 7.31 | 2.98 / 3.29 / 3.35 | 6.67 / 5.94 / 5.79 | cp 189 MB, mr 95 MB | 0.9800 | |
| v7 (work/submission_v7) | 2026-09-26 | v6 + 300k more S1 per country (seed 1) | 7.62 / 7.50 / 7.28 | 2.98 / 3.29 / 3.35 | 6.70 / 5.94 / 5.77 | cp 188 MB, mr 95 MB | 0.9815* | **0.974** |
| sub_fr_acro | 2026-09-27 | v7 + France sibling + acronym rules | same as v7 | | | | | 0.974 (+0.0001) |
| sub_dec3 (rejected) | 2026-09-27 | v7 + strong decoy penalties (decoding) | same as v7 | | | | OOF -0.0031 | 0.972 |
| v8 candidate (work/submission_v8) | 2026-09-27 | v7 + group CE v2 (e5-small cross-encoder: score, rank, gap, rev_gap) | 7.62 / 7.50 / 7.28 | 3.01 / 3.30 / 3.35 | 6.43 / 5.96 / 5.83 | | 0.9845 | |
| v8_fr (work/submission_v8_fr) | 2026-09-27 | v8 + France sibling (clean) + acronym rules | same | 2.99 / 3.30 / 3.35 | 6.56 / 5.96 / 5.83 | cp 188 MB, mr 96 MB | 0.9845 | **0.978** |
| v9_fr (work/submission_v9_fr) | 2026-09-27 | v8 + dense retrieval channel, dense pruner th:0.002:16 (groups C,B,CE,DI) + France rules | 9.39 / 9.75 / 9.12 | 3.15 / 3.35 / 3.38 | 5.97 / 5.81 / 5.76 | cp 211 MB, mr 96 MB | 0.9882 | **0.9834** |

v7 upload confirmed: 3.2671 matches/S1, 103,791 empty rows (matches work/submission_v7 exactly).
CV ranked every submission correctly; LB sat 0.0048-0.009 below CV (0.9753->0.966, 0.9788->0.971, 0.9815->0.974, 0.9845->0.978, 0.9882->0.9834).
v9_fr = branch `day-3-submission-2`.
France shift probe: sub_fr_up (France logit + 0.5, India/US identical to v9_fr) scored 0.9833 vs 0.9834 -> shift 0
(work/fr_shift.txt = 0); sub_fr_up1 (+1.0) and sub_fr_down (-0.5) not submitted.
v8_fr = branch `day-3-submission-1` (outputs gzip, models_v8.pkl, logs). v8 LOCO US->India 0.9811 / India->US 0.9837 (v7: 0.9413 / 0.9678); the CE model was trained on both countries, so the
LOCO gain overstates transfer. House-number decode shift (hn_adjust.py): +0.00000 on the v8 OOF -> rejected.

v2 = branch `submission-2` on GitHub (Asitha-S/Amazon-ML-Challenge; code at 841229e + gzipped outputs, models, logs).
v3b (`train.py --final ... --group-version B=3 --tag v3b`, models work/models_v3b.pkl, B v3 sidecars needed to rescore):
failed the LOCO gate (US->India 0.9346) but built as a leaderboard A/B test for France. Same candidate set as v2;
keeps 99.2% (France) / 98.2% (India, US) of v2's matches; of the 32,540 flagged France S1 (v2: 0-1 matches despite
>= 2 kept candidates with sc_full >= 0.6), 2,690 now get >= 2 matches. validate --check-ids PASS, subset OK.

v2: validate_submission.py PASS with and without --check-ids; matches subset of candidates (0 violations); 3 S1
without candidates. v2 vs v1 overlap: France keeps 91.3% of v1 matches (2.6% pruned away, 6.1% kept but below the
decoder threshold, +0.7% new); India 97.2%, US 98.4%. v1 backup: work/submission_v1/; miss_rate 0.02 variant:
work/matching_results_mr002.tsv.

- `tests/test_normalize.py`: plain asserts, `python tests/test_normalize.py`. 186 checks pass. KNOWN_FAILURES (tracked, not failing):
  `best ventures ~ besht bhenychars` (phon_key2) and `tech consulting ~ tek kansalting` (covered by phon_key key1 in blocking).
- `analysis/eda_noise_operators.py`: writes `work/noise_operators.md` and `work/unresolved_translit_review.tsv`.

Parquet columns: entity_id, business_name, business_address, country, [src 2|3 in s23], name_full, name_core,
name_sq, name_sfx, name_sq_full, name_alias_flag, name_had_domain, name_ph2, addr_full, addr_nums, addr_aux_nums,
addr_hnum, addr_hnum_digits, addr_state, addr_region, addr_street. Prep takes about 6 min per split.

Blocking texts: full = name_core + name_sq + ~phon_key + ~~phon_key2 + addr_full; name = the same name parts plus
name_sq_full, without the address; addr = addr_full.

## Candidate generation (for the methodology document)
Pipeline: normalization (transliteration, aliases, legal suffixes, lookalikes, country-aware address tables) ->
TF-IDF sparse top-k in BOTH directions (every S2/S3 record queries its top-3 S1 by full text and top-1 by address
over an index of all S1 of its country; every S1 queries its top-30 S2/S3 by full text and top-5 by address) +
a per-region name blocker (name top-1 within the record's state / French region) -> cheap pruner (50-tree LightGBM on
blocking scores only: cosines, ranks, reverse top-2, hit flags, group gaps; keep score >= 0.03, 1..8 per S1) -> final
two-stage model, which scores only the kept pairs (candidate_pairs.tsv is exactly that set).
Complexity: no all-pairs comparison. Blocking runs per country; each query touches only the posting lists of its
tokens (max_df 0.005 caps them), so cost is roughly linear in records x k (test: 9.97M S2/S3 + 1.73M S1 blocked in
~33 min); pair features are computed for candidate pairs only.
Measured candidates per S1 and recall (train, 100k S1 per country, exact lists):

| stage | cands/S1 India | cands/S1 US | recall India | recall US |
|---|---|---|---|---|
| blocking (CONFIG) | 39.8 | 40.7 | 0.9756 | 0.9830 |
| + pruner th:0.03:8 | 4.9 | 5.1 | 98.3% of retrieved links kept (both countries) | |
| final predictions (decoded) | 3.26 | 3.31 | pair recall 0.938 | 0.954 |

Test (all S1): blocking 45.5 / 42.8 / 42.4 (France / India / US) -> pruner 5.84 / 5.75 / 5.92 cands/S1.

## Blocking recall, honest evaluation (block_eval.py, 20k S1 per country)
Index = ALL S1 of the country. Queries = every S2/S3 linked to the 20k sampled S1 + every other S2/S3 with
p = 20k / N_S1. Cands/S1 = full-run estimate per sampled S1 (weight 1 for linked or forward-found candidates, 1/p
otherwise; agrees with a Horvitz-Thompson estimate over all S1 within 1%). India 69,417 / US 69,325 true links.

| blocker set (seed 0) | India recall | India cands | US recall | US cands |
|---|---|---|---|---|
| forward (old: full30 + name10 + addr10) | 0.9662 | 39.6 | 0.9671 | 39.7 |
| reverse-only (full + name + addr, R=5) | 0.9633 | 53.4 | 0.9827 | 55.5 |
| reverse + hnum / + phcity / + stname | 0.9649 / 0.9656 / 0.9725 | 64.9 / 62.5 / 66.9 | 0.9837 / 0.9833 / 0.9834 | 82.8 / 61.6 / 71.2 |
| reverse + all three new | 0.9748 | 87.4 | 0.9847 | 104.5 |
| **CONFIG** (rev_full3, rev_addr1, stname1, fwd_full30, fwd_addr5) | **0.9760** | **39.9** | **0.9838** | **40.7** |
| CONFIG on an independent seed-1 sample | 0.9764 | 40.6 | 0.9828 | 40.3 |

CONFIG marginal (seed 0; links only it finds / cands only it adds, India; US; mean recall per 5 cands):
rev_full3 0.75%/5.9, 1.13%/6.1, 0.77% | rev_addr1 0.07%/0.9, 0.17%/1.1, 0.59% | stname1 0.17%/1.4, 0.02%/1.1, 0.36% |
fwd_full30 1.98%/21.8, 0.84%/22.0, 0.32% | fwd_addr5 0.08%/1.1, 0.15%/1.7, 0.40%. All >= 0.3% (seed 1: fwd_full 0.306%).
Dropped at < 0.3% per 5 cands: hnum (0.04%, 12-28 cands/S1), phcity (0.05%), rev_name pairs (0.02%), fwd_name.
The greedy frontier (block_select) shows India needs forward blocking (reverse-only tops out at 0.969 at 50 cands)
while US is best served by reverse. 1.4% (India) / 0.9% (US) of true links are found by no blocker even at generous
cut-offs (empty or truncated address + common or typo'd name; pseudo-word names with short addresses).

Test (label-free, block_sanity.py, CONFIG, 20k S1): cands/S1 mean India 42.3, US 42.1, France 45.7; 0.00% of S1
with zero candidates; median 33 / 34 / 35, p99 204 / 170 / 235, max 3960 / 2017 / 1223 (generic-name S1 that many
S2/S3 records pick in their top-3). France top-3 candidates look right (abbreviations, departments, legal forms).

## India blocking recall history, old forward blocker (20k S1 sample, 69,417 true links)
| version | change | union | full | name | addr | cands/S1 |
|---|---|---|---|---|---|---|
| v1 | phon_key added | 0.9238 | 0.8937 | 0.4535 | 0.7572 | 38.9 |
| v2 | address fixes, French regions, learned dictionary, phon_key2 | 0.9579 | 0.9344 | 0.4668 | 0.7852 | 39.6 |
| v3 | ZWJ, pra/li, country-aware abbreviations, suffix typos, dictionary strong rule | 0.9639 | 0.9423 | 0.4745 | 0.7853 | 39.7 |
| v4 | aliases, ID tags, lookalikes, honorifics, Om, name_sq_full in name+full | 0.9588 | 0.9297 | 0.5342 | 0.7853 | 38.2 |
| v4A | as v4, name_sq_full in the name text only (current) | **0.9663** | 0.9454 | 0.5342 | 0.7853 | 39.6 |

v4A union recall@rk_full <= 5/10/20/30: 0.824 / 0.904 / 0.934 / 0.945. (The old "2-2.5 h full-India" estimate
scaled fixed costs linearly; measured: sklearn fit+transform 3.2 min, top-k 13 min for all 883k S1.)

## Full test run estimate (measured rates on test sizes, CONFIG)
Blocking India 18.5 min (forward 10.8, reverse 5.0), US 13.1, France 1.9; features 74M pairs at ~160k pairs/s
= 11 min. Blocking + features ~45-50 min. Blocking peak RSS measured 5.1 GB (India test, TF-IDF phase; train US
6.2 GB); the full-country union phase adds ~1.7 GB of pair columns, est. ~5.5 GB. Features need per-S1 chunks
(see predict.py above).

v4 misses (first 15): truncated address 5, empty address 4, transliteration 2 (jai/jay, ಒನ್ -> "on"),
pseudo-word name 1, other 3 (corrupted name, "FLATNO##1" tokenization, trailing "- 1144736936" on a non-domain name).
In 6 of 15 the name cores are identical: ranking failures for common names with truncated or empty addresses.

## Working rules
- Never replace a failing real-data test example with an invented one. Fix the code or add it to KNOWN_FAILURES and say so.
- Before adopting any normalization rule, measure the before/after change on clean S1 names (how many cores change,
  and the top rewritten tokens). Rules that rewrite real words get narrowed (see SUFFIX_TYPO_JW, _fix_l_i).
- Use the Edit tool, not heredocs or `python -c` strings, for code containing backslashes or non-ASCII.
  Heredocs have silently turned `\b` into backspace bytes; check with `grep -c $'\x08'`.
- Run anything that may take longer than 9 minutes in the background with a log in `work/`, and poll the log.
- One heavy process at a time when free RAM is under 4 GB. Load only the parquet columns you need, by country.
- Blocking changes are judged by `block_eval.py India 20000` AND `US 20000` (seed 0), cut-offs by `block_select.py`,
  confirmed on seed 1. One configuration for all countries (country is an open set). A blocker must add >= 0.3%
  recall per 5 cands/S1 (mean over India and US); target >= 0.975 recall at <= 50 cands/S1 in both.
- numpy 2.5's plain `np.unique` is hash-based and ~40x slower than sort+dedupe on int64 keys: use `blocking.uniq`.
- Load parquets with `blocking.load_country(split, country, cols)`, not `read_parquet(filters=...)`.
- Never re-block or recompute cached features: use `predict.py --rescore` and `append_features.py`; build_pairs.py
  skips valid caches. Judge every decision against work/oof_baseline.parquet / the pruned CV (train.py --cv --loco).
- LightGBM: free_raw_data=True with our own raw matrix; load kept rows only (train.py Data) to stay under ~6 GB.
- git repo at student_resource/ (dataset/, work/, output/ ignored); commit after each phase. Do not touch
  cross_encoder/ or packaging/ (another laptop).

## Backlog (not started)
- France is predicted more conservatively by v2 (2.94 vs 3.20 matches/S1); check against the leaderboard. LOCO
  precision is the main gap: consider country-invariant score normalisation or a cross-encoder score
  (work/ce_export.parquet) as an extra stage-2 feature.
- Strip trailing "- <10 digits>" on non-domain names ("Smt Zanskar Clinic Company - 1144736936").
- Add FIXUPS "on" -> "one" for ಒನ್ (only when followed by a word; "on" also means Om in other scripts).
- Tokenize "FLATNO##1GULAB..." the same as "Flatno1Gulab..." in addresses.
- Modelling: build_pairs -> train (leave-country-out) -> predict; use alias/domain flags and distractor vocabulary as features.
