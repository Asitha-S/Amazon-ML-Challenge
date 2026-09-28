# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** HAC-V
**Team Members:** M Charulatha (team leader), Asitha Srithar, Nukavarapu Hema Harika, Tumati Vasatha Lakshmi
**Submission Date:** 2026-09-27

Final model: **v9 + France self-training blend + per-source caps** (file `submission_v9blend_fr_caps`).
- **India / US:** v9 (dense retrieval channel, pruner with dense features, groups C, B, CE and DI, sibling features).
- **France:** p = sigmoid((logit p_v9 + logit p_v11pl) / 2), where v11pl is v9 retrained with France pseudo-labels
  (self-training on v9's confident France test pairs), then the France rules.
- **Everywhere:** at most 5 S2 and 6 S3 matches per S1.

---

## 1. Executive Summary

The pipeline has five stages:
1. **Normalisation:** a country-aware normaliser with Indic transliteration, aliases, legal forms, and address
   tables for India, the US and France.
2. **Blocking:** bidirectional TF-IDF blocking per country, plus a dense bi-encoder retrieval channel.
3. **Pruning:** a LightGBM pruner that keeps about 7–9 candidates per S1.
4. **Scoring:** a two-stage LightGBM matcher over 57 pair features and a fine-tuned multilingual cross-encoder
   (e5-small, MIT licence), with isotonic calibration.
5. **Decoding:** an exact expected-F0.5 decoder per S1 that enforces the "each S2/S3 record has at most one owner"
   rule.

Every change had to pass two gates before it was kept: 4-fold CV on 800k training S1, and leave-one-country-out
(LOCO), our stand-in for France, which has no labels. Public leaderboard: 0.966 → 0.971 → 0.974 → 0.978 →
0.9834 → **0.98355** (final).

---

## 2. Methodology Used

### 2.1 Problem Analysis (EDA)

**Scale and structure**
- Train: S1 2.21M, S2 5.03M, S3 5.29M. Test: S1 1.73M (India 810k, US 663k, France 259k), S2+S3 9.97M.
- **One-owner rule:** every S2/S3 record matches at most one S1 (verified on all train links). The decoder enforces
  it: one S1 per candidate.
- **Zero cross-country links**, so blocking and retrieval run per country. Country itself is never a model feature,
  and the code treats it as an open set; France appears only in test.
- Mean 3.46 matches per S1; 5.6% of S1 are singletons (an empty prediction scores 1.0 on them). About 26% of S2/S3
  records are unmatched distractors.

**Noise operators** (measured on train links; full table in `work/noise_operators.md`)
- **India addresses:** truncated (S2 53%, S3 35%), components reordered (~30%), house number changed (20%), extra
  number added (15%), "H.no / # / Door No" prefixes (11%), state in native script (22%), state abbreviated in S3
  (64%).
- **India names:** in native scripts in 23% of S2 and 13% of S3 records (9 scripts); S1 is always Latin.
- **US addresses:** street words abbreviated (44%), S2 upper-case (88%), S3 spells out the state (90%). About 4–5% of
  addresses are empty everywhere.
- **Names:** legal suffix dropped (19–25%) or moved (9–14%), a core token dropped (9–19%), a word appended (9–12%;
  center / services / service / partners make up 71% of these), honorific added (India only, 8%), domain style
  (`.com`, 4–5%).
- **Aliases (S3 only, 3–4%):** "<pseudo-word> dba | aka | t/a | trading as | formerly known as | fka | née <real
  name>". The pseudo-words come from a small set of word parts, and the same generator replaces 1–3% of whole names.
- **Distractor-only vocabulary:** tokens that occur only in unmatched S2/S3 records (US "midtown", "northside";
  India transliterated shop words). They are learned without labels per split and country, and used as a feature,
  not a rule.

### 2.2 Solution Strategy

**Approach type:** blocking plus a learned matcher. The hybrid adds sparse (TF-IDF) and dense (bi-encoder)
candidate generation, a cross-encoder feature, and a set decoder.

**Core innovations:**
1. **Bidirectional blocking over the full index:** every S2/S3 record also queries all S1 of its country (reverse
   direction). This finds links that forward top-k misses for generic or truncated S1 names.
2. **A learned pruner with the dense signals** keeps about 7–9 candidates per S1 at over 99% retention of blocked
   positives. `candidate_pairs.tsv` is exactly this pruned set.
3. **An exact expected-F0.5 decoder per S1** (Poisson-binomial expectation over the calibrated probabilities),
   combined with the one-owner rule.
4. **A validation discipline built for an unseen country:** CV plus LOCO gates; unsupervised, per-split vocabularies;
   no country feature.

Architecture:

```
raw TSV --prep/normalise--> records (name_core, aliases, legal suffix, phonetic keys, addr_full, house number, admin area)
   |                                                   |
   | TF-IDF (full / name / addr), per country          | e5-small bi-encoder (Kaggle GPU), per country
   v                                                   v
 reverse top-3 (S2/S3 -> all S1) + forward top-30   dense top-5 forward + top-1 reverse
 + addr top-1/5 + name top-1 within state/region     |
   \___________________ union ______________________/
                        |
          pruner (50-tree LightGBM on blocking + dense signals)  -> candidate_pairs.tsv
                        |
   57 pair features + groups C (address containment, house numbers, phonetic, alias/domain/distractor flags),
   B (typed difference tokens), CE (cross-encoder score, rank, gaps), DI (dense cosine, ranks)
                        |
   stage 1 LightGBM -> stage 2 LightGBM (+ p1 group stats, sibling support) -> isotonic calibration
                        |
   one S1 per candidate -> expected-F0.5 set per S1 -> France sibling / acronym rules -> matching_results.tsv
```

---

## 3. Candidate Generation / Blocking Strategy

**Normalisation** (`normalize.py`, `translit.py`)
- Rule-based Indic → Latin transliteration for 9 scripts, plus a dictionary of 541 token mappings learned from train
  links.
- Alias extraction, ID tags, `.com` handling, digit lookalikes (0/1/5), honorifics, and legal-suffix typos (Jaro–
  Winkler ≥ 0.90).
- Country-aware address abbreviation tables: US and Indian states; French regions and departments; house number and
  extra numbers; directionals.
- Two phonetic keys for names.

**Sparse blocking** (`blocking.py`, per country)
- Three TF-IDF vectorisers: full (name + phonetic keys + address), name, address. Sublinear tf, max_df 0.005. They are
  implemented in pyarrow/numpy and are identical to sklearn's `TfidfVectorizer`.
- **Reverse:** every S2/S3 record queries its top-3 S1 by full text and top-1 by address, over all S1 of the country.
- **Forward:** every S1 queries its top-30 S2/S3 by full text and top-5 by address.
- **Name within area:** name top-1 within the same state (France: region).
- The mix came from a greedy search over blockers. Each blocker had to add ≥ 0.3% recall per 5 candidates per S1,
  averaged over India and US, and the result was confirmed on an independent sample. Blockers that failed the rule
  (house-number keys, phonetic + city keys, forward name) are left out.

**Dense channel** (`kaggle_ce/dense_retrieve.py`)
- `intfloat/multilingual-e5-small` bi-encoder: "query: name | address" for S1, "passage: name | address" for S2/S3.
- max_len 64, fp16, mean pooling, L2-normalised; exact top-k by GPU matrix product.
- Forward top-10 per S1 and reverse top-3 per S2/S3 record over all S1 of the country. 84.6 min on 2 × T4.
- Kept as candidates: forward ≤ 5 or reverse ≤ 1.

**Measured recall and size** (train, 800k sampled S1, exact candidate lists)

| stage | cands/S1 India | cands/S1 US | recall India | recall US |
|---|---|---|---|---|
| sparse blocking (CONFIG) | 39.8 | 40.5 | 0.9760 | 0.9833 |
| + dense (fwd ≤ 5, rev ≤ 1) | +1.65 | +1.03 | **0.9863** | **0.9908** |
| + dense (fwd ≤ 10, rev ≤ 3), for reference | +12.7 | +11.0 | 0.9884 | 0.9920 |
| after the pruner with dense features (th:0.002:16), v9 | 8.51 | 8.58 | **0.9831** | **0.9896** |
| after the sparse-only pruner (th:0.01:12), v8, for reference | 6.48 | 6.47 | 0.9653 | 0.9793 |

Dense recovers:
- **India:** 54% of the blocking misses whose names share no token (transliteration) and 77% of those whose names
  and addresses overlap but were lost to top-k cut-offs.
- **US:** 77% and 96% of the same two groups.
- It recovers few misses with an empty address (11% India, 20% US).

**Candidate pairs generated (test):** v8, sparse only: 12.88M pairs after pruning (France 7.62, India 7.50, US
7.28 per S1) from 74.5M blocked pairs. Final (v9): 16.38M pairs after pruning (France 9.39, India 9.75, US 9.12 per
S1) from 76.8M blocked + dense pairs; every S1 has at least one candidate.

**How true matches were not lost:**
- The blocker mix was chosen on recall (no blocker was removed if it met the marginal rule).
- The pruner (50-tree LightGBM) is trained out-of-fold on blocking and dense signals: cosines, ranks, reverse top-2,
  hit flags, dense cosine and dense ranks. Its most important feature is the dense reverse rank (71% of gain).
  The setting was chosen for the best positive retention at ≤ 9 kept cands/S1: th:0.002:16 (score ≥ 0.002, 1–16
  per S1) keeps 8.55 cands/S1 and 99.78% of the positives among the candidates. v8's sparse-only pruner kept
  99.25% at 6.48.
- Only 3 of the 1.73M test S1 have no candidate at all (v8).

---

## 4. Model Architecture and Feature Engineering

### Features

**Name (57 base pair features in total, `features.py`):**
- Jaro–Winkler, ratio, token-set and token-sort ratio, partial ratio, Levenshtein, Jaccard and overlap.
- Token counts and differences, first-token equality, acronym match, number conflicts, prefix length, substring
  match.
- Legal-suffix presence, equality and conflict; phonetic-key ratios.

**Address:**
- Presence, token-set ratio, Jaccard and overlap, Levenshtein ratio.
- House number equal / conflict / ratio, number Jaccard and conflicts.
- State or region equality and conflict, street ratio and equality, city-token overlap.

**Blocking signals:** TF-IDF cosines and ranks (full, name, address); the candidate's reverse top-1 and top-2
cosines; hit flags per blocker; group gaps; number of candidates.

**Group C:**
- Address containment both ways.
- House-number digits equal / contained / one edit apart.
- Best phonetic ratio.
- Alias and domain flags.
- The unsupervised distractor-token flag and the pseudo-word flag, both learned per split and country without
  labels.

**Group B:** difference tokens by type, for each side (generic appended words, numbers, legal forms, pseudo-words,
other), plus address difference counts.

**Group CE:** the cross-encoder probability, its rank among the S1's candidates, the gap to the S1's best, and the
gap to the candidate's best over its S1s.

**Group DI:** dense cosine, dense forward and reverse ranks, is-dense-new (the pair came only from dense retrieval),
candidate name without a Latin letter. These columns are stored in the candidate cache and are used by both the
pruner and the model.

**Stage 2 (collective):**
- The stage-1 probability p1, and its max, gap, rank, sum and counts above 0.5 and 0.9 within the S1.
- **Sibling support:** similarity of this candidate to the S1's other likely matches (p1 ≥ 0.7): best name
  similarity, address containment, same house number, source differs.

### Cross-encoder (`kaggle_ce/ce_train_score.py`)
- **Model:** `intfloat/multilingual-e5-small` (MIT licence, 117.7M parameters), fine-tuned as a sequence-pair
  classifier on "name | address" for each side. max_len 96, fp16, batch 256, 1 epoch at lr 2e-5, negatives sampled
  3:1 per S1.
- **Out-of-fold protocol:** the CV folds (GroupKFold by S1) are split into halves {0,1} and {2,3}. Model A trains on
  {0,1} and scores {2,3}; model B does the reverse. So every train score is out-of-fold for the S1 it belongs to.
  Test is scored with the mean of A and B.
- OOF AUC 0.9988; 4.82 h on 2 × T4 (Kaggle).
- **More cross-encoders** (same OOF protocol):
  - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, 118M parameters): OOF AUC 0.9980,
    4.90 h, used as group CE2.
  - **CE-lite:** e5-small fine-tuned on 1M pairs including the dense-new pairs, which have no e5s score. OOF AUC
    0.9974, 1.05 h. It gives CE scores to the dense-new pairs (group CEL).
  - **xlm-roberta-base** (MIT, 279M parameters), fine-tuned only on the uncertain band (v9 p in [0.02, 0.98]: 425k
    train and 993k test pairs; 0.83 h). OOF AUC 0.8140 on the band, against 0.9086 for v9's own p there. As
    group CE3 in v11, India + US CV was +0.0000 over v9 (India 0.9881 vs 0.9880, US 0.9884 vs 0.9884), so it
    is not part of the final model.
- The final model is the LightGBM stack. Both neural models are MIT-licensed and far below the 8B-parameter limit.

### Model type

**Two-stage LightGBM** (binary; num_leaves 127, lr 0.1, 750 + 100 rounds, feature and bagging fractions 0.8).
Stage 2 is trained on out-of-fold stage-1 predictions, and the final stage-2 probability goes through isotonic
calibration fitted out-of-fold. Stage-2 gain for v8: p1 71.7%, ce_score 26.9%.

### Threshold selection method

There is no global threshold.
1. **One owner:** each S2/S3 record keeps only its highest-probability S1.
2. **Set per S1:** for each S1, the decoder picks the top-k candidates that maximise the *expected* F0.5 under the
   calibrated probabilities, using the exact Poisson-binomial distribution of the number of true matches.
   Candidates below 1e-3 are ignored.

3. **Per-source caps:** at most 5 S2 and 6 S3 matches per S1, the maxima in the train ground truth. Over-cap
   S1 lose their lowest-p matches of that source. OOF: 22 S1 affected, F0.5 unchanged; test: 76 S1, 81 matches.

This is optimal for the macro-F0.5 metric when the probabilities are calibrated. It handles singletons (an empty set
is chosen when no candidate is likely) and multi-match S1 in the same way.

### France (no training data)
- **Country is never a feature,** and all vocabularies are learned without labels per split and country. France
  therefore gets its own distractor list, pseudo-word endings and region tables.
- **LOCO as the proxy:** train on one country, score the other, and reject any change that makes either direction
  worse (§5).
- **French address and name handling:** French region and department tables, French legal forms (SARL, SAS, EURL,
  SCI…), and a region-level name blocker.
- **Two decoding-only France rules:**
  - **Sibling conflict:** the two names carry different organisation-type words from an unsupervised France
    vocabulary, but share the rest ("Amicale X" vs "Club X").
  - **Acronym conflict.**
  - Each has a gate on how many matches it may remove. Together they removed 0.6% of France matches in v8
    (4,389 removed, 34 added).
- **France self-training blend (final):**
  - Pseudo-labels come from v9's confident France test pairs (p ≥ 0.99 as 1, p ≤ 0.01 as 0).
  - Selection: S1 whose best candidate has p in (0.2, 0.8) are left out; at most 3 negatives per positive per S1
    (hardest first); weight 0.5·(2|p − 0.5|)².
  - That gives 1,880,864 France pairs (757,169 positive) over 256,857 S1. They are added to the India/US training set
    as model v11pl, with calibration fitted on true-label pairs only.
  - France test scores are the 50/50 logit average of v9 and v11pl over v9's kept France pairs (the models agree at
    r = 0.996). The France rules are applied after the blend. India and US are untouched.
  - Chosen by a leaderboard A/B test, because CV can't measure France: v9_fr 0.9834, pseudo-label model alone
    0.98354, 50/50 blend 0.98355.

---

## 5. Results & Error Analysis

**Validation discipline**
- **CV:** 4-fold GroupKFold by S1 over 800k sampled train S1 (400k India, 400k US), macro-F0.5 over all sampled S1,
  including S1 with no candidates.
- **LOCO:** train on one country, score the other.
- **Gate:** a change is kept only if CV improves by ≥ 0.0005–0.001 and LOCO is not worse.
- **CV vs leaderboard:** CV ranked every submission correctly, and the leaderboard sat 0.0048–0.009 below CV
  (0.9753 → 0.966, 0.9788 → 0.971, 0.9815 → 0.974, 0.9845 → 0.978, 0.9882 → 0.9834). We attribute the gap to
  France; the dense channel narrowed it the most.

| submission | model | CV (India / US / all) | LOCO US→India / India→US | public LB |
|---|---|---|---|---|
| v1 | two-stage, 57 features, 42 cands/S1 | 0.9709 / 0.9794 / 0.9753 | – | 0.966 |
| v2 | + pruner, groups C, B, siblings | 0.9751 / 0.9824 / 0.9788 | 0.9421 / 0.9676 | 0.971 |
| v7 | + looser pruner, 4× training S1 | 0.9791 / 0.9839 / 0.9815 | 0.9413 / 0.9678 | 0.974 |
| v7 + France rules (sub_fr_acro) | v7 + sibling / acronym rules | same as v7 | same as v7 | 0.974 (+0.0001) |
| sub_dec3 (rejected) | v7 + strong decoy penalties at decoding | OOF −0.0031 | – | 0.972 |
| v8_fr | + cross-encoder + France rules | 0.9832 / 0.9858 / 0.9845 | 0.9811 / 0.9837 * | **0.978** |
| v9_fr | + dense retrieval channel, pruner with dense features (8.55 cands/S1) | 0.9880 / 0.9884 / 0.9882 | 0.9837 / 0.9855 * | **0.9834** |
| sub_fr_up (probe) | v9_fr with France logit(p) + 0.5 | same as v9 (France-only change) | – | 0.9833 |
| v9pl_fr_caps | v9 + France pseudo-labels (France rows only) + caps | same as v9 (France-only change) | – | 0.98354 |
| **final: v9blend_fr_caps** | v9 + France 50/50 logit blend of v9 and v11pl + France rules + per-source caps (S2 ≤ 5, S3 ≤ 6) | 0.9880 / 0.9884 / 0.9882 (caps: +0.00000 OOF) | 0.9837 / 0.9855 * | **0.98355** |

\* The cross-encoder was trained on both countries, so LOCO with the CE feature overstates transfer to France.

- **F0.5 (macro), best validation:** 0.9882 (v9; v8: 0.9845).
- **Common false positives:**
  - sibling businesses at the same address (same base name, different organisation type or branch);
  - generic names ("Sharma Traders") with truncated addresses;
  - distractor records built from a matched record's name.
- **Common false negatives:**
  - empty or truncated addresses combined with a common or typo'd name;
  - pseudo-word replacement names with short addresses;
  - transliterations the rule set does not cover.

  At the pair level, the decoder is precision-first: pair precision 0.998 against recall 0.957 in CV. Most of the
  remaining F0.5 is lost on recall.

**What didn't work** (all measured and rejected by the gates)
- **Decoy penalties at decoding** (logit penalties by house-number relation, empty candidate address, sibling
  groups): OOF −0.0008 to −0.0031. The strongest variant (sub_dec3) scored 0.972 on the public leaderboard, against
  0.974 for v7.
- **Per-group thresholds / density correction** (filling empty rows or adding matches where test looks denser than
  train): no OOF gain; it only helps if test differs from train, which cannot be checked.
- **Learned appended-word vocabulary** (v3, v3b): CV −0.0002 to −0.0003, but LOCO US→India −0.0075 to −0.0080. The
  lists pick up country-specific typos and location words.
- **Explainability / uniqueness feature group** (token alignment, same-name counts, IDF overlap): CV +0.0009, but
  LOCO US→India −0.0019.
- **House-number decode shift** (+0.05 if equal, −0.05 if 1–5 apart): +0.00000.
- **Empty-address name-only channel** (reverse top-40 by name for records with an empty address): +0.19 pt recall
  for +3–5 cands/S1, below the 0.2 pt bar.
- **Non-Latin rank-50 dense pass** (forward ranks 11–50 to India S2/S3 names without a Latin letter, reverse ranks
  4–50 from them): +0.012 pt recall for +0.71 cands/S1, at most +0.07 pt at about 37 cands/S1.
- **Per-country calibration** (an isotonic map per training country on top of the pooled calibrator, cross-fitted):
  −0.00002 on the v9 OOF.
- **Mean-probability ensemble of v8 and v9** (OOF): 0.9882, the same as v9 alone.
- **CE2 + CE-lite + stage-2 CE features (v10a):** CV 0.9883 against 0.9882 (+0.0001), below the +0.0005 gate.
- **France self-training (pseudo-labels)**, tested with a proxy:
  - Method: a US-only model scores India; confident India pairs (p ≥ 0.99 as 1, ≤ 0.01 as 0; 3.12M pairs,
    0.11% wrong) join the training set at weight 0.5; the model retrains and re-scores India.
  - Result: India 0.9837 → 0.9844 (+0.0007), below the +0.002 bar.
  - CV can't measure France, so the decision went to a **leaderboard A/B test**: one file with v11 trained on
    France pseudo-labels, one with v9's France rows. India and US rows are identical in both. The refined
    selection was used: S1 whose best candidate has p in (0.2, 0.8) excluded, at most 3 negatives per
    positive per S1 (hardest first), soft weights 0.5·(2|p − 0.5|)². Leaderboard: pseudo-label model alone 0.98354,
    50/50 logit blend with v9 0.98355, v9_fr 0.9834. The final uses the blend (France only; see §4).
- **France decoding shift** (logit(p) + 0.5 for France before decoding; India and US rows identical): 0.9833 on the
  public leaderboard against 0.9834 for v9_fr (−0.0001), so no shift is applied. +1.0 and −0.5 were built but not
  submitted.
- **Exact-duplicate propagation** and **tighter blocking cut-offs** (the pruner does better at every candidate
  budget).

---

## 6. Conclusion

- The largest gains came from three sources:
  1. the reverse-direction blocker over the full S1 index;
  2. a fine-tuned multilingual cross-encoder used as a feature;
  3. dense retrieval: +1.0 pt blocking recall in India and +0.8 pt in US at under 2 extra candidates per S1.
- Each gain was kept only after CV and leave-one-country-out gates.
- Exact expected-F0.5 decoding with the one-owner rule turns calibrated pair probabilities into the metric's optimal
  sets.
- The main lesson: with an unseen test country, the gate that matters is transfer (LOCO), not in-distribution CV.
  Several CV gains were rejected because they learned country-specific vocabulary.

---

## 7. Any Other Relevant Information

**Fair play and data**
- No external data, databases, APIs, geocoding or downloaded datasets are used.
- Every lookup table (US and Indian states, French regions and departments, street and legal-form abbreviations,
  honorifics) is hand-written code in `src/normalize.py`.
- The Indic-to-Latin dictionary (541 token mappings) is learned from the training ground truth only
  (`learn_translit.py`).

**Models and licences**

| model | licence | parameters | role |
|---|---|---|---|
| LightGBM (pruner, stage 1, stage 2) | MIT | – | final matcher |
| `intfloat/multilingual-e5-small` | MIT | 117.7M | cross-encoder (group CE) and dense bi-encoder (group DI) in the final model |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 | 118M | tested only (CE2); not in the final model |
| `FacebookAI/xlm-roberta-base` | MIT | 279M | tested only (CE3); not in the final model |

All are far below the 8B-parameter limit. The weights are downloaded from the Hugging Face hub by the Kaggle
kernels; there is no other network access.

**Countries**
- Country is never a model feature and is treated as an open set. Blocking and retrieval run per country, because
  the training data has no cross-country links.
- France has no labels. It is handled by LOCO validation, unsupervised per-country vocabularies, French address and
  legal-form tables, the France decoding rules, and the self-training blend chosen by a leaderboard A/B test.

**Compute**
- Laptop (Windows 11, 16 CPU cores, 15 GB RAM, no GPU) for everything except two GPU steps.
- The GPU steps ran as Kaggle kernels on 2 x T4: the cross-encoder (4.82 h) and dense retrieval (84.6 min).
- Heaviest laptop step: `train.py --final` at 33 min and 8.9 GB peak RAM.

**Reproducibility**
- `code/business_entity_resolution/README.md` gives the exact order of commands with measured run times.
- `requirements.txt` pins every version, including the Kaggle image's.
- `src/models/` holds the two final models (`models_v9.pkl`, `models_v11pl.pkl`) and `MANIFEST.json` with their
  hashes and the hashes of both output files.
- `output/candidate_pairs.tsv` is exactly the set of pairs the final model scored: the scored pairs and the
  candidate file were checked against each other, and every match is a candidate.

---

## Appendix

### A. Code Artefacts
- `code/business_entity_resolution/src/`: the whole pipeline. Entry points in order: `prep.py` → `learn_translit.py`
  → `build_pairs.py` → `append_features.py` → Kaggle (`kaggle_ce/ce_train_score.py`, `kaggle_ce/dense_retrieve.py`)
  → `build_dense.py` → `train.py --final` (v9) → `predict.py --rescore` → `fr_sib.py` / `fr_acro.py` → `frpl.py
  build` → `train.py --final` (v11pl) → `predict.py --rescore --countries France` → `blend_fr.py` (France rules and
  `caps.py` included).
- `README.md` has the exact commands, inputs and outputs, and measured run times.
- `requirements.txt` pins versions, for the laptop and (as a commented section) for the Kaggle GPU image.
- `src/models/` holds both final models (`models_v9.pkl`, `models_v11pl.pkl`) and a manifest with the hashes of the
  models and output files.

### B. Additional Results
- **Blocking ablation** (20k S1 per country, recall / cands per S1):

  | blocker set | India | US |
  |---|---|---|
  | forward only | 0.9662 / 39.6 | 0.9671 / 39.7 |
  | reverse only | 0.9633 / 53.4 | 0.9827 / 55.5 |
  | CONFIG | 0.9760 / 39.9 | 0.9838 / 40.7 |
  | CONFIG, independent seed | 0.9764 | 0.9828 |

- **India normalisation history** (union recall, old forward blocker): 0.9238 → 0.9579 (addresses, French regions,
  learned dictionary) → 0.9639 (country-aware abbreviations, suffix typos) → 0.9663 (aliases, lookalikes,
  honorifics).
- **Pruner:** th:0.01:12 keeps 6.48 cands/S1 on train with 99.25% of blocked positives, against 40 blocked; CV
  0.9800 vs 0.9788 at th:0.03:8.
