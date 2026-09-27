#!/usr/bin/env bash
# France-only leaderboard probe (decoding only). Usage: bash fr_probe.sh <tag> [NAME SHIFT ...]
#   default variants: sub_fr_up 0.5, sub_fr_up1 1.0, sub_fr_down -0.5
# From work/test_scored_France_<tag>.parquet: France logit(p) + SHIFT -> work/<NAME>/,
# each: one S1 per candidate + expected-F0.5 decoder + France rules (fr_sib --clean, fr_acro). India / US rows are
# copied byte for byte from work/submission_<tag>/, and so is candidate_pairs.tsv. Then validate --check-ids and
# check_subset (with submission_<tag>_fr for comparison).
set -e
TAG="$1"; shift
VARIANTS=("$@"); [ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(sub_fr_up 0.5 sub_fr_up1 1.0 sub_fr_down -0.5)
SRC="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SRC/../../.." && pwd)"
W="$ROOT/work"
export DEC_CANDS_SUFFIX="${DEC_CANDS_SUFFIX:-_d}"
cd "$SRC"
NAMES=()
for ((i = 0; i < ${#VARIANTS[@]}; i += 2)); do
  NAME=${VARIANTS[i]}; S=${VARIANTS[i+1]}; NAMES+=("$W/$NAME")
  echo "$(date +%T) $NAME: France shift $S from $TAG"
  python fr_sib.py "submission_$TAG" --clean --out "sub_fr_sib_$NAME" --scored-tag "$TAG" --fr-shift "$S" > "$W/fr_sib_$NAME.log" 2>&1
  python fr_acro.py --base "submission_$TAG" --sib-sub "sub_fr_sib_$NAME" --out "$NAME" --scored-tag "$TAG" --fr-shift "$S" > "$W/fr_acro_$NAME.log" 2>&1
  tail -2 "$W/fr_acro_$NAME.log"
  (cd "$ROOT" && python utils/validate_submission.py -m "work/$NAME/matching_results.tsv" -c "work/$NAME/candidate_pairs.tsv" --check-ids > "$W/validate_$NAME.log" 2>&1) \
    && echo "  validate PASS" || echo "  validate FAILED (see work/validate_$NAME.log)"
  cmp "$W/$NAME/candidate_pairs.tsv" "$W/submission_$TAG/candidate_pairs.tsv" && echo "  candidate file identical to submission_$TAG"
done
python check_subset.py "$W/submission_${TAG}_fr" "${NAMES[@]}" | tee "$W/check_subset_fr_probe.log"
echo "$(date +%T) France probe done"
