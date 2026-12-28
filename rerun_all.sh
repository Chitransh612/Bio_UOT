#!/usr/bin/env bash
# Full rerun of the combined bio-UOT pipeline (README run order) from scratch, December 2026.
# Differences from the README commands, both needed to reproduce the November run:
#   --base_growth 1.0 on the positive-control steps (paper Eq. 13; the script default is 0.5)
#   real_f0_{shuffled,rotated}_k0_train.json copied into the fresh checkpoint folder beforehand
#   (validate_score reads the placebo "gaming" weights from the stopped kappa-0 real run).
# Third README gap, found at step 06: --positive with all strengths in one call writes one combined
#   positive_control_s0_0.25_0.5_1[_k0_1].json, but --validate_score reads positive_control_s<s>.json
#   (November ran each strength separately). The combined files were split per strength (contents unchanged)
#   into that layout; originals kept in outputs/ucsd_combined_uot/combined_positive_files/.
# Resume from a later step with:  START=6 bash rerun_all.sh
set -euo pipefail
START=${START:-1}
cd "$(dirname "$0")"
: "${UCSD_PTGBM_DIR:?Set UCSD_PTGBM_DIR to the folder holding the UCSD-PTGBM dataset}"
export UCSD_PTGBM_DIR
export PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe
LOG=outputs/rerun_logs
mkdir -p "$LOG"

step() {  # step <name> <args...>
  local name=$1; shift
  if (( 10#${name%%_*} < START )); then return 0; fi
  echo "=== $(date '+%F %T') START $name: $*" | tee -a "$LOG/progress.txt"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  echo "=== $(date '+%F %T') DONE  $name" | tee -a "$LOG/progress.txt"
}

step 01_treatment      _ucsd_combined_uot.py --treatment
step 02_corr           _ucsd_combined_uot.py --corr
step 03_positive_k01   _ucsd_combined_uot.py --positive --strengths 0,0.25,0.5,1 --kappas 0.1 --base_growth 1.0 -P 8
step 04_positive_k0_1  _ucsd_combined_uot.py --positive --strengths 0,0.25,0.5,1 --kappas 0,1 --base_growth 1.0 -P 8
step 05_pos_summary    _ucsd_combined_positive_summary.py
step 06_validate_score _ucsd_combined_uot.py --validate_score -P 8
grep -q "SCORE VALIDATION OVERALL: PASS" "$LOG/06_validate_score.log" \
  || { echo "validate_score did not PASS; stopping before the real run" | tee -a "$LOG/progress.txt"; exit 1; }
step 07_real           _ucsd_combined_uot.py --real -P 8
step 08_fkpp           _ucsd_fkpp_baseline.py -P 8
step 09_voxel_export   _ucsd_combined_voxel_export.py --out outputs/voxel_data.json -P 8
echo "=== $(date '+%F %T') ALL DONE" | tee -a "$LOG/progress.txt"
