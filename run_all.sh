#!/usr/bin/env bash
# Runs the study (Munich internal development and test, Barcelona external test). Every training run is resumable:
# rerun the same command after an interruption.
#   ./run_all.sh            everything: training, then scoring, evaluation, figures and manuscript
#   ./run_all.sh core       data, baselines, a-priori configuration (5 seeds), controls       (training only)
#   ./run_all.sh search     GSECA search on validation data + selected configuration (5 seeds) (training only)
#   ./run_all.sh score      scoring of the test and external images only (GPU; e.g. on Colab before 'report')
#   ./run_all.sh report     scoring (skips runs already scored with this code), evaluation, figures, manuscript and
#                           checks; refuses (non-zero exit) until every planned run has finished or diverged
#   CACHE_DIR=/path         read the image caches from a local copy (Colab: copy them off Google Drive first)
#   PYTHON=python3          interpreter to use (default: ~/miniforge3/bin/python if present, else python3)
#   SMOKE=1 ./run_all.sh    every stage on a few batches, into results_smoke/ and figures_smoke/
#   RUN_LOG=/path           log file (default run_log.txt, or run_log_smoke.txt with SMOKE=1); output also goes to the screen
set -euo pipefail
cd "$(dirname "$0")/code"
LOG="${RUN_LOG:-$(cd .. && pwd)/run_log${SMOKE:+_smoke}.txt}"
exec > >(tee -a "$LOG") 2>&1                     # the script logs itself, so no pipe hides its exit status
if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"; elif [[ -x "$HOME/miniforge3/bin/python" ]]; then PY="$HOME/miniforge3/bin/python"; else PY=python3; fi
CACHE="${CACHE_DIR:-../cache}"
export PYTHONWARNINGS=ignore
STAGE="${1:-all}"
log() { printf '\n=== %s  %s\n' "$(date '+%H:%M:%S')" "$*"; }

case "$STAGE" in all|core|search|score|report) ;; *) echo "unknown stage '$STAGE' (use all, core, search, score or report)"; exit 2;; esac

if [[ "$STAGE" == score ]]; then
  log "scoring test and external images"; "$PY" 06_predict.py
  log "scoring done; run './run_all.sh report' for evaluation, figures and manuscript"
  exit 0
fi
if [[ "$STAGE" != report ]]; then
  [[ -f "$CACHE/munich_299.npy" && -f "$CACHE/barcelona_299.npy" && -f "$CACHE/barcelona_299_unmatched.npy" && -f ../results/data_summary.json ]] \
    || { log "prepare data"; "$PY" 00_prepare_data.py; }
  log "background-colour baseline and mask check"; "$PY" 01_shortcut_baselines.py
  log "frozen-feature baselines";                  "$PY" 02_frozen_baseline.py
fi
if [[ "$STAGE" == all || "$STAGE" == core ]]; then
  log "a-priori configuration (training only)"; "$PY" 04_final_models.py --config default
  log "controls (training only)";               "$PY" 05_controls.py
fi
if [[ "$STAGE" == all || "$STAGE" == search ]]; then
  log "GSECA search (validation only)";           "$PY" 03_gseca_search.py
  log "selected configuration (training only)";   "$PY" 04_final_models.py --config selected
fi
if [[ "$STAGE" == core || "$STAGE" == search ]]; then
  log "training stage done; when both 'core' and 'search' have finished, run './run_all.sh report'"
  exit 0
fi
# Test and external images are scored only now, once every planned run has ended (06 checks this and stops otherwise).
log "scoring test and external images"; "$PY" 06_predict.py
log "evaluation";  "$PY" 07_evaluate.py
log "figures";     "$PY" 08_figures.py
log "manuscript";  "$PY" 09_build_manuscript.py
log "checks";      "$PY" 10_check_manuscript.py
log "done"
