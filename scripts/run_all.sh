#!/usr/bin/env bash
# usage: bash scripts/run_all.sh [first_step]
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
L=logs/run_all
mkdir -p "$L"
FROM=${1:-}
step() {
  local name=$1; shift
  if [ -n "$FROM" ]; then
    if [ "$name" != "$FROM" ]; then echo "skip $name"; return; fi
    FROM=""
  fi
  echo "$(date +%H:%M:%S) start $name"; "$@" > "$L/$name.log" 2>&1; echo "$(date +%H:%M:%S) done  $name"
}

step panel_moving      $PY -W ignore scripts/grid_panel.py
step panel_fixed       $PY -W ignore scripts/grid_panel.py --baseline fixed --tag fixed
step scales            $PY -W ignore scripts/physical_scales.py
step persistent        $PY scripts/clcd_persistent.py
step smoothing         $PY -W ignore scripts/smoothing_recovery.py
step precipitation     $PY -W ignore scripts/precipitation_event.py
step pixel             $PY -W ignore scripts/pixel_validation.py compare
step def_continuous    $PY scripts/definitions_continuous.py reversal firststage main unreported
step def_designs       $PY scripts/definitions_designs.py panels recovery spec location placebo moving trends vegtrends
step landcover         $PY scripts/landcover_check.py compare timing
step def_differences   $PY scripts/definition_differences.py
step yrcc              $PY scripts/yrcc_persistent.py
step prod_comparison   $PY scripts/product_comparison.py
step prod_disagreement $PY scripts/product_disagreement.py
step figs              $PY -W ignore scripts/make_figures.py
step supplement        $PY -W ignore scripts/make_supplement.py
echo "$(date +%H:%M:%S) all done"
