#!/usr/bin/env bash
# Run the full-flight CORA reachability for both Lab 3 controllers, one MATLAB
# process per slice, several at once (MATLAB here has no Parallel Computing
# Toolbox, so this replaces parfor). Run from the repository root:
#
#   bash lab5/run_reach_parallel.sh            # 16 slices, 20 s, 12 at a time
#   JOBS=16 bash lab5/run_reach_parallel.sh    # all 32 at once in 2 waves (~40 min on 18 cores)
#   TAGS=pdt JOBS=16 bash lab5/run_reach_parallel.sh   # only the PDT controller's 16 slices
#   JOBS=6 bash lab5/run_reach_parallel.sh     # fewer at once on a smaller machine
#
# Each slice takes about 19-40 minutes (19 with 16 running on 18 cores); results go to lab5/reach_results/ and
# the figure is made by plot_alsomitra_reachability_lab5.m.
set -euo pipefail
MATLAB=${MATLAB:-matlab}
SLICES=${SLICES:-16}
TFINAL=${TFINAL:-20}
JOBS=${JOBS:-12}
TAGS=${TAGS:-base pdt}   # e.g. TAGS=pdt when only the PDT controller changed
mkdir -p lab5/reach_results/logs
# Un-normalise the current Lab 3 models once (Colin's normalise_network.py),
# before the parallel runs start reading them.
"$MATLAB" -batch "addpath('lab5'); denormalise_lab3_models"
for tag in $TAGS; do
  for k in $(seq 1 "$SLICES"); do
    echo "$tag $k"
  done
done | xargs -P "$JOBS" -n 2 sh -c '
  tag=$1 k=$2 log="lab5/reach_results/logs/$1_$2.log"
  # A failed slice must not leave the previous run of it in place for the plot to pick up.
  rm -f "lab5/reach_results/reach_${tag}_$k.mat"
  run() { "$0" -batch "addpath('"'"'lab5'"'"'); alsomitra_reach_slice('"'"'$tag'"'"', $k, '"$SLICES"', '"$TFINAL"')" > "$log" 2>&1; }
  # With many MATLABs starting at once, its licence service can refuse one (error 5006): retry once.
  { run || run; } && grep "slice" "$log" || echo "$tag slice $k FAILED (see $log)"
' "$MATLAB"
