#!/usr/bin/env bash
# Run the full-flight CORA reachability for both Lab 3 controllers, one MATLAB
# process per slice, several at once (MATLAB here has no Parallel Computing
# Toolbox, so this replaces parfor). Run from the repository root:
#
#   bash lab5/run_reach_parallel.sh            # 16 slices, 20 s, 12 at a time
#   JOBS=6 bash lab5/run_reach_parallel.sh     # fewer at once on a smaller machine
#
# Each slice takes about 25-40 minutes; results go to lab5/reach_results/ and
# the figure is made by plot_alsomitra_reachability_lab5.m.
set -euo pipefail
MATLAB=${MATLAB:-matlab}
SLICES=${SLICES:-16}
TFINAL=${TFINAL:-20}
JOBS=${JOBS:-12}
mkdir -p lab5/reach_results/logs
# Un-normalise the current Lab 3 models once (Colin's normalise_network.py),
# before the parallel runs start reading them.
"$MATLAB" -batch "addpath('lab5'); denormalise_lab3_models"
for tag in base pdt; do
  for k in $(seq 1 "$SLICES"); do
    echo "$tag $k"
  done
done | xargs -P "$JOBS" -n 2 sh -c '
  "$0" -batch "addpath('"'"'lab5'"'"'); alsomitra_reach_slice('"'"'$1'"'"', $2, '"$SLICES"', '"$TFINAL"')" \
    > "lab5/reach_results/logs/$1_$2.log" 2>&1 \
    && grep "slice" "lab5/reach_results/logs/$1_$2.log" || echo "$1 slice $2 FAILED (see lab5/reach_results/logs/$1_$2.log)"
' "$MATLAB"
