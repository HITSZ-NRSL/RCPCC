#!/usr/bin/env bash
# Headless RCPCC demo: compress + decompress the bundled KITTI scans at every
# compression level, then print ratio / timing / accuracy and a PASS/FAIL line.
#   RCPCC_LEVELS  comma-separated levels (default 0,1,2,3,4,5,6)
#   RCPCC_PARAMS  parameters of the extra level 6 (default: the paper's Table III
#                 setting 0.5,0.5,0.3,0.2 = pitch, yaw, fit threshold, DCT step)
#   RCPCC_KSAMPLE decoder up-sampling of fitted tiles (default 1; "level" = as example.cpp)
#   RCPCC_VERBOSE set to 1 to keep the library's own progress prints
#   RCPCC_DATA    directory with .bin scans (default: bundled test_file/)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LEVELS="${RCPCC_LEVELS:-0,1,2,3,4,5,6}"
export RCPCC_PARAMS="${RCPCC_PARAMS:-0.5,0.5,0.3,0.2}"
DATA="${RCPCC_DATA:-${ROOT}/test_file}"
BUILD="${RCPCC_BUILD:-${ROOT}/build}"

mapfile -t SCANS < <(find "${DATA}" -maxdepth 1 -name '*.bin' | sort)
if [ "${#SCANS[@]}" -eq 0 ]; then
    echo "[demo] no .bin scans in ${DATA}"
    echo "[demo] RESULT: FAIL"
    exit 1
fi

echo "[demo] ${#SCANS[@]} scans from ${DATA}, levels ${LEVELS}, nproc=$(nproc)"
if [ "${RCPCC_VERBOSE:-0}" = "1" ]; then
    exec "${BUILD}/rcpcc_bench" "${LEVELS}" "${SCANS[@]}"
fi
# The library prints per-stage diagnostics to stdout; keep only the benchmark lines.
"${BUILD}/rcpcc_bench" "${LEVELS}" "${SCANS[@]}" | grep -a -E '^\[(bench|summary|demo)\]'
