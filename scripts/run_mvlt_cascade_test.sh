#!/usr/bin/env bash
# CASCADE test script for IIIT5k_3000, SVT, IC13_857, IC15_1811, SVTP, CUTE80.
# Architecture flags are restored from the checkpoint.
# Usage:
#   bash scripts/run_mvlt_cascade_test.sh output/cascade_full/checkpoint-best.pth
#   NPROC=4 bash scripts/run_mvlt_cascade_test.sh output/cascade_full/checkpoint-best.pth

set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/lib_gpu.sh
set -x

CHECKPOINT=${1:?"Usage: $0 <checkpoint.pth>"}
OUTPUT_DIR=$(dirname ${CHECKPOINT})

DATA_PATH_VAL="./data/evaluation"
BATCH_SIZE=128
ITER_CORRECT=3
NPROC="$(mvlt_resolve_nproc)"
NUM_WORKERS=0

echo "============================================"
echo " CASCADE Test — 6 Benchmark Evaluation"
echo "============================================"
echo "Checkpoint:   ${CHECKPOINT}"
echo "Output:       ${OUTPUT_DIR}"
echo "GPUs:         ${NPROC}"
echo "============================================"

mvlt_ddp_launch "${NPROC}" \
    main_mvlt_cascade.py \
    --model mvlt_vit_base_patch16_cascade \
    --batch_size ${BATCH_SIZE} \
    --iter_correct ${ITER_CORRECT} \
    --num_workers ${NUM_WORKERS} \
    --data_path_val ${DATA_PATH_VAL} \
    --resume ${CHECKPOINT} \
    --output_dir ${OUTPUT_DIR} \
    --test

echo "CASCADE test finished. Results in ${OUTPUT_DIR}/log_all_evaluation.txt"
