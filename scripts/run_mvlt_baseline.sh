#!/usr/bin/env bash
# ============================================================================
# MVLT Baseline 训练脚本 (无 ASA, 纯微调)
#
# 用法:
#   bash scripts/run_mvlt_baseline.sh [pretrain_checkpoint] [output_dir]
#
# 示例:
#   bash scripts/run_mvlt_baseline.sh models/MVLT_star_pretrained.pth output/baseline
# ============================================================================

set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/lib_gpu.sh
set -x

CHECKPOINT=${1:-models/MVLT_star_pretrained.pth}
OUTPUT_DIR=${2:-output/baseline}
LOG_DIR=${OUTPUT_DIR}/logs

DATA_PATH="./data/training"
DATA_PATH_VAL="${DATA_PATH_VAL:-./data/evaluation}"

# ====================================================================
# 训练超参数
# ====================================================================
BATCH_SIZE=${MVLT_BATCH_PER_GPU}
NUM_ITER=20000
WARMUP_ITERS=2000
BLR=2.5e-6
MIN_LR=5e-7
WEIGHT_DECAY=0.05
LAYER_DECAY=0.75
CLIP_GRAD=2.0
ITER_CORRECT=3
VAL_INTERVAL=${VAL_INTERVAL:-1000}

NPROC="$(mvlt_resolve_nproc)"
NUM_WORKERS=0

echo "============================================"
echo "Baseline Training (no ASA)"
echo "Checkpoint:   ${CHECKPOINT}"
echo "Output:       ${OUTPUT_DIR}"
echo "GPUs:         ${NPROC}"
echo "Batch/GPU:    ${BATCH_SIZE}"
echo "Total Iters:  ${NUM_ITER}"
echo "============================================"

mkdir -p ${OUTPUT_DIR}
mkdir -p ${LOG_DIR}

mvlt_ddp_launch "${NPROC}" \
    main_mvlt_finetune.py \
    --model mvlt_vit_base_patch16 \
    --batch_size ${BATCH_SIZE} \
    --num_iter ${NUM_ITER} \
    --blr ${BLR} \
    --min_lr ${MIN_LR} \
    --warmup_iters ${WARMUP_ITERS} \
    --weight_decay ${WEIGHT_DECAY} \
    --layer_decay ${LAYER_DECAY} \
    --iter_correct ${ITER_CORRECT} \
    --clip_grad ${CLIP_GRAD} \
    --abinet_augment \
    --num_workers ${NUM_WORKERS} \
    --val_interval ${VAL_INTERVAL} \
    --data_path ${DATA_PATH} \
    --data_path_val ${DATA_PATH_VAL} \
    --finetune ${CHECKPOINT} \
    --output_dir ${OUTPUT_DIR} \
    --log_dir ${LOG_DIR}

echo "Baseline training finished. Output saved to ${OUTPUT_DIR}"
