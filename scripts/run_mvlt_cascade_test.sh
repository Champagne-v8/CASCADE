#!/usr/bin/env bash
# ============================================================================
# CASCADE 测试脚本
#
# 在全部 6 个基准数据集上评估:
#   IIIT5k_3000, SVT, IC13_857, IC15_1811, SVTP, CUTE80
#
# 用法:
#   bash scripts/run_mvlt_cascade_test.sh output/cascade_full/checkpoint-best.pth
#
#   # 自定义 GPU 数量
#   NPROC=4 bash scripts/run_mvlt_cascade_test.sh output/cascade_full/checkpoint-best.pth
# ============================================================================

set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/lib_gpu.sh
set -x

CHECKPOINT=${1:?"Usage: $0 <checkpoint.pth>"}
OUTPUT_DIR=$(dirname ${CHECKPOINT})

DATA_PATH="./data/training"
DATA_PATH_VAL="./data/evaluation"

BATCH_SIZE=128
ITER_CORRECT=3

# ====================================================================
# CASCADE 参数 (需与训练时一致)
# ====================================================================
CASCADE_POSITION=${CASCADE_POS:-both}
CASCADE_REDUCTION=${CASCADE_REDUCTION:-4}
CASCADE_NUM_HEADS=${CASCADE_NUM_HEADS:-8}
USE_CROSS_ATTENTION=${USE_CA:-1}
USE_DIFFICULTY_ESTIMATOR=${USE_DE:-1}
USE_DELTA_REFINEMENT=${USE_DR:-1}

NPROC="$(mvlt_resolve_nproc)"
NUM_WORKERS=0

# 构建 CASCADE 参数
CASCADE_ARGS="--use_cascade --cascade_position ${CASCADE_POSITION}"
CASCADE_ARGS+=" --cascade_reduction ${CASCADE_REDUCTION}"
CASCADE_ARGS+=" --cascade_num_heads ${CASCADE_NUM_HEADS}"

if [ "${USE_CROSS_ATTENTION}" = "1" ]; then
    CASCADE_ARGS+=" --use_cross_attention"
else
    CASCADE_ARGS+=" --no_cross_attention"
fi

if [ "${USE_DIFFICULTY_ESTIMATOR}" = "1" ]; then
    CASCADE_ARGS+=" --use_difficulty_estimator"
else
    CASCADE_ARGS+=" --no_difficulty_estimator"
fi

if [ "${USE_DELTA_REFINEMENT}" = "1" ]; then
    CASCADE_ARGS+=" --use_delta_refinement"
else
    CASCADE_ARGS+=" --no_delta_refinement"
fi

if [ "${BETA_MODULATE:-0}" = "1" ]; then
    CASCADE_ARGS+=" --beta_modulate_alpha"
fi
CASCADE_ARGS+=" --de_fallback ${DE_FALLBACK:-cls_norm}"
# Gate input dim must match training (1025 legacy vs 1537 with CLS).
# main_mvlt_cascade.py auto-infers from checkpoint; override if needed:
#   USE_CLS_GATE=0  → --no_cls_gate | USE_CLS_GATE=1 → --use_cls_gate
if [ "${USE_CLS_GATE:-}" = "0" ]; then
  CASCADE_ARGS+=" --no_cls_gate"
elif [ "${USE_CLS_GATE:-}" = "1" ]; then
  CASCADE_ARGS+=" --use_cls_gate"
fi

echo "============================================"
echo " CASCADE Test — 6 Benchmark Evaluation"
echo "============================================"
echo "Checkpoint:   ${CHECKPOINT}"
echo "Output:       ${OUTPUT_DIR}"
echo "GPUs:         ${NPROC}"
echo "============================================"

# shellcheck disable=SC2086
mvlt_ddp_launch "${NPROC}" \
    main_mvlt_cascade.py \
    --model mvlt_vit_base_patch16_cascade \
    --batch_size ${BATCH_SIZE} \
    --iter_correct ${ITER_CORRECT} \
    --num_workers ${NUM_WORKERS} \
    --data_path ${DATA_PATH} \
    --data_path_val ${DATA_PATH_VAL} \
    --resume ${CHECKPOINT} \
    --output_dir ${OUTPUT_DIR} \
    --test \
    ${CASCADE_ARGS}

echo "CASCADE test finished. Results in ${OUTPUT_DIR}/log_all_evaluation.txt"
