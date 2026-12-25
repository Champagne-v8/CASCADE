#!/usr/bin/env bash
# ============================================================================
# MVLT Baseline — 仅在六个基准上测试（不写训练 log）
#
# 用法:
#   bash scripts/run_mvlt_baseline_test.sh output/step1_baseline/checkpoint-best.pth
#   bash scripts/run_mvlt_baseline_test.sh output/step1_baseline/checkpoint-19999.pth
#
#   NPROC=1 bash scripts/run_mvlt_baseline_test.sh <ckpt>   # 单卡，推荐
# ============================================================================

set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/lib_gpu.sh

CHECKPOINT=${1:?"Usage: $0 <checkpoint.pth>"}
OUTPUT_DIR=${2:-$(dirname "${CHECKPOINT}")}
NPROC="$(mvlt_resolve_nproc)"
BS=${BS:-128}

echo "Checkpoint: ${CHECKPOINT}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Batch size: ${BS}"

COMMON_ARGS=(
  main_mvlt_finetune.py
  --model mvlt_vit_base_patch16
  --batch_size "${BS}"
  --num_iter 20000
  --iter_correct 3
  --num_workers 0
  --data_path ./data/training
  --data_path_val ./data/evaluation
  --resume "${CHECKPOINT}"
  --output_dir "${OUTPUT_DIR}"
  --test
)

mvlt_ddp_launch "${NPROC}" "${COMMON_ARGS[@]}"

echo ""
echo "Results appended to: ${OUTPUT_DIR}/log_all_evaluation.txt"
echo "  tail -1 ${OUTPUT_DIR}/log_all_evaluation.txt"