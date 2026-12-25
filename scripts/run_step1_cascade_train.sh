#!/usr/bin/env bash
# ============================================================================
# CASCADE Full 单独重跑 — 对齐论文 §4.1（与 run_step1_reproduce.sh 训练段一致）
#
#   20K iter | batch 32/GPU | seed 0 | warmup 2000 | val every 1K
#   AdamW blr 2.5e-6 | min_lr 5e-7 | wd 0.05 | layer_decay 0.75 | clip 2.0
#   iter_train 4 | iter_correct 3 | cascade_lr_mult 10
#   Full: CA + DE + DR | position both | reduction 4
#
# 用法:
#   bash scripts/run_step1_cascade_train.sh
#   bash scripts/run_step1_cascade_train.sh models/MVLT_star_pretrained.pth output/step1_full
#
#   NPROC=1 bash scripts/run_step1_cascade_train.sh   # 单卡（推荐先试）
#   NPROC=2 bash scripts/run_step1_cascade_train.sh   # 2 卡 DDP，有效 batch=64
#   不要 NPROC=0
#   FORCE=1 bash scripts/run_step1_cascade_train.sh   # 覆盖非空输出目录前会询问
# ============================================================================

set -euo pipefail

cd "$(dirname "$0")/.."
. scripts/lib_gpu.sh

PRETRAIN=${1:-models/MVLT_star_pretrained.pth}
CASCADE_OUT=${2:-output/step1_full}
SEED=${SEED:-0}
NPROC="$(mvlt_resolve_nproc)"

if [ ! -f "${PRETRAIN}" ]; then
  echo "ERROR: missing ${PRETRAIN}"
  exit 1
fi

if [ -d "${CASCADE_OUT}" ] && [ "$(ls -A "${CASCADE_OUT}" 2>/dev/null | wc -l)" -gt 0 ] && [ "${FORCE:-0}" != "1" ]; then
  echo "Output dir not empty: ${CASCADE_OUT}"
  echo "Backup or rm it, or: FORCE=1 bash scripts/run_step1_cascade_train.sh"
  exit 1
fi

mkdir -p "${CASCADE_OUT}"
mkdir -p "${CASCADE_OUT}/logs"

COMMON=(
  main_mvlt_cascade.py
  --model mvlt_vit_base_patch16_cascade
  --batch_size "${MVLT_BATCH_PER_GPU}"
  --num_iter 20000
  --warmup_iters 2000
  --blr 2.5e-6
  --min_lr 5e-7
  --weight_decay 0.05
  --layer_decay 0.75
  --clip_grad 2.0
  --val_interval "${VAL_INTERVAL:-1000}"
  --iter_train 4
  --iter_correct 3
  --abinet_augment
  --num_workers 0
  --data_path ./data/training
  --data_path_val "${DATA_PATH_VAL:-./data/evaluation}"
  --init_from "${PRETRAIN}"
  --seed "${SEED}"
  --output_dir "${CASCADE_OUT}"
  --log_dir "${CASCADE_OUT}/logs"
  --use_cascade --cascade_position both --cascade_reduction 4
  --use_cross_attention --use_difficulty_estimator --use_delta_refinement
  --no_cls_gate
  --cascade_lr_mult 10.0
)

echo "============================================"
echo " CASCADE Full §4.1 protocol"
echo " Pretrain: ${PRETRAIN}"
echo " Output:   ${CASCADE_OUT}"
echo " NPROC:    ${NPROC}  (eff batch = ${MVLT_BATCH_PER_GPU} * NPROC)"
echo "============================================"

mvlt_ddp_launch "${NPROC}" "${COMMON[@]}"

echo ""
echo "Training done. Next:"
echo "  NPROC=1 bash scripts/run_mvlt_cascade_test.sh ${CASCADE_OUT}/checkpoint-best.pth"
echo "  python revision_checkpoint.py --log ${CASCADE_OUT}/log.txt"
echo ""
echo "McNemar (use your baseline ckpt):"
echo "  STEP1_MODE=forward MVLT_CKPT=output/baseline/checkpoint-best.pth \\"
echo "    CASCADE_CKPT=${CASCADE_OUT}/checkpoint-best.pth \\"
echo "    bash scripts/run_step1_reproduce.sh"