#!/usr/bin/env bash
# CASCADE Full 多种子 — §4.1（20K, bs 32/GPU, seed 可变），默认 2 GPU。
#
#   bash scripts/run_cascade_multiseed.sh models/MVLT_star_pretrained.pth
#   SEEDS="0 1 2" bash scripts/run_cascade_multiseed.sh models/MVLT_star_pretrained.pth
#
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/lib_gpu.sh

CHECKPOINT=${1:?"Usage: $0 <pretrain_checkpoint.pth>"}
BASE=${CASCADE_MULTISEED_OUT:-./output/multiseed}
DATA=./data/training
DATA_VAL=./data/evaluation
SEEDS=${SEEDS:-"0 1 2"}

NPROC="$(mvlt_resolve_nproc)"
mvlt_print_gpu_banner "CASCADE multiseed"

TRAIN_COMMON=(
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
  --val_interval 1000
  --iter_train 4
  --iter_correct 3
  --abinet_augment
  --num_workers 0
  --data_path "${DATA}"
  --data_path_val "${DATA_VAL}"
  --use_cascade --cascade_position both --cascade_reduction 4
  --use_cross_attention --use_difficulty_estimator --use_delta_refinement
  --no_cls_gate
  --cascade_lr_mult 10.0
)

mkdir -p "${BASE}"

for SEED in ${SEEDS}; do
    OUT="${BASE}/seed_${SEED}"
    mkdir -p "${OUT}/logs"
    echo "[$(date)] train CASCADE seed ${SEED}" | tee -a "${BASE}/multiseed.log"
    mvlt_ddp_launch "${NPROC}" "${TRAIN_COMMON[@]}" \
        --init_from "${CHECKPOINT}" \
        --output_dir "${OUT}" \
        --log_dir "${OUT}/logs" \
        --seed "${SEED}"

    echo "[$(date)] test CASCADE seed ${SEED}" | tee -a "${BASE}/multiseed.log"
    NPROC="${NPROC}" bash scripts/run_mvlt_cascade_test.sh "${OUT}/checkpoint-best.pth"
done

echo "Done. Per-seed protocol:"
echo "  cat ${BASE}/seed_*/checkpoint_protocol.txt"
echo "  grep total_accuracy ${BASE}/seed_*/log_all_evaluation.txt"