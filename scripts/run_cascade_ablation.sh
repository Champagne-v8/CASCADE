#!/usr/bin/env bash
# ============================================================================
# CASCADE 完整消融实验 (20K iter, batch 32/GPU §4.1 when lib_gpu sourced)
# 已有实验: bash scripts/run_cascade_ablation.sh models/MVLT_star_pretrained.pth
# 返修新增: PHASE=review bash scripts/run_cascade_ablation.sh models/MVLT_star_pretrained.pth
# 多种子:   bash scripts/run_cascade_multiseed.sh models/MVLT_star_pretrained.pth
# ============================================================================

set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/lib_gpu.sh
set -x

CHECKPOINT=${1:?"Usage: $0 <pretrain_checkpoint.pth>"}
BASE="./output/ablation"
DATA="./data/training"
DATA_VAL="./data/evaluation"

BS=${MVLT_BATCH_PER_GPU}
NUM_ITER=20000
WARMUP=2000
BLR=2.5e-6
MIN_LR=5e-7
WD=0.05
LD=0.75
CG=2.0
VAL_INT=1000
NW=0

PYTHON=${PYTHON:-python}
PORT=23456
SEED=${SEED:-0}
# legacy = 已有 A/P/R；review = 返修新增；all = 全部
PHASE=${PHASE:-legacy}

run() {
    local NAME=$1; shift
    local OUT="${BASE}/${NAME}"
    mkdir -p "${BASE}"
    echo "============================================"
    echo "[$(date)] ${NAME}" | tee -a "${BASE}/ablation.log"
    echo "============================================"
    mkdir -p "${OUT}"
    NPROC="$(mvlt_resolve_nproc)"
    TRAIN_ARGS=(
        main_mvlt_cascade.py
        --model mvlt_vit_base_patch16_cascade --batch_size ${BS}
        --num_iter ${NUM_ITER} --warmup_iters ${WARMUP}
        --blr ${BLR} --min_lr ${MIN_LR} --weight_decay ${WD}
        --layer_decay ${LD} --clip_grad ${CG} --val_interval ${VAL_INT}
        --iter_train 4 --iter_correct 3
        --abinet_augment --num_workers ${NW}
        --data_path ${DATA} --data_path_val ${DATA_VAL}
        --init_from "${CHECKPOINT}" --output_dir "${OUT}"
        --seed ${SEED} --no_cls_gate --cascade_lr_mult 10.0
        --cascade_position both --cascade_reduction 4
        "$@"
    )
    mvlt_ddp_launch "${NPROC}" "${TRAIN_ARGS[@]}"
    echo "[$(date)] ${NAME} train done (exit $?)" | tee -a "${BASE}/ablation.log"
    if [ "${EVAL:-0}" = "1" ]; then
        NPROC="${NPROC}" bash scripts/run_mvlt_cascade_test.sh "${OUT}/checkpoint-best.pth"
        echo "[$(date)] ${NAME} test done (exit $?)" | tee -a "${BASE}/ablation.log"
    fi
}

if [ "${PHASE}" = "legacy" ] || [ "${PHASE}" = "all" ]; then
rm -f "${BASE}/ablation.log"

# ═══════════════════════════════════════════════════════
# Phase 1: 组件消融 (A1-A4)
# ═══════════════════════════════════════════════════════
echo "########## Component Ablation ##########"

run "A1_alpha_blend" \
    --no_cross_attention --no_difficulty_estimator --no_delta_refinement

run "A2_cross_attn" \
    --use_cross_attention --no_difficulty_estimator --no_delta_refinement

run "A3_diff_est" \
    --use_cross_attention --use_difficulty_estimator --no_delta_refinement

run "A4_delta_refine" \
    --use_cross_attention --no_difficulty_estimator --use_delta_refinement

# ═══════════════════════════════════════════════════════
# Phase 2: 位置消融 (P1-P2)
# ═══════════════════════════════════════════════════════
echo "########## Position Ablation ##########"

run "P1_decoder_only" \
    --use_cross_attention --use_difficulty_estimator --use_delta_refinement \
    --cascade_position decoder

run "P2_iterative_only" \
    --use_cross_attention --use_difficulty_estimator --use_delta_refinement \
    --cascade_position iterative

# ═══════════════════════════════════════════════════════
# Phase 3: 超参数消融 (R2,R8)
# ═══════════════════════════════════════════════════════
echo "########## Hyperparameter Ablation ##########"

run "R2_reduction_2" \
    --use_cross_attention --use_difficulty_estimator --use_delta_refinement \
    --cascade_reduction 2

run "R8_reduction_8" \
    --use_cross_attention --use_difficulty_estimator --use_delta_refinement \
    --cascade_reduction 8

fi

# ═══════════════════════════════════════════════════════
# 返修新增
#   F1 只开 DE          补全因子格，检验“单加 DE 是否掉点”是否依赖 CA
#   F2 只开 δ           把非线性修正从 CA 里拆出来
#   F3 DE+δ、无 CA      检验 DE 是否要和 δ 一起才有用
#   L_no_de             从完整模型去掉 DE，β 固定 0.5，不再用 CLS 范数
#   E_beta_mod          完整模型 + α_eff=α·(1-β)
# 用法: PHASE=review bash scripts/run_cascade_ablation.sh <pretrain.pth>
# ═══════════════════════════════════════════════════════
if [ "${PHASE}" = "review" ] || [ "${PHASE}" = "all" ]; then
echo "########## Review ablations ##########"
EVAL=1

run "C_fix_global_gates" \
    --use_cross_attention --use_difficulty_estimator --use_delta_refinement \
    --global_scalar_gates

# R4-5.5 (optional): retrain Full with second softmax on visual axis
# run "Eq6_softmax_align" \
#     --use_cross_attention --use_difficulty_estimator --use_delta_refinement \
#     --align_renorm softmax

if [ "${REVIEW_ONLY:-}" = "C_fix" ]; then
    echo "REVIEW_ONLY=C_fix — skip other review ablations"
else

run "F1_de_only" \
    --no_cross_attention --use_difficulty_estimator --no_delta_refinement

run "F2_dr_only" \
    --no_cross_attention --no_difficulty_estimator --use_delta_refinement \
    --de_fallback constant

run "F3_de_dr" \
    --no_cross_attention --use_difficulty_estimator --use_delta_refinement

run "L_no_de" \
    --use_cross_attention --no_difficulty_estimator --use_delta_refinement \
    --de_fallback constant

run "E_beta_modulate" \
    --use_cross_attention --use_difficulty_estimator --use_delta_refinement \
    --beta_modulate_alpha
fi
fi

echo ""
echo "All done. Results: ${BASE}/"
echo "Collect: grep -r 'total_accuracy' ${BASE}/*/log_all_evaluation.txt"
echo "Protocol: cat ${BASE}/*/checkpoint_protocol.txt"
