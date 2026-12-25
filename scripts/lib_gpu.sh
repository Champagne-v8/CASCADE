#!/usr/bin/env bash
# Shared GPU defaults for revision experiments (2×GPU, §4.1 batch 32/GPU).
# Usage (from another script in scripts/):
#   . "$(dirname "$0")/lib_gpu.sh"
#   NPROC="$(mvlt_resolve_nproc)"
#   mvlt_ddp_launch "${NPROC}" main_mvlt_cascade.py --batch_size ...

MVLT_BATCH_PER_GPU=${MVLT_BATCH_PER_GPU:-32}
DEFAULT_NPROC=${DEFAULT_NPROC:-2}
PYTHON=${PYTHON:-python}

mvlt_gpu_count() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        local n
        n=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
        n=${n:-1}
        [ "${n}" -lt 1 ] && n=1
        echo "${n}"
    else
        echo 1
    fi
}

# Honor NPROC if set and >0; else min(DEFAULT_NPROC, visible GPUs).
mvlt_resolve_nproc() {
  local avail want
    avail=$(mvlt_gpu_count)
    if [ -n "${NPROC+x}" ] && [ "${NPROC}" != "" ] && [ "${NPROC}" -gt 0 ] 2>/dev/null; then
        echo "${NPROC}"
        return
    fi
    want=${DEFAULT_NPROC}
    if [ "${avail}" -lt "${want}" ]; then
        echo "WARN: requested ${want} GPUs, only ${avail} visible (set NPROC=1 or CUDA_VISIBLE_DEVICES)" >&2
        echo "${avail}"
    else
        echo "${want}"
    fi
}

# Usage: mvlt_ddp_launch <nproc> <python-entry> [args...]
mvlt_ddp_launch() {
    local nproc=$1
    shift
    if [ "${nproc}" -eq 1 ]; then
        ${PYTHON} -u "$@"
    else
        local port=${PORT:-$((23000 + RANDOM % 2000))}
        ${PYTHON} -u -m torch.distributed.launch \
            --master_port "${port}" --nproc_per_node="${nproc}" \
            "$@"
    fi
}

mvlt_print_gpu_banner() {
    local tag=$1
    local nproc
    nproc=$(mvlt_resolve_nproc)
    echo "============================================"
    echo " ${tag}"
    echo " NPROC:           ${nproc} (DEFAULT=${DEFAULT_NPROC})"
    echo " Batch/GPU:       ${MVLT_BATCH_PER_GPU}"
    echo " Effective batch: $((MVLT_BATCH_PER_GPU * nproc))"
    echo "============================================"
}
