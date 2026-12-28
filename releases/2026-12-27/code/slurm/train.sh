#!/bin/bash
#SBATCH --job-name=mvla-train
#SBATCH --nodes=1
#SBATCH --cpus-per-task=112
#SBATCH --mem=400G
#SBATCH --time=12:00:00
# usage: MVLA_ROOT=... sbatch --gres=gpu:4 slurm/train.sh MODEL NAME "ROLLOUTS ..." [options]
# SCRIPT=train_grpo.py selects the second stage.
set -uo pipefail
R="${MVLA_ROOT:?project folder}"; MODEL="$R/$1"; NAME=$2; FOLDERS=(); for f in $3; do FOLDERS+=("$R/data/rollouts/$f"); done; shift 3
cd "$R/code"; OUT="$R/log/train/$NAME"; mkdir -p "$OUT"
# One node needs no InfiniBand, and NVLS can hang when only some GPUs of a node are used.
export NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false MVLA_ENCODERS="$R/base" HF_HOME="$R/base/hf" PTV3_CACHE="$R/base/hf/ptv3"
"$R/env/bin/torchrun" --standalone --nproc-per-node "${SLURM_GPUS_ON_NODE:-4}" "${SCRIPT:-train.py}" --model "$MODEL" \
  --rollouts "${FOLDERS[@]}" --output "$R/runs/$NAME" --history "$OUT/train.jsonl" "$@" > "$OUT/train.log" 2>&1
s=$?
# Logs keep relative paths and no host name.
find "$OUT" -type f \( -name "*.log" -o -name "*.json*" \) -exec sed -i "s#$R#.#g; s#$(hostname -f)#host#g; s#$(hostname -s)\\b#host#g" {} +
exit $s
