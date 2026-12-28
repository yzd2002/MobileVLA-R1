#!/bin/bash
#SBATCH --job-name=mvla-eval
#SBATCH --nodes=1
#SBATCH --cpus-per-task=112
#SBATCH --mem=400G
#SBATCH --time=12:00:00
# usage: MVLA_ROOT=... sbatch --gres=gpu:4 slurm/eval.sh MODEL NAME [evaluate.py options]
set -uo pipefail
R="${MVLA_ROOT:?project folder}"; MODEL=$1; NAME=$2; shift 2
[ -d "$R/$MODEL" ] && MODEL="$R/$MODEL"
cd "$R/code"; OUT="$R/log/eval/$NAME"; mkdir -p "$OUT"
export LD_LIBRARY_PATH="$R/simenv/lib:${LD_LIBRARY_PATH:-}" TOKENIZERS_PARALLELISM=false MVLA_ENCODERS="$R/base" HF_HOME="$R/base/hf" PTV3_CACHE="$R/base/hf/ptv3" OMP_NUM_THREADS=4
GPUS=${SLURM_GPUS_ON_NODE:-4}; N=$((GPUS * ${PER_GPU:-1})); pids=()  # PER_GPU policy processes share one GPU
for i in $(seq 0 $((N - 1))); do
  # EGL ignores CUDA_VISIBLE_DEVICES, so the simulator gets the physical index.
  G=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f$((i % GPUS + 1)))
  CUDA_VISIBLE_DEVICES=$G SIM_GPU=${SIM_GPU_OVERRIDE:-0} "$R/env/bin/python" evaluation/evaluate.py --model "$MODEL" --output "$OUT" \
    --data "$R/data" --sim-python "$R/simenv/bin/python" --rank "$i" --world "$N" "$@" > "$OUT/rank_$i.log" 2>&1 &
  pids+=($!)
done
s=0; for p in "${pids[@]}"; do wait "$p" || s=1; done
# Logs keep relative paths and no host name.
find "$OUT" -type f \( -name "*.log" -o -name "*.json*" \) -exec sed -i "s#$R#.#g; s#$(hostname -f)#host#g; s#$(hostname -s)\\b#host#g" {} +
"$R/env/bin/python" evaluation/evaluate.py --model x --output "$OUT" --data x --sim-python x --summary | tee "$OUT/summary.json"
exit $s
