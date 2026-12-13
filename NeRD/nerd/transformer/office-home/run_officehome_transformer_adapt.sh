#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-2020}"
DATA_DIR="${DATA_DIR:-$ROOT/data/office-home}"
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/transformer/office-home/seed${SEED}}"
TASKS=(a2c a2p a2r c2a c2p c2r p2a p2c p2r r2a r2c r2p)

for task in "${TASKS[@]}"; do
    task_dir="$OUT_DIR/$task"
    for part in F B C; do
        test -s "$task_dir/source_${part}.pt" || { echo "Missing source checkpoint for $task: $part" >&2; exit 1; }
    done
    echo "Target adaptation: $task"
    python -u transformer/office-home/nerd.py \
        --gpu_id "$GPU_ID" --dset "$task" --seed "$SEED" \
        --data_dir "$DATA_DIR" --output "$OUT_DIR" \
        --clip_classnames "$DATA_DIR/classname.txt" \
        --max_epoch 40 --issave 2>&1 | tee "$task_dir/train.log"
done
