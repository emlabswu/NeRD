#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-2020}"
DATA_DIR="${DATA_DIR:-$ROOT/data/office-home}"
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/transformer/office-home/seed${SEED}}"
PRETRAINED_PATH="${PRETRAINED_PATH:-$ROOT/pretrained/model.safetensors}"
TASKS=(a2c a2p a2r c2a c2p c2r p2a p2c p2r r2a r2c r2p)

for task in "${TASKS[@]}"; do
    task_dir="$OUT_DIR/$task"
    if [[ -s "$task_dir/source_F.pt" && -s "$task_dir/source_B.pt" && -s "$task_dir/source_C.pt" ]]; then
        echo "Skip $task: source checkpoints already exist"
        continue
    fi
    echo "Source pretraining: $task"
    python -u transformer/office-home/train_src_transformer224.py \
        --gpu_id "$GPU_ID" --dset "$task" --seed "$SEED" \
        --data_dir "$DATA_DIR" --output "$OUT_DIR" \
        --pretrained_path "$PRETRAINED_PATH"
done

for task in "${TASKS[@]}"; do
    task_dir="$OUT_DIR/$task"
    for part in F B C; do
        test -s "$task_dir/source_${part}.pt"
    done
done
echo "All 12 source checkpoint sets are ready."
