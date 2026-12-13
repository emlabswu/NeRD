# NeRD: Training and Evaluation

This repository provides source-domain pretraining and source-free target-domain adaptation on VisDA and Office-Home with conventional CNN and Transformer backbones.

## 1. Environment Setup

For the conventional CNN implementation, the original environment uses Python 3.8, PyTorch 1.10.0 and CUDA 11.3.

```bash
conda create -n nerd python=3.8 -y
conda activate nerd
conda install pytorch=1.10.0 torchvision=0.11.1 cudatoolkit=11.3 -c pytorch -c conda-forge
pip install 'numpy<2' scipy scikit-learn matplotlib seaborn pillow tqdm
pip install git+https://github.com/openai/CLIP.git
```

For the Transformer implementation, use a separate environment with DINOv2 support. The following is a suggested configuration:

```bash
conda create -n nerd-transformer python=3.10 -y
conda activate nerd-transformer
conda install pytorch=2.2.2 torchvision=0.17.2 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install 'numpy<2' scipy scikit-learn matplotlib seaborn pillow tqdm timm==0.9.16 safetensors
pip install git+https://github.com/openai/CLIP.git
```

A CUDA-enabled GPU and a compatible NVIDIA driver are required. ImageNet, DINOv2 and CLIP weights may be downloaded during the first run. For offline CLIP loading, specify `--clip_model_path` in the corresponding adaptation command. The suggested Transformer environment has not been verified by end-to-end GPU training. The conventional pretraining scripts use the legacy DataLoader iterator API, so the original PyTorch environment is recommended for those scripts.

## 2. Repository Structure

Extract the archive and enter the inner `nerd/` directory. All commands below are executed from this directory unless otherwise specified.

```text
nerd/
├── visda/
│   ├── src_pretrain.py
│   ├── nerd.py
│   ├── network.py
│   └── data_list.py
├── office-home/
│   ├── train_src.py
│   ├── nerd.py
│   ├── network.py
│   ├── utils.py
│   ├── run_officehome_cnn_pretrain.sh
│   └── run_officehome_cnn_adapt.sh
└── transformer/
    ├── visda/
    │   ├── pretrain_visda_transformer.py
    │   ├── nerd.py
    │   ├── nerd_vit_rsut.py
    │   ├── network_transformer.py
    │   └── data_list.py
    └── office-home/
        ├── train_src_transformer224.py
        ├── nerd.py
        ├── network_transformer224.py
        ├── utils.py
        ├── run_officehome_transformer_pretrain.sh
        └── run_officehome_transformer_adapt.sh
```

## 3. Dataset Preparation

Prepare the following directories and image lists (datasets and pretrained weights are not included in the archive):

```text
nerd/
├── data/
│   ├── visda-2017/
│   │   ├── training/
│   │   ├── validation/
│   │   ├── train_list.txt
│   │   ├── validation_list.txt
│   │   ├── train_rs.txt          # VisDA-RSUT only
│   │   └── validation_ut.txt    # VisDA-RSUT only
│   └── office-home/
│       ├── Art/
│       ├── Clipart/
│       ├── Product/
│       ├── Real_World/
│       ├── Art.txt
│       ├── Clipart.txt
│       ├── Product.txt
│       ├── Real_World.txt
│       └── classname.txt
└── pretrained/
    └── model.safetensors
```

VisDA lists contain an image path relative to `data/visda-2017/` and a zero-based class label, separated by a space. For example (illustrative filenames):

```text
training/plane/example.jpg 0
```

Office-Home lists contain image paths resolved directly from the working directory (or absolute paths on the user's machine) and zero-based labels. For the commands in this README, use paths relative to `nerd/`, such as:

```text
data/office-home/Art/Alarm_Clock/example.jpg 0
```

Use your actual image filenames and consistent label assignments across domains. VisDA has 12 classes and Office-Home has 65 classes. `classname.txt` contains one Office-Home class name per line, matching the class directory names after the normalization in the code. Each target list must contain all 65 classes for the Office-Home class-name alignment routine. VisDA class names are defined in the adaptation scripts. The local `model.safetensors` file is required for Transformer Office-Home pretraining and must match the DINOv2 ViT-B/14 backbone.

## 4. Conventional CNN Architecture

### 4.1. VisDA-C (ResNet-101)

#### Step 1: Source-domain pretraining

The supplied `visda/src_pretrain.py` uses `train_list.txt` for training and `validation_list.txt` for target evaluation. The default source seed is 2024 and the default training duration is 10 epochs.

**Compatibility note:** The current archive does not include `visda/loss.py`, but `src_pretrain.py` imports `loss.CrossEntropyLabelSmooth`. It also saves checkpoints under an additional seed subdirectory, while its final evaluation expects `source_F.pt`, `source_B.pt` and `source_C.pt` in the parent directory. To run the existing code without adding or editing Python files, the following command uses the label-smoothed cross-entropy already implemented in `office-home/utils.py` as an in-memory import alias, and creates symbolic links for the final evaluation. This is a compatibility workaround, not a verified replacement for the original missing loss module. If the original loss module is available, prefer that implementation and run `python visda/src_pretrain.py` with the same arguments after creating the links.

```bash
conda activate nerd
SOURCE_ROOT=./outputs/cnn/visda/source
SOURCE_SEED=2024
SOURCE_RUN="$SOURCE_ROOT/uda/visda-2017/T/$SOURCE_SEED"
mkdir -p "$SOURCE_RUN/$SOURCE_SEED"
for part in F B C; do
    ln -sfn "$SOURCE_SEED/source_${SOURCE_SEED}_${part}.pt" "$SOURCE_RUN/source_${part}.pt"
done
PYTHONPATH="$(pwd)/office-home:$(pwd)/visda${PYTHONPATH:+:$PYTHONPATH}" \
python -c 'import runpy, sys, utils; sys.modules["loss"] = utils; runpy.run_path("visda/src_pretrain.py", run_name="__main__")' \
    --gpu_id 0 --data_dir ./data --dset visda-2017 \
    --net resnet101 --seed "$SOURCE_SEED" --output "$SOURCE_ROOT"
```

The saved source checkpoints are located in `$SOURCE_RUN/$SOURCE_SEED/`. The adaptation script expects the filenames `base_F.pt`, `base_B.pt` and `base_C.pt` in the directory specified by `--output_src`. Prepare them without changing their contents:

```bash
SOURCE_MODEL_DIR=./outputs/cnn/visda/base
mkdir -p "$SOURCE_MODEL_DIR"
for part in F B C; do
    cp "$SOURCE_RUN/$SOURCE_SEED/source_${SOURCE_SEED}_${part}.pt" \
        "$SOURCE_MODEL_DIR/base_${part}.pt"
done
```

If compatible source checkpoints already exist, skip pretraining and place them directly in `SOURCE_MODEL_DIR` under the expected `base_*.pt` names.

#### Step 2: Target-domain adaptation

```bash
python -u visda/nerd.py \
    --gpu_id 0 --data_dir ./data --dset visda-2017 \
    --output_src ./outputs/cnn/visda/base/ \
    --output ./outputs/cnn/visda/target \
    --net resnet101 --seed 2019 --max_epoch 20
```

Keep the trailing slash in `--output_src` because the script concatenates the directory and checkpoint filenames directly. Use `--disable_tsne` to skip t-SNE generation when needed. The adaptation code uses the validation split and saves the target checkpoints under its generated output subdirectory.

### 4.2. Office-Home (ResNet-50)

The following example runs Art → Clipart (`a2c`).

#### Step 1: Source-domain pretraining

```bash
conda activate nerd
python -u office-home/train_src.py \
    --gpu_id 0 --dset a2c --seed 2020 \
    --data_dir ./data/office-home \
    --output ./outputs/cnn/office-home
```

Source checkpoints are stored under `outputs/cnn/office-home/seed2020/a2c/` as `source_F.pt` and `source_C.pt`. The feature extractor includes the bottleneck; there is no separate `source_B.pt` in this implementation.

#### Step 2: Target-domain adaptation

```bash
python -u office-home/nerd.py \
    --gpu_id 0 --dset a2c --seed 2020 \
    --data_dir ./data/office-home \
    --output ./outputs/cnn/office-home \
    --clip_classnames ./data/office-home/classname.txt \
    --max_epoch 40 --issave
```

## 5. Transformer Architecture

The target backbone is DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`) with 224 × 224 input images. CLIP is a separate model used for target adaptation.

### 5.1. VisDA-C

#### Step 1: Source-domain pretraining

```bash
conda activate nerd-transformer
python -u transformer/visda/pretrain_visda_transformer.py \
    --gpu_id 0 --data_dir ./data \
    --source_list train_list.txt \
    --model_dir ./outputs/transformer/visda/source \
    --model_prefix visda --seed 2020
```

The pretraining script initializes DINOv2 through `timm` and saves `visda_F.pt`, `visda_B.pt` and `visda_C.pt` in the specified model directory. The script selects checkpoints using source-set accuracy and defaults to 20 epochs.

#### Step 2: Target-domain adaptation

```bash
python -u transformer/visda/nerd.py \
    --gpu_id 0 --data_dir ./data --dset visda-2017 \
    --model_dir ./outputs/transformer/visda/source \
    --model_prefix visda --seed 2019 --max_epoch 20 \
    --output ./outputs/transformer/visda/target --issave
```

### 5.2. VisDA-RSUT

The separate `nerd_vit_rsut.py` entry point is retained in the final archive. It reads `train_rs.txt` and `validation_ut.txt` and defaults to CLIP RN101. Pretrain on the RS source split rather than the standard VisDA-C source split:

```bash
python -u transformer/visda/pretrain_visda_transformer.py \
    --gpu_id 0 --data_dir ./data --source_list train_rs.txt \
    --model_dir ./outputs/transformer/visda-rsut/source \
    --model_prefix rust_source --seed 2020

python -u transformer/visda/nerd_vit_rsut.py \
    --gpu_id 0 --data_dir ./data --dset visda-2017 \
    --model_dir ./outputs/transformer/visda-rsut/source \
    --model_prefix rust_source --seed 2019 --max_epoch 20 \
    --output ./outputs/transformer/visda-rsut/target \
    --log_dir ./outputs/transformer/visda-rsut/logs --issave
```

The checkpoint prefix `rust_source` matches the existing script. Use the actual RSUT lists and compatible source checkpoints for reproduction.

### 5.3. Office-Home

#### Step 1: Source-domain pretraining

```bash
conda activate nerd-transformer
python -u transformer/office-home/train_src_transformer224.py \
    --gpu_id 0 --dset a2c --seed 2020 \
    --data_dir ./data/office-home \
    --output ./outputs/transformer/office-home/seed2020 \
    --pretrained_path ./pretrained/model.safetensors
```

The source checkpoints `source_F.pt`, `source_B.pt` and `source_C.pt` are saved under `outputs/transformer/office-home/seed2020/a2c/`.

#### Step 2: Target-domain adaptation

```bash
python -u transformer/office-home/nerd.py \
    --gpu_id 0 --dset a2c --seed 2020 \
    --data_dir ./data/office-home \
    --output ./outputs/transformer/office-home/seed2020 \
    --clip_classnames ./data/office-home/classname.txt \
    --max_epoch 40 --issave
```

Unlike the CNN implementation, the Transformer Office-Home scripts do not automatically append `seed2020` to the output path; it is specified explicitly above.

## 6. Office-Home: All 12 Transfer Tasks

| Source domain | Transfer tasks      |
| ------------- | ------------------- |
| Art           | `a2c`, `a2p`, `a2r` |
| Clipart       | `c2a`, `c2p`, `c2r` |
| Product       | `p2a`, `p2c`, `p2r` |
| Real World    | `r2a`, `r2c`, `r2p` |

The source pretraining scripts copy the source checkpoints to the other tasks with the same source domain. Starting from empty output directories, only four source-model training runs are required per architecture, followed by twelve independent target adaptation runs. The batch scripts skip complete source checkpoint sets.

The archive already includes all four shell scripts in their respective experiment directories. Their original `ROOT` definitions resolve to the script directories, but the Python commands and default data paths are relative to the project root. **Replace the contents of the four existing shell scripts with the versions below** (only the `ROOT` resolution is corrected). No Python files need to be changed.

### 6.1. CNN source pretraining

`office-home/run_officehome_cnn_pretrain.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-2020}"
DATA_DIR="${DATA_DIR:-$ROOT/data/office-home}"
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/cnn/office-home}"
TASKS=(a2c a2p a2r c2a c2p c2r p2a p2c p2r r2a r2c r2p)

for task in "${TASKS[@]}"; do
    task_dir="$OUT_DIR/seed${SEED}/$task"
    if [[ -s "$task_dir/source_F.pt" && -s "$task_dir/source_C.pt" ]]; then
        echo "Skip $task: source checkpoints already exist"
        continue
    fi
    if [[ -e "$task_dir/source_F.pt" || -e "$task_dir/source_C.pt" ]]; then
        echo "Incomplete source checkpoints in $task_dir; restore or remove the incomplete pair before retrying" >&2
        exit 1
    fi
    echo "Source pretraining: $task"
    python -u office-home/train_src.py \
        --gpu_id "$GPU_ID" --dset "$task" --seed "$SEED" \
        --data_dir "$DATA_DIR" --output "$OUT_DIR"
done

for task in "${TASKS[@]}"; do
    task_dir="$OUT_DIR/seed${SEED}/$task"
    for part in F C; do
        test -s "$task_dir/source_${part}.pt"
    done
done
echo "All 12 source checkpoint sets are ready."
```

### 6.2. CNN target adaptation

`office-home/run_officehome_cnn_adapt.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-2020}"
DATA_DIR="${DATA_DIR:-$ROOT/data/office-home}"
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/cnn/office-home}"
TASKS=(a2c a2p a2r c2a c2p c2r p2a p2c p2r r2a r2c r2p)

for task in "${TASKS[@]}"; do
    task_dir="$OUT_DIR/seed${SEED}/$task"
    for part in F C; do
        test -s "$task_dir/source_${part}.pt" || { echo "Missing source checkpoint for $task: $part" >&2; exit 1; }
    done
    echo "Target adaptation: $task"
    python -u office-home/nerd.py \
        --gpu_id "$GPU_ID" --dset "$task" --seed "$SEED" \
        --data_dir "$DATA_DIR" --output "$OUT_DIR" \
        --clip_classnames "$DATA_DIR/classname.txt" \
        --max_epoch 40 --issave 2>&1 | tee "$task_dir/train.log"
done
```

### 6.3. Transformer source pretraining

`transformer/office-home/run_officehome_transformer_pretrain.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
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
```

### 6.4. Transformer target adaptation

`transformer/office-home/run_officehome_transformer_adapt.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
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
```

### 6.5. Run all tasks

From the `nerd/` project root, after replacing the scripts above:

```bash
conda activate nerd
bash office-home/run_officehome_cnn_pretrain.sh
bash office-home/run_officehome_cnn_adapt.sh
```

```bash
conda activate nerd-transformer
bash transformer/office-home/run_officehome_transformer_pretrain.sh
bash transformer/office-home/run_officehome_transformer_adapt.sh
```

The scripts support `GPU_ID`, `SEED`, `DATA_DIR` and `OUT_DIR` environment-variable overrides. The Transformer pretraining script additionally supports `PRETRAINED_PATH`. For example:

```bash
GPU_ID=0 SEED=2020 bash office-home/run_officehome_cnn_pretrain.sh
GPU_ID=0 SEED=2020 bash office-home/run_officehome_cnn_adapt.sh
```

Use the same seed and output directory for pretraining and adaptation. With the corrected shell scripts, defaults are resolved from the project root. When overriding paths, absolute paths are recommended.

## 7. Training Logs and Checkpoints

The adaptation progress bar reports `Lcon` and `Lpl`. The epoch summaries also report target mean-class and overall accuracy. `Lcon` contains the supervised and weighted neighborhood components, while `Lpl` is the prototype compactness loss.

| Experiment               | Source checkpoints                                        | Target checkpoints                          |
| ------------------------ | --------------------------------------------------------- | ------------------------------------------- |
| CNN VisDA                | `base_F.pt`, `base_B.pt`, `base_C.pt` (adaptation inputs) | `target_F.pt`, `target_B.pt`, `target_C.pt` |
| CNN Office-Home          | `source_F.pt`, `source_C.pt`                              | `target_F.pt`, `target_C.pt`                |
| Transformer VisDA / RSUT | `<prefix>_F.pt`, `<prefix>_B.pt`, `<prefix>_C.pt`         | `target_F.pt`, `target_B.pt`, `target_C.pt` |
| Transformer Office-Home  | `source_F.pt`, `source_B.pt`, `source_C.pt`               | `target_F.pt`, `target_B.pt`, `target_C.pt` |

Office-Home batch adaptation saves console logs as `train.log` inside each task directory. Source checkpoints are preserved; adaptation saves separate `target_*.pt` files when saving is enabled.

The commands use the supplied training entry points and their default hyperparameters except where explicitly specified. Exact results depend on the dataset splits, source checkpoints, dependency versions and hardware. The original Python files have not been modified; the instructions and shell syntax have been checked statically, not by end-to-end GPU execution.
