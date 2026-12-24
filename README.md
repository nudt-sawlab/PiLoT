# PiLoT-Train

Training code for PiLoT.

## Requirements

- Linux with NVIDIA GPU (CUDA)
- Conda 

## Installation (conda, env name: `pilot-train`)

```bash
git clone --branch train --single-branch https://github.com/nudt-sawlab/PiLoT.git PiLoT-Train
cd PiLoT-Train
conda env create -f environment.yml
conda activate pilot-train
```

## Dataset layout

Point `dataset_dir` in the train config to your dataset root. Expected structure:

```
<dataset_dir>/
  Train/
  Validation/
  ...
```

Download from [Hugging Face](https://huggingface.co/datasets/choyaa/PiLoT-data) (`choyaa/PiLoT-data`):

```bash
hf auth login
hf download choyaa/PiLoT-data --repo-type dataset --local-dir /path/to/your/dataset
```

This creates `/path/to/your/dataset/Train/` and `/path/to/your/dataset/Validation/`. To download only one split:

```bash
hf download choyaa/PiLoT-data --repo-type dataset --include "Train/**" --local-dir /path/to/your/dataset
hf download choyaa/PiLoT-data --repo-type dataset --include "Validation/**" --local-dir /path/to/your/dataset
```

Extract each trajectory archive into its split directory before training. For example, from the dataset root run

```bash
unzip Train/England_seq1@200@30_50.zip -d Train/
```

## Training configuration

The configuration files live in `configs/train/` in the code repository.

| File | Purpose |
|------|---------|
| `train_Aero_seq_pilot_fusion_crop_512.yaml` | **Template** with `${work_dir}` and `/path/to/your/dataset` |
| `train_Aero_seq_pilot_fusion_crop_512.local.yaml` | **Local** config with machine-specific paths (gitignored) |

From the repository root, copy the template and edit the local configuration.

```bash
cp configs/train/train_Aero_seq_pilot_fusion_crop_512.yaml \
   configs/train/train_Aero_seq_pilot_fusion_crop_512.local.yaml
```

Then edit `save_dir`, `dataset_dir`, and `device.gpu_ids` in the `.local.yaml` file.

```yaml
save_dir: ${work_dir}/workspace/train_Aero_seq_pilot_fusion
data:
  dataset_dir: /path/to/your/dataset
device:
  gpu_ids: [0, 1, 2, 3, 4, 5, 6, 7]
```

## Run training

Run this command from the repository root after editing your local configuration.

```bash
python run.py +train=train_Aero_seq_pilot_fusion_crop_512.local
```

Logs and checkpoints are written under `save_dir` (default: `workspace/train_Aero_seq_pilot_fusion/` relative to `work_dir`).

## TensorBoard

```bash
tensorboard --logdir=workspace/train_Aero_seq_pilot_fusion --port 8123
```

