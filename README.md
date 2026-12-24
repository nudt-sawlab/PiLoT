# PiLoT: Neural Pixel-to-3D Registration for UAV-based Ego and Target Geo-localization
[![License](https://img.shields.io/badge/license-Saw%20Lab-003399.svg)](LICENSE)

[Website](https://nudt-sawlab.github.io/PiLoT/) | [arXiv](https://arxiv.org/abs/2603.20778) | [PiLoT-data](https://huggingface.co/datasets/choyaa/PiLoT-data) | [UAVD4L-2yr dataset](https://huggingface.co/datasets/choyaa/PiLoT-demo/tree/main/UAVD4L-2yr)

**PiLoT** is a unified framework for UAV ego-localization and target geo-localization from a live frame and a geo-referenced 3D map.

<p align="center">
  <img src="assets/teaser.png" width="95%" alt="PiLoT Overview Teaser">
</p>

> The two demos use **3D Gaussian Splatting** maps and share the `pilot` conda environment. The renderer used for the paper is not included.

## 📌 TODO

- [x] Inference code (3DGS rendering backend)
- [x] Demo data & pretrained model
- [x] Training data
- [x] Training code (train branch)
- [x] Improved pose refiner with spatio-temporal constraints (more robust)

## Agent Quick Start

Using an AI coding assistant (Cursor, Claude Code, Codex, etc.)? Open this repo and try:

| Goal | Prompt | Guide |
|------|--------|-------|
| **Install** | *"Read AGENTS.md and install PiLoT"* | [AGENTS.md](AGENTS.md) |
| **Run SMBU demo** | *"Download data and run SMBU seq2 with visualization"* | [AGENTS.md](AGENTS.md) · [docs/demos/smbu.md](docs/demos/smbu.md) |
| **Run Feicuiwan demo** | *"Run the Feicuiwan 3DGS demo"* | [AGENTS.md](AGENTS.md) · [docs/demos/feicuiwan.md](docs/demos/feicuiwan.md) |
| **Own data** | *"Read docs/custom_data.md and help me prepare my sequence"* | [docs/custom_data.md](docs/custom_data.md) |
| **Custom renderer** | *"Read docs/render_backends.md and add a Blender renderer"* | [docs/render_backends.md](docs/render_backends.md) |

## Two demo cases (same env, same entry point)

| Case | Scene | Renderer | Coordinates | Data |
|------|-------|----------|-------------|------|
| **1. SMBU** | Campus UAV seq2 | CityGaussian checkpoint | normalized `x y z` | `data_demo/` |
| **2. Feicuiwan** | Jadebay partial area | vanilla 3DGS PLY | ECEF `lon lat alt` | `data_demo/` |

```
PiLoT (main.py + learned optimizer)
    ├── citygs  → SMBU          configs/demos/smbu_seq2.yaml
    └── 3dgs    → Feicuiwan     configs/demos/feicuiwan.yaml
```

Details: [docs/coordinate_systems.md](docs/coordinate_systems.md)

## Installation

Full steps: **[docs/install.md](docs/install.md)**

The commands below use Python 3.10 and the CUDA 12.4 toolkit on Linux x86-64.

```bash
git clone https://github.com/nudt-sawlab/PiLoT.git && cd PiLoT
git clone https://github.com/DekuLiuTesla/CityGaussian.git third_party/CityGaussian

conda create -n pilot python=3.10 pip -y
conda activate pilot
python -m pip install "setuptools<81" wheel ninja "numpy<2"
python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --no-build-isolation -r third_party/CityGaussian/requirements.txt
python -m pip install --no-build-isolation -r third_party/CityGaussian/requirements/CityGS.txt
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./DirectAbsoluteCostCuda
```

## Download data

Run the following commands from the repository root to download [PiLoT-demo](https://huggingface.co/datasets/choyaa/PiLoT-demo).

```bash
pip install huggingface_hub
./scripts/download_data_demo.sh              # all (~13.5 GB)
# ./scripts/download_data_demo.sh smbu       # SMBU only (~9 GB)
# ./scripts/download_data_demo.sh feicuiwan  # Feicuiwan only (~4.6 GB)
```

The files are saved in `./data_demo/`. Details: [data_demo/README.md](data_demo/README.md).

[**UAVD4L-2yr**](https://huggingface.co/datasets/choyaa/PiLoT-demo/tree/main/UAVD4L-2yr) is available separately on Hugging Face. It includes 9,000 frames from 10 drone flights, recalibrated camera poses, DJI telemetry, and target annotations. [Compare drone images with 3D map renderings](https://huggingface.co/spaces/choyaa/UAVD4L-2yr-Query-Ref).

## Run

```bash
conda activate pilot
```

### Case 1: SMBU

```bash
./scripts/run_smbu_seq2.sh
./scripts/run_smbu_seq2.sh --viz          # save renders + video
```

More: [docs/demos/smbu.md](docs/demos/smbu.md)

### Case 2: Feicuiwan

```bash
./scripts/run_feicuiwan.sh
./scripts/run_feicuiwan.sh 3dgs_test --viz
```

More: [docs/demos/feicuiwan.md](docs/demos/feicuiwan.md)

### Direct Python

```bash
python main.py -c configs/demos/smbu_seq2.yaml
python main.py -c configs/demos/feicuiwan.yaml --name 3dgs_test
```

Outputs: `outputs/<output_name>.txt` (+ images with `--viz`).

## Your own data

Prepare query images, a pose file, and a 3D map that matches one of the render backends. Copy a demo config and point paths at your sequence.

Full checklist: **[docs/custom_data.md](docs/custom_data.md)**

Minimal layout:

```
data_demo/query/images/<seq>/   # 0_0.png, 1_0.png, ...
data_demo/query/poses/<seq>.txt
data_demo/<your_map>/           # CityGaussian ckpt or 3DGS PLY
```

```bash
python main.py -c configs/demos/my_seq.yaml --name <seq>
```

## Pluggable render backends

The render worker in `main.py` is backend-agnostic: it only needs `(color, depth)` per pose. The two built-in backends are `citygs` and `3dgs`. You can add **Blender**, **Unreal**, mesh rasterizers, or other map servers by implementing the same `render(trans, euler)` interface.

How to extend: **[docs/render_backends.md](docs/render_backends.md)**

## Pose file formats

| Case | Columns |
|------|---------|
| SMBU | `image_name x y z pitch roll yaw` |
| Feicuiwan | `image_name lon lat alt roll pitch yaw` |

## Configuration

- Official demos: `configs/demos/`
- Legacy / internal: `configs/legacy/`
- Paths support env vars: `${CITYGAUSSIAN_ROOT:-third_party/CityGaussian}`, `${SMBU_MODEL_DIR:-data_demo/smbu_model}`

| Key | SMBU | Feicuiwan |
|-----|------|-----------|
| `render_config.type` | `citygs` | `3dgs` |
| `coordinate_system` | `normalized` | `ecef` |
| `trust_prior_sequential` | `false` (7×7 yaw/pitch seeds) | `false` |

## Project layout

```
PiLoT/
├── main.py
├── configs/demos/          # smbu_seq2, feicuiwan
├── scripts/                # run_smbu_seq2.sh, run_feicuiwan.sh
├── data_demo/              # all demo data (download from Hugging Face)
├── third_party/CityGaussian/
├── pixloc/                 # localization core
└── docs/                   # install, custom data, render backends, demos
```

## Citation

```bibtex
@inproceedings{cheng2026pilot,
  title={PiLoT: Neural Pixel-to-3D Registration for UAV-based Ego and Target Geo-localization},
  author={Cheng, Xiaoya and Wang, Long and Liu, Yan and Liu, Xinyi and Tan, Hanlin and Liu, Yu and Zhang, Maojun and Yan, Shen},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}
```

## Acknowledgments

Data sources and platform supported by [Google Earth](https://earth.google.com/web/) and [Cesium for Unreal](https://cesium.com/platform/cesium-for-unreal/).
