# Installation (`pilot` environment)

Both demos run in one `pilot` environment. The commands below assume Linux x86-64, an NVIDIA GPU, the CUDA 12.4 toolkit (including `nvcc`) and conda.

## 1. Clone repositories

```bash
git clone https://github.com/nudt-sawlab/PiLoT.git
cd PiLoT

git clone https://github.com/DekuLiuTesla/CityGaussian.git third_party/CityGaussian
```

## 2. Create the environment

Run these commands from the PiLoT repository root.

```bash
conda create -n pilot python=3.10 pip -y
conda activate pilot
python -m pip install "setuptools<81" wheel ninja "numpy<2"
python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
```

## 3. Install the renderers

CityGaussian's requirements include the two-output Gaussian rasterizer used by Feicuiwan. Keep the pinned version so that PiLoT receives color and radii.

```bash
python -m pip install --no-build-isolation -r third_party/CityGaussian/requirements.txt
python -m pip install --no-build-isolation -r third_party/CityGaussian/requirements/CityGS.txt
```

## 4. Install PiLoT and the precompiled pose optimizer

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./DirectAbsoluteCostCuda
```

The installer selects a binary by CPython version. The 3.8 and 3.10 binaries link against CUDA 12. The 3.9 binary requires CUDA 11 and a compatible PyTorch build. Use the Python 3.10 environment above for CUDA 12.4.

## 5. Download data

From the PiLoT repo root:

```bash
pip install huggingface_hub
./scripts/download_data_demo.sh
```

Layout: [data_demo/README.md](../data_demo/README.md).

## Verify

```bash
conda activate pilot
python -c "import torch, direct_abs_cost_cuda; print('ok', torch.__version__)"
```
