#!/bin/sh
# Build E:/venvs/mg-dimed for E2-0 (DIMED / MoGe official evaluation). Pip cache on E:.
set -e
export PIP_CACHE_DIR=E:/venvs/pip-cache
py -3.10 -m venv E:/venvs/mg-dimed
P=E:/venvs/mg-dimed/Scripts/python.exe
$P -m pip install --upgrade pip==25.3
$P -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
$P -m pip install numpy==2.2.6 opencv-python-headless==4.11.0.86 scipy==1.15.3 pillow==12.3.0 click==8.5.1 tqdm \
  matplotlib==3.10.9 trimesh==5.2.2 huggingface-hub==0.34.4 safetensors==0.8.0 einops==0.8.1 timm==1.0.19 requests \
  PyYAML==6.0.4 pytest==9.2.0 wandb==0.21.1 pillow_heif==1.8.1 \
  "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" \
  "pipeline @ git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4"
$P -m pip freeze > E:/venvs/mg-dimed.freeze.txt
$P -c "import torch,torchvision,cv2,numpy,utils3d_moge,pipeline; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), cv2.__version__, numpy.__version__)"
echo "all done"
# 2026-12-11: wandb==0.21.1 and pillow_heif==1.8.1 added after the first build (UniDepth utils and depth_pro/__init__ import them)
