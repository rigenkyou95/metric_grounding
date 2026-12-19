#!/bin/sh
# Build E:/venvs/mg-ff3d for the Zp pre-check (MapAnything Apache, D-A30.4). Pip cache on E:.
# mg-repro and mg-fm are not touched.
set -e
export PIP_CACHE_DIR=E:/venvs/pip-cache
REPO=E:/research/metric_grounding
MA_COMMIT=b9e220cd778b8559e8a868a553bc6890e684ae94      # facebookresearch/map-anything main, v1.1.4
HF_REV=00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a          # facebook/map-anything-apache
HF_SHA=fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201
py -3.10 -m venv E:/venvs/mg-ff3d
P=E:/venvs/mg-ff3d/Scripts/python.exe
$P -m pip install --upgrade pip==25.3
$P -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
$P -m pip install "mapanything @ git+https://github.com/facebookresearch/map-anything.git@$MA_COMMIT"
$P -m pip install numpy==2.2.6 scipy==1.15.3 scikit-learn PyYAML==6.0.4 pytest==9.2.0 pandas
# Weights: pinned HF revision, local dir under the git-ignored weights/ folder
$P -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/map-anything-apache', revision='$HF_REV', local_dir='$REPO/weights/mapanything_apache')"
$P - <<EOF
import hashlib, pathlib
p = pathlib.Path("$REPO/weights/mapanything_apache/model.safetensors")
h = hashlib.sha256()
with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
assert h.hexdigest() == "$HF_SHA", h.hexdigest()
print("weights sha256 ok", p.stat().st_size)
EOF
# dinov2 hub code (code only, no DINOv2 weights): pinned commit in a project-local torch hub dir
HUB=$REPO/weights/torch_hub
mkdir -p $HUB
if [ ! -d $HUB/facebookresearch_dinov2_main ]; then
  git clone https://github.com/facebookresearch/dinov2.git $HUB/facebookresearch_dinov2_main
fi
git -C $HUB/facebookresearch_dinov2_main rev-parse HEAD > $HUB/dinov2_commit.txt
$P -m pip freeze > $REPO/docs/envs/mg-ff3d.freeze.txt
$P -c "import torch,torchvision,cv2,numpy,mapanything,uniception; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), cv2.__version__, numpy.__version__)"
echo "all done"
