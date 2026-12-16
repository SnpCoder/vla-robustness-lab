# Source this file before running training or evaluation:
#   source scripts/env.sh
export CONDA_PREFIX="/home/xianchangdeng/anaconda3/envs/lerobot"
export PATH="$CONDA_PREFIX/bin:$PATH"
_SP="$CONDA_PREFIX/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$_SP/nvidia/cu13/lib:$_SP/torch/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

export https_proxy=http://127.0.0.1:7890
export http_proxy=http://127.0.0.1:7890
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
