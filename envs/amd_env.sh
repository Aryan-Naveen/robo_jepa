# Source this to run robo_jepa on the AMD (MI325X, ROCm) cluster:  source envs/amd_env.sh
#   ~/.venv/rj            Python 3.11, torch 2.11.0+rocm7.1, the pinned deps of experiments/environment-cu128.yml
#   ~/.local/opt/mesa     Mesa llvmpipe (conda-forge): the GPU nodes have no libEGL/libGL, so MuJoCo renders in software
RJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HOME/.venv/rj/bin/activate"
MESA="$HOME/.local/opt/mesa"
export LD_LIBRARY_PATH="$MESA/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_DIRS="$MESA/share/glvnd/egl_vendor.d"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache_$USER}"
export MIOPEN_USER_DB_PATH="${MIOPEN_USER_DB_PATH:-/tmp/miopen_$USER}" MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_CUSTOM_CACHE_DIR:-/tmp/miopen_$USER}"
mkdir -p "$TRITON_CACHE_DIR" "$MIOPEN_USER_DB_PATH"
cd "$RJ_ROOT"
# Site settings that stay out of the repo, e.g. `export SBATCH_WCKEY=...` where Slurm requires a wckey (untracked)
[ -f "$RJ_ROOT/envs/local.sh" ] && source "$RJ_ROOT/envs/local.sh"
# Encoder architecture from a local clone of facebookresearch/vjepa2 (parallel jobs would otherwise each hit GitHub)
[ -d "$HOME/.local/opt/vjepa2" ] && export VJEPA2_HUB_REPO="$HOME/.local/opt/vjepa2"
# Without this Mesa lists the node's 8 MI325X DRM devices first (no radeonsi driver here) and EGL init fails;
# with it there is exactly one EGL device, the software one, at index 0 (what CUDA_VISIBLE_DEVICES=0 selects).
export LIBGL_ALWAYS_SOFTWARE=1
