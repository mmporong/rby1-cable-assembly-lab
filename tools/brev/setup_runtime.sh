#!/usr/bin/env bash
# Prepare a dedicated Crusoe L40S VM for Isaac Sim 5.1.0 / Isaac Lab 2.3.0.
# Usage on the VM: setup_runtime.sh driver   (then reboot)
#                  setup_runtime.sh install  (needs $RT/runtime-104721a uploaded)
# Steps follow docs/brev-run.md at rby1-assembly-lab@104721a. Never run on a shared server.
set -euo pipefail

RT="${RT:-/home/ubuntu/workspace/rby1-runtime}"
LAB_COMMIT=3c6e67bb5c7ada942a6d1884ab69338f57596f77
DRIVER=nvidia-driver-580

driver() {
  sudo apt-get update -qq
  mapfile -t held < <(apt-mark showhold | grep -E '^(lib)?nvidia|cuda' || true)
  if [ "${#held[@]}" -gt 0 ]; then sudo apt-mark unhold "${held[@]}" >/dev/null; fi
  mapfile -t old < <(dpkg -l | awk '$1 ~ /^[ih]i$/ && $2 ~ /565/ {print $2}')
  echo "purge: ${old[*]:-none}"
  if [ "${#old[@]}" -gt 0 ]; then
    sudo DEBIAN_FRONTEND=noninteractive apt-get purge -y -qq "${old[@]}"
  fi
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$DRIVER" libglu1-mesa
  dkms status | grep -i nvidia || true
  dpkg -l | awk '$2 ~ /^nvidia-driver/ {print $1,$2,$3}'
}

install_runtime() {
  test -f "$RT/runtime-104721a/configs/runtime.json"
  cd "$RT"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  python3 -m pip --version >/dev/null 2>&1 || sudo apt-get install -y -qq python3-pip
  python3 -m pip install -q --user uv
  export PATH="$HOME/.local/bin:$PATH"
  uv venv --python 3.11 --seed .venv-isaac
  # shellcheck disable=SC1091
  source .venv-isaac/bin/activate
  local constraints="$RT/runtime-104721a/configs/isaac-compat-constraints.txt"
  python -m pip install -q --upgrade pip
  python -m pip install -q -c "$constraints" setuptools wheel
  python -m pip install -q 'torch==2.7.0' 'torchvision==0.22.0' --index-url https://download.pytorch.org/whl/cu128
  python -m pip install -q -c "$constraints" 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
  python -m pip install -q --no-build-isolation 'flatdict==4.0.1'
  mkdir -p upstream
  git clone -q --depth 1 --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git upstream/IsaacLab
  test "$(git -C upstream/IsaacLab rev-parse HEAD)" = "$LAB_COMMIT"
  python -m pip install -q -c "$constraints" \
    -e upstream/IsaacLab/source/isaaclab \
    -e upstream/IsaacLab/source/isaaclab_assets \
    -e upstream/IsaacLab/source/isaaclab_tasks \
    -e 'upstream/IsaacLab/source/isaaclab_rl[rsl_rl]' \
    -e "$RT/runtime-104721a" 'rsl-rl-lib==3.0.1' 'torch==2.7.0' 'torchvision==0.22.0' imageio-ffmpeg
  python -m pip check
  python -c "import torch, numpy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__)"
  date -u +%FT%TZ > "$RT/install-complete-utc.txt"
}

case "${1:-}" in
  driver) driver ;;
  install) install_runtime ;;
  *) echo "usage: $0 driver|install" >&2; exit 2 ;;
esac
