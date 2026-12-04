#!/usr/bin/env bash
# 在 WSL2 Ubuntu 裡執行：bash ~/projects/paper-radar/scripts/setup/check_env.sh
# 只做檢查，不修改任何東西。每項失敗不會中斷，最後印出摘要。
export PATH="$HOME/.local/bin:$PATH"
fail=0
step() { echo; echo "===== $1 ====="; }
run() { "$@" || { echo "!! 失敗：$*"; fail=1; }; }

step "OS / kernel"
run grep PRETTY /etc/os-release
run uname -r

step "GPU（WSL 內 nvidia-smi）"
run nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv

step "Docker"
run docker version --format 'client {{.Client.Version}} / server {{.Server.Version}}'
run docker compose version

step "Docker GPU passthrough"
run docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi -L

step "uv"
run uv --version

step "PyTorch + CUDA（暫時環境，不影響專案）"
run uv run --no-project --python 3.11 --with torch --index https://download.pytorch.org/whl/cu128 \
  python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0)); x=torch.randn(1024,1024,device='cuda'); print('matmul ok', (x@x).sum().item() is not None)"

echo
if [ "$fail" -eq 0 ]; then echo "全部通過"; else echo "有項目失敗，請檢查上方輸出"; fi
