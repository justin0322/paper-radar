#!/usr/bin/env bash
# 在 WSL2 Ubuntu 裡執行一次：bash ~/projects/paper-radar/scripts/setup/install_wsl_tools.sh
# 安裝 Docker Engine、NVIDIA Container Toolkit、uv。過程中會要求輸入你的 sudo 密碼。
# 不安裝 NVIDIA 驅動或 CUDA toolkit：WSL2 直接使用 Windows 端驅動。
set -euo pipefail

echo "==> [1/5] 確認 systemd 已啟用"
if ! grep -qs "systemd=true" /etc/wsl.conf; then
  printf "[boot]\nsystemd=true\n" | sudo tee -a /etc/wsl.conf >/dev/null
  echo "已寫入 /etc/wsl.conf。請在 Windows 執行 'wsl --shutdown' 後重開 Ubuntu，再重跑本腳本。"
  exit 0
fi

echo "==> [2/5] 更新系統套件"
sudo apt-get update
sudo apt-get upgrade -y
sudo apt-get install -y ca-certificates curl gnupg git build-essential

echo "==> [3/5] 安裝 Docker Engine（官方 apt repo）"
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker "$USER"

echo "==> [4/5] 安裝 NVIDIA Container Toolkit"
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

echo "==> [5/5] 安裝 uv"
curl -LsSf https://astral.sh/uv/install.sh | sh

echo
echo "完成。請在 Windows 執行 'wsl --shutdown'，重開 Ubuntu（讓 docker 群組生效），然後執行："
echo "  bash ~/projects/paper-radar/scripts/setup/check_env.sh"
