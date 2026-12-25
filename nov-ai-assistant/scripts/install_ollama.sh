#!/usr/bin/env bash
# =====================================================================
#  install_ollama.sh  -  Phase 2: install Ollama and download the models
#
#  Run on the Azure VM:   bash scripts/install_ollama.sh
#  Needs sudo. Safe to run more than once.
# =====================================================================
set -euo pipefail

CHAT_MODEL="${CHAT_MODEL:-qwen3:1.7b}"
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"

echo "== 1. Check the NVIDIA driver first =="
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
  echo "WARNING: nvidia-smi does not work yet."
  echo "Install the driver first (recommended - signed, works with Secure Boot):"
  echo "    sudo apt update && sudo apt install -y ubuntu-drivers-common"
  echo "    sudo ubuntu-drivers install"
  echo "    sudo reboot"
  echo "Without a driver Ollama will fall back to the (much slower) CPU."
  read -r -p "Continue anyway? [y/N] " ans || true
  [[ "${ans:-N}" =~ ^[Yy]$ ]] || exit 1
fi

echo
echo "== 2. Install helper tools =="
# zstd   - the current Ollama installer needs it to unpack its download
# pciutils (lspci), curl, python3-venv - used by our other scripts
sudo apt-get update -y
sudo apt-get install -y zstd curl pciutils python3-venv python3-pip

echo
echo "== 3. Install Ollama (official installer from ollama.com) =="
if command -v ollama >/dev/null 2>&1; then
  echo "Ollama already installed: $(ollama --version 2>&1 | tail -1)"
else
  # This is the official Linux install command. It installs the 'ollama'
  # program and creates a systemd service called 'ollama'.
  curl -fsSL https://ollama.com/install.sh | sh
fi

echo
echo "== 4. Start Ollama and start it automatically after reboot =="
sudo systemctl enable --now ollama
sleep 2
systemctl --no-pager --lines=0 status ollama || true

echo
echo "== 5. Security check: Ollama must listen on 127.0.0.1 only =="
ss -ltn | grep ':11434 ' || echo "(port 11434 not open yet - it may still be starting)"
if ss -ltn | grep ':11434 ' | grep -qv -e '127.0.0.1' -e '\[::1\]'; then
  echo "DANGER: Ollama is listening on a public address. Remove OLLAMA_HOST=0.0.0.0 from"
  echo "        'sudo systemctl edit ollama' and run 'sudo systemctl restart ollama'."
  exit 1
fi
echo "OK - Ollama is private to this VM."

echo
echo "== 6. Download the AI models (this needs internet; ~1.4 GB + ~0.3 GB) =="
for M in "$CHAT_MODEL" "$EMBED_MODEL"; do
  for attempt in 1 2 3; do
    if ollama pull "$M"; then break; fi
    echo "Download of $M failed (attempt $attempt/3). Retrying in 5 seconds..."
    sleep 5
    [ "$attempt" -eq 3 ] && { echo "Could not download $M. Check internet/DNS: curl -I https://ollama.com"; exit 1; }
  done
done
ollama list

echo
echo "== Done! Try the model in the terminal: =="
echo "    ollama run $CHAT_MODEL \"Explain what a GPU is in two sentences.\""
echo "Then check it ran on the GPU:"
echo "    ollama ps          # PROCESSOR column should say 100% GPU"
