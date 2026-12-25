#!/usr/bin/env bash
# =====================================================================
#  check_gpu.sh  -  Phase 1: "Is my Azure GPU VM ready for AI?"
#
#  Run on the Azure VM:   bash scripts/check_gpu.sh
#  It only READS information. It changes nothing on the VM.
# =====================================================================

CHAT_MODEL="${CHAT_MODEL:-qwen3:1.7b}"
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"
OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; BLUE='\033[1;34m'; NC='\033[0m'
ok()    { echo -e "  ${GREEN}[OK]${NC}   $*"; }
bad()   { echo -e "  ${RED}[FAIL]${NC} $*"; FAILS=$((FAILS+1)); }
warn()  { echo -e "  ${YELLOW}[WARN]${NC} $*"; }
step()  { echo; echo -e "${BLUE}== $* ==${NC}"; }
FAILS=0

# ---------------------------------------------------------------------
step "1. Operating system"
# Purpose: this project is tested on Ubuntu 22.04 LTS.
if [ -f /etc/os-release ]; then
  . /etc/os-release
  echo "  $PRETTY_NAME  (kernel $(uname -r))"
  [ "$VERSION_ID" = "22.04" ] && ok "Ubuntu 22.04" || warn "Expected Ubuntu 22.04, found $VERSION_ID - it may still work."
else
  bad "Cannot read /etc/os-release - is this Linux?"
fi

# ---------------------------------------------------------------------
step "2. Is there an NVIDIA GPU attached to the VM? (hardware)"
# Purpose: prove Azure gave us a GPU, even before any driver is installed.
if command -v lspci >/dev/null 2>&1; then
  GPU_PCI=$(lspci | grep -i nvidia)
  if [ -n "$GPU_PCI" ]; then
    ok "GPU hardware found:"; echo "        $GPU_PCI"
  else
    bad "No NVIDIA device on the PCI bus. Check the VM size is a GPU size (e.g. Standard_NC4as_T4_v3)."
  fi
else
  warn "lspci not installed (sudo apt install -y pciutils) - skipping hardware check."
fi

# ---------------------------------------------------------------------
step "3. NVIDIA driver + nvidia-smi"
# Purpose: the driver lets Linux (and Ollama) talk to the GPU.
#          You do NOT need the CUDA Toolkit - Ollama ships its own CUDA libraries.
if command -v nvidia-smi >/dev/null 2>&1; then
  if nvidia-smi >/dev/null 2>&1; then
    ok "nvidia-smi works. Full output:"
    nvidia-smi | sed 's/^/        /'
    echo
    echo "  GPU summary:"
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu \
               --format=csv | sed 's/^/        /'
  else
    bad "nvidia-smi is installed but failed:"
    nvidia-smi 2>&1 | head -5 | sed 's/^/        /'
    echo "        Common cause on Azure: Secure Boot blocks an unsigned driver (see step 4),"
    echo "        or the VM needs a reboot after installing the driver: sudo reboot"
  fi
else
  bad "nvidia-smi not found - the NVIDIA driver is not installed."
  echo "        Fix:  sudo apt update && sudo apt install -y ubuntu-drivers-common"
  echo "              sudo ubuntu-drivers install"
  echo "              sudo reboot"
fi

# ---------------------------------------------------------------------
step "4. Secure Boot (Azure 'Trusted Launch')"
# Purpose: with Secure Boot ON, only signed kernel drivers can load.
if command -v mokutil >/dev/null 2>&1; then
  SB=$(mokutil --sb-state 2>/dev/null)
  echo "  $SB"
  if echo "$SB" | grep -qi enabled; then
    warn "Secure Boot is ON. Use Ubuntu's signed driver (sudo ubuntu-drivers install)."
    echo "        If nvidia-smi still fails, disable Secure Boot: Azure Portal > VM > Configuration > Security type."
  fi
else
  echo "  mokutil not installed - skipping (fine if nvidia-smi works)."
fi

# ---------------------------------------------------------------------
step "5. Ollama (the AI runtime)"
if command -v ollama >/dev/null 2>&1; then
  ok "Ollama installed: $(ollama --version 2>&1 | tail -1)"
  if systemctl is-active --quiet ollama 2>/dev/null; then
    ok "ollama service is running (systemd)"
  else
    bad "ollama service is not running. Fix: sudo systemctl enable --now ollama"
  fi
  if curl -fsS "$OLLAMA_URL/api/version" >/dev/null 2>&1; then
    ok "Ollama API answers at $OLLAMA_URL ($(curl -fsS "$OLLAMA_URL/api/version"))"
  else
    bad "Ollama API not reachable at $OLLAMA_URL"
  fi
  # Security: port 11434 must listen on 127.0.0.1 only, never 0.0.0.0
  LISTEN=$(ss -ltn 2>/dev/null | grep ':11434 ' | awk '{print $4}')
  if [ -n "$LISTEN" ]; then
    case "$LISTEN" in
      127.0.0.1:*|"[::1]":*) ok "Ollama listens on $LISTEN (localhost only - good)";;
      *) bad "Ollama listens on $LISTEN - this is reachable from outside! Remove OLLAMA_HOST=0.0.0.0 and restart.";;
    esac
  fi
else
  bad "Ollama not installed. Run:  bash scripts/install_ollama.sh"
fi

# ---------------------------------------------------------------------
step "6. AI models downloaded?"
if command -v ollama >/dev/null 2>&1; then
  ollama list 2>/dev/null | sed 's/^/        /'
  for M in "$CHAT_MODEL" "$EMBED_MODEL"; do
    if ollama list 2>/dev/null | awk '{print $1}' | grep -qx -e "$M" -e "$M:latest"; then
      ok "$M is downloaded"
    else
      bad "$M missing. Fix: ollama pull $M"
    fi
  done
fi

# ---------------------------------------------------------------------
step "7. Can the model answer? Does it use the GPU?"
# Purpose: one tiny real request, then 'ollama ps' shows CPU or GPU.
if command -v ollama >/dev/null 2>&1 && curl -fsS "$OLLAMA_URL/api/version" >/dev/null 2>&1; then
  echo "  Asking $CHAT_MODEL: 'Reply with one short sentence: what is a GPU?' ..."
  RESP=$(curl -fsS "$OLLAMA_URL/api/generate" \
    -d "{\"model\":\"$CHAT_MODEL\",\"prompt\":\"Reply with one short sentence: what is a GPU?\",\"stream\":false,\"think\":false}" 2>&1)
  if echo "$RESP" | grep -q '"response"'; then
    ANSWER=$(echo "$RESP" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d["response"].strip())' 2>/dev/null)
    SPEED=$(echo "$RESP" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(round(d["eval_count"]/(d["eval_duration"]/1e9),1))' 2>/dev/null)
    ok "Model answered: $ANSWER"
    [ -n "$SPEED" ] && echo "        Measured speed: $SPEED tokens/second"
    echo
    echo "  ollama ps  (look at the PROCESSOR column: '100% GPU' is what we want)"
    ollama ps | sed 's/^/        /'
    if ollama ps | grep -q "GPU"; then ok "Model is running on the GPU"; else warn "Model is NOT on the GPU - check steps 3 and 4."; fi
  else
    bad "Model did not answer: $RESP"
  fi
fi

# ---------------------------------------------------------------------
echo
if [ "$FAILS" -eq 0 ]; then
  echo -e "${GREEN}All checks passed - your GPU VM is ready for Nov AI Assistant!${NC}"
else
  echo -e "${RED}$FAILS check(s) failed. Fix them top-to-bottom, then run this script again.${NC}"
fi
exit "$FAILS"
