#!/usr/bin/env bash
# =====================================================================
#  start_app.sh  -  start Nov AI Assistant on the Azure VM
#
#  Run from the project folder:   bash scripts/start_app.sh
#  Stop it with Ctrl+C.
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")/.."   # go to the project root

# 1. Create the Python virtual environment the first time.
if [ ! -d .venv ]; then
  echo "Creating Python virtual environment (.venv)..."
  python3 -m venv .venv || { echo "Run: sudo apt install -y python3-venv"; exit 1; }
fi
source .venv/bin/activate

# 2. Install / update the Python packages.
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

# 3. Is Ollama running? (The app still starts, but will show a friendly warning.)
if ! curl -fsS http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
  echo "WARNING: Ollama is not answering. Start it with: sudo systemctl start ollama"
fi

# 4. Start Streamlit.
#    --server.address 127.0.0.1  -> only reachable through the SSH tunnel (safest)
#    Set APP_ADDRESS=0.0.0.0 only if you created an NSG rule for trusted IPs.
ADDRESS="${APP_ADDRESS:-127.0.0.1}"
PORT="${APP_PORT:-8501}"
echo
echo "Nov AI Assistant is starting on $ADDRESS:$PORT"
echo "On YOUR laptop run:   ssh -L $PORT:localhost:$PORT azureuser@<VM_PUBLIC_IP>"
echo "Then open:            http://localhost:$PORT"
echo "Stop the app with Ctrl+C (this does NOT stop the VM billing - deallocate the VM after class!)"
echo
streamlit run app.py \
  --server.address "$ADDRESS" \
  --server.port "$PORT" \
  --server.headless true \
  --server.maxUploadSize 20 \
  --browser.gatherUsageStats false 2>&1 | tee -a logs/app.log
