# 📓 Nov AI Assistant — Build and Run AI on an Azure GPU VM

**VedInc · November batch · GPU Lab**

Nov AI Assistant is a chatbot that runs **entirely on your own Azure GPU virtual machine**.
You ask a question in the browser, a Python app passes it to an open-source AI model,
and the model writes the answer **on the VM's NVIDIA GPU**. You can also upload PDFs and ask
questions about them. The answers show which file and page they came from.

No paid AI APIs. No Docker. No Kubernetes. Just a VM, Python, and an open-source model.

---

## 1. What you will learn

1. **What an AI model is**: a big file of numbers that predicts the next word.
2. **What a GPU does**: thousands of small cores doing maths at the same time.
3. **Why AI models need GPUs**: you will *measure* GPU vs CPU speed yourself.
4. **How a model runs on an Azure GPU VM**: driver → Ollama → model.
5. **How a Python app talks to a model**: plain HTTP requests to a local API.
6. **How to build a chatbot**: a chat UI with streaming answers.
7. **How RAG works**: the chatbot answers from *your* PDFs and shows sources.

---

## 2. Architecture

### Normal chat

```mermaid
flowchart LR
    A["💻 Your browser<br/>localhost:8501"] -- "SSH tunnel<br/>(port 22)" --> B["🐍 Streamlit app<br/>app.py"]
    subgraph VM["☁️ Azure GPU VM (Ubuntu 22.04)"]
        B -- "HTTP POST /api/chat" --> C["🦙 Ollama<br/>127.0.0.1:11434"]
        C --> D["🎮 NVIDIA T4 GPU<br/>runs qwen3:1.7b"]
    end
    D -- "answer, streamed word by word" --> A
```

### Document question answering (RAG)

```mermaid
flowchart LR
    P["📕 PDF upload"] --> X["✂️ pypdf extracts text"]
    X --> CH["Split into chunks<br/>(~900 characters)"]
    CH --> E["🔢 nomic-embed-text<br/>makes embeddings"]
    E --> DB[("🗄️ ChromaDB<br/>data/chroma_db")]
    Q["❓ Question"] --> QE["🔢 embed the question"]
    QE --> S{"Search ChromaDB<br/>for closest chunks"}
    DB --> S
    S -- "good match" --> PR["🧾 Prompt = rules + chunks + question"]
    S -- "no good match" --> NF["🔎 'I could not find this<br/>in the uploaded documents'"]
    PR --> L["🎮 LLM on GPU"]
    L --> ANS["💬 Answer + 📎 file & page sources"]
```

### Technology stack

| Component | Technology | Why |
|---|---|---|
| Cloud | Microsoft Azure | You already know VNets, NSGs and VMs |
| Compute | `Standard_NC4as_T4_v3` (NC-series) | 4 vCPU + 1 × NVIDIA Tesla T4 (16 GB GPU memory) |
| OS | Ubuntu 22.04 LTS | Stable, well supported by NVIDIA and Ollama |
| GPU driver | NVIDIA driver via `ubuntu-drivers` | Signed driver works with Azure Secure Boot |
| AI runtime | [Ollama](https://ollama.com) | Downloads and runs open models, includes its own CUDA libraries |
| LLM | `qwen3:1.7b` | Small (~1.4 GB), fast on a T4, good at explaining |
| Embeddings | `nomic-embed-text` (via Ollama) | Turns text into vectors for search |
| Vector database | ChromaDB 1.5.9 | Stores embeddings on the VM's disk |
| PDF reading | pypdf 7.3.1 | Pure Python, no extra system packages |
| UI | Streamlit 1.65.0 | Web app written in Python |
| HTTP | requests 2.34.2 | Talks to the Ollama API |

> **Why Streamlit 1.65 and not the newest?** Streamlit 1.66+ needs Python 3.11, but Ubuntu 22.04
> ships Python 3.10. All the pinned versions in `requirements.txt` work on Python 3.10.

> **Do I need to install CUDA?** **No.** Ollama ships its own CUDA runtime libraries.
> You only need the **NVIDIA driver** (the thing that makes `nvidia-smi` work).

### Project folders

```
nov-ai-assistant/
├── app.py                  # starts the app, picks the page to show
├── config.py               # every setting (model names, chunk size, ...)
├── requirements.txt        # Python packages (pinned versions)
├── .env.example            # copy to .env to change settings (no secrets needed)
├── .streamlit/config.toml  # Streamlit settings: localhost only, upload limit, colours
├── services/               # the "back end" - no UI code here
│   ├── ollama_service.py   #   talks to Ollama over HTTP (chat, embeddings, status)
│   ├── gpu_service.py      #   reads live GPU numbers from nvidia-smi
│   ├── pdf_service.py      #   checks PDFs, extracts text, makes chunks
│   ├── embedding_service.py#   stores/searches chunks in ChromaDB
│   └── rag_service.py      #   decides: normal chat, document answer, or "not found"
├── components/             # the pages you see
│   ├── sidebar.py          #   top bar + sidebar
│   ├── chat_ui.py          #   chat page
│   ├── document_ui.py      #   documents page
│   ├── gpu_dashboard.py    #   GPU monitor page + speed test
│   ├── about_ui.py         #   about page
│   └── ui_helpers.py       #   shared drawing helpers
├── styles/custom.css       # the VedInc notebook look
├── scripts/
│   ├── check_gpu.sh        # Phase 1: is the VM ready?
│   ├── install_ollama.sh   # Phase 2: install Ollama + download models
│   └── start_app.sh        # start the app
├── tests/                  # automated tests + sample PDFs + a mock server
├── data/uploads/           # uploaded PDFs        (never committed to Git)
├── data/chroma_db/         # the vector database  (never committed to Git)
└── logs/                   # app.log              (never committed to Git)
```

---

## 3. Azure GPU VM prerequisites

This guide **assumes the VM already exists**. Nothing here creates or resizes Azure resources.

| Setting | Recommended value |
|---|---|
| Size | `Standard_NC4as_T4_v3` (or any NC-series size with an NVIDIA GPU) |
| Image | Ubuntu Server 22.04 LTS (Gen2) |
| OS disk | 64 GB or more (models + Python packages) |
| Authentication | SSH public key, user `azureuser` |
| NSG inbound | **Only port 22 (SSH), restricted to your IP address** |
| Security type | Trusted launch is fine (see Secure Boot notes in Troubleshooting) |

> **GPU quota:** new subscriptions often have **0 GPU quota**. If the VM size is greyed out,
> request quota for *Standard NCASv3_T4 Family vCPUs* in **Portal → Quotas** (it can take a while to approve).
> GPU sizes are not available in every region.

### Copy the project to the VM

On **your laptop**, from the folder that contains `nov-ai-assistant`:

```bash
# Pack the project WITHOUT the local virtual environment and data
tar --exclude=.venv --exclude=data/chroma_db/* --exclude=data/uploads/* -czf nov-ai-assistant.tgz nov-ai-assistant

# Copy it to the VM (replace the key path and IP)
scp -i ~/.ssh/your-key.pem nov-ai-assistant.tgz azureuser@VM_PUBLIC_IP:~/
```

(If the project is in a Git repository, you can `git clone` it on the VM instead.)

---

## 4. Step by step on the VM

### Step 1: Connect with SSH

```bash
ssh -i ~/.ssh/your-key.pem azureuser@VM_PUBLIC_IP
```

**Purpose:** open a terminal on the VM. **Expect:** a prompt like `azureuser@nov-gpu-vm-01:~$`.

Unpack the project:

```bash
tar -xzf nov-ai-assistant.tgz && cd nov-ai-assistant
```

### Step 2: Update Ubuntu

```bash
sudo apt update && sudo apt -y upgrade
```

**Purpose:** install security fixes. **Expect:** a list of upgraded packages.
If it says a reboot is required, run `sudo reboot`, wait a minute, and SSH in again.

### Step 3: Phase 1, check the GPU and install the NVIDIA driver

First, is a GPU attached at all?

```bash
lspci | grep -i nvidia
```

**Expect:** a line like `0001:00:00.0 3D controller: NVIDIA Corporation TU104GL [Tesla T4]`.
Nothing printed means the VM size has no GPU.

Does the driver work?

```bash
nvidia-smi
```

**Expect:** a table showing `Tesla T4`, about `15360MiB` of memory, and a driver version.

If you get `nvidia-smi: command not found`, install the driver:

```bash
sudo apt install -y ubuntu-drivers-common
sudo ubuntu-drivers install        # picks and installs the right signed NVIDIA driver
sudo reboot                        # the driver loads after a reboot
```

**Purpose:** `ubuntu-drivers` installs Canonical's **signed** NVIDIA driver, which still loads
when Azure Secure Boot is on. SSH back in after about a minute and run `nvidia-smi` again.

> Alternative: Azure's *NVIDIA GPU Driver Extension* can install the driver for you
> (Portal → VM → Extensions). Use one method, not both.

Run the full readiness check at any time:

```bash
bash scripts/check_gpu.sh
```

**Purpose:** checks Ubuntu, GPU hardware, driver, Secure Boot, Ollama, models, and runs a test
question. **Expect:** green `[OK]` lines. Fix any red `[FAIL]` line from top to bottom.
(Before Step 4 the Ollama checks fail. That is expected.)

### Step 4: Phase 2, install Ollama and download the models

```bash
bash scripts/install_ollama.sh
```

**What it does, in order:**

1. Checks the NVIDIA driver.
2. Installs helper tools (`zstd` is required by the current Ollama installer).
3. Runs the official installer: `curl -fsSL https://ollama.com/install.sh | sh`.
4. Starts the `ollama` systemd service and enables it after reboots.
5. **Security check:** confirms Ollama listens on `127.0.0.1:11434` only.
6. Downloads `qwen3:1.7b` (~1.4 GB) and `nomic-embed-text` (~0.3 GB), retrying if the download fails.

**Expect at the end:** `ollama list` shows both models.

### Step 5: Test the model from the terminal

```bash
ollama run qwen3:1.7b "Explain what a GPU is in two sentences."
```

**Expect:** a short answer after a few seconds. The first run is slower because the model
loads into GPU memory.

Now check **where** it ran:

```bash
ollama ps
```

**Expect:**

```
NAME          ID      SIZE      PROCESSOR    UNTIL
qwen3:1.7b    ...     ~2 GB     100% GPU     4 minutes from now
```

`100% GPU` means the model is in GPU memory. `100% CPU` means the GPU is not being used:
see Troubleshooting.

Ask the model through its **HTTP API**, exactly like our Python app does:

```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen3:1.7b",
  "messages": [{"role": "user", "content": "What is a VNet? One sentence."}],
  "stream": false,
  "think": false
}'
```

**Expect:** JSON containing `"message":{"role":"assistant","content":"..."}` plus timing numbers
such as `eval_count` (tokens written) and `eval_duration` (nanoseconds).

> Qwen3 can "think out loud" before answering. `"think": false` turns that off for faster,
> cleaner answers. The app does the same (set `MODEL_THINKING=true` in `.env` to see the thinking).

### Step 6: Install the Python dependencies

`start_app.sh` does this for you, but here is what happens:

```bash
sudo apt install -y python3-venv          # lets Python create virtual environments
python3 -m venv .venv                     # a private folder for this project's packages
source .venv/bin/activate                 # use it (your prompt now starts with (.venv))
pip install -r requirements.txt           # install the pinned packages
```

**Expect:** `Successfully installed ... streamlit-1.65.0 chromadb-1.5.9 pypdf-7.3.1 ...`

Optional: change settings

```bash
cp .env.example .env
nano .env          # e.g. a different model or chunk size; there are no secrets in this project
```

### Step 7: Start the application

```bash
bash scripts/start_app.sh
```

**Expect:**

```
Nov AI Assistant is starting on 127.0.0.1:8501
On YOUR laptop run:   ssh -L 8501:localhost:8501 azureuser@<VM_PUBLIC_IP>
...
  You can now view your Streamlit app in your browser.
```

The app listens on **127.0.0.1 only**, so it can't be reached from the internet, only through
your SSH tunnel. Leave this terminal open.

> **Keep it running after you close SSH:** run `nohup bash scripts/start_app.sh > logs/nohup.log 2>&1 &`.
> Stop it later with `pkill -f "streamlit run app.py"`.

### Step 8: Open the app from your laptop (SSH tunnel)

Open a **new terminal on your laptop** (PowerShell, macOS or Linux all work):

```bash
ssh -i ~/.ssh/your-key.pem -L 8501:localhost:8501 azureuser@VM_PUBLIC_IP
```

**Purpose:** anything you send to port 8501 *on your laptop* travels inside the encrypted SSH
connection to port 8501 *on the VM*. Keep this terminal open, then browse to:

**http://localhost:8501**

You should see the notebook-style **Welcome to Nov AI Assistant!** page.

#### Optional: direct browser access without a tunnel

Only do this if a tunnel is impossible (for example, a locked-down classroom PC):

1. Find your public IP: search "what is my IP".
2. **Portal → VM → Networking → Add inbound port rule:**
   Source = *IP Addresses*, Source IP = `YOUR.IP.ADDRESS/32`, Destination port = `8501`,
   Protocol = TCP, Action = Allow, Name = `allow-streamlit-classroom`.
3. Start the app listening on all interfaces: `APP_ADDRESS=0.0.0.0 bash scripts/start_app.sh`.
4. Browse to `http://VM_PUBLIC_IP:8501`.

> ⚠️ **Never** use `Any`/`*`/`0.0.0.0/0` as the source. The app has **no login page** and
> traffic is plain HTTP, so anyone allowed through the NSG can use your GPU.
> Delete the rule after class. **Never open port 11434** (Ollama) in the NSG.

---

## 5. Testing the chatbot (Phase 3)

| Try this | What you should see |
|---|---|
| Click the sticky note **"Why do AI models need GPUs?"** | Bouncing dots, then the answer appears word by word |
| Look under the answer | `💬 General knowledge` and `⚡ NN tokens/s · N s`, measured by Ollama |
| Ask a follow-up: "Give me an analogy for that" | The model remembers the conversation |
| **✚ New Chat** in the sidebar | Fresh conversation; the old one stays in the list |
| **🧽 Clear chat** | Empties the current conversation |
| `sudo systemctl stop ollama`, then ask something | Friendly "I can't reach Ollama…" message, no crash. Then `sudo systemctl start ollama`. |

> Conversation history lives in your browser session only. Refreshing the page starts over.

---

## 6. Testing PDF question answering (Phase 4)

Make the sample PDF. It contains made-up lab facts the model can't know on its own:

```bash
source .venv/bin/activate
python tests/make_sample_pdf.py
```

Copy `tests/sample_vedinc_lab_guide.pdf` to your laptop (`scp`), or use any text-based PDF of your own.

1. Open **📄 Documents**, upload the PDF, and click **⚙️ Index**.
   You'll see each step: *saved → extracted text from 3 pages → split into chunks → embeddings → stored*.
2. Click **💬 Ask questions about my documents** (this switches the mode to **Documents**).
3. Ask the questions below:

| Question | Expected answer | Expected source |
|---|---|---|
| What is the lab VM called? | `nov-gpu-vm-01` | page 1 |
| What is the address space of vnet-nov-lab? | `10.50.0.0/16` | page 2 |
| What is the budget per student? | 40 US dollars per month | page 3 |
| What is the capital of France? *(Documents mode)* | "I could not find this in the uploaded documents…" | none: shows the closest sections it checked |

**How the three answer modes work** (the radio buttons above the chat):

- **Auto:** searches your PDFs. If a chunk matches well, it answers from the PDF with sources.
  If nothing matches, it answers from general knowledge and says so.
  If the question clearly asks about "the document"/"the PDF" and nothing matches, it says so honestly.
- **Documents:** PDFs only. It never falls back to general knowledge.
- **General:** never looks at PDFs.

**Why the sources can be trusted:** the file names, page numbers and snippets come from the
**database search results**, not from the model's text, so they can't be invented. If the
model writes `[2]`, source 2 is marked **cited**. Each source shows a **match %**.

Other things to try:

- Upload the same PDF again: it shows **already indexed** and no duplicate is created.
- Upload `tests/sample_no_text.pdf`: *"No text found… probably a scanned image"*.
- Upload `tests/sample_corrupted.pdf`: *"Could not read this PDF…"*.
- Rename a `.txt` file to `.pdf`: rejected as *"does not look like a real PDF"*.
- Click **🗑️** next to a document: it is removed from ChromaDB and from `data/uploads/`.

---

## 7. GPU monitoring and the speed test (Phase 5)

Open **🎛️ GPU Monitor**. With **Live refresh** on, it reads `nvidia-smi` every 2 seconds:

- GPU detected / not detected, GPU name and driver version
- Utilization % (with a 2-minute chart)
- GPU memory used / total
- Temperature
- Ollama service status
- Which model is loaded, and **how much of it is on the GPU** (from Ollama's `/api/ps`)

**Classroom demo:**

1. Keep the GPU Monitor open in one browser tab.
2. Open a **second tab** at `http://localhost:8501` and ask: *"Write a 300-word story about a GPU."*
3. Switch back: utilization jumps while the words are generated.
4. GPU memory stays at ~2 GB for about 5 minutes after the last question (Ollama keeps the model loaded), then drops.

You can also watch from the VM terminal: `watch -n 1 nvidia-smi`.

> 📝 **Honest note:** `qwen3:1.7b` is small and answers short questions in a second or two,
> so utilization may only **spike briefly, or look low**. That's normal. Longer answers and the
> speed test keep the GPU busy longer.

**Speed test:** click **🎮 Run on GPU**, then **🐢 Run on CPU**. Both send the same prompt
(fixed seed, 200 tokens max). The CPU run tells Ollama `num_gpu = 0` so the model stays off the GPU.
The table shows **measured** tokens/second, writing time, model load time and peak GPU utilization.
Everything in it is a real measurement from your VM, never an estimate. After both runs, a
sticky note shows how many times faster the GPU was **in your own test**.

> After a CPU run, the next chat question reloads the model onto the GPU (a few seconds).

If there is no GPU, the page says **GPU not detected**, explains why, and lists commands to try.
It never shows made-up numbers.

---

## 8. Common errors and troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `lspci` shows no NVIDIA device | VM size has no GPU | Use an NC-series size (resizing is a manual Azure step) |
| `nvidia-smi: command not found` | Driver not installed | `sudo apt install -y ubuntu-drivers-common && sudo ubuntu-drivers install && sudo reboot` |
| `NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver` | Driver installed but not loaded: reboot needed, or **Secure Boot** blocked an unsigned driver | `sudo reboot`. Check `mokutil --sb-state`. With Secure Boot on, use the signed `ubuntu-drivers` driver (remove other NVIDIA driver installs first). Last resort: disable Secure Boot in Portal → VM → Configuration. |
| `ollama ps` shows `100% CPU` | Ollama started before the driver worked | `sudo systemctl restart ollama`, ask again, re-check `ollama ps` |
| Ollama install fails: *requires zstd* | Missing tool | `sudo apt-get install -y zstd`, then re-run `install_ollama.sh` |
| `ollama pull` fails / is very slow | No outbound internet or DNS | `curl -I https://ollama.com`. Check NSG **outbound** rules and the VNet's DNS. Re-run the script (it retries). |
| App says **Ollama is not reachable** | Service stopped | `sudo systemctl start ollama`, then `journalctl -u ollama -n 50` for errors |
| App says **model … is not downloaded** | Model missing | `ollama pull qwen3:1.7b` / `ollama pull nomic-embed-text` |
| Browser can't open `localhost:8501` | Tunnel not running, or app not started | Keep the `ssh -L ...` terminal open. Check the app terminal for errors. |
| `bind: Address already in use` when tunnelling | Something on your laptop already uses 8501 | Use `-L 8502:localhost:8501` and browse to `localhost:8502` |
| `python3 -m venv` fails | `python3-venv` missing | `sudo apt install -y python3-venv` |
| `$'\r': command not found` running a script | Windows line endings | `sed -i 's/\r$//' scripts/*.sh` |
| Document answers say "not found" although the PDF has the answer | Match threshold too strict for your PDFs | Look at the **match %** under answers. Raise `MAX_DISTANCE` in `.env` slightly (e.g. `0.50`) and restart the app. |
| Off-topic questions get answered "from documents" | Threshold too loose | Lower `MAX_DISTANCE` (e.g. `0.40`) |
| "No text found in this PDF" | Scanned/image-only PDF | This lab has no OCR. Use a text-based PDF. |
| First answer takes 10+ seconds | Model loading into GPU memory | Normal. Later answers are fast. |

---

## 9. Security considerations

- **Ollama stays private.** It listens on `127.0.0.1:11434` (Ollama's default). Never set
  `OLLAMA_HOST=0.0.0.0` and never open 11434 in the NSG: the Ollama API has **no authentication**.
  `check_gpu.sh` and `install_ollama.sh` both warn you if it is exposed.
- **The app stays private.** Streamlit listens on `127.0.0.1:8501` and you reach it through the
  SSH tunnel. The only open inbound port is **22**, restricted to your IP.
- **No secrets.** No API keys exist in this project. `.env` is in `.gitignore` anyway.
- **Uploads are checked:** `.pdf` extension, real PDF header, 20 MB size limit, safe
  file names (no `../` tricks), and PDF text is HTML-escaped before it is displayed.
- **Data stays on the VM:** PDFs, embeddings and chats never leave it.
  Streamlit and ChromaDB usage telemetry is switched off.
- **Never commit** `data/uploads/`, `data/chroma_db/`, `logs/` or `.env` (already in `.gitignore`).

---

## 10. Cost control

GPU VMs cost much more per hour than the B-series VMs you used before. Check the
[Azure pricing calculator](https://azure.microsoft.com/pricing/calculator/) for your region.

> ⚠️ **Stopping the app is NOT stopping the VM.**
> `Ctrl+C` stops Streamlit, but the VM keeps running **and billing**.
> Even `sudo shutdown` inside Linux leaves the VM in a **"Stopped"** state that **still bills for compute**.
> Only **"Stopped (deallocated)"** stops compute charges.

**After every lab:**

1. Stop the app: `Ctrl+C` in the app terminal (or `pkill -f "streamlit run app.py"`).
2. **Deallocate** the VM in **Portal → VM → Stop**. Wait until the status says **Stopped (deallocated)**.

   Or with the Azure CLI (from your laptop or Cloud Shell):

   ```bash
   az vm deallocate --resource-group <your-rg> --name <your-vm>
   az vm get-instance-view --resource-group <your-rg> --name <your-vm> \
     --query "instanceView.statuses[?starts_with(code,'PowerState')].displayStatus" -o tsv
   # Expect: VM deallocated
   ```

3. Turn on **Auto-shutdown** (Portal → VM → Auto-shutdown) as a safety net.
4. The OS disk and public IP still cost a little while deallocated. See Cleanup.

---

## 11. Cleanup

**Delete only your documents and chats** (keeps the app):

```bash
rm -rf data/uploads/* data/chroma_db/*      # removes all PDFs and the vector database
```

**Remove the models** (frees ~1.7 GB):

```bash
ollama rm qwen3:1.7b nomic-embed-text
```

**Delete the whole lab in Azure** when the course is finished. ⚠️ This permanently deletes
**everything** in the resource group: VM, disks, IP, VNet. Double-check the name.

```bash
az group delete --name <your-rg> --yes --no-wait
```

---

## 12. Automated tests

On the VM, with real Ollama running:

```bash
source .venv/bin/activate
python tests/make_sample_pdf.py
python -m unittest tests.test_services tests.test_app -v
```

These check the Ollama connection, streaming, friendly errors, GPU reporting, PDF validation,
chunking, duplicate detection, search, mode routing, deletion, and click through every page.
They use a temporary data folder, so your real documents are untouched.

**Without a GPU (for instructors preparing on a laptop):** `tests/mock_ollama.py` is a
fake Ollama server that speaks the same API with canned answers. Start it with
`python tests/mock_ollama.py`, then run the app. The sidebar shows **MOCK** warnings everywhere.
Never use it for the real class.

---

## 13. Validation status

| What | Where it was validated | Result |
|---|---|---|
| Python code, UI, RAG pipeline, error handling, every page | Windows laptop, Python 3.12, **mock Ollama** | ✅ 23 automated tests pass, plus a full browser walkthrough (desktop + mobile) |
| Package versions on Python 3.10 | PyPI metadata (`requires_python`) | ✅ all pinned versions allow 3.10 |
| Shell scripts | `bash -n` syntax check | ✅ (needs a real run on the VM) |
| NVIDIA driver, `nvidia-smi`, real GPU numbers | **Azure GPU VM** | ⏳ run `bash scripts/check_gpu.sh` |
| Real model answers + GPU speed | **Azure GPU VM** | ⏳ Steps 5 and 7, then the speed test |
| Real embeddings + `MAX_DISTANCE` default (0.45) | **Azure GPU VM** | ⏳ run the tests in section 12 and the questions in section 6. Tune if needed. |
