# Paste & run this entire script in a Kaggle Notebook cell
# Settings (right sidebar):
#   - Accelerator: GPU T4 x2 (30 GB VRAM)
#   - Internet: On

import os, re, secrets, subprocess, time, urllib.request

API_KEY = "sk-qwen4-" + secrets.token_hex(16)
BASE_DIR = "/tmp/qwen4"
BIN_DIR = f"{BASE_DIR}/llama-bin"
MODEL_DIR = f"{BASE_DIR}/models"
os.makedirs(BIN_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Download prebuilt llama.cpp b13046 (CUDA 12.8) + cudart + cloudflared
if not os.path.exists(f"{BIN_DIR}/llama-b13046/llama-server"):
    for url, fname in [
        ("https://github.com/ggml-org/llama.cpp/releases/download/b13046/llama-b13046-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama.tar.gz"),
        ("https://github.com/ggml-org/llama.cpp/releases/download/b13046/cudart-llama-b13046-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart.tar.gz"),
    ]:
        print("Downloading", fname, flush=True)
        subprocess.run(["curl", "-fLsS", "-o", f"{BIN_DIR}/{fname}", url], check=True)
        subprocess.run(["tar", "-xzf", f"{BIN_DIR}/{fname}", "-C", BIN_DIR], check=True)
        os.remove(f"{BIN_DIR}/{fname}")

if not os.path.exists("/tmp/cloudflared"):
    print("Downloading cloudflared...", flush=True)
    subprocess.run(["curl", "-fLsS", "-o", "/tmp/cloudflared",
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], check=True)
    os.chmod("/tmp/cloudflared", 0o755)

# 2. Download models (alesha-pro IQ3_S 15.47 GB + ngram Q8_0 20.27 GB)
# Fits 100% on 2x T4 (30 GB VRAM) with 262K context + K=q8_0/V=q4_0 + native draft-mtp!
downloads = [
    ("https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
     f"{MODEL_DIR}/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"),
    ("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
     f"{MODEL_DIR}/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
]

for url, dest in downloads:
    if not os.path.exists(dest):
        print("Downloading", os.path.basename(dest), flush=True)
        subprocess.run(["curl", "-fL", "--progress-bar", "-o", dest, url], check=True)

# 3. Launch llama-server across BOTH T4 GPUs (--split-mode tensor)
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = f"{BIN_DIR}/llama-b13046:{BIN_DIR}/cudart-llama-b13046-bin-ubuntu-cuda-12.8-x64:/usr/local/nvidia/lib64:" + env.get("LD_LIBRARY_PATH", "")

cmd = [
    f"{BIN_DIR}/llama-b13046/llama-server",
    "-m", f"{MODEL_DIR}/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
    "--ple", f"{MODEL_DIR}/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    "--spec-type", "draft-mtp",
    "--spec-draft-n-max", "2",
    "--host", "127.0.0.1",
    "--port", "18080",
    "--api-key", API_KEY,
    "-fit", "off",
    "--split-mode", "tensor",
    "--load-mode", "mmap",
    "--lazy-mode", "on",
    "--cache-ram", "0",
    "-ot", "per_layer_token_embd=CPU",
    "-ngl", "99",
    "-t", "4",
    "-c", "262144",
    "-fa", "on",
    "--jinja",
    "-np", "1",
    "--cache-type-k", "q8_0",
    "--cache-type-v", "q4_0",
    "-b", "2048",
    "-ub", "1024",
    "--temp", "1.0",
    "--top-p", "0.95",
    "--top-k", "20",
    "--min-p", "0.0",
    "--presence-penalty", "0.0",
    "--repeat-penalty", "1.0",
    "--reasoning", "on",
]

llama_log = open("/tmp/llama.log", "w")
proc = subprocess.Popen(cmd, env=env, stdout=llama_log, stderr=subprocess.STDOUT)

print("Waiting for llama-server on 2x T4...", flush=True)
for _ in range(60):
    if proc.poll() is not None:
        print("llama-server exited:", proc.returncode)
        print(open("/tmp/llama.log").read()[-2000:])
        raise SystemExit(1)
    try:
        req = urllib.request.Request("http://127.0.0.1:18080/health", headers={"Authorization": f"Bearer {API_KEY}"})
        if urllib.request.urlopen(req, timeout=2).status == 200:
            print("llama-server READY!", flush=True)
            break
    except Exception:
        pass
    time.sleep(3)

print(subprocess.getoutput("nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv"), flush=True)

# 4. Start Cloudflare Tunnel
cf_log = open("/tmp/cloudflared.log", "w")
subprocess.Popen(["/tmp/cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:18080"],
                 stdout=cf_log, stderr=subprocess.STDOUT)

pub_url = None
for _ in range(20):
    time.sleep(2)
    m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", open("/tmp/cloudflared.log").read())
    if m:
        pub_url = m.group(0)
        break

print("=" * 60)
print(f"BASE_URL : {pub_url}/v1")
print(f"API_KEY  : {API_KEY}")
print(f"MODEL    : {MODEL_DIR}/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
print("=" * 60, flush=True)

# Keep Kaggle notebook cell alive (up to Kaggle's 12h session limit)
while proc.poll() is None:
    time.sleep(60)
