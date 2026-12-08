#!/usr/bin/env python3
"""
Automated deployment script for Qwen4-35B-A3B-abliterated (SC117 GSQ-RCO IQ2_S + ngram-Q8_0)
on Google Colab Free Tier (Tesla T4) via google-colab-cli + llama.cpp + Cloudflare Tunnel.

Verified T4 Benchmark:
  - VRAM: 14,619 MiB / 15,360 MiB (100% MoE on GPU, 0 CPU offload)
  - Context: 131,072 (128K) with K=q8_0 / V=q4_0 + Flash Attention
  - Speed: ~41-45 tok/s decode, ~150+ tok/s prefill (with native draft-mtp)

Usage:
  python3 deploy_qwen4_colab.py [--session qwen4-t4] [--api-key sk-qwen4-...] [--keepalive]
"""

import argparse
import json
import secrets
import subprocess
import sys
import time


REMOTE_SCRIPT_TEMPLATE = r'''
import subprocess, os, time, urllib.request, json, re

api_key = __API_KEY__

os.makedirs("/content/llama-bin", exist_ok=True)
os.makedirs("/content/models/sc117", exist_ok=True)
os.makedirs("/content/models/extras", exist_ok=True)
os.chdir("/content/llama-bin")

if not os.path.exists("/content/llama-bin/llama-b13046/llama-server"):
    for url, fname in [
        ("https://github.com/ggml-org/llama.cpp/releases/download/b13046/llama-b13046-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama.tar.gz"),
        ("https://github.com/ggml-org/llama.cpp/releases/download/b13046/cudart-llama-b13046-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart.tar.gz"),
    ]:
        print("Downloading", fname, flush=True)
        subprocess.run(["curl", "-fLsS", "-o", fname, url], check=True)
        subprocess.run(["tar", "-xzf", fname], check=True)
        os.remove(fname)

if not os.path.exists("/usr/local/bin/cloudflared"):
    print("Downloading cloudflared...", flush=True)
    subprocess.run(["curl", "-fLsS", "-o", "/usr/local/bin/cloudflared",
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], check=True)
    os.chmod("/usr/local/bin/cloudflared", 0o755)

main_gguf = "/content/models/sc117/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf"
ngram_q8 = "/content/models/extras/Qwen4-35B-A3B-ngram-Q8_0.gguf"

downloads = [
    ("https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf",
     main_gguf, 12.47),
    ("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
     ngram_q8, 20.27),
]

for url, dest, target_gb in downloads:
    if os.path.exists(dest) and os.path.getsize(dest) > (target_gb - 0.5) * 1024**3:
        print(f"Already exists: {dest}", flush=True)
        continue
    print(f"Downloading {os.path.basename(dest)} ({target_gb} GB)...", flush=True)
    p = subprocess.Popen(["curl", "-fLsS", "-o", dest, url])
    last = 0
    while p.poll() is None:
        if os.path.exists(dest):
            gb = os.path.getsize(dest) / (1024**3)
            if gb - last >= 3.0:
                print(f"  {os.path.basename(dest)}: {gb:.2f} / {target_gb} GB", flush=True)
                last = gb
        time.sleep(5)
    if p.returncode != 0:
        raise SystemExit(p.returncode)
    print(f"Ready: {os.path.basename(dest)} ({os.path.getsize(dest)/(1024**3):.2f} GB)", flush=True)

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = "/content/llama-bin/llama-b13046:/content/llama-bin/cudart-llama-b13046-bin-ubuntu-cuda-12.8-x64:" + env.get("LD_LIBRARY_PATH", "")

subprocess.run(["pkill", "-f", "llama-server"], check=False)
time.sleep(2)

cmd = [
    "/content/llama-bin/llama-b13046/llama-server",
    "-m", main_gguf,
    "--ple", ngram_q8,
    "--host", "127.0.0.1",
    "--port", "18080",
    "--api-key", api_key,
    "-fit", "off",
    "--load-mode", "mmap",
    "--lazy-mode", "on",
    "--cache-ram", "0",
    "-ot", "per_layer_token_embd=CPU",
    "-ngl", "99",
    "-t", "2",
    "-c", "131072",
    "-fa", "on",
    "--jinja",
    "-np", "1",
    "--cache-type-k", "q8_0",
    "--cache-type-v", "q4_0",
    "-b", "2048",
    "-ub", "512",
    "--spec-type", "draft-mtp",
    "--spec-draft-n-max", "2",
    "--temp", "1.0",
    "--top-p", "0.95",
    "--top-k", "20",
    "--min-p", "0.0",
    "--presence-penalty", "0.0",
    "--repeat-penalty", "1.0",
    "--reasoning", "on",
]

logf = open("/tmp/llama.log", "w")
proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
print(f"Starting llama-server (PID {proc.pid})...", flush=True)

ready = False
for _ in range(40):
    if proc.poll() is not None:
        with open("/tmp/llama.log") as f: print("".join(f.readlines()[-25:]))
        raise SystemExit(1)
    try:
        req = urllib.request.Request("http://127.0.0.1:18080/health", headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=2) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        pass
    time.sleep(3)

if not ready:
    with open("/tmp/llama.log") as f: print("".join(f.readlines()[-30:]))
    raise SystemExit(1)

print(subprocess.getoutput("nvidia-smi --query-gpu=memory.used,memory.total --format=csv; free -h | head -n 2"), flush=True)

subprocess.run(["pkill", "-f", "cloudflared"], check=False)
cf_log = open("/tmp/cloudflared.log", "w")
subprocess.Popen(
    ["/usr/local/bin/cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:18080"],
    stdout=cf_log, stderr=subprocess.STDOUT, start_new_session=True
)
pub_url = None
for _ in range(20):
    time.sleep(2)
    with open("/tmp/cloudflared.log") as f:
        m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", f.read())
        if m:
            pub_url = m.group(0)
            break

print("BASE_URL=" + str(pub_url) + "/v1", flush=True)
print("API_KEY=" + api_key, flush=True)
print("MODEL=" + main_gguf, flush=True)
print("CONTEXT=131072", flush=True)
'''


def run_cmd(args, input_text=None):
    return subprocess.run(args, input=input_text, text=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", "-s", default="qwen4-t4", help="Colab session name")
    parser.add_argument("--api-key", default=None, help="OpenAI Bearer API key")
    parser.add_argument("--keepalive", action="store_true", help="Keep pinging Colab kernel every 10 minutes")
    args = parser.parse_args()

    api_key = args.api_key or ("sk-qwen4-" + secrets.token_hex(16))

    print(f"[1/2] Ensuring Colab T4 session '{args.session}' is active...")
    sessions = subprocess.run(["colab", "sessions"], capture_output=True, text=True)
    if args.session not in sessions.stdout:
        r = run_cmd(["colab", "new", "-s", args.session, "--gpu", "T4"])
        if r.returncode != 0:
            sys.exit(r.returncode)

    print(f"[2/2] Deploying SC117 IQ2_S-abliterated + ngram-Q8_0 + Cloudflare Tunnel on '{args.session}'...")
    remote_code = REMOTE_SCRIPT_TEMPLATE.replace("__API_KEY__", json.dumps(api_key))
    r = run_cmd(["colab", "exec", "-s", args.session, "--timeout", "600"], input_text=remote_code)
    if r.returncode != 0:
        sys.exit(r.returncode)

    if args.keepalive:
        print("[keepalive] Running kernel keep-alive every 10 minutes (Ctrl+C to stop)...")
        while True:
            time.sleep(600)
            subprocess.run(
                ["colab", "exec", "-s", args.session, "--timeout", "30"],
                input="import urllib.request; print('keepalive', urllib.request.urlopen('http://127.0.0.1:18080/health').status)",
                text=True,
                check=False,
            )


if __name__ == "__main__":
    main()
