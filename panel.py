#!/usr/bin/env python3
"""
Qwen4-35B-A3B Multi-Account Smart Rotation Pool + Unified OpenAI Proxy + Web Panel.
- Single-active GPU rule: only 1 Colab T4 runs normally; pre-warms next account before rotation for 0-downtime handover, then stops old account into cooldown.
- Reactive failover if active account dies unexpectedly.
- Permanent unified OpenAI API at /v1/* (streaming SSE supported, single fixed API key).
- Password-protected Web Control Panel + browser-based Google OAuth2 multi-account login.
- Zero external dependencies (Python 3 stdlib only, ~20 MB RAM).
"""

import hmac
import http.client
import http.cookies
import json
import os
import re
import secrets
import shutil
import signal
import socket
import ssl
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ACCOUNTS_DIR = os.path.join(BASE_DIR, "accounts")
STATE_FILE = os.path.join(BASE_DIR, "state_pool.json")
POOL_LOG_FILE = os.path.join(BASE_DIR, "pool.log")

PANEL_PORT = int(os.environ.get("PANEL_PORT", "8787"))
PANEL_BIND = os.environ.get("PANEL_BIND", "127.0.0.1")
PANEL_PASSWORD = os.environ.get("PANEL_PASSWORD", "")
COLAB_BIN = os.environ.get("COLAB_BIN", os.path.expanduser("~/.local/bin/colab"))

FRP_HOST = os.environ.get("FRP_HOST", "").strip()
FRP_PORT = int(os.environ.get("FRP_PORT", "7000"))
FRP_TOKEN = os.environ.get("FRP_TOKEN", "").strip()
FRP_VER = os.environ.get("FRP_VER", "0.72.0").strip()

VALID_TOKENS = set()
LOCK = threading.RLock()
OAUTH_FLOWS = {}
ACTIVE_PROCS = {}  # acct_id -> Popen
INFLIGHT = {}  # acct_id -> active proxy request count
HANDOVER_LOCK = threading.Lock()
HANDOVER_IN_PROGRESS = False
CONSECUTIVE_FAILS = 0
NEXT_AUTO_HANDOVER_AT = 0
STOP_EVENT = threading.Event()


def _low_prio_preexec():
    """Run spawned colab CLI subprocesses at lower CPU priority to protect VPS services."""
    try:
        os.nice(10)
    except OSError:
        pass

os.makedirs(ACCOUNTS_DIR, exist_ok=True)

REMOTE_DEPLOY_SCRIPT = r'''
import subprocess, os, time, urllib.request, re

api_key = __API_KEY__
frp_host = __FRP_HOST__
frp_port = __FRP_PORT__
frp_token = __FRP_TOKEN__
frp_ver = __FRP_VER__
frp_remote_port = __FRP_REMOTE_PORT__
frp_proxy_name = __FRP_PROXY_NAME__
os.makedirs("/content/llama-bin", exist_ok=True)
os.makedirs("/content/models", exist_ok=True)
os.chdir("/content/llama-bin")

if not os.path.exists("/content/llama-bin/llama-b13046/llama-server"):
    for url, fname in [
        ("https://github.com/ggml-org/llama.cpp/releases/download/b13046/llama-b13046-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama.tar.gz"),
        ("https://github.com/ggml-org/llama.cpp/releases/download/b13046/cudart-llama-b13046-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart.tar.gz"),
    ]:
        print("Downloading " + fname, flush=True)
        subprocess.run(["curl", "-fLsS", "-o", fname, url], check=True)
        subprocess.run(["tar", "-xzf", fname], check=True)
        os.remove(fname)

main_gguf = "/content/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf"
ple_gguf = "/content/models/Qwen4-35B-A3B-ngram-IQ4_NL.gguf"

downloads = [
    ("https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf", main_gguf, 12.47),
    ("https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf", ple_gguf, 10.73),
]

procs = []
for url, dest, gb in downloads:
    if os.path.exists(dest) and os.path.getsize(dest) > (gb - 0.5) * 1024**3:
        print("Already downloaded: " + os.path.basename(dest), flush=True)
        continue
    print(f"Downloading {os.path.basename(dest)} ({gb} GB)...", flush=True)
    procs.append((subprocess.Popen(["curl", "-fLsS", "-o", dest, url]), dest, gb))

last_t = 0
while any(p.poll() is None for p, _, _ in procs):
    if time.time() - last_t >= 15:
        parts = []
        for _, dest, gb in procs:
            cur = os.path.getsize(dest) / (1024**3) if os.path.exists(dest) else 0
            parts.append(f"{os.path.basename(dest)[:15]}: {cur:.1f}/{gb}GB")
        print(" | ".join(parts), flush=True)
        last_t = time.time()
    time.sleep(2)

for p, dest, _ in procs:
    if p.returncode != 0:
        raise SystemExit(p.returncode)
    print(f"DONE {os.path.basename(dest)}: {os.path.getsize(dest)/(1024**3):.2f} GB", flush=True)

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = "/content/llama-bin/llama-b13046:/content/llama-bin/cudart-llama-b13046-bin-ubuntu-cuda-12.8-x64:" + env.get("LD_LIBRARY_PATH", "")

subprocess.run(["pkill", "-f", "llama-server"], check=False)
time.sleep(2)
cmd = [
    "/content/llama-bin/llama-b13046/llama-server",
    "-m", main_gguf,
    "--ple", ple_gguf,
    "--host", "127.0.0.1",
    "--port", "18080",
    "--api-key", api_key,
    "-fit", "off",
    "--load-mode", "dio",
    "--lazy-mode", "on",
    "--cache-ram", "0",
    "-ot", "per_layer_token_embd=CPU",
    "-ngl", "99",
    "-t", "2",
    "-c", "131072",
    "-fa", "on",
    "--jinja",
    "-np", "1",
    "--cache-type-k", "q4_0",
    "--cache-type-v", "q4_0",
    "-b", "2048",
    "-ub", "1024",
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
print(f"Starting llama-server ctx=131072 + draft-mtp (PID {proc.pid})...", flush=True)

ready = False
for _ in range(90):
    if proc.poll() is not None:
        print(f"Exited early ({proc.returncode})", flush=True)
        print("".join(open("/tmp/llama.log").readlines()[-25:]), flush=True)
        raise SystemExit(1)
    try:
        req = urllib.request.Request("http://127.0.0.1:18080/health", headers={"Authorization": f"Bearer {api_key}"})
        if urllib.request.urlopen(req, timeout=2).status == 200:
            ready = True
            break
    except Exception:
        pass
    time.sleep(3)

if not ready:
    print("Timed out waiting for llama-server", flush=True)
    raise SystemExit(1)

vram = subprocess.getoutput("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader").strip()
print("VRAM=" + vram, flush=True)

# Lightweight warmup inference pass (compiles CUDA graphs cleanly without saturating 12.6 GiB RAM)
print("Running fast warmup prompt on new T4...", flush=True)
try:
    import json as _json
    wp = _json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 4,
        "temperature": 1.0
    }).encode()
    wreq = urllib.request.Request(
        "http://127.0.0.1:18080/v1/chat/completions",
        data=wp,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    )
    t_w = time.time()
    with urllib.request.urlopen(wreq, timeout=90) as wr:
        wr.read()
    print(f"Warmup pass DONE in {time.time() - t_w:.1f}s!", flush=True)
except Exception as we:
    print(f"Warmup warning (non-fatal): {we}", flush=True)

pub_url = None
if frp_host and frp_token:
    print(f"Setting up encrypted FRP tunnel -> {frp_host}:{frp_port} (remotePort={frp_remote_port})...", flush=True)
    if not os.path.exists("/usr/local/bin/frpc"):
        frp_url = f"https://github.com/fatedier/frp/releases/download/v{frp_ver}/frp_{frp_ver}_linux_amd64.tar.gz"
        subprocess.run(["curl", "-fLsS", "-o", "/tmp/frp.tar.gz", frp_url], check=True)
        subprocess.run(["tar", "-xzf", "/tmp/frp.tar.gz", "-C", "/tmp", f"frp_{frp_ver}_linux_amd64/frpc"], check=True)
        os.replace(f"/tmp/frp_{frp_ver}_linux_amd64/frpc", "/usr/local/bin/frpc")
        os.chmod("/usr/local/bin/frpc", 0o755)
        os.remove("/tmp/frp.tar.gz")

    subprocess.run(["pkill", "-f", "frpc"], check=False)
    time.sleep(1)
    with open("/tmp/frpc.toml", "w") as f:
        f.write(
            f'serverAddr = "{frp_host}"\n'
            f'serverPort = {frp_port}\n'
            f'auth.method = "token"\n'
            f'auth.token = "{frp_token}"\n'
            f'transport.tls.enable = true\n\n'
            f'[[proxies]]\n'
            f'name = "{frp_proxy_name}"\n'
            f'type = "tcp"\n'
            f'localIP = "127.0.0.1"\n'
            f'localPort = 18080\n'
            f'remotePort = {frp_remote_port}\n'
        )
    frp_log = open("/tmp/frpc.log", "w")
    frp_proc = subprocess.Popen(
        ["/usr/local/bin/frpc", "-c", "/tmp/frpc.toml"],
        stdout=frp_log, stderr=subprocess.STDOUT, start_new_session=True
    )
    for _ in range(15):
        time.sleep(1)
        try:
            txt = open("/tmp/frpc.log", errors="ignore").read()
        except Exception:
            txt = ""
        if "start proxy success" in txt:
            pub_url = f"http://127.0.0.1:{frp_remote_port}"
            break
        if frp_proc.poll() is not None:
            break
    if not pub_url:
        print("frpc failed to connect:", flush=True)
        for ln in open("/tmp/frpc.log", errors="ignore").readlines()[-15:]:
            print("[frpc] " + ln.rstrip(), flush=True)
else:
    if not os.path.exists("/usr/local/bin/cloudflared"):
        print("Downloading cloudflared...", flush=True)
        subprocess.run(["curl", "-fLsS", "-o", "/usr/local/bin/cloudflared",
                        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], check=True)
        os.chmod("/usr/local/bin/cloudflared", 0o755)
    for attempt in range(1, 3):
        subprocess.run(["pkill", "-f", "cloudflared"], check=False)
        time.sleep(1)
        cf_log = open("/tmp/cloudflared.log", "w")
        cf_proc = subprocess.Popen(
            ["/usr/local/bin/cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:18080"],
            stdout=cf_log, stderr=subprocess.STDOUT, start_new_session=True
        )
        for _ in range(30):
            time.sleep(2)
            try:
                txt = open("/tmp/cloudflared.log", errors="ignore").read()
            except Exception:
                txt = ""
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", txt)
            if m:
                pub_url = m.group(0)
                break
            if cf_proc.poll() is not None:
                break
        if pub_url:
            break
        print(f"cloudflared attempt {attempt} failed to get URL; retrying...", flush=True)
        try:
            for ln in open("/tmp/cloudflared.log", errors="ignore").readlines()[-15:]:
                print("[cloudflared] " + ln.rstrip(), flush=True)
        except Exception:
            pass

print("PUBLIC_URL=" + str(pub_url), flush=True)
print("MODEL_ID=" + main_gguf, flush=True)
'''


def sanitize_id(name):
    return re.sub(r"[^a-zA-Z0-9_-]", "", (name or "").strip().lower())[:24]


def acct_dir(acct_id):
    return os.path.join(ACCOUNTS_DIR, acct_id)


def colab_env_for(acct_id):
    d = acct_dir(acct_id)
    data_dir = os.path.join(d, "data")
    cfg_dir = os.path.join(d, "config")
    dot_cfg = os.path.join(d, ".config")
    os.makedirs(os.path.join(data_dir, "python_keyring"), exist_ok=True)
    os.makedirs(os.path.join(cfg_dir, "colab-cli"), exist_ok=True)
    # colab_cli resolves ~/.config/colab-cli via HOME (ignoring XDG_CONFIG_HOME),
    # so isolate HOME per account and link .config -> config to prevent shared sessions.json collisions.
    if not os.path.lexists(dot_cfg):
        try:
            os.symlink("config", dot_cfg)
        except FileExistsError:
            pass
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env.get("PATH", "")
    env["HOME"] = d
    env["XDG_DATA_HOME"] = data_dir
    env["XDG_CONFIG_HOME"] = cfg_dir
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "30")
    return env


def default_account(acct_id, email=""):
    return {
        "id": acct_id,
        "email": email,
        "session": "qwen4-t4",
        "status": "STANDBY",  # ACTIVE, PREWARMING, STANDBY, COOLDOWN, ERROR
        "public_url": "",
        "vram": "",
        "started_at": 0,
        "last_used_at": 0,
        "cooldown_until": 0,
        "last_ping": "",
        "fail_count": 0,
        "last_error": "",
    }


def load_state():
    default = {
        "pool_enabled": True,
        "target_active": 2,
        "panel_password": PANEL_PASSWORD,
        "unified_api_key": os.environ.get("UNIFIED_API_KEY") or ("sk-qwen4-" + secrets.token_hex(16)),
        "model_id": "/content/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf",
        "active_account": "",
        "prewarming_account": "",
        "rotate_minutes": 90,
        "cooldown_minutes": 180,
        "accounts": {},
    }
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                saved = json.load(f)
            default.update(saved)
            default["target_active"] = max(1, min(4, int(default.get("target_active", 2))))
            if not default.get("panel_password"):
                default["panel_password"] = PANEL_PASSWORD
            # Recover any orphaned PREWARMING state left behind by a service restart
            default["prewarming_account"] = ""
            for a in default.get("accounts", {}).values():
                if a.get("status") == "PREWARMING":
                    a["status"] = "STANDBY"
                    a["last_error"] = "Interrupted by panel restart (reset to STANDBY)"
            return default
        except Exception:
            pass
    # Migrate from previous state_multi.json if present
    old_file = os.path.join(BASE_DIR, "state_multi.json")
    if os.path.exists(old_file):
        try:
            old = json.load(open(old_file))
            for k, v in old.get("accounts", {}).items():
                a = default_account(k, email=v.get("email", ""))
                if v.get("status") == "RUNNING" and v.get("public_url"):
                    a["status"] = "ACTIVE"
                    a["public_url"] = v["public_url"]
                    a["vram"] = v.get("vram", "")
                    a["started_at"] = int(time.time())
                    a["last_used_at"] = int(time.time())
                    a["last_ping"] = v.get("last_ping", "")
                    default["active_account"] = k
                    default["unified_api_key"] = v.get("api_key", default["unified_api_key"])
                default["accounts"][k] = a
        except Exception:
            pass
    return default


STATE = load_state()


def save_state():
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(STATE, f, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, STATE_FILE)


def update_env_password(new_pw):
    env_path = os.path.join(BASE_DIR, ".env")
    if not os.path.exists(env_path):
        return
    try:
        lines = open(env_path).readlines()
        out = []
        found = False
        for ln in lines:
            if ln.startswith("PANEL_PASSWORD="):
                out.append(f"PANEL_PASSWORD={new_pw}\n")
                found = True
            else:
                out.append(ln)
        if not found:
            out.append(f"PANEL_PASSWORD={new_pw}\n")
        with open(env_path, "w") as f:
            f.writelines(out)
        os.chmod(env_path, 0o600)
    except Exception:
        pass


def pool_log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(POOL_LOG_FILE, "a") as f:
        f.write(f"[{ts}] {msg}\n")
    # Keep log bounded (~200KB)
    try:
        if os.path.getsize(POOL_LOG_FILE) > 300_000:
            lines = open(POOL_LOG_FILE, errors="ignore").readlines()[-400:]
            with open(POOL_LOG_FILE, "w") as f:
                f.writelines(lines)
    except Exception:
        pass


def read_pool_logs(max_lines=120):
    if not os.path.exists(POOL_LOG_FILE):
        return ""
    with open(POOL_LOG_FILE, errors="ignore") as f:
        return "".join(f.readlines()[-max_lines:])


def force_stop_account(acct_id):
    """Force-kill any stuck local deploy subprocess and terminate ALL Colab VMs on this account."""
    pool_log(f"[{acct_id}] FORCE STOP diminta...")
    p = ACTIVE_PROCS.pop(acct_id, None)
    if p and p.poll() is None:
        _kill_proc_group(p)
        pool_log(f"[{acct_id}] Killed stuck local colab subprocess (PID {p.pid})")
    try:
        r = subprocess.run(
            [COLAB_BIN, "stop", "--all"],
            env=colab_env_for(acct_id),
            capture_output=True, text=True, timeout=60
        )
        out = (r.stdout + " " + r.stderr).strip()
        if out:
            pool_log(f"[{acct_id}] colab stop --all: {out}")
    except Exception as e:
        pool_log(f"[{acct_id}] force stop error: {e}")

    with LOCK:
        a = STATE["accounts"].get(acct_id)
        if a:
            a["status"] = "STANDBY"
            a["public_url"] = ""
            a["vram"] = ""
            a["started_at"] = 0
            a["cooldown_until"] = 0
            a["fail_count"] = 0
            a["last_error"] = ""
        if STATE.get("active_account") == acct_id:
            STATE["active_account"] = ""
        if STATE.get("prewarming_account") == acct_id:
            STATE["prewarming_account"] = ""
        ensure_primary_valid_locked()
        save_state()
    pool_log(f"[{acct_id}] FORCE STOP selesai -> STANDBY.")


def stop_account_vm(acct_id, put_cooldown=True, cooldown_sec=None):
    with LOCK:
        a = STATE["accounts"].get(acct_id)
        if not a:
            return
        sess = a["session"]
    pool_log(f"[{acct_id}] Stopping Colab session '{sess}'...")
    try:
        env = colab_env_for(acct_id)
        r = subprocess.run([COLAB_BIN, "stop", "-s", sess], env=env, capture_output=True, text=True, timeout=60)
        out = (r.stdout + " " + r.stderr).strip()
        if out:
            pool_log(f"[{acct_id}] stop: {out}")
        if r.returncode != 0 or "not found" in out.lower():
            r2 = subprocess.run([COLAB_BIN, "stop", "--all"], env=env, capture_output=True, text=True, timeout=60)
            out2 = (r2.stdout + " " + r2.stderr).strip()
            if out2:
                pool_log(f"[{acct_id}] stop --all fallback: {out2}")
    except Exception as e:
        pool_log(f"[{acct_id}] stop error: {e}")

    now = int(time.time())
    with LOCK:
        a = STATE["accounts"].get(acct_id)
        if a:
            a["public_url"] = ""
            a["vram"] = ""
            a["started_at"] = 0
            a["fail_count"] = 0
            if put_cooldown:
                cd_sec = cooldown_sec if cooldown_sec is not None else (int(STATE.get("cooldown_minutes", 180)) * 60)
                a["status"] = "COOLDOWN"
                a["cooldown_until"] = now + cd_sec
            else:
                a["status"] = "STANDBY"
                a["cooldown_until"] = 0
            if STATE.get("active_account") == acct_id:
                STATE["active_account"] = ""
            ensure_primary_valid_locked()
            save_state()


def _kill_proc_group(proc):
    """Force-terminate a subprocess and its process group."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _stream_colab_proc(acct_id, proc, hard_timeout, label, on_line=None):
    """Stream proc.stdout with a hard watchdog timeout and hung-websocket detection."""
    timed_out = threading.Event()
    hung_conn = threading.Event()
    conn_kill_timer = [None]

    def _on_timeout():
        timed_out.set()
        pool_log(f"[{acct_id}] {label} exceeded hard timeout ({hard_timeout}s); killing process...")
        _kill_proc_group(proc)

    watchdog = threading.Timer(hard_timeout, _on_timeout)
    watchdog.daemon = True
    watchdog.start()
    ACTIVE_PROCS[acct_id] = proc
    try:
        for ln in proc.stdout:
            ln = ln.rstrip()
            if ln:
                pool_log(f"[{acct_id}] {ln}")
                if on_line:
                    on_line(ln)
                # colab_cli sometimes hangs after printing "Connection was lost."
                if "Connection was lost." in ln and not hung_conn.is_set():
                    hung_conn.set()
                    def _kill_hung():
                        if proc.poll() is None:
                            pool_log(f"[{acct_id}] {label} hung after Connection was lost; killing process...")
                            _kill_proc_group(proc)
                    t = threading.Timer(5.0, _kill_hung)
                    t.daemon = True
                    t.start()
                    conn_kill_timer[0] = t
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _kill_proc_group(proc)
            proc.wait(timeout=5)
    finally:
        watchdog.cancel()
        if conn_kill_timer[0]:
            conn_kill_timer[0].cancel()
        ACTIVE_PROCS.pop(acct_id, None)

    if timed_out.is_set():
        raise RuntimeError(f"{label} timed out after {hard_timeout}s")
    if hung_conn.is_set():
        raise RuntimeError(f"{label} lost connection to Colab runtime")
    return proc.returncode


def alloc_frp_port(acct_id):
    """Allocate an unused local FRP remotePort in 18100..18299 without crc32 collisions."""
    with LOCK:
        used_ports = set()
        for aid, a in STATE["accounts"].items():
            if aid == acct_id:
                continue
            m = re.search(r"127\.0\.0\.1:(\d+)", a.get("public_url") or "")
            if m:
                used_ports.add(int(m.group(1)))
    start_off = zlib.crc32(acct_id.encode()) % 200
    for i in range(200):
        port = 18100 + ((start_off + i) % 200)
        if port in used_ports:
            continue
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
            return port
        except OSError:
            continue
    return 18100 + start_off


def deploy_account_sync(acct_id):
    """Provisions & warms up acct_id until Health 200 OK + Cloudflare URL is verified. Returns (ok, pub_url, vram, err)."""
    with LOCK:
        a = STATE["accounts"].get(acct_id)
        if not a:
            return False, "", "", "account not found"
        sess = a["session"]
        api_key = STATE["unified_api_key"]
        a["status"] = "PREWARMING"
        a["last_error"] = ""
        STATE["prewarming_account"] = acct_id
        save_state()

    pool_log(f"[{acct_id}] === PRE-WARM START (session={sess}) ===")
    env = colab_env_for(acct_id)

    vm_touched = False
    try:
        chk = subprocess.run([COLAB_BIN, "sessions"], env=env, capture_output=True, text=True, timeout=60, preexec_fn=_low_prio_preexec)
        if sess in chk.stdout:
            vm_touched = True
        else:
            if "[?]" in chk.stdout:
                vm_touched = True
                pool_log(f"[{acct_id}] Cleaning up orphaned Colab session before provisioning...")
                try:
                    subprocess.run([COLAB_BIN, "stop", "--all"], env=env, capture_output=True, text=True, timeout=30, preexec_fn=_low_prio_preexec)
                except Exception:
                    pass
            vm_touched = True
            pool_log(f"[{acct_id}] Provisioning T4 GPU...")
            p_new = subprocess.Popen(
                [COLAB_BIN, "new", "-s", sess, "--gpu", "T4"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True, preexec_fn=_low_prio_preexec
            )
            new_lines = []
            rc_new = _stream_colab_proc(acct_id, p_new, hard_timeout=360, label="colab new", on_line=new_lines.append)
            if rc_new != 0:
                new_out = "\n".join(new_lines)
                if ("HTTP 502" in new_out or "HTTP 503" in new_out or "HTTP 504" in new_out or "temporarily unavailable" in new_out.lower()) and "Allocation refused" not in new_out:
                    raise RuntimeError(f"colab new transient backend error (exit {rc_new}) - kapasitas Colab sibuk sementara")
                raise RuntimeError(f"colab new failed (exit {rc_new}) - kemungkinan akun sedang limit/cooldown GPU")

        pool_log(f"[{acct_id}] Running model download & llama-server startup...")
        frp_remote_port = alloc_frp_port(acct_id)
        code = (
            REMOTE_DEPLOY_SCRIPT
            .replace("__API_KEY__", json.dumps(api_key))
            .replace("__FRP_HOST__", json.dumps(FRP_HOST))
            .replace("__FRP_PORT__", str(FRP_PORT))
            .replace("__FRP_TOKEN__", json.dumps(FRP_TOKEN))
            .replace("__FRP_VER__", json.dumps(FRP_VER))
            .replace("__FRP_REMOTE_PORT__", str(frp_remote_port))
            .replace("__FRP_PROXY_NAME__", json.dumps(f"qwen4-{acct_id}"))
        )
        pub_url, vram, model_id = "", "", ""
        rc_exec = 1
        for exec_try in range(1, 3):
            p_exec = subprocess.Popen(
                [COLAB_BIN, "exec", "-s", sess, "--timeout", "840"],
                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True, preexec_fn=_low_prio_preexec
            )
            p_exec.stdin.write(code)
            p_exec.stdin.close()

            meta = {"pub_url": "", "vram": "", "model_id": "", "kernel_timeout": False, "started_llama": False}
            def _parse_line(ln):
                if ln.startswith("PUBLIC_URL="):
                    meta["pub_url"] = ln.split("=", 1)[1].strip()
                elif ln.startswith("VRAM="):
                    meta["vram"] = ln.split("=", 1)[1].strip()
                elif ln.startswith("MODEL_ID="):
                    meta["model_id"] = ln.split("=", 1)[1].strip()
                elif "Starting llama-server" in ln:
                    meta["started_llama"] = True
                elif "Read timed out" in ln or "ReadTimeout" in ln:
                    meta["kernel_timeout"] = True

            rc_exec = _stream_colab_proc(acct_id, p_exec, hard_timeout=960, label="colab exec", on_line=_parse_line)
            pub_url, vram, model_id = meta["pub_url"], meta["vram"], meta["model_id"]
            if rc_exec == 0 and pub_url and pub_url != "None":
                break
            if exec_try == 1 and meta["kernel_timeout"] and not meta["started_llama"]:
                pool_log(f"[{acct_id}] colab exec hit ReadTimeout before startup; retrying once in 5s...")
                time.sleep(5)
                continue
            break

        if rc_exec != 0 or not pub_url or pub_url == "None":
            raise RuntimeError(f"deploy failed (exit {rc_exec}, url={pub_url})")

        # Wait up to 90s for trycloudflare DNS & HTTPS tunnel to respond 200 OK before switching traffic!
        pool_log(f"[{acct_id}] Verifying public tunnel {pub_url}/health ...")
        verified = False
        last_probe_err = ""
        for _ in range(30):
            try:
                req = urllib.request.Request(
                    f"{pub_url}/health",
                    headers={"Authorization": f"Bearer {api_key}", "User-Agent": "curl/8.5.0"}
                )
                if urllib.request.urlopen(req, timeout=5).status == 200:
                    verified = True
                    break
            except Exception as pe:
                last_probe_err = str(pe)
                time.sleep(3)
        if not verified:
            raise RuntimeError(
                f"Public tunnel {pub_url} did not return 200 OK within 90s ({last_probe_err}); aborting handover to protect active account."
            )

        if model_id:
            with LOCK:
                STATE["model_id"] = model_id
                save_state()

        pool_log(f"[{acct_id}] === PRE-WARM READY: {pub_url} (VRAM: {vram}) ===")
        return True, pub_url, vram, ""

    except Exception as e:
        err = str(e)
        pool_log(f"[{acct_id}] PRE-WARM ERROR: {err}")
        # Clean up any orphaned Colab VM only if provisioning/session was actually touched
        if vm_touched:
            try:
                subprocess.run([COLAB_BIN, "stop", "--all"], env=env, capture_output=True, text=True, timeout=30, preexec_fn=_low_prio_preexec)
            except Exception:
                pass
        now = int(time.time())
        with LOCK:
            a = STATE["accounts"].get(acct_id)
            if a:
                a["status"] = "COOLDOWN"
                a["last_error"] = err
                # Full cooldown only if Colab refused allocation (quota/limit); 15m retry for transient 502/503/504 or timeouts
                el = err.lower()
                is_transient = ("transient" in el) or ("timed out" in el) or ("lost connection" in el)
                is_quota = (not is_transient) and (("colab new failed" in el) or ("quota" in el) or ("limit" in el))
                full_cd = int(STATE.get("cooldown_minutes", 180)) * 60
                a["cooldown_until"] = now + (full_cd if is_quota else min(900 if is_transient else 1200, full_cd))
            if STATE.get("prewarming_account") == acct_id:
                STATE["prewarming_account"] = ""
            save_state()
        return False, "", "", err


def get_active_ids_locked():
    """Return active account IDs with Primary first, then newest Hot-Standby accounts."""
    prim = STATE.get("active_account", "")
    actives = [
        (aid, a.get("started_at", 0))
        for aid, a in STATE["accounts"].items()
        if a.get("status") == "ACTIVE" and a.get("public_url")
    ]
    actives.sort(key=lambda x: (0 if x[0] == prim else 1, -x[1]))
    return [aid for aid, _ in actives]


def ensure_primary_valid_locked(exclude_id=""):
    """Ensure STATE['active_account'] points to a live ACTIVE account if any exist."""
    cur = STATE.get("active_account", "")
    cur_a = STATE["accounts"].get(cur) if cur else None
    if cur and cur != exclude_id and cur_a and cur_a.get("status") == "ACTIVE" and cur_a.get("public_url"):
        return cur
    for aid, a in sorted(STATE["accounts"].items(), key=lambda kv: -kv[1].get("started_at", 0)):
        if aid != exclude_id and a.get("status") == "ACTIVE" and a.get("public_url"):
            STATE["active_account"] = aid
            return aid
    STATE["active_account"] = ""
    return ""


def promote_next_active(failed_id="", reason=""):
    """Immediately promote a surviving Hot-Standby ACTIVE account to Primary without waiting for VM stop."""
    with LOCK:
        old_prim = STATE.get("active_account", "")
        new_prim = ensure_primary_valid_locked(exclude_id=failed_id)
        if new_prim and new_prim != old_prim:
            save_state()
        else:
            new_prim = ""
    if new_prim:
        msg = f"INSTANT FAILOVER PRIMARY -> '{new_prim}'!"
        if reason:
            msg += f" ({reason})"
        pool_log(msg)
    return new_prim


def pick_next_account(exclude_ids=None):
    """Pick the best standby account (not in cooldown, least recently used)."""
    if isinstance(exclude_ids, str):
        excl = {exclude_ids} if exclude_ids else set()
    else:
        excl = set(exclude_ids or [])
    now = int(time.time())
    candidates = []
    with LOCK:
        active_emails = {
            (a.get("email") or "").strip().lower()
            for a in STATE["accounts"].values()
            if a.get("status") in ("ACTIVE", "PREWARMING") and a.get("email")
        }
        for aid, a in STATE["accounts"].items():
            if aid in excl:
                continue
            # Clear expired cooldowns
            if a["status"] == "COOLDOWN" and a.get("cooldown_until", 0) <= now:
                a["status"] = "STANDBY"
                a["cooldown_until"] = 0
            em = (a.get("email") or "").strip().lower()
            if em and em in active_emails:
                continue
            if a["status"] in ("STANDBY", "ERROR"):
                candidates.append((a.get("last_used_at", 0), aid))
        save_state()
    if candidates:
        candidates.sort()
        return candidates[0][1]
    return None


def perform_handover(target_id=None, reason="scheduled rotation", replace_id="__AUTO__", make_primary=True):
    """Deploy/promote target_id in serialized fashion; optionally retire replace_id into cooldown."""
    global HANDOVER_IN_PROGRESS, CONSECUTIVE_FAILS, NEXT_AUTO_HANDOVER_AT
    # Fast-path: if target_id is already ACTIVE, promote it in 0ms without launching another VM
    if target_id:
        with LOCK:
            ta = STATE["accounts"].get(target_id)
            if ta and ta.get("status") == "ACTIVE" and ta.get("public_url"):
                if make_primary and STATE.get("active_account") != target_id:
                    STATE["active_account"] = target_id
                    save_state()
                    pool_log(f"PRIMARY SWITCHED -> '{target_id}' (Hot-Standby dipromosikan, 0 detik downtime)!")
                return True

    if not HANDOVER_LOCK.acquire(blocking=False):
        return False
    HANDOVER_IN_PROGRESS = True
    try:
        with LOCK:
            active_ids = get_active_ids_locked()
            cur_primary = STATE.get("active_account", "")
            target_active = max(1, min(4, int(STATE.get("target_active", 2))))
            if replace_id == "__AUTO__":
                # Rotate Primary (or oldest standby if manually activating when full)
                replace_id = cur_primary if (len(active_ids) >= target_active and cur_primary) else None
                if target_id and len(active_ids) >= target_active and active_ids:
                    non_prim = [aid for aid in reversed(active_ids) if aid != cur_primary]
                    replace_id = non_prim[0] if non_prim else active_ids[-1]
            if not target_id:
                target_id = pick_next_account(exclude_ids=active_ids)
            if not target_id and not active_ids:
                accts = STATE["accounts"]
                if len(accts) == 1:
                    only_id = next(iter(accts.keys()))
                    if accts[only_id].get("cooldown_until", 0) <= int(time.time()):
                        target_id = only_id

        if not target_id:
            pool_log(f"Handover ({reason}): tidak ada akun standby tersedia (akun lain sedang active/cooldown).")
            return False

        pool_log(f"Handover ({reason}): pre-warming '{target_id}' (active pool: {active_ids or ['none']}, primary: '{cur_primary or 'none'}')...")
        ok, pub_url, vram, err = deploy_account_sync(target_id)
        if not ok:
            with LOCK:
                CONSECUTIVE_FAILS += 1
                if CONSECUTIVE_FAILS >= 3:
                    delay = min(600, 60 * (2 ** (CONSECUTIVE_FAILS - 3)))
                    NEXT_AUTO_HANDOVER_AT = time.time() + delay
                    pool_log(f"Pool backoff: {CONSECUTIVE_FAILS} gagal beruntun -> jeda auto-handover {delay}s agar VPS tetap ringan.")
            return False
        with LOCK:
            CONSECUTIVE_FAILS = 0
            NEXT_AUTO_HANDOVER_AT = 0

        now = int(time.time())
        promoted_msg = ""
        with LOCK:
            a = STATE["accounts"].get(target_id)
            if a:
                a["status"] = "ACTIVE"
                a["public_url"] = pub_url
                a["vram"] = vram
                a["started_at"] = now
                a["last_used_at"] = now
                a["cooldown_until"] = 0
                a["fail_count"] = 0
                a["last_ping"] = time.strftime("%Y-%m-%d %H:%M:%S")
                a["last_error"] = ""
            STATE["prewarming_account"] = ""
            cur_p = STATE.get("active_account", "")
            cur_pa = STATE["accounts"].get(cur_p) if cur_p else None
            cur_p_valid = bool(cur_p and cur_p != replace_id and cur_pa and cur_pa.get("status") == "ACTIVE" and cur_pa.get("public_url"))
            if make_primary or not cur_p_valid:
                STATE["active_account"] = target_id
                promoted_msg = f"TRAFFIC PRIMARY -> '{target_id}' ({pub_url})!"
            else:
                promoted_msg = f"HOT-STANDBY ACTIVE -> '{target_id}' ({pub_url}) (Primary tetap: '{cur_p}')!"
            save_state()
        pool_log(promoted_msg)

        if replace_id and replace_id != target_id:
            pool_log(f"Menunggu 15 detik agar request berjalan di '{replace_id}' selesai sebelum stop...")
            time.sleep(15)
            stop_account_vm(replace_id, put_cooldown=True)
            pool_log(f"'{replace_id}' dihentikan & masuk COOLDOWN.")
        return True
    finally:
        with LOCK:
            STATE["prewarming_account"] = ""
            save_state()
        HANDOVER_IN_PROGRESS = False
        HANDOVER_LOCK.release()


def fast_http_health(acct_id):
    with LOCK:
        a = STATE["accounts"].get(acct_id)
        if not a or not a.get("public_url"):
            return False
        url = a["public_url"]
        api_key = STATE["unified_api_key"]
    try:
        req = urllib.request.Request(f"{url}/health", headers={"Authorization": f"Bearer {api_key}"})
        return urllib.request.urlopen(req, timeout=8).status == 200
    except Exception:
        return False


def kernel_keepalive(acct_id):
    with LOCK:
        a = STATE["accounts"].get(acct_id)
        if not a:
            return False
        sess = a["session"]
        api_key = STATE["unified_api_key"]
    code = f"""
import subprocess, urllib.request
vram = subprocess.getoutput("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader").strip()
req = urllib.request.Request("http://127.0.0.1:18080/health", headers={{"Authorization": "Bearer {api_key}"}})
st = urllib.request.urlopen(req, timeout=10).status
print("HEALTH_OK", st, "VRAM=" + vram)
"""
    try:
        r = subprocess.run(
            [COLAB_BIN, "exec", "-s", sess, "--timeout", "30"],
            env=colab_env_for(acct_id), input=code, capture_output=True, text=True, timeout=45, preexec_fn=_low_prio_preexec
        )
        out = r.stdout + "\n" + r.stderr
        if r.returncode == 0 and "HEALTH_OK 200" in out:
            m = re.search(r"VRAM=(.+)", out)
            with LOCK:
                a = STATE["accounts"].get(acct_id)
                if a:
                    a["last_ping"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    a["fail_count"] = 0
                    if m:
                        a["vram"] = m.group(1).strip()
                    save_state()
            return True
        snippet = " ".join(out.strip().splitlines()[-2:])[:180]
        pool_log(f"[{acct_id}] Keep-alive detail (rc={r.returncode}): {snippet or 'empty output'}")
    except Exception as e:
        pool_log(f"[{acct_id}] Keep-alive exception: {e}")
    return False


def pool_manager_loop():
    last_http_chk = 0
    last_kernel_ping = 0
    while not STOP_EVENT.is_set():
        time.sleep(20)
        now = time.time()

        # Refresh expired cooldown statuses & ensure primary is valid if any active exists
        with LOCK:
            changed = False
            for a in STATE["accounts"].values():
                if a["status"] == "COOLDOWN" and a.get("cooldown_until", 0) <= int(now):
                    a["status"] = "STANDBY"
                    a["cooldown_until"] = 0
                    changed = True
            old_prim = STATE.get("active_account", "")
            new_prim = ensure_primary_valid_locked()
            if changed or new_prim != old_prim:
                save_state()
            pool_on = STATE.get("pool_enabled", False)
            target_active = max(1, min(4, int(STATE.get("target_active", 2))))
            active_id = STATE.get("active_account", "")
            active_ids = get_active_ids_locked()
            rot_sec = int(STATE.get("rotate_minutes", 180)) * 60

        if not pool_on:
            continue

        # Case 1: Fast HTTP health check every 2 minutes across ALL ACTIVE accounts
        if active_ids and (now - last_http_chk >= 120):
            last_http_chk = now
            for aid in active_ids:
                ok = fast_http_health(aid)
                if ok:
                    with LOCK:
                        if aid in STATE["accounts"]:
                            STATE["accounts"][aid]["fail_count"] = 0
                            STATE["accounts"][aid]["last_ping"] = time.strftime("%Y-%m-%d %H:%M:%S")
                            save_state()
                else:
                    with LOCK:
                        a = STATE["accounts"].get(aid)
                        fc = 0
                        if a:
                            a["fail_count"] = a.get("fail_count", 0) + 1
                            fc = a["fail_count"]
                            save_state()
                    pool_log(f"[{aid}] Health check HTTP gagal ({fc}/2)")
                    if fc >= 2:
                        # Mid-session preempt/disconnect gets shorter cooldown (45m) vs full quota cooldown
                        preempt_cd = min(2700, int(STATE.get("cooldown_minutes", 180)) * 60)
                        pool_log(f"[{aid}] Terdeteksi MATI! Memindahkan primary & cooldown {preempt_cd // 60}m...")
                        with LOCK:
                            dead_a = STATE["accounts"].get(aid)
                            if dead_a:
                                dead_a["public_url"] = ""
                                dead_a["status"] = "COOLDOWN"
                                dead_a["cooldown_until"] = int(time.time()) + preempt_cd
                            save_state()
                        if aid == STATE.get("active_account"):
                            promote_next_active(failed_id=aid, reason=f"{aid} health fail 2x")
                        threading.Thread(target=stop_account_vm, args=(aid, True, preempt_cd), daemon=True).start()

        # Case 2: Colab kernel keep-alive every 8 minutes across ALL ACTIVE accounts
        if active_ids and (now - last_kernel_ping >= 480):
            last_kernel_ping = now
            for aid in active_ids:
                ok = kernel_keepalive(aid)
                pool_log(f"[{aid}] Kernel keep-alive: {'OK' if ok else 'WARN'}")

        if HANDOVER_IN_PROGRESS:
            continue

        with LOCK:
            backoff_until = NEXT_AUTO_HANDOVER_AT
        if now < backoff_until:
            continue

        # Case 3: Top-up active pool if below target_active (Primary + Hot-Standby)
        if len(active_ids) < target_active:
            nxt = pick_next_account(exclude_ids=active_ids)
            if nxt:
                reason = "auto-start empty pool" if not active_ids else f"hot-standby top-up ({len(active_ids)}/{target_active})"
                make_prim = (len(active_ids) == 0)
                threading.Thread(
                    target=perform_handover,
                    args=(nxt, reason, None, make_prim),
                    daemon=True
                ).start()
                continue

        # Case 4: Proactive pre-warm rotation for any ACTIVE account reaching rotate_minutes
        oldest_expired = None
        oldest_up = 0
        with LOCK:
            for aid in active_ids:
                a = STATE["accounts"].get(aid)
                st_at = a.get("started_at", 0) if a else 0
                if st_at > 0 and (now - st_at) >= rot_sec and (now - st_at) > oldest_up:
                    oldest_up = now - st_at
                    oldest_expired = aid
        if oldest_expired:
            nxt = pick_next_account(exclude_ids=active_ids)
            if nxt:
                pool_log(f"[{oldest_expired}] Mencapai batas rotasi ({int(oldest_up//60)} menit) -> memulai pre-warm '{nxt}'!")
                # If expired account is Primary, promote surviving standby or let new one take over
                is_prim = (oldest_expired == STATE.get("active_account"))
                threading.Thread(
                    target=perform_handover,
                    args=(nxt, f"proactive rotation ({oldest_expired})", oldest_expired, is_prim),
                    daemon=True
                ).start()
                continue


# --- OAuth2 Multi-Account Login from Web ---
def start_oauth_flow(acct_id):
    acct_id = sanitize_id(acct_id)
    if not acct_id:
        return {"ok": False, "error": "Nama akun tidak valid (huruf/angka/strip saja)."}
    old = OAUTH_FLOWS.get(acct_id)
    if old and old.get("proc") and old["proc"].poll() is None:
        try:
            old["proc"].terminate()
        except Exception:
            pass
    kr = os.path.join(acct_dir(acct_id), "data", "python_keyring", "keyring_pass.cfg")
    if os.path.exists(kr):
        os.remove(kr)
    env = colab_env_for(acct_id)
    proc = subprocess.Popen(
        [COLAB_BIN, "whoami"], env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    flow = {"proc": proc, "url": "", "output": [], "done": False, "email": "", "error": ""}
    OAUTH_FLOWS[acct_id] = flow

    def reader():
        for ln in proc.stdout:
            flow["output"].append(ln)
            m = re.search(r"(https://accounts\.google\.com/o/oauth2/auth\S+)", ln)
            if m:
                flow["url"] = m.group(1)
            em = re.search(r"Email:\s+(\S+)", ln)
            if em:
                flow["email"] = em.group(1)
        proc.wait()
        flow["done"] = True
        if proc.returncode == 0 and flow["email"]:
            with LOCK:
                if acct_id not in STATE["accounts"]:
                    STATE["accounts"][acct_id] = default_account(acct_id, email=flow["email"])
                else:
                    STATE["accounts"][acct_id]["email"] = flow["email"]
                save_state()
            pool_log(f"[{acct_id}] Akun Google Colab ditambahkan: {flow['email']}")
        elif not flow["email"]:
            flow["error"] = "Verifikasi gagal atau kode salah."

    threading.Thread(target=reader, daemon=True).start()
    for _ in range(40):
        if flow["url"] or flow["done"]:
            break
        time.sleep(0.2)
    if flow["url"]:
        return {"ok": True, "acct_id": acct_id, "auth_url": flow["url"]}
    return {"ok": False, "error": "Gagal membuat link OAuth. " + "".join(flow["output"][-4:])}


def submit_oauth_code(acct_id, code):
    acct_id = sanitize_id(acct_id)
    flow = OAUTH_FLOWS.get(acct_id)
    if not flow or not flow.get("proc") or flow["proc"].poll() is not None:
        return {"ok": False, "error": "Sesi login kedaluwarsa. Klik 'Buat Link Login Google' lagi."}
    try:
        flow["proc"].stdin.write(code.strip() + "\n")
        flow["proc"].stdin.flush()
    except Exception as e:
        return {"ok": False, "error": str(e)}
    for _ in range(50):
        if flow["done"]:
            break
        time.sleep(0.2)
    if flow["email"]:
        return {"ok": True, "acct_id": acct_id, "email": flow["email"]}
    return {"ok": False, "error": flow.get("error") or "Verifikasi kode gagal."}


LOGIN_HTML = """<!doctype html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 Pool Panel — Masuk</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at 20% 15%, rgba(56,189,248,.08), transparent 45%),
                radial-gradient(circle at 85% 80%, rgba(99,102,241,.08), transparent 45%),
                #0b0f17;
    color: #e6edf6;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 100vh;
    margin: 0;
    padding: 1.25rem;
  }
  .card {
    background: #121826;
    border: 1px solid rgba(148,163,184,.14);
    padding: 2rem;
    border-radius: 16px;
    width: 100%;
    max-width: 380px;
    box-shadow: 0 20px 50px rgba(0,0,0,.45);
  }
  .brand { display: flex; align-items: center; gap: .7rem; margin-bottom: .35rem; }
  .logo {
    width: 34px; height: 34px; border-radius: 10px;
    background: linear-gradient(135deg, rgba(56,189,248,.22), rgba(99,102,241,.28));
    border: 1px solid rgba(125,211,252,.28);
    display: grid; place-items: center; font-weight: 700; color: #7dd3fc; font-size: .95rem;
  }
  h1 { margin: 0; font-size: 1.2rem; font-weight: 650; letter-spacing: -.01em; }
  .sub { margin: 0 0 1.4rem; color: #94a3b8; font-size: .85rem; }
  label { display: block; font-size: .78rem; color: #94a3b8; margin-bottom: .4rem; font-weight: 500; }
  input {
    width: 100%; padding: .72rem .85rem; border-radius: 10px;
    border: 1px solid rgba(148,163,184,.18); background: #0b101b; color: #f8fafc;
    font-size: .92rem; margin-bottom: 1rem; outline: none; transition: border-color .15s, box-shadow .15s;
  }
  input:focus { border-color: #38bdf8; box-shadow: 0 0 0 3px rgba(56,189,248,.14); }
  button {
    width: 100%; padding: .75rem; border: 1px solid rgba(59,130,246,.45); border-radius: 10px;
    background: #2563eb; color: #fff; font-weight: 600; font-size: .92rem; cursor: pointer;
    transition: background .15s, transform .05s;
  }
  button:hover { background: #1d4ed8; }
  button:active { transform: translateY(1px); }
  .err {
    background: rgba(244,63,94,.12); border: 1px solid rgba(244,63,94,.28);
    color: #fda4af; font-size: .85rem; padding: .6rem .8rem; border-radius: 10px; margin-bottom: 1rem;
  }
</style></head><body>
<div class="card">
  <div class="brand">
    <div class="logo">Q4</div>
    <div>
      <h1>Qwen4 Colab Pool</h1>
    </div>
  </div>
  <p class="sub">Masuk untuk mengelola pool GPU &amp; endpoint OpenAI</p>
  __ERR__
  <form method="POST" action="/login">
    <label for="pw">Password Panel</label>
    <input id="pw" type="password" name="password" placeholder="Masukkan password panel" autofocus required>
    <button type="submit">Masuk ke Dashboard</button>
  </form>
</div></body></html>"""

DASHBOARD_HTML = """<!doctype html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 Colab Rotation Pool</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b0f17;
    --surface: #121826;
    --surface-2: #0b101b;
    --border: rgba(148, 163, 184, 0.13);
    --border-strong: rgba(148, 163, 184, 0.22);
    --text: #e6edf6;
    --muted: #94a3b8;
    --dim: #64748b;
  }
  * { box-sizing: border-box; }
  body {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at 12% 0%, rgba(56,189,248,.06), transparent 40%),
                radial-gradient(circle at 88% 10%, rgba(99,102,241,.06), transparent 40%),
                var(--bg);
    color: var(--text);
    margin: 0;
    padding: 1.5rem 1.25rem 2.5rem;
    line-height: 1.45;
    font-size: 14px;
  }
  .wrap { max-width: 1180px; margin: 0 auto; }

  /* Header */
  .top {
    display: flex; justify-content: space-between; align-items: center;
    gap: 1rem; flex-wrap: wrap; margin-bottom: 1.25rem;
    padding-bottom: 1rem; border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: .8rem; }
  .logo {
    width: 38px; height: 38px; border-radius: 11px; flex-shrink: 0;
    background: linear-gradient(135deg, rgba(56,189,248,.18), rgba(99,102,241,.24));
    border: 1px solid rgba(125,211,252,.25);
    display: grid; place-items: center; font-weight: 700; color: #7dd3fc; font-size: .95rem;
  }
  h1 { margin: 0; font-size: 1.22rem; font-weight: 650; letter-spacing: -.015em; }
  .subtitle { font-size: .8rem; color: var(--muted); margin-top: .1rem; }
  .top-right { display: flex; align-items: center; gap: .6rem; flex-wrap: wrap; }

  /* Stats strip */
  .stats {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: .85rem; margin-bottom: 1rem;
  }
  .stat {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 13px; padding: .9rem 1.05rem;
  }
  .stat-label { font-size: .74rem; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; font-weight: 600; }
  .stat-val { margin-top: .35rem; font-size: 1.08rem; font-weight: 650; display: flex; align-items: center; gap: .45rem; flex-wrap: wrap; }
  .stat-sub { margin-top: .22rem; font-size: .78rem; color: var(--dim); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* Grids & Cards */
  .grid-2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 1rem; margin-bottom: 1rem; }
  .grid-even { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem; }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 1.15rem 1.25rem; margin-bottom: 1rem;
  }
  .grid-2 .card, .grid-even .card { margin-bottom: 0; }
  .card-head {
    display: flex; justify-content: space-between; align-items: center;
    gap: .75rem; flex-wrap: wrap; margin-bottom: .9rem;
  }
  h2 { margin: 0; font-size: .96rem; font-weight: 650; letter-spacing: -.01em; color: #f1f5f9; }
  .small { font-size: .8rem; color: var(--muted); }
  .dim { font-size: .76rem; color: var(--dim); }

  /* Badges */
  .badge {
    display: inline-flex; align-items: center; gap: .32rem;
    padding: .2rem .58rem; border-radius: 999px;
    font-weight: 600; font-size: .72rem; letter-spacing: .02em;
    border: 1px solid transparent; white-space: nowrap;
  }
  .badge::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; opacity: .85; }
  .PRIMARY::before, .HOT::before { display: none; }
  .ACTIVE, .ON { background: rgba(16,185,129,.13); color: #6ee7b7; border-color: rgba(16,185,129,.26); }
  .PREWARMING { background: rgba(245,158,11,.13); color: #fcd34d; border-color: rgba(245,158,11,.26); }
  .STANDBY { background: rgba(56,189,248,.11); color: #7dd3fc; border-color: rgba(56,189,248,.24); }
  .PRIMARY { background: rgba(99,102,241,.2); color: #c7d2fe; border-color: rgba(129,140,248,.35); margin-left: .35rem; }
  .HOT { background: rgba(148,163,184,.12); color: #cbd5e1; border-color: rgba(148,163,184,.22); margin-left: .35rem; }
  .COOLDOWN, .OFF, .ERROR { background: rgba(244,63,94,.11); color: #fda4af; border-color: rgba(244,63,94,.24); }

  /* Inputs & Buttons */
  .row { display: flex; flex-wrap: wrap; gap: .55rem; align-items: center; }
  .field { display: flex; flex-direction: column; gap: .3rem; }
  .field label { font-size: .74rem; color: var(--muted); font-weight: 500; }
  input {
    padding: .5rem .72rem; border-radius: 9px;
    border: 1px solid var(--border-strong); background: var(--surface-2); color: #f8fafc;
    font-size: .84rem; outline: none; transition: border-color .15s, box-shadow .15s;
  }
  input:focus { border-color: #38bdf8; box-shadow: 0 0 0 3px rgba(56,189,248,.12); }

  button, a.btn {
    display: inline-flex; align-items: center; justify-content: center; gap: .35rem;
    padding: .46rem .85rem; border-radius: 9px; border: 1px solid transparent;
    font-weight: 580; font-size: .81rem; cursor: pointer; text-decoration: none;
    transition: background .15s, border-color .15s, color .15s, transform .05s;
    white-space: nowrap; line-height: 1.2;
  }
  button:active, a.btn:active { transform: translateY(1px); }
  .btn-sm { padding: .32rem .58rem; font-size: .75rem; border-radius: 7px; }

  .btn-on { background: rgba(16,185,129,.18); color: #6ee7b7; border-color: rgba(16,185,129,.35); }
  .btn-on:hover { background: rgba(16,185,129,.28); }
  .btn-off { background: rgba(244,63,94,.15); color: #fda4af; border-color: rgba(244,63,94,.3); }
  .btn-off:hover { background: rgba(244,63,94,.25); }
  .btn-blue { background: rgba(59,130,246,.2); color: #93c5fd; border-color: rgba(59,130,246,.38); }
  .btn-blue:hover { background: rgba(59,130,246,.32); }
  .btn-amber { background: rgba(245,158,11,.15); color: #fcd34d; border-color: rgba(245,158,11,.3); }
  .btn-amber:hover { background: rgba(245,158,11,.25); }
  .btn-sec { background: rgba(148,163,184,.1); color: #cbd5e1; border-color: rgba(148,163,184,.2); }
  .btn-sec:hover { background: rgba(148,163,184,.18); color: #fff; }
  .btn-danger { background: transparent; color: #fda4af; border-color: rgba(244,63,94,.24); }
  .btn-danger:hover { background: rgba(244,63,94,.16); }

  /* Endpoint Key-Value list */
  .kv { display: flex; flex-direction: column; gap: .6rem; }
  .kv-item {
    display: grid; grid-template-columns: 112px 1fr auto; gap: .65rem; align-items: center;
    background: var(--surface-2); border: 1px solid var(--border);
    padding: .5rem .65rem; border-radius: 10px;
  }
  .kv-label { font-size: .76rem; color: var(--muted); font-weight: 500; }
  code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color: #e2e8f0; word-break: break-all; font-size: .79rem;
  }

  /* Settings Grid */
  .cfg-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .65rem; margin-top: .85rem; }
  .cfg-grid input { width: 100%; font-variant-numeric: tabular-nums; }
  .divider { height: 1px; background: var(--border); margin: .9rem 0; }

  /* Table */
  .filter-bar { display: flex; gap: .35rem; flex-wrap: wrap; align-items: center; }
  .pill-tab {
    background: transparent; color: var(--muted); border: 1px solid var(--border);
    padding: .28rem .65rem; border-radius: 999px; font-size: .75rem; font-weight: 550;
  }
  .pill-tab:hover { color: var(--text); border-color: var(--border-strong); }
  .pill-tab.active { background: rgba(56,189,248,.14); color: #7dd3fc; border-color: rgba(56,189,248,.32); }

  .tbl-wrap { overflow-x: auto; margin: 0 -.25rem; }
  table { width: 100%; border-collapse: collapse; font-size: .83rem; }
  th, td { text-align: left; padding: .68rem .6rem; border-bottom: 1px solid var(--border); vertical-align: middle; }
  th {
    color: var(--dim); font-size: .73rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: .04em;
  }
  tbody tr { transition: background .12s; }
  tbody tr:hover { background: rgba(148,163,184,.04); }
  tbody tr:last-child td { border-bottom: none; }
  .acct-name { font-weight: 650; color: #f8fafc; }
  .err-note {
    margin-top: .28rem; font-size: .74rem; color: #fda4af;
    max-width: 300px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .num { font-variant-numeric: tabular-nums; }
  .actions-cell { display: flex; flex-wrap: wrap; gap: .32rem; align-items: center; }

  /* OAuth wizard */
  .oauth-box {
    background: var(--surface-2); border: 1px solid var(--border-strong);
    border-radius: 11px; padding: .9rem; margin-top: .8rem; display: none;
  }

  /* Logs */
  pre {
    background: #070a11; border: 1px solid var(--border); color: #cbd5e1;
    padding: .9rem 1rem; border-radius: 11px; max-height: 320px; overflow: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: .76rem; line-height: 1.5; margin: 0;
  }
  pre::-webkit-scrollbar { width: 8px; height: 8px; }
  pre::-webkit-scrollbar-thumb { background: rgba(148,163,184,.22); border-radius: 99px; }

  /* Toast */
  .toast {
    position: fixed; right: 1.25rem; bottom: 1.25rem; z-index: 99;
    background: #1e293b; color: #f8fafc; border: 1px solid var(--border-strong);
    padding: .6rem .95rem; border-radius: 10px; font-size: .82rem; font-weight: 500;
    box-shadow: 0 12px 30px rgba(0,0,0,.45);
    opacity: 0; transform: translateY(8px); pointer-events: none;
    transition: opacity .18s, transform .18s;
  }
  .toast.show { opacity: 1; transform: translateY(0); }

  @media (max-width: 920px) {
    .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid-2, .grid-even { grid-template-columns: 1fr; }
  }
  @media (max-width: 560px) {
    body { padding: 1rem .75rem 2rem; }
    .stats { grid-template-columns: 1fr; }
    .kv-item { grid-template-columns: 1fr; gap: .35rem; }
    .cfg-grid { grid-template-columns: 1fr; }
  }
</style></head><body>
<div class="wrap">
  <div class="top">
    <div class="brand">
      <div class="logo">Q4</div>
      <div>
        <h1>Qwen4-35B-A3B Rotation Pool</h1>
        <div class="subtitle">Multi-Account Colab T4 &middot; Encrypted FRP Tunnel &middot; Unified OpenAI API</div>
      </div>
    </div>
    <div class="top-right">
      <span id="poolBadge" class="badge OFF">...</span>
      <form method="POST" action="/logout" style="margin:0;"><button class="btn-sec" type="submit">Logout</button></form>
    </div>
  </div>

  <!-- Summary KPIs -->
  <div class="stats">
    <div class="stat">
      <div class="stat-label">Active Pool</div>
      <div class="stat-val num" id="statPool">-</div>
      <div class="stat-sub" id="activeSummary">Memuat status...</div>
    </div>
    <div class="stat">
      <div class="stat-label">Primary Node</div>
      <div class="stat-val" id="statPrimary">-</div>
      <div class="stat-sub" id="statPrimarySub">-</div>
    </div>
    <div class="stat">
      <div class="stat-label">Standby / Pre-warm</div>
      <div class="stat-val" id="statPrewarm">-</div>
      <div class="stat-sub" id="handoverSummary">Tidak ada handover berjalan</div>
    </div>
    <div class="stat">
      <div class="stat-label">Distribusi Akun</div>
      <div class="stat-val num" id="statCounts">-</div>
      <div class="stat-sub" id="statCountsSub">-</div>
    </div>
  </div>

  <!-- Unified API + Pool Control -->
  <div class="grid-2">
    <div class="card">
      <div class="card-head">
        <h2>Unified OpenAI Endpoint</h2>
        <span class="dim">Permanent Base URL &amp; Key</span>
      </div>
      <div class="kv">
        <div class="kv-item">
          <div class="kv-label">Base URL</div>
          <code id="unifiedUrl">-</code>
          <button class="btn-sec btn-sm" onclick="copyEl('unifiedUrl')">Copy</button>
        </div>
        <div class="kv-item">
          <div class="kv-label">API Key</div>
          <code id="unifiedKey">-</code>
          <div class="row" style="gap:.3rem;">
            <button class="btn-sec btn-sm" onclick="toggleKey()" id="keyVisBtn">Hide</button>
            <button class="btn-sec btn-sm" onclick="copyEl('unifiedKey')">Copy</button>
          </div>
        </div>
        <div class="kv-item">
          <div class="kv-label">Model ID</div>
          <code id="modelId">-</code>
          <button class="btn-sec btn-sm" onclick="copyEl('modelId')">Copy</button>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Kontrol Pool &amp; Jadwal</h2>
        <span id="cfgMsg" class="small"></span>
      </div>
      <div class="row">
        <button class="btn-on" onclick="post('/api/pool/on','Pool diaktifkan')">POOL ON</button>
        <button class="btn-off" onclick="post('/api/pool/off','Pool dimatikan')">POOL OFF</button>
        <button class="btn-amber" onclick="post('/api/pool/rotate','Rotasi manual dimulai')">Rotate Sekarang</button>
      </div>
      <div class="divider"></div>
      <div class="cfg-grid">
        <div class="field">
          <label for="targetAct">Target Aktif</label>
          <input id="targetAct" type="number" min="1" max="4" title="2 = 1 Primary + 1 Hot-Standby">
        </div>
        <div class="field">
          <label for="rotMin">Rotasi (menit)</label>
          <input id="rotMin" type="number" min="30" max="660">
        </div>
        <div class="field">
          <label for="cdMin">Cooldown (menit)</label>
          <input id="cdMin" type="number" min="15" max="1440">
        </div>
      </div>
      <div class="row" style="margin-top:.75rem;justify-content:space-between;">
        <span class="dim">Target 2 = 1 Primary + 1 Hot-Standby</span>
        <button class="btn-blue" onclick="saveSettings()">Simpan Jadwal</button>
      </div>
    </div>
  </div>

  <!-- Accounts Pool Table -->
  <div class="card">
    <div class="card-head">
      <div>
        <h2>Daftar Akun Google Colab</h2>
      </div>
      <div class="filter-bar">
        <button class="pill-tab active" data-filter="ALL" onclick="setFilter('ALL')">Semua</button>
        <button class="pill-tab" data-filter="ACTIVE" onclick="setFilter('ACTIVE')">Active</button>
        <button class="pill-tab" data-filter="STANDBY" onclick="setFilter('STANDBY')">Standby</button>
        <button class="pill-tab" data-filter="COOLDOWN" onclick="setFilter('COOLDOWN')">Cooldown</button>
      </div>
    </div>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr><th>Akun</th><th>Email</th><th>Status</th><th>Uptime / Cooldown</th><th>VRAM</th><th>Aksi</th></tr>
        </thead>
        <tbody id="acctRows"></tbody>
      </table>
    </div>
  </div>

  <!-- Add Account + Security -->
  <div class="grid-even">
    <div class="card">
      <div class="card-head">
        <h2>+ Tambah Akun Google Colab</h2>
        <span id="oauthMsg" class="small"></span>
      </div>
      <div class="row">
        <input id="newAcctId" placeholder="Label akun (cth: akun14)" style="flex:1;min-width:170px;">
        <button class="btn-blue" onclick="startOAuth()">1. Buat Link Login</button>
      </div>
      <div id="oauthBox" class="oauth-box">
        <div class="small" style="margin-bottom:.55rem;">Langkah 2: Login akun Google Colab, lalu paste <b>authorization code</b>:</div>
        <div class="row" style="margin-bottom:.65rem;">
          <a id="oauthLink" class="btn btn-on btn-sm" href="#" target="_blank" rel="noopener">Buka Halaman Login Google</a>
        </div>
        <div class="row">
          <input id="oauthCode" placeholder="Paste authorization code (4/0A...)" style="flex:1;min-width:200px;">
          <button class="btn-blue btn-sm" onclick="submitOAuth()">3. Verifikasi &amp; Simpan</button>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Keamanan Panel</h2>
        <span id="pwMsg" class="small"></span>
      </div>
      <div class="row">
        <input id="oldPw" type="password" placeholder="Password Lama" style="flex:1;min-width:140px;">
        <input id="newPw" type="password" placeholder="Password Baru (min 6)" style="flex:1;min-width:150px;">
        <button class="btn-blue" onclick="changePw()">Ubah Password</button>
      </div>
      <div class="dim" style="margin-top:.6rem;">Mengubah password akan memperbarui file .env dan state_pool.json otomatis.</div>
    </div>
  </div>

  <!-- Live Logs -->
  <div class="card">
    <div class="card-head">
      <div class="row" style="gap:.6rem;">
        <h2>Pool &amp; Rotation Logs</h2>
        <span class="dim">Auto-refresh 4s</span>
      </div>
      <div class="row" style="gap:.45rem;">
        <input id="logFilter" placeholder="Filter log (cth: akun3)" oninput="renderLogs()" style="width:185px;padding:.34rem .6rem;font-size:.78rem;">
        <button class="btn-sec btn-sm" id="scrollToggle" onclick="toggleAutoScroll()">Auto-scroll: ON</button>
      </div>
    </div>
    <pre id="logs">Memuat log...</pre>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
let pendingOAuthAcct = null;
let settingsLoaded = false;
let currentFilter = 'ALL';
let autoScrollLogs = true;
let rawLogs = '';
let fullApiKey = '';
let maskKey = false;
let toastTimer = null;

function esc(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function showToast(msg) {
  if (!msg) return;
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2200);
}

function fmtMin(sec) {
  if (!sec || sec <= 0) return '-';
  const m = Math.floor(sec / 60);
  const h = Math.floor(m / 60);
  return h > 0 ? `${h}j ${m % 60}m` : `${m}m`;
}

function setFilter(f) {
  currentFilter = f;
  document.querySelectorAll('.pill-tab').forEach(b => {
    b.classList.toggle('active', b.dataset.filter === f);
  });
  refresh();
}

function toggleKey() {
  maskKey = !maskKey;
  document.getElementById('keyVisBtn').textContent = maskKey ? 'Show' : 'Hide';
  renderKey();
}

function renderKey() {
  const el = document.getElementById('unifiedKey');
  if (!fullApiKey) { el.textContent = '-'; return; }
  el.textContent = maskKey
    ? fullApiKey.slice(0, 10) + '••••••••••••' + fullApiKey.slice(-4)
    : fullApiKey;
}

function toggleAutoScroll() {
  autoScrollLogs = !autoScrollLogs;
  document.getElementById('scrollToggle').textContent = 'Auto-scroll: ' + (autoScrollLogs ? 'ON' : 'OFF');
}

function renderLogs() {
  const pre = document.getElementById('logs');
  const q = (document.getElementById('logFilter').value || '').trim().toLowerCase();
  const txt = q
    ? rawLogs.split('\\n').filter(ln => ln.toLowerCase().includes(q)).join('\\n')
    : rawLogs;
  const atBottom = autoScrollLogs || (pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40);
  pre.textContent = txt || '(Tidak ada log yang cocok)';
  if (atBottom) pre.scrollTop = pre.scrollHeight;
}

async function post(url, body = {}, toastMsg = '') {
  if (typeof body === 'string') { toastMsg = body; body = {}; }
  const r = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  const data = await r.json();
  if (toastMsg && data && data.ok !== false) showToast(toastMsg);
  setTimeout(refresh, 350);
  return data;
}

async function saveSettings() {
  const r = await post('/api/pool/settings', {
    target_active: parseInt(document.getElementById('targetAct').value || '2'),
    rotate_minutes: parseInt(document.getElementById('rotMin').value || '180'),
    cooldown_minutes: parseInt(document.getElementById('cdMin').value || '360'),
  });
  document.getElementById('cfgMsg').textContent = r.ok ? 'Tersimpan!' : 'Gagal';
  showToast(r.ok ? 'Jadwal pool diperbarui' : 'Gagal menyimpan jadwal');
}

async function changePw() {
  const old_password = document.getElementById('oldPw').value;
  const new_password = document.getElementById('newPw').value;
  const r = await post('/api/security/password', {old_password, new_password});
  document.getElementById('pwMsg').textContent = r.ok ? 'Berhasil diubah!' : ('Gagal: ' + (r.error || ''));
  if (r.ok) {
    document.getElementById('oldPw').value = '';
    document.getElementById('newPw').value = '';
    showToast('Password panel diubah');
  }
}

async function startOAuth() {
  const id = document.getElementById('newAcctId').value.trim();
  if (!id) { showToast('Isi label akun dulu (misal: akun14)'); return; }
  document.getElementById('oauthMsg').textContent = 'Membuat link...';
  const d = await post('/api/oauth/start', {acct_id: id});
  if (!d.ok) { document.getElementById('oauthMsg').textContent = 'Gagal: ' + (d.error || ''); return; }
  pendingOAuthAcct = d.acct_id;
  document.getElementById('oauthLink').href = d.auth_url;
  document.getElementById('oauthBox').style.display = 'block';
  document.getElementById('oauthMsg').textContent = 'Link siap untuk ' + d.acct_id;
}

async function submitOAuth() {
  const code = document.getElementById('oauthCode').value.trim();
  if (!pendingOAuthAcct || !code) { showToast('Paste authorization code dulu'); return; }
  document.getElementById('oauthMsg').textContent = 'Memverifikasi...';
  const d = await post('/api/oauth/code', {acct_id: pendingOAuthAcct, code});
  if (!d.ok) { document.getElementById('oauthMsg').textContent = 'Gagal: ' + (d.error || ''); return; }
  document.getElementById('oauthMsg').textContent = 'Tersimpan: ' + d.email;
  document.getElementById('oauthBox').style.display = 'none';
  document.getElementById('oauthCode').value = '';
  document.getElementById('newAcctId').value = '';
  showToast('Akun ' + d.email + ' ditambahkan');
}

async function refresh() {
  try {
    const r = await fetch('/api/status');
    if (r.status === 401) { location.href = '/login'; return; }
    const d = await r.json();
    const accounts = Object.values(d.accounts || {});
    const now = d.now || Math.floor(Date.now() / 1000);

    const pb = document.getElementById('poolBadge');
    pb.textContent = d.pool_enabled ? 'POOL ON' : 'POOL OFF';
    pb.className = 'badge ' + (d.pool_enabled ? 'ON' : 'OFF');

    const activeObjs = accounts.filter(x => x.status === 'ACTIVE');
    const standbyCnt = accounts.filter(x => x.status === 'STANDBY').length;
    const cdCnt = accounts.filter(x => x.status === 'COOLDOWN').length;
    const primObj = accounts.find(x => x.id === d.active_account);
    const activeNames = activeObjs.map(x => x.id === d.active_account ? `${x.id} (Primary)` : `${x.id} (Standby)`);

    document.getElementById('statPool').textContent = `${activeObjs.length} / ${d.target_active || 2} Aktif`;
    document.getElementById('activeSummary').textContent = activeNames.length ? activeNames.join(', ') : 'Tidak ada backend aktif';

    document.getElementById('statPrimary').textContent = primObj ? primObj.id : '-';
    document.getElementById('statPrimarySub').textContent = primObj
      ? `${primObj.email || ''} · ${primObj.vram || 'Ready'}`
      : 'Menunggu node aktif';

    const hotObjs = activeObjs.filter(x => x.id !== d.active_account);
    document.getElementById('statPrewarm').textContent = d.prewarming_account
      ? `Pre-warm: ${d.prewarming_account}`
      : (hotObjs.length ? `Siap: ${hotObjs.map(x => x.id).join(', ')}` : 'Kosong');
    document.getElementById('handoverSummary').textContent = d.prewarming_account
      ? 'Sedang provisioning & load model...'
      : (hotObjs.length ? 'Failover 0 detik siap' : 'Menunggu top-up hot-standby');

    document.getElementById('statCounts').textContent = `${accounts.length} Akun`;
    document.getElementById('statCountsSub').textContent = `${activeObjs.length} Active · ${standbyCnt} Standby · ${cdCnt} Cooldown`;

    document.getElementById('unifiedUrl').textContent = location.origin + '/v1';
    fullApiKey = d.unified_api_key || '';
    renderKey();
    document.getElementById('modelId').textContent = d.model_id || '-';

    if (!settingsLoaded) {
      document.getElementById('targetAct').value = d.target_active || 2;
      document.getElementById('rotMin').value = d.rotate_minutes;
      document.getElementById('cdMin').value = d.cooldown_minutes;
      settingsLoaded = true;
    }

    const rank = a => a.id === d.active_account ? 0 : (a.status === 'ACTIVE' ? 1 : (a.status === 'PREWARMING' ? 2 : (a.status === 'STANDBY' ? 3 : 4)));
    const sorted = [...accounts].sort((a, b) => rank(a) - rank(b) || a.id.localeCompare(b.id, undefined, {numeric: true}));
    const filtered = sorted.filter(a => currentFilter === 'ALL' || a.status === currentFilter);

    const tbody = document.getElementById('acctRows');
    tbody.innerHTML = '';
    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="small" style="text-align:center;padding:1.25rem;">Tidak ada akun pada filter ini.</td></tr>';
    } else {
      filtered.forEach(a => {
        const tr = document.createElement('tr');
        let timeInfo = '-';
        if (a.status === 'ACTIVE' && a.started_at) {
          const up = now - a.started_at;
          const left = (d.rotate_minutes * 60) - up;
          timeInfo = `Aktif ${fmtMin(up)} · rotasi ${left > 0 ? fmtMin(left) : 'segera'}`;
        } else if (a.status === 'COOLDOWN' && a.cooldown_until > now) {
          timeInfo = `Sisa CD ${fmtMin(a.cooldown_until - now)}`;
        }
        const roleTag = a.status === 'ACTIVE'
          ? (a.id === d.active_account ? '<span class="badge PRIMARY">PRIMARY</span>' : '<span class="badge HOT">HOT-STANDBY</span>')
          : '';
        const errHtml = a.last_error
          ? `<div class="err-note" title="${esc(a.last_error)}">${esc(a.last_error)}</div>`
          : '';
        const aidJs = esc(a.id);
        tr.innerHTML = `
          <td><span class="acct-name">${esc(a.id)}</span></td>
          <td class="small">${esc(a.email || '-')}</td>
          <td><span class="badge ${esc(a.status)}">${esc(a.status)}</span>${roleTag}${errHtml}</td>
          <td class="small num">${esc(timeInfo)}</td>
          <td class="small num">${esc(a.vram || '-')}</td>
          <td>
            <div class="actions-cell">
              ${a.status === 'ACTIVE' && a.id !== d.active_account ? `<button class="btn-blue btn-sm" onclick="post('/api/acct/promote',{acct_id:'${aidJs}'},'Dipromosikan ke Primary')">Jadikan Primary</button>` : ''}
              ${a.status !== 'ACTIVE' && a.status !== 'PREWARMING' ? `<button class="btn-on btn-sm" onclick="post('/api/acct/activate',{acct_id:'${aidJs}'},'Mengaktifkan ${aidJs}...')">Aktifkan</button>` : ''}
              ${a.status === 'COOLDOWN' ? `<button class="btn-sec btn-sm" onclick="post('/api/acct/reset-cd',{acct_id:'${aidJs}'},'Cooldown ${aidJs} direset')">Reset CD</button>` : ''}
              ${a.status === 'ACTIVE' ? `<button class="btn-off btn-sm" onclick="post('/api/acct/stop',{acct_id:'${aidJs}'},'Menghentikan ${aidJs}...')">Stop</button>` : ''}
              <button class="btn-amber btn-sm" onclick="if(confirm('Force Stop semua VM Colab di akun ${aidJs}?')) post('/api/acct/force-stop',{acct_id:'${aidJs}'},'Force Stop ${aidJs}...')">Force Stop</button>
              <button class="btn-danger btn-sm" onclick="if(confirm('Hapus akun ${aidJs}?')) post('/api/acct/delete',{acct_id:'${aidJs}'},'Menghapus ${aidJs}...')">Hapus</button>
            </div>
          </td>
        `;
        tbody.appendChild(tr);
      });
    }

    rawLogs = d.logs || '(Belum ada log)';
    renderLogs();
  } catch (e) {}
}

function copyEl(id) {
  const txt = id === 'unifiedKey' ? fullApiKey : document.getElementById(id).textContent;
  if (txt && txt !== '-') {
    navigator.clipboard.writeText(txt);
    showToast('Disalin ke clipboard');
  }
}

refresh();
setInterval(refresh, 4000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def is_authed(self):
        c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
        m = c.get("qwen4_session")
        return bool(m and m.value in VALID_TOKENS)

    def _write_response(self, code, content_type, data, extra_headers=None):
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_html(self, code, body, extra_headers=None):
        self._write_response(code, "text/html; charset=utf-8", body.encode("utf-8"), extra_headers=extra_headers)

    def send_json(self, code, obj):
        self._write_response(code, "application/json", json.dumps(obj).encode("utf-8"))

    def redirect(self, loc, extra_headers=None):
        self.send_response(302)
        self.send_header("Location", loc)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()

    def proxy_openai(self, method):
        # Verify Bearer token against unified_api_key
        auth = self.headers.get("Authorization", "")
        with LOCK:
            expected = STATE.get("unified_api_key", "")
            prim_id = STATE.get("active_account", "")
            active_ids = get_active_ids_locked()
            if method == "POST":
                # Prefer idle backends (least inflight) so parallel requests use Hot-Standby
                # without queueing on -np 1 or thrashing Primary's KV cache.
                active_ids.sort(key=lambda aid: (INFLIGHT.get(aid, 0), 0 if aid == prim_id else 1))
            candidates = [
                (aid, STATE["accounts"][aid]["public_url"])
                for aid in active_ids
            ]

        if not expected or not hmac.compare_digest(auth, f"Bearer {expected}"):
            self.send_json(401, {"error": {"message": "Invalid API Key", "type": "invalid_request_error"}})
            return

        if not candidates:
            self.send_json(503, {"error": {"message": "No active Colab T4 backend available (pool is starting or offline).", "type": "server_error"}})
            return

        length = int(self.headers.get("Content-Length", "0"))
        req_body = self.rfile.read(length) if length > 0 else None

        headers_sent = False
        failed_ids = []
        last_err = None

        for idx, (cand_id, target_url) in enumerate(candidates):
            parsed = urllib.parse.urlparse(target_url)
            conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
            ctx = ssl.create_default_context() if parsed.scheme == "https" else None
            conn = (
                conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=600, context=ctx)
                if ctx else
                conn_cls(parsed.hostname, parsed.port or 80, timeout=600)
            )
            fwd_headers = {
                "Host": parsed.netloc,
                "Authorization": f"Bearer {expected}",
                "Accept": self.headers.get("Accept", "*/*"),
            }
            if self.headers.get("Content-Type"):
                fwd_headers["Content-Type"] = self.headers["Content-Type"]
            if req_body is not None:
                fwd_headers["Content-Length"] = str(len(req_body))

            inflight_counted = False
            try:
                if method == "POST":
                    with LOCK:
                        INFLIGHT[cand_id] = INFLIGHT.get(cand_id, 0) + 1
                    inflight_counted = True
                conn.request(method, self.path, body=req_body, headers=fwd_headers)
                resp = conn.getresponse()

                # Failover seamlessly to Hot-Standby if upstream proxy/tunnel returns 502/503/504/52x/530
                if resp.status in (502, 503, 504, 520, 521, 522, 523, 524, 530) and (idx + 1) < len(candidates):
                    last_err = f"HTTP {resp.status} {resp.reason}"
                    failed_ids.append(cand_id)
                    pool_log(f"[proxy] Upstream {last_err} di '{cand_id}', instant failover ke '{candidates[idx + 1][0]}'...")
                    try:
                        resp.read()
                    except Exception:
                        pass
                    continue

                if failed_ids:
                    # Hot-Standby took over after an earlier candidate failed -> promote it to Primary!
                    with LOCK:
                        if STATE["accounts"].get(cand_id, {}).get("status") == "ACTIVE":
                            STATE["active_account"] = cand_id
                        for fid in failed_ids:
                            fa = STATE["accounts"].get(fid)
                            if fa:
                                fa["fail_count"] = fa.get("fail_count", 0) + 1
                        save_state()
                    pool_log(f"[proxy] Failover 0s sukses: Primary pindah ke '{cand_id}'!")

                try:
                    self.send_response(resp.status, resp.reason)
                    ct = resp.getheader("Content-Type") or "application/json"
                    self.send_header("Content-Type", ct)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    cl = resp.getheader("Content-Length")
                    is_chunked = (cl is None) or ("text/event-stream" in ct)
                    if is_chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    else:
                        self.send_header("Content-Length", cl)
                    self.end_headers()
                    headers_sent = True

                    while True:
                        chunk = resp.read1(4096)
                        if not chunk:
                            break
                        if is_chunked:
                            self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        else:
                            self.wfile.write(chunk)
                        self.wfile.flush()
                    if is_chunked:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    return
                except (BrokenPipeError, ConnectionResetError):
                    pool_log(f"[proxy] Client memutus koneksi saat menerima respons dari '{cand_id}' (kemungkinan client timeout)")
                    return
            except Exception as e:
                last_err = e
                failed_ids.append(cand_id)
                pool_log(f"[proxy] Upstream error on '{cand_id}': {e}")
                if headers_sent:
                    return
                if (idx + 1) < len(candidates):
                    pool_log(f"[proxy] Instant failover ke '{candidates[idx + 1][0]}'...")
                    continue
            finally:
                if inflight_counted:
                    with LOCK:
                        INFLIGHT[cand_id] = max(0, INFLIGHT.get(cand_id, 1) - 1)
                try:
                    conn.close()
                except Exception:
                    pass

        if not headers_sent:
            try:
                self.send_json(502, {"error": {"message": f"Upstream Colab error: {last_err}", "type": "server_error"}})
            except Exception:
                pass

    def do_OPTIONS(self):
        if self.path.startswith("/v1/"):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path.startswith("/v1/") or path == "/health":
            self.proxy_openai("GET")
            return

        if path == "/login":
            self.send_html(200, LOGIN_HTML.replace("__ERR__", ""))
            return
        if not self.is_authed():
            if path.startswith("/api/"):
                self.send_json(401, {"error": "unauthorized"})
            else:
                self.redirect("/login")
            return
        if path == "/":
            self.send_html(200, DASHBOARD_HTML)
        elif path == "/api/status":
            with LOCK:
                resp = {
                    "pool_enabled": STATE["pool_enabled"],
                    "target_active": STATE.get("target_active", 2),
                    "unified_api_key": STATE["unified_api_key"],
                    "model_id": STATE["model_id"],
                    "active_account": STATE["active_account"],
                    "prewarming_account": STATE["prewarming_account"],
                    "rotate_minutes": STATE["rotate_minutes"],
                    "cooldown_minutes": STATE["cooldown_minutes"],
                    "accounts": {k: dict(v) for k, v in STATE["accounts"].items()},
                    "now": int(time.time()),
                }
            resp["logs"] = read_pool_logs()
            self.send_json(200, resp)
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path

        if path.startswith("/v1/"):
            self.proxy_openai("POST")
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8", errors="ignore")

        if path == "/login":
            form = urllib.parse.parse_qs(body)
            pw = (form.get("password") or [""])[0]
            with LOCK:
                cur_pw = STATE.get("panel_password") or PANEL_PASSWORD
            if cur_pw and hmac.compare_digest(pw, cur_pw):
                tok = secrets.token_hex(32)
                VALID_TOKENS.add(tok)
                self.redirect("/", {"Set-Cookie": f"qwen4_session={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000"})
            else:
                self.send_html(401, LOGIN_HTML.replace("__ERR__", '<div class="err">Password salah.</div>'))
            return

        if path == "/logout":
            c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
            m = c.get("qwen4_session")
            if m:
                VALID_TOKENS.discard(m.value)
            self.redirect("/login", {"Set-Cookie": "qwen4_session=; Path=/; Max-Age=0"})
            return

        if not self.is_authed():
            self.send_json(401, {"error": "unauthorized"})
            return

        data = {}
        if body:
            try:
                data = json.loads(body)
            except Exception:
                pass
        acct_id = sanitize_id(data.get("acct_id", ""))

        if path == "/api/oauth/start":
            self.send_json(200, start_oauth_flow(acct_id))
        elif path == "/api/oauth/code":
            self.send_json(200, submit_oauth_code(acct_id, data.get("code", "")))
        elif path == "/api/pool/on":
            with LOCK:
                STATE["pool_enabled"] = True
                active_ids = get_active_ids_locked()
                target_active = max(1, min(4, int(STATE.get("target_active", 2))))
                save_state()
            pool_log("POOL -> ON")
            if len(active_ids) < target_active:
                threading.Thread(
                    target=perform_handover,
                    args=(None, "manual pool ON", None, len(active_ids) == 0),
                    daemon=True
                ).start()
            self.send_json(200, {"ok": True})
        elif path == "/api/pool/off":
            with LOCK:
                STATE["pool_enabled"] = False
                STATE["active_account"] = ""
                to_stop = [
                    aid for aid, a in STATE["accounts"].items()
                    if a.get("status") == "ACTIVE"
                ]
                save_state()
            pool_log(f"POOL -> OFF (stopping {len(to_stop)} active VM)")
            if to_stop:
                def _stop_all(ids):
                    for aid in ids:
                        stop_account_vm(aid, False)
                threading.Thread(target=_stop_all, args=(to_stop,), daemon=True).start()
            self.send_json(200, {"ok": True})
        elif path == "/api/pool/rotate":
            with LOCK:
                cur_prim = STATE.get("active_account", "")
            threading.Thread(
                target=perform_handover,
                args=(None, "manual rotation", cur_prim or None, True),
                daemon=True
            ).start()
            self.send_json(200, {"ok": True})
        elif path == "/api/pool/settings":
            target_act = max(1, min(4, int(data.get("target_active", STATE.get("target_active", 2)))))
            rot = max(30, min(660, int(data.get("rotate_minutes", 180))))
            cd = max(15, min(1440, int(data.get("cooldown_minutes", 360))))
            with LOCK:
                STATE["target_active"] = target_act
                STATE["rotate_minutes"] = rot
                STATE["cooldown_minutes"] = cd
                save_state()
            pool_log(f"Jadwal diupdate: target_active={target_act}, rotasi={rot} menit, cooldown={cd} menit")
            self.send_json(200, {"ok": True})
        elif path == "/api/security/password":
            old_pw = data.get("old_password", "")
            new_pw = data.get("new_password", "").strip()
            with LOCK:
                cur_pw = STATE.get("panel_password") or PANEL_PASSWORD
                if not cur_pw or not hmac.compare_digest(old_pw, cur_pw):
                    self.send_json(400, {"ok": False, "error": "Password lama salah."})
                    return
                if len(new_pw) < 6:
                    self.send_json(400, {"ok": False, "error": "Password baru minimal 6 karakter."})
                    return
                STATE["panel_password"] = new_pw
                save_state()
            update_env_password(new_pw)
            # Keep only current user's session token active
            c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
            cur_tok = c.get("qwen4_session").value if c.get("qwen4_session") else None
            VALID_TOKENS.clear()
            if cur_tok:
                VALID_TOKENS.add(cur_tok)
            pool_log("Password panel berhasil diubah dari Web UI.")
            self.send_json(200, {"ok": True})
        elif path == "/api/acct/promote":
            threading.Thread(target=perform_handover, args=(acct_id, "manual promote " + acct_id, None, True), daemon=True).start()
            self.send_json(200, {"ok": True})
        elif path == "/api/acct/activate":
            with LOCK:
                STATE["pool_enabled"] = True
                save_state()
            threading.Thread(target=perform_handover, args=(acct_id, "manual switch to " + acct_id), daemon=True).start()
            self.send_json(200, {"ok": True})
        elif path == "/api/acct/stop":
            threading.Thread(target=stop_account_vm, args=(acct_id, True), daemon=True).start()
            self.send_json(200, {"ok": True})
        elif path == "/api/acct/force-stop":
            threading.Thread(target=force_stop_account, args=(acct_id,), daemon=True).start()
            self.send_json(200, {"ok": True})
        elif path == "/api/acct/reset-cd":
            with LOCK:
                a = STATE["accounts"].get(acct_id)
                if a:
                    a["status"] = "STANDBY"
                    a["cooldown_until"] = 0
                    a["last_error"] = ""
                    save_state()
            pool_log(f"[{acct_id}] Cooldown direset -> STANDBY")
            self.send_json(200, {"ok": True})
        elif path == "/api/acct/delete":
            def _del():
                stop_account_vm(acct_id, put_cooldown=False)
                with LOCK:
                    STATE["accounts"].pop(acct_id, None)
                    save_state()
                shutil.rmtree(acct_dir(acct_id), ignore_errors=True)
                pool_log(f"[{acct_id}] Akun dihapus dari pool.")
            threading.Thread(target=_del, daemon=True).start()
            self.send_json(200, {"ok": True})
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()


if __name__ == "__main__":
    if not PANEL_PASSWORD:
        raise SystemExit("PANEL_PASSWORD env var must be set!")
    save_state()
    pool_log("Qwen4 Smart Rotation Pool started.")
    threading.Thread(target=pool_manager_loop, daemon=True).start()
    srv = ThreadingHTTPServer((PANEL_BIND, PANEL_PORT), Handler)
    print(f"Qwen4 Pool listening on http://{PANEL_BIND}:{PANEL_PORT}", flush=True)
    srv.serve_forever()
