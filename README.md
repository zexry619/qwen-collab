# Qwen4-35B-A3B on Google Colab T4 — Smart Rotation Pool & Unified OpenAI API

Menjalankan **Qwen4-35B-A3B** (*abliterated/uncensored*, **128K context**, **~40–45 tok/s**) secara otomatis di **Google Colab Free Tier (Tesla T4 15 GB VRAM)** menggunakan `google-colab-cli` + `llama.cpp`, lengkap dengan:

- **Web Control Panel ber-password** (zero external Python dependencies, ~20 MB RAM — cocok untuk VPS 1 GB RAM).
- **Login Multi-Akun Google Colab langsung dari browser** (OAuth2 code flow terisolasi per akun via `XDG_DATA_HOME` / `XDG_CONFIG_HOME`).
- **Smart Single-Active Rotation Pool (Zero-Downtime Handover):**
  - Hanya **1 akun Colab** yang aktif berjalan pada kondisi normal; akun lain dalam status `STANDBY` atau `COOLDOWN`.
  - Sebelum sesi aktif mencapai batas rotasi (default **180 menit / 3 jam**), pool otomatis melakukan **pre-warm** akun `STANDBY` berikutnya di background.
  - Begitu akun baru `READY`, trafik dialihkan secara atomik lalu akun lama dimatikan (`colab stop`) dan masuk `COOLDOWN` (default **360 menit / 6 jam**).
  - **Reactive Failover:** health check HTTP tiap 2 menit + kernel keep-alive tiap 8 menit; jika akun aktif mati mendadak, pool langsung menyalakan akun cadangan.
- **Unified Permanent OpenAI-Compatible API (`/v1/*`):**
  - Satu **Base URL** dan **API Key** permanen (`https://<domain>/v1`) yang mendukung real-time SSE streaming dan otomatis meneruskan request ke akun Colab yang sedang aktif.

---

## Arsitektur

```
Client / Coding Agent
   │  POST https://<domain>/v1/chat/completions  (Bearer UNIFIED_API_KEY)
   ▼
Angie / Nginx (HTTPS + SSE unbuffered)
   ▼
panel.py (VPS 127.0.0.1:8787) ── Smart Rotation Pool + OAuth2 Multi-Account + Keepalive
   │  (routing ke akun ACTIVE; pre-warm akun STANDBY sebelum rotasi)
   ▼
Cloudflare Quick Tunnel (trycloudflare.com)
   ▼
Google Colab T4 VM (15 GB VRAM, 12 GB RAM)
   └─ llama-server (b13046 CUDA 12.8) @ 127.0.0.1:18080
        • Model : SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF (IQ2_S, 12.47 GB, 100% VRAM)
        • PLE   : ngram-IQ4_NL.gguf (10.73 GB, mmap --lazy-mode on di RAM/Disk)
        • Spec  : Native MTP (--spec-type draft-mtp --spec-draft-n-max 2)
        • Ctx   : 131,072 (128K), Flash Attention, KV q4_0/q4_0
```

---

## Hasil Benchmark Terukur

| Platform | Model & Quant | Context | VRAM | Decode Speed (Warm) | Prefill |
|---|---|---|---|---|---|
| **Colab Free 1×T4** (15 GB VRAM, 12 GB RAM) | `SC117 IQ2_S` GSQ-RCO + `ngram-IQ4_NL` + `draft-mtp` | **128K** (`131072`) | 14,1 / 15,3 GB | **40–45,7 tok/s** | **110–154 tok/s** |
| **Colab Free 1×T4** | `AtomicChat IQ2_XXS` + `draft-mtp` | 128K | 13,1 / 15,3 GB | 35,6 tok/s | 30–83 tok/s |
| **Colab Free 1×T4** | `alesha-pro IQ3_XXS` (`--n-cpu-moe 10`) | 128K | 13,7 / 15,3 GB | 8,6 tok/s *(bottleneck 2 vCPU)* | 12 tok/s |
| **Kaggle 2×T4** (30 GB VRAM, 31 GB RAM) | `alesha-pro IQ3_S` + `ngram-Q8_0` + `draft-mtp` (`--split-mode tensor`) | **262K** (`262144`) | 12,7 GB × 2 | *(lihat `kaggle_qwen4_2xt4.py`)* | — |

---

## Struktur File

- `panel.py` — Web Control Panel, Smart Rotation Pool, OAuth2 multi-account manager, dan Unified OpenAI SSE proxy (pure Python 3 stdlib).
- `deploy_qwen4_colab.py` — Skrip CLI standalone untuk deploy 1 akun Colab T4 dari terminal lokal.
- `kaggle_qwen4_2xt4.py` — Skrip 1-cell siap paste untuk Kaggle Notebook (`GPU T4 x2`, 30 GB VRAM, `--split-mode tensor`, `IQ3_S` + `ngram-Q8_0` + `262K`).
- `keepalive.sh` — Loop keep-alive sederhana untuk CLI standalone.
- `.env.example` — Contoh environment variables untuk `panel.py`.
- `deploy/qwen4-panel.service.example` — Unit file `systemd` untuk VPS Ubuntu.
- `deploy/angie-collab.conf.example` — Contoh reverse proxy HTTPS (Angie/Nginx) dengan SSE streaming non-buffered.
- `HANDOVER.md` — Dokumen handover teknis untuk AI agent / developer berikutnya.

---

## Instalasi di VPS Ubuntu (24.04)

### 1. Install `uv` & `google-colab-cli` (dengan `keyrings.alt`)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv tool install --with keyrings.alt google-colab-cli
```
> **Penting:** `keyrings.alt` wajib di Linux server headless agar token OAuth Google Colab tersimpan permanen tanpa GNOME Keyring.

### 2. Clone & Konfigurasi Panel
```bash
git clone git@github.com:zexry619/qwen-collab.git ~/qwen4-panel
cd ~/qwen4-panel
cp .env.example .env
nano .env   # Ubah PANEL_PASSWORD
chmod 600 .env
```

### 3. Jalankan sebagai `systemd` Service
```bash
sudo cp deploy/qwen4-panel.service.example /etc/systemd/system/qwen4-panel.service
sudo systemctl daemon-reload
sudo systemctl enable --now qwen4-panel.service
sudo systemctl status qwen4-panel.service
```

### 4. Pasang Reverse Proxy HTTPS (Angie / Nginx)
Salin `deploy/angie-collab.conf.example`, sesuaikan `server_name`, lalu reload Angie/Nginx.

### 5. Tambah Akun Google Colab dari Web UI
1. Buka `https://<domain-anda>` dan login dengan `PANEL_PASSWORD`.
2. Di bagian **+ Tambah / Login Akun Google Colab Baru**, masukkan label akun (misal `akun1`, `akun2`, `akun3`) → klik **1. Buat Link Login Google**.
3. Buka link login di browser, login akun Google, copy **authorization code**, paste ke form → klik **3. Verifikasi & Simpan Akun**.
4. Klik **POOL ON** dan salin **Unified Base URL** serta **Unified API Key** untuk dipakai di client / coding agent.

---

## Contoh Pemakaian OpenAI API

```bash
curl https://<domain-anda>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <UNIFIED_API_KEY>" \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Halo! Jelaskan singkat apa itu Docker."}],
    "max_tokens": 256,
    "temperature": 1.0,
    "stream": true
  }'
```

---

## Catatan Teknis & Gotcha Penting

1. **Wajib `-fit off` di `llama-server`:** Auto-fit bawaan `llama.cpp` tidak memperhitungkan lazy `mmap` pada tabel PLE sehingga akan membatalkan offload GPU dan jatuh ke CPU (~1,3 tok/s).
2. **Wajib `ngram-IQ4_NL.gguf` (10,73 GB) di Colab 12 GB RAM:** Jangan pakai `ngram-Q8_0.gguf` (20,27 GB) di Colab T4 karena melebihi RAM 12 GB dan memicu *disk thrashing* berat (`>60s` per prompt). `ngram-Q8_0` hanya cocok di Kaggle (31 GB RAM) atau PC lokal RAM ≥32 GB.
3. **Wajib `LD_LIBRARY_PATH` mencakup folder `cudart`:** Binary rilis `cudart-llama-b13046-bin-ubuntu-cuda-12.8-x64.tar.gz` terekstrak di folder terpisah; tanpa path ini `llama-server --list-devices` akan melaporkan `(none)`.
4. **Port internal Colab:** Port `8080` dipakai oleh proxy Colab—gunakan port `18080`.
5. **Speculative Decoding (`draft-mtp` vs `draft-dflash2`):** Pada bobot *abliterated* (`SC117` / `alesha-pro`), `draft-dflash2` (dilatih di base model) hanya mendapat ~11,8% acceptance, sedangkan native **`draft-mtp`** (`--spec-type draft-mtp --spec-draft-n-max 2`) mendapat **50%–72% acceptance** dan mendongkrak kecepatan dari ~24 tok/s ke **~40–45 tok/s**.
6. **Cloudflare WAF & User-Agent:** Jika domain berada di balik Cloudflare Proxy, beberapa HTTP client dengan User-Agent default seperti `Python-urllib` dapat terkena HTTP 403 WAF; gunakan SDK OpenAI standar atau set header `User-Agent` normal.
