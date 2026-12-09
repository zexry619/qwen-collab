# AI Handover Context: `qwen-collab`

Dokumen ini disiapkan khusus agar **AI agent / developer berikutnya** bisa langsung memahami seluruh sistem, konfigurasi produksi di VPS, hasil riset tuning, dan cara troubleshooting tanpa perlu mengulang eksperimen dari nol.

---

## 1. Tujuan Sistem
Menyediakan endpoint OpenAI-compatible permanen untuk **Qwen4-35B-A3B (Uncensored / Abliterated)** dengan biaya **$0** menggunakan **Google Colab Free Tier (Tesla T4)** yang dirotasi secara otomatis antar beberapa akun Google melalui sebuah **VPS control plane**.

---

## 2. Deployment Produksi Saat Ini (Ringkasan Tanpa Secret)
- **VPS:** Ubuntu 24.04 x86_64 (~954 MB RAM, Oracle Cloud) — akses via `ssh ubuntu@<VPS_IP>`.
- **Direktori Aplikasi di VPS:** `/home/ubuntu/qwen4-panel/`
  - `panel.py` — server utama (pure Python 3 stdlib, ~20 MB RAM).
  - `.env` — menyimpan `PANEL_PASSWORD`, `PANEL_PORT=8787`, `PANEL_BIND=127.0.0.1`, `COLAB_BIN`. *(chmod 600, tidak di-commit ke git)*
  - `state_pool.json` — state runtime pool, daftar akun, status `ACTIVE`/`STANDBY`/`COOLDOWN`, `unified_api_key`, `panel_password`, timer rotasi/cooldown. *(chmod 600, tidak di-commit)*
  - `pool.log` — log aktivitas pool manager, pre-warm, handover, failover, dan keep-alive.
  - `accounts/<acct_id>/data/python_keyring/keyring_pass.cfg` & `accounts/<acct_id>/config/colab-cli/` — kredensial OAuth2 & state sesi Colab terisolasi per akun.
- **Systemd Service:** `/etc/systemd/system/qwen4-panel.service`
  - Cek status: `sudo systemctl status qwen4-panel.service`
  - Restart: `sudo systemctl restart qwen4-panel.service`
  - Log service: `sudo journalctl -u qwen4-panel.service -n 50`
- **Reverse Proxy (Docker `angie`):**
  - Config vhost: `/home/ubuntu/angie/conf.d/collab.conf`
  - Domain: `https://collab.zekri.my.id` (ACME SSL `acme le` + Cloudflare Proxy, `proxy_buffering off` untuk SSE streaming)
  - Test & reload: `sudo docker exec angie angie -t && sudo docker exec angie angie -s reload`

---

## 3. Arsitektur `panel.py`
`panel.py` menjalankan dua hal dalam satu proses ringan (`ThreadingHTTPServer`):
1. **Web Control Panel (`/`, `/login`, `/api/*`):**
   - Autentikasi password (`PANEL_PASSWORD` / `state_pool.json`), cookie `HttpOnly; SameSite=Lax`, fitur ubah password langsung dari UI (`/api/security/password`).
   - Browser-based Google OAuth2 login (`/api/oauth/start` + `/api/oauth/code`) yang memanggil `colab whoami` di direktori `XDG_DATA_HOME` & `XDG_CONFIG_HOME` terpisah per akun.
   - Kontrol `POOL ON / OFF`, `Rotate Sekarang (Pre-warm)`, `Aktifkan / Stop / Reset CD / Hapus` per akun, serta edit `rotate_minutes` (default 180m) & `cooldown_minutes` (default 360m).
2. **Unified OpenAI Proxy (`/v1/*`, `/health`):**
   - Memverifikasi `Authorization: Bearer <unified_api_key>`.
   - Meneruskan request ke `public_url` akun yang sedang `ACTIVE`.
   - Menggunakan `resp.read1(4096)` + HTTP/1.1 `Transfer-Encoding: chunked` + `X-Accel-Buffering: no` agar token SSE mengalir real-time tanpa buffering.
3. **Background Pool Manager (`pool_manager_loop`):**
   - **Proactive Pre-Warm:** saat uptime akun `ACTIVE` ≥ `rotate_minutes`, menyalakan akun `STANDBY` berikutnya di background. Setelah tunnel publik akun baru siap, trafik `/v1/*` dialihkan secara atomik, tunggu 15 detik, lalu jalankan `colab stop` pada akun lama dan tandai `COOLDOWN`.
   - **Health Check & Reactive Failover:** cek HTTP `/health` tiap 2 menit; jika gagal 2× berturut-turut, tandai akun aktif `COOLDOWN` dan langsung failover ke akun `STANDBY` berikutnya.
   - **Kernel Keep-Alive:** menjalankan `colab exec` ringan tiap 8 menit ke akun `ACTIVE` agar Colab tidak memutus VM karena *idle timeout* (~90 menit).

---

## 4. Temuan Riset & Tuning (Jangan Diubah Sembarangan!)
1. **Kenapa bukan NInfer (`Neroued/ninfer`)?**
   - NInfer hanya mendukung arsitektur Blackwell (`sm_120a` / `sm_121a`, yaitu Colab G4 / RTX 5090 / DGX Spark) dan menolak Tesla T4 (`sm_75`).
2. **Model Sweet Spot untuk Colab Free 1×T4 (15 GB VRAM, 12 GB RAM, 2 vCPU):**
   - Main weights: `SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` (`IQ2_S`, **12,47 GB**) — muat **100% MoE di VRAM T4** (`-ngl 99 -fit off`, tanpa `--n-cpu-moe`).
   - PLE / N-gram table: `alesha-pro/.../ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` (**10,73 GB**) — **WAJIB `IQ4_NL`**, jangan `Q8_0` (20,27 GB) di Colab 12 GB RAM karena memicu *disk thrashing* (`>60s` per prompt).
   - Speculative decoding: **`--spec-type draft-mtp --spec-draft-n-max 2`** (acceptance 50–72%, decode **40–45 tok/s**). Hindari `draft-dflash2` pada model abliterated karena acceptance-nya hanya ~11,8%.
   - KV Cache & Context: **`-c 131072` (128K)** + `-fa on` + `--cache-type-k q4_0 --cache-type-v q4_0`. Menaikkan ke `192K` atau `K=q8_0` di 1×T4 akan menyentuh batas 15 GB VRAM dan melempar buffer `h_nextn` ke CPU.
   - Sampling resmi Qwen4 (`--reasoning on`): `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0`.
3. **Kaggle 2×T4 (30 GB VRAM, 31 GB RAM) — lihat `kaggle_qwen4_2xt4.py` — RUTE TUTUP (2026-12-09):** Kaggle saat ini tidak bisa dipakai, sehingga rute ini tidak lagi relevan; hasil di bawah hanya catatan historis.
   - `--split-mode row` gagal di T4 (`device CUDA0 does not support split buffers`).
   - **`--split-mode tensor`** berhasil seimbang penuh (`12.721 MiB` di GPU 0 & `12.721 MiB` di GPU 1) untuk `alesha-pro IQ3_S` (15,47 GB) + `ngram-Q8_0` (20,27 GB) + **`262K` context** + `K=q8_0/V=q4_0` + `draft-mtp`.
   - Di container Kaggle via SSH, `nvidia-smi` berada di `/opt/bin/nvidia-smi` dan butuh `LD_LIBRARY_PATH=/usr/local/nvidia/lib64`.
4. **Level 3: RPC antar 2 VM Colab — DIEVALUASI & SKIP (2026-12-09):**
    - **Mekanisme `llama.cpp` RPC** (terverifikasi dari docs `multi-gpu.md` + diskusi #9136 + sharedllm): worker menjalankan `rpc-server -H 0.0.0.0 -p 50052` (cuma advertise VRAM, tanpa model); primary menjalankan `llama-server --rpc <ip>:50052 -ngl 99`. Ini **pipeline/layer-split**, bukan tensor-parallel → **1 network round-trip per token**. Rule of thumb: RTT < 5 ms = overhead nyaris tak terlihat; ~50 ms = painful; ≥ 150 ms = tidak layak untuk decode.
    - **Fakta empiris antar VM Colab free tier (probe 2026-12-09, read-only via `colab exec`):**
      - Inbound TCP arbitrer antar VM **DIBLOKIR firewall** — akun3 ↔ akun9 external IP timeout 2500 ms, fails 6/6 di semua port (22/18080/50052). Raw `--rpc ip:50052` langsung **tidak bisa**; butuh mesh overlay (Tailscale/ZeroTier, WireGuard via outbound UDP).
      - Internal IP kedua VM **sama-sama `172.28.0.12`** (beda project/VPC) → komunikasi hanya via external IP; `ping` tidak tersedia di VM Colab (ukur via `socket.create_connection`).
      - RTT ke VPS Jakarta (proksi geolokasi): **akun3 = 1,4 ms** (region Asia), **akun9 = 167 ms** (US/Eropa). RTT akun3↔akun9 ≈ **150–200 ms** → decode turun dari 40–45 tok/s jadi ~5–7 tok/s.
    - **Verdict:** RPC antar VM **tidak layak** dengan penempatan region saat ini. Benefit RPC di sini murni kapasitas (IQ3_S 15,47 GB + 262K ctx di 30 GB VRAM gabungan), bukan speed — IQ2_S 12,47 GB sudah muat 100% di 1 T4.
    - **Syarat agar layak bila direvisit:** pair **region affinity** (dua akun satu region, RTT < 5 ms) + Tailscale untuk konektivitas (IP Colab berubah tiap restart). Region Colab free di-assign acak → perlu probe RTT dulu sebelum pair. Untuk speed tensor-split sungguhan hanya mungkin di 1 mesin 2 GPU → Kaggle (poin 3), bukan antar-VM.

---

## 5. Cara Update & Debugging Cepat di VPS
```bash
# 1. Edit panel.py di lokal, push ke git, lalu sync ke VPS:
scp panel.py ubuntu@<VPS_IP>:~/qwen4-panel/panel.py
ssh ubuntu@<VPS_IP> "sudo systemctl restart qwen4-panel.service && sudo systemctl status qwen4-panel.service --no-pager"

# 2. Lihat log rotasi & error:
ssh ubuntu@<VPS_IP> "tail -n 50 ~/qwen4-panel/pool.log"

# 3. Lihat status state pool:
ssh ubuntu@<VPS_IP> "cat ~/qwen4-panel/state_pool.json"

# 4. Tes endpoint streaming dari CLI:
curl -N https://collab.zekri.my.id/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <UNIFIED_API_KEY>" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Tes"}],"max_tokens":64,"stream":true}'
```

---

## 6. Ide Pengembangan Berikutnya (Opsional)
- **Persistent Login Sessions:** saat ini `VALID_TOKENS` disimpan di memori (`panel.py`), sehingga restart service mewajibkan login ulang ke Web UI. Bisa dipindah ke signed HMAC cookie agar tetap login meski service restart.
- **Per-Account Custom Config:** pilihan model/context per akun (misal jika salah satu akun punya Colab Pro+ / L4 / A100 / G4).
- **Dashboard Metrics:** menampilkan riwayat TPS, jumlah request yang diproxy, dan estimasi sisa kuota harian per akun.
- **API Key Rotation / Multiple Keys:** tombol regenerate `unified_api_key` langsung dari Web UI.
