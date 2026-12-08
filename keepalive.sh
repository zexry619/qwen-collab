#!/usr/bin/env bash
SESSION="${1:-qwen4-t4}"
while true; do
  sleep 600
  echo "[$(date -Iseconds)] pinging Colab session $SESSION..." >> /tmp/qwen4_keepalive.log
  echo "import urllib.request; print('keepalive', urllib.request.urlopen('http://127.0.0.1:18080/health', timeout=5).status)" \
    | colab exec -s "$SESSION" --timeout 30 >> /tmp/qwen4_keepalive.log 2>&1 || true
done
