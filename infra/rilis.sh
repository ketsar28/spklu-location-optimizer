#!/usr/bin/env bash
# Memasang satu versi di server: ./rilis.sh 2.1.0
# Bila versi baru tidak sehat, versi sebelumnya dijalankan lagi.
set -euo pipefail
cd "$(dirname "$0")"

versi="${1:-}"
[[ "$versi" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Pakai: ./rilis.sh 2.1.0"; exit 1; }
lama="$(cat .env 2>/dev/null || true)"
situs=/var/www/spklu-optimizer

sudo SPKLU_TAG="$versi" docker compose pull --quiet
echo "SPKLU_TAG=$versi" > .env
if ! sudo docker compose up -d --wait --wait-timeout 120; then
  sudo docker compose logs --tail 30
  [[ -n "$lama" ]] && { echo "$lama" > .env; sudo docker compose up -d --wait; }
  echo "Versi $versi gagal dijalankan. Keadaan dikembalikan ke: ${lama:-belum ada versi}"
  exit 1
fi

# Halaman pengenalan ikut di dalam image, dan disajikan langsung oleh nginx.
sudo mkdir -p "$situs"
sudo docker compose cp web:/app/situs/hasil/. "$situs"
sudo chmod -R a+rX "$situs"
echo "Versi $versi berjalan."
