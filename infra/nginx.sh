#!/usr/bin/env bash
# Memasang nginx.conf yang baru di server yang sudah berjalan: ./nginx.sh
# Baris HTTPS buatan certbot dipertahankan. Bila susunannya salah, yang lama dipasang lagi.
set -euo pipefail
cd "$(dirname "$0")"

baru="${1:-nginx.conf}"
tujuan="${2:-/etc/nginx/sites-available/spklu.ketsarali.my.id}"
domain="$(awk '$1 == "server_name" { sub(";", "", $2); print $2; exit }' "$baru")"
https="$(grep -E '^ +(listen .*443|ssl_|include /etc/letsencrypt)' "$tujuan" || true)"
[[ -n "$https" ]] || { echo "Baris HTTPS tidak ditemukan. Pakai langkah server baru di panduan."; exit 1; }

cp "$tujuan" nginx.lama
{
  https="$https" awk '
    /^    listen 80;/ { print ENVIRON["https"]; next }
    /^    listen \[::\]:80;/ { next }
    { print }' "$baru"
  printf '\nserver {\n    listen 80;\n    listen [::]:80;\n    server_name %s;\n' "$domain"
  printf '    return 301 https://$host$request_uri; # managed by Certbot\n}\n'
} > nginx.siap
[[ -n "${2:-}" ]] && exit 0 # hanya menyusun, untuk dicoba di komputer sendiri

sudo cp nginx.siap "$tujuan"
if ! sudo nginx -t; then
  sudo cp nginx.lama "$tujuan"
  echo "Aturan baru ditolak. Yang lama dipasang lagi."
  exit 1
fi
sudo systemctl reload nginx
echo "Aturan nginx terbaru berjalan. Yang lama disimpan di nginx.lama."
