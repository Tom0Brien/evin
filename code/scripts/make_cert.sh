#!/usr/bin/env bash
# Self-signed TLS certificate for the dashboard (valid 2 years). Your browser will warn once;
# accept it on each device. With Tailscale you can instead run `tailscale cert` for a trusted one.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p certs
HOST=$(hostname)
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 730 \
  -keyout certs/key.pem -out certs/cert.pem -subj "/CN=${HOST}.local" \
  -addext "subjectAltName=DNS:${HOST}.local,DNS:${HOST},DNS:localhost,IP:127.0.0.1"
chmod 600 certs/key.pem
echo "wrote certs/cert.pem and certs/key.pem"
