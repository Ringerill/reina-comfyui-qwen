#!/usr/bin/env bash
# Solo lanza el servidor HTTP (puerto 3000). La descarga de WAI v17 con
# verificacion sha256 y el entrenamiento ocurren en POST /start (server.py),
# para que Salad vea /health y /ready antes de subir el dataset.
set -euo pipefail
mkdir -p "${DATA_DIR:-/data/reina-fujimura}" "${OUTPUT_DIR:-/output}/logs" \
         "$(dirname "${MODEL_PATH:-/models/waiIllustriousSDXL_v170.safetensors}")"
if [ -z "${TRAINER_TOKEN:-}" ] && [ "${TRAINER_ALLOW_NO_AUTH:-}" != "1" ]; then
  echo '{"event":"fatal","error":"TRAINER_TOKEN not set; /ready will be 503 and protected endpoints refuse"}' >&2
fi
exec python3 /app/server.py
