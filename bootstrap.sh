#!/usr/bin/env bash
set -euxo pipefail
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=/models/hf-cache PORT=3000
export DATA_DIR=/data/reina-fujimura OUTPUT_DIR=/output MODEL_PATH=/models/waiIllustriousSDXL_v170.safetensors
export CONFIG_DIR=/config SD_SCRIPTS_DIR=/opt/sd-scripts EXPECTED_DATASET_COUNT=50 TOTAL_STEPS=2500
mkdir -p /data/reina-fujimura /output/logs /models/hf-cache /config /app
cp train_config.toml dataset.toml sample_prompts.txt /config/
cp server.py /app/server.py
python3 -m pip install --no-cache-dir --break-system-packages \
  accelerate==1.2.1 transformers==4.48.0 diffusers==0.32.2 huggingface-hub==0.26.2 \
  safetensors ftfy einops albumentations==1.4.18 opencv-python-headless \
  pytorch-lightning bitsandbytes prodigyopt lion-pytorch schedulefree pytorch-optimizer \
  open-clip-torch timm voluptuous imagesize rich toml tensorboard matplotlib
if [ ! -f /opt/sd-scripts/sdxl_train_network.py ]; then
  rm -rf /opt/sd-scripts; mkdir -p /opt/sd-scripts; cd /opt/sd-scripts
  git init -q; git remote add origin https://github.com/kohya-ss/sd-scripts.git
  git fetch --depth 1 origin sd3; git checkout -q FETCH_HEAD; git rev-parse HEAD
fi
cd /app
exec python3 server.py
