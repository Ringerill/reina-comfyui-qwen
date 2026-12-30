# Imagen entrenador LoRA SDXL (Reina Fujimura / Illustrious) para SaladCloud.
# Construir y publicar ANTES de encender nada. No contiene dataset ni token:
# el dataset llega por POST /upload y el token por env TRAINER_TOKEN.
#
#   docker build -f Dockerfile.trainer -t <registro>/lora-reina-trainer:<tag> .
#
# Fijar SD_SCRIPTS_REF a un commit concreto en el build real para
# reproducibilidad:  --build-arg SD_SCRIPTS_REF=<sha>
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ARG SD_SCRIPTS_REF=sd3
ARG SD_SCRIPTS_REPO=https://github.com/kohya-ss/sd-scripts.git

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/models/hf-cache \
    HOME=/home/trainer \
    PORT=3000 \
    DATA_DIR=/data/reina-fujimura \
    OUTPUT_DIR=/output \
    MODEL_PATH=/models/waiIllustriousSDXL_v170.safetensors \
    CONFIG_DIR=/config \
    SD_SCRIPTS_DIR=/opt/sd-scripts \
    EXPECTED_DATASET_COUNT=50 \
    TOTAL_STEPS=2500

# git para sd-scripts; curl para HEALTHCHECK; libglib/libgomp para opencv-headless.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git ca-certificates curl libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# sd-scripts rama sd3 (acepta rama, tag o SHA). El commit resuelto queda
# en /opt/sd-scripts-commit.txt para auditar con que se entreno.
RUN set -eux; \
    mkdir -p /opt/sd-scripts; cd /opt/sd-scripts; \
    git init -q; \
    git remote add origin "${SD_SCRIPTS_REPO}"; \
    git fetch --depth 1 origin "${SD_SCRIPTS_REF}"; \
    git checkout -q FETCH_HEAD; \
    git rev-parse HEAD | tee /opt/sd-scripts-commit.txt; \
    test -f sdxl_train_network.py

COPY requirements-trainer.txt /opt/requirements-trainer.txt

# Constraints: pip NO debe mover torch de la imagen base (2.5.1/cu124),
# porque xformers 0.0.28.post3 y bitsandbytes 0.45.0 dependen de el.
RUN set -eux; \
    printf 'torch==2.5.1\ntorchvision==0.20.1\ntorchaudio==2.5.1\nnumpy==2.1.3\n' \
      > /opt/constraints.txt; \
    python -m pip install --upgrade "pip==24.3.1" "setuptools==75.6.0" "wheel==0.45.1"; \
    python -m pip install -c /opt/constraints.txt -r /opt/requirements-trainer.txt; \
    python -m pip install -c /opt/constraints.txt \
      --extra-index-url https://download.pytorch.org/whl/cu124 \
      "xformers==0.0.28.post3"; \
    python -m pip check

# Verificacion en build (sin GPU): si algo no importa o torch se movio,
# el build falla aqui y no en Salad facturando.
RUN set -eux; \
    python - <<'PYEOF'
import torch
assert torch.__version__.startswith("2.5.1"), torch.__version__
assert (torch.version.cuda or "").startswith("12.4"), torch.version.cuda
import xformers, bitsandbytes, accelerate, diffusers, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("xformers", xformers.__version__, "bitsandbytes", bitsandbytes.__version__)
print("accelerate", accelerate.__version__, "diffusers", diffusers.__version__,
      "transformers", transformers.__version__)
PYEOF
    cd /opt/sd-scripts && python sdxl_train_network.py --help > /tmp/sdxl-help.txt \
      && head -5 /tmp/sdxl-help.txt

# Config de entrenamiento (dim 32 / alpha 16 / 2500 steps) y servidor stdlib.
COPY train_config.toml dataset.toml sample_prompts.txt /config/
COPY server.py /app/server.py
COPY entrypoint.sh /entrypoint.sh
RUN python -m py_compile /app/server.py \
 && chmod +x /entrypoint.sh \
 && useradd --create-home --uid 10001 trainer \
 && mkdir -p /data/reina-fujimura /output/logs /models/hf-cache /app \
 && chown -R trainer:trainer /data /output /models /app /config /home/trainer \
 && chmod 700 /data /output /models

USER trainer
WORKDIR /app
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://127.0.0.1:3000/health || exit 1
ENTRYPOINT ["/entrypoint.sh"]
