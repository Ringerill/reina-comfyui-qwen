# Ambiente Qwen: ComfyUI nuevo + comfyui-api de Salad.
# Base oficial Salad mas nueva verificada 2026-12-29 (GHCR, 277 tags):
# comfy0.35.0-api1.19.2-torch2.13.0-cuda13.0-runtime. Qwen-Image 2.1 exige
# ComfyUI >=0.37 (recomendado >=0.40); se actualiza el core a v0.50.0
# (release 2026-12-23) conservando torch/CUDA de la base.
# OJO: CUDA 13.0 exige driver compatible en el nodo Salad; si un nodo
# 3090 lo rechaza, reconstruir con BASE_IMAGE cuda12.8 (comfy0.8.2) y el
# mismo checkout: requirements de v0.50 no fijan torch.
ARG BASE_IMAGE=ghcr.io/saladtechnologies/comfyui-api:comfy0.35.0-api1.19.2-torch2.13.0-cuda13.0-runtime
FROM ${BASE_IMAGE}

ARG COMFY_VERSION=v0.50.0
ENV PIP_BREAK_SYSTEM_PACKAGES=1 UV_BREAK_SYSTEM_PACKAGES=1

RUN cd /opt/ComfyUI \
 && git fetch --depth 1 origin tag ${COMFY_VERSION} \
 && git checkout ${COMFY_VERSION} \
 && python -c 'import importlib.metadata as m; print("\n".join(f"{p}=={m.version(p)}" for p in ("torch","torchvision")))' > /opt/pytorch-constraints.txt \
 && uv pip install --no-cache-dir --system -c /opt/pytorch-constraints.txt -r requirements.txt \
 && python -c "import comfy.sd, comfy.text_encoders.qwen_image21" \
 && grep -rq "TextEncodeQwenImage21" /opt/ComfyUI/comfy_extras/ \
 && echo "Qwen-Image 2.1 OK en ComfyUI ${COMFY_VERSION}"

# comfyui-api (binario de la base) sigue siendo el CMD y lee MANIFEST_JSON.
ENV PORT=3000
EXPOSE 3000
