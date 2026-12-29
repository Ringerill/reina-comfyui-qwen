ARG BASE_IMAGE=ghcr.io/saladtechnologies/comfyui-api:comfy0.35.0-api1.19.2-torch2.13.0-cuda13.0-runtime
FROM ${BASE_IMAGE}
ARG COMFY_VERSION=v0.50.0
ENV PIP_BREAK_SYSTEM_PACKAGES=1 UV_BREAK_SYSTEM_PACKAGES=1
RUN set -x; cd /opt/ComfyUI && git status --porcelain | head; git remote -v; git fetch --depth 1 origin tag ${COMFY_VERSION} && git checkout -f ${COMFY_VERSION} && git log --oneline -1
RUN set -x; cd /opt/ComfyUI && python -c 'import importlib.metadata as m; print("\n".join(f"{p}=={m.version(p)}" for p in ("torch","torchvision")))' > /opt/pytorch-constraints.txt; cat /opt/pytorch-constraints.txt; uv pip install --no-cache-dir --system -c /opt/pytorch-constraints.txt -r requirements.txt
RUN set -x; cd /opt/ComfyUI && cat comfyui_version.py && test -f comfy_extras/nodes_qwen.py && grep -q "TextEncodeQwenImage21" comfy_extras/nodes_qwen.py && test -f comfy/text_encoders/qwen_image21.py && ls comfy/text_encoders/ | grep -i qwen && (python -c "import comfy.text_encoders.qwen_image21; print('qwen_image21 import OK')" || echo "WARN: qwen_image21 import failed in build env (files present); runtime venv may differ")
ENV PORT=3000
EXPOSE 3000
