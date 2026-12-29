# Dos ambientes intercalables: SDXL Illustrious y Qwen Noct

## Estructura
- **sdxl** → grupo existente `royal-pain-comfyui`, imagen Salad
  `comfy0.7.0-api1.16.1-torch2.8.0-cuda12.8-runtime`, manifiesto
  Illustrious en `scripts/deploy_salad.py`. Intacto, no se recrea.
- **qwen** → grupo nuevo `reina-qwen-noct`, imagen propia
  (`Dockerfile.qwen`: base Salad `comfy0.35.0-api1.19.2` + core
  ComfyUI actualizado a v0.50.0), manifiesto `manifest-qwen-noct.yaml`
  (Noct + encoder + VAE + LoRA GPT-Image-2 + RealESRGAN, ~17,5 GB).
- Alternar: `deploy_ambientes.py switch sdxl|qwen` (stop del otro,
  start de este). Cada grupo conserva imagen y manifiesto.
- Aviso honesto: el disco Salad es efímero; los modelos se
  redescargan en cada arranque en frío de cada ambiente. Dos grupos
  evitan reconfigurar, no la descarga de modelos.

## Rutas investigadas (2026-12-29)
1. Imagen pública Salad: la más nueva en GHCR es comfy0.35.0
   (277 tags revisados); Qwen-Image 2.1 exige >=0.37. No sirve.
2. Imagen comunitaria con comfyui-api >=0.40: no se encontró ninguna
   pública compatible (las comunitarias con Qwen 2.1 son ComfyUI
   pelado, sin la API de Salad ni su manifiesto).
3. Actualizar core vía manifiesto: el manifiesto solo hace
   apt/pip/custom_nodes/modelos antes de arrancar; no hay hook para
   actualizar el core y reiniciar de forma fiable. Descartado.
4. **Imagen propia (elegida)**: Dockerfile.qwen sobre la base Salad,
   checkout v0.50.0 + requirements conservando torch/CUDA, con
   verificación en build de `qwen_image21` y `TextEncodeQwenImage21`.

## Lo que falta del usuario (sin claves en el chat)
Publicar la imagen exige una cuenta de registry. Ruta recomendada,
sin crear tokens: GitHub Actions con el GITHUB_TOKEN del repo.
1. Crear un repo en GitHub (p. ej. `reina-comfyui-qwen`).
2. Subir `Dockerfile.qwen` renombrado a `Dockerfile` y
   `.github/workflows/build-qwen.yml` tal cual.
3. Actions → build-qwen → Run workflow. Publica
   `ghcr.io/<usuario>/reina-comfyui-qwen:comfy0.50.0-api1.19.2`.
4. En el perfil de GitHub → Packages → la imagen → Package settings
   → Change visibility → Public (para que Salad la baje sin login).
5. Avisar el nombre de usuario de GitHub; con eso se crea el grupo:
   `deploy_ambientes.py create-qwen --image ghcr.io/<usuario>/reina-comfyui-qwen:comfy0.50.0-api1.19.2`
   y se corre la muestra `scripts/generate_qwen_noct.py`.
Alternativa: Docker Hub (cuenta + `docker push` desde su PC con
Docker Desktop). GHCR es gratis para imágenes públicas.

## Riesgos a verificar en el primer arranque Qwen
- CUDA 13.0 de la base exige driver nuevo en el nodo 3090; si Salad
  asigna nodos con driver viejo, reconstruir con base cuda12.8
  (ARG BASE_IMAGE, ver comentario en Dockerfile.qwen).
- comfyui-api 1.19.2 contra ComfyUI v0.50.0: la API habla con
  ComfyUI por su /prompt; si algo cambió, bajar a v0.40.0.
- Licencia Qwen Research no comercial (Noct, encoder, VAE).
