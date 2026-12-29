# Ambiente SDXL Illustrious

Uno de los dos ambientes intercalables (ver `AMBIENTES.md`): este es
SDXL Illustrious; el otro es Qwen Noct (Dockerfile en la raíz del repo).

## Receta aprobada
- Checkpoint: WAI-illustrious-SDXL v17.0
- Embedding: lazypos
- LoRA 748cm: **0.45** (trigger `748cmstyle`)
- LoRA AIイラストおじさん V3-Exp: 0.1
- 768×1344 vertical (1344×768 apaisado para enfoques traseros),
  CFG 4, Euler a, 25 pasos, CLIP skip 2, sin negative salvo ajustes
  puntuales (p. ej. anti-censura: `censored, mosaic censoring, bar censor`)
- Prompt de estilo: `\(blue gk art style\)`
- Upscale 2x tras cada generación (RealESRGAN x4plus anime 6B,
  reescalado lanczos a 2x exacto: 1536×2688 / 2688×1536)
- **Detallador de cara aprobado** (2026-12-29): crop de cara +
  img2img denoise 0.35 con la receta, pegado con máscara suave;
  excluir cuello/accesorios del crop.
- **ControlNet solo para poses muy específicas**, normalmente no se
  usa: toca el arte a fuerza alta y no sigue el esqueleto a fuerza
  baja. Punto medio probado: fuerza 0.95, end_percent 0.75, prompt
  de pose en inglés, fondo claro.
- **Sin armamentos, artefactos ni accesorios** ni objetos en manos:
  Illustrious se rompe al agregarlos. Única excepción: espada con
  la armadura.
- Máscara de cambio de outfit: rechazada, no reintentar.

## Archivos
- `manifest-receta-solo-imagenes.json`: manifiesto recortado
  solo-imágenes (~7,65 GB, sin ControlNet) para la imagen pública
  de SaladCloud ComfyUI API.
- `scripts/workflow_receta.py`: constructor del workflow ComfyUI
  (formato API) de la receta, sin claves ni hosts.
- `AMBIENTES.md`: estructura de los dos ambientes y cómo alternar.

## Licencias a vigilar
- LoRA 748cm: licencia solo RentCivit según Civitai; no consta
  resuelta antes de un uso comercial vendible.
- RealESRGAN x4plus anime 6B: BSD-3-Clause.
