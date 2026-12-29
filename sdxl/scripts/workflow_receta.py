#!/usr/bin/env python3
"""Workflow ComfyUI (formato API) de la receta aprobada SDXL Illustrious.

WAI v17 + lazypos + 748cm 0.45 + ojisan 0.1, 768x1344, CFG 4,
Euler a, 25 pasos, CLIP skip 2, upscale 2x. Sin claves ni hosts:
el envio al gateway lo hace el script de despliegue local.
"""
from __future__ import annotations


def build(prompt: str, seed: int, width: int = 768, height: int = 1344,
          negative: str = "") -> dict:
    p = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": "waiIllustriousSDXL_v170.safetensors"}},
        "20": {"class_type": "LoraLoader",
               "inputs": {"model": ["1", 0], "clip": ["1", 1],
                          "lora_name": "748cmSDXL.safetensors",
                          "strength_model": 0.45, "strength_clip": 0.45}},
        "21": {"class_type": "LoraLoader",
               "inputs": {"model": ["20", 0], "clip": ["20", 1],
                          "lora_name": "ai_illust_ojisan_v3exp.safetensors",
                          "strength_model": 0.1, "strength_clip": 0.1}},
        "2": {"class_type": "CLIPSetLastLayer",
              "inputs": {"clip": ["21", 1], "stop_at_clip_layer": -2}},
        "3": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["2", 0], "text": prompt}},
        "4": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["2", 0], "text": negative}},
        "6": {"class_type": "EmptyLatentImage",
              "inputs": {"width": width, "height": height, "batch_size": 1}},
        "7": {"class_type": "KSampler",
              "inputs": {"model": ["21", 0], "positive": ["3", 0],
                         "negative": ["4", 0], "latent_image": ["6", 0],
                         "seed": seed, "steps": 25, "cfg": 4.0,
                         "sampler_name": "euler_ancestral",
                         "scheduler": "normal", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode",
              "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
        "9": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": "reina_base", "images": ["8", 0]}},
        "10": {"class_type": "UpscaleModelLoader",
               "inputs": {"model_name": "RealESRGAN_x4plus_anime_6B.pth"}},
        "11": {"class_type": "ImageUpscaleWithModel",
               "inputs": {"upscale_model": ["10", 0], "image": ["8", 0]}},
        "12": {"class_type": "ImageScale",
               "inputs": {"image": ["11", 0], "upscale_method": "lanczos",
                          "width": 2 * width, "height": 2 * height,
                          "crop": "disabled"}},
        "13": {"class_type": "SaveImage",
               "inputs": {"filename_prefix": "reina_upscale2x",
                          "images": ["12", 0]}},
    }
    return {"prompt": p}
