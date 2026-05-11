---
title: Text-to-Image Diffusion Model
emoji: 🎨
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "5.29.0"
app_file: app.py
pinned: false
---

# Text-to-Image Diffusion Model — Built From Scratch

A complete text-to-image diffusion model built entirely from scratch using PyTorch. No pre-trained diffusion models or HuggingFace pipelines were used — every component was implemented from the ground up.

## Architecture
- **Denoiser:** U-Net with encoder-decoder structure, skip connections, and cross-attention
- **Text Encoder:** Pre-trained CLIP (openai/clip-vit-base-patch32) — frozen, not trained
- **Noise Scheduler:** Linear beta schedule, 1000 timesteps
- **Sampling:** DDIM with classifier-free guidance
- **Parameters:** ~35M
- **Resolution:** 64×64
- **Dataset:** COCO Captions 2017 (118K images, 591K image-caption pairs)
- **Training:** 10 epochs on NVIDIA A100 GPU

## What Was Built From Scratch
- TimestepEmbedding (sinusoidal encoding + MLP)
- ResidualBlock (Conv2d + GroupNorm + SiLU + timestep injection)
- CrossAttention (multi-head attention between image features and text embeddings)
- U-Net (3-level encoder-decoder with skip connections)
- NoiseScheduler (forward diffusion process)
- DDIM sampling loop with classifier-free guidance

## How It Works
1. Text prompt is encoded by CLIP into a 512-dim embedding per token
2. Pure Gaussian noise (64×64) is generated as the starting image
3. The U-Net iteratively predicts and removes noise over 200 steps
4. At each step, cross-attention allows the U-Net to read the text embedding
5. Classifier-free guidance amplifies the text's influence on generation
6. After all steps, a clean 64×64 image emerges

## Controls
- **Denoising Steps:** More steps = smoother results (200 recommended)
- **Guidance Scale:** Controls text influence (1.0-2.0 works best)

## Limitations
- 64×64 resolution produces blurry images
- 35M parameters limits detail capacity
- Trained on 118K images (Stable Diffusion uses 5B+)
- Best results with simple, common prompts (animals, vehicles, scenes)
