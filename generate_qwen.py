"""Generate from an outline and a prompt with Qwen-Image + ControlNet-Union. No training.

  python generate_qwen.py embed "PROMPT"                          encode the prompt (text encoder only)
  python generate_qwen.py gen OUTLINE.png "PROMPT" [--seed 0]     generate (image model only)

Settings of the paper (Table 7): control scale 0.9, 30 steps, true CFG 4.0, 1024 px, negative prompt " ".
The two steps are separate so that the text encoder and the image model are never loaded together; this fits a
20 GB GPU. The transformer is loaded in 4-bit (bitsandbytes NF4), or from a GGUF file if QWEN_GGUF points to one
(the paper used a Q4_K_M GGUF file). The outline is black lines on white; it is inverted for the ControlNet.
Use the descriptive style sentence (ksl.prompts.STYLE_LONG) in the prompt.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from PIL import Image, ImageOps

MODEL, CONTROLNET = "Qwen/Qwen-Image", "InstantX/Qwen-Image-ControlNet-Union"
SCALE, STEPS, CFG, NEG = 0.9, 30, 4.0, " "
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["embed", "gen"])
ap.add_argument("args", nargs="+")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="outputs")
a = ap.parse_args()
O = Path(a.out)
E = O / "embeds"
E.mkdir(parents=True, exist_ok=True)
dev = "cuda"


def key(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


if a.mode == "embed":
    from diffusers import QwenImagePipeline
    pipe = QwenImagePipeline.from_pretrained(MODEL, transformer=None, vae=None, torch_dtype=torch.bfloat16).to(dev)
    for t in (a.args[0], NEG):
        with torch.no_grad():
            emb, mask = pipe.encode_prompt(t, device=dev, max_sequence_length=512)
        torch.save({"text": t, "emb": emb.cpu(), "mask": None if mask is None else mask.cpu()}, E / f"{key(t)}.pt")
    print("prompt encoded:", E / f"{key(a.args[0])}.pt")
else:
    from diffusers import (BitsAndBytesConfig, QwenImageControlNetModel, QwenImageControlNetPipeline,
                           QwenImageTransformer2DModel)
    outline, prompt = a.args[0], a.args[1]
    G = os.environ.get("QWEN_GGUF")
    if G:
        from diffusers import GGUFQuantizationConfig
        tr = QwenImageTransformer2DModel.from_single_file(
            G, quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16), config=MODEL,
            subfolder="transformer", torch_dtype=torch.bfloat16).to(dev)
    else:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        tr = QwenImageTransformer2DModel.from_pretrained(MODEL, subfolder="transformer", quantization_config=q,
                                                         torch_dtype=torch.bfloat16)
    cn = QwenImageControlNetModel.from_pretrained(CONTROLNET, torch_dtype=torch.bfloat16).to(dev)
    pipe = QwenImageControlNetPipeline.from_pretrained(MODEL, transformer=tr, controlnet=cn, text_encoder=None,
                                                       tokenizer=None, torch_dtype=torch.bfloat16)
    pipe.vae.to(dev)
    pipe.vae.enable_tiling()

    def load(t):
        d = torch.load(E / f"{key(t)}.pt")
        return d["emb"].to(dev), None if d["mask"] is None else d["mask"].to(dev)

    emb, mask = load(prompt)
    nemb, nmask = load(NEG)
    ctrl = ImageOps.invert(Image.open(outline).convert("L")).convert("RGB")   # white lines on black
    img = pipe(prompt_embeds=emb, prompt_embeds_mask=mask, negative_prompt_embeds=nemb,
               negative_prompt_embeds_mask=nmask, true_cfg_scale=CFG, control_image=ctrl,
               controlnet_conditioning_scale=SCALE, width=1024, height=1024, num_inference_steps=STEPS,
               generator=torch.Generator(dev).manual_seed(a.seed)).images[0]
    f = O / f"{Path(outline).stem}_qwen_seed{a.seed}.png"
    img.save(f)
    f.with_suffix(".json").write_text(json.dumps(
        {"prompt": prompt, "negative_prompt": NEG, "seed": a.seed, "method": "Qwen-Image (quantised) + ControlNet-Union",
         "transformer": G or "bitsandbytes NF4", "controlnet_scale": SCALE, "steps": STEPS, "true_cfg_scale": CFG},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f)
