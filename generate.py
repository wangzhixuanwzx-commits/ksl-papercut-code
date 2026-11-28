"""Generate from an outline and a prompt with an off-the-shelf model and its ControlNet. No training.

  python generate.py sdxl OUTLINE.png "PROMPT" [--seed 0] [--out outputs]
  python generate.py sd15 OUTLINE.png "PROMPT"

  sdxl   stable-diffusion-xl-base-1.0 + controlnet-canny-sdxl-1.0   1024 px, control scale 0.7, 50 steps, CFG 5.0
  sd15   stable-diffusion-v1-5 + ControlNet v1.1 lineart             768 px, control scale 1.0, 50 steps, CFG 7.5
These are the settings of the paper (Table 7). The outline is black lines on white, as written by ksl/outline.py;
it is inverted before it is passed to the ControlNet. Needs a CUDA GPU and downloads the models on first use.
For Qwen-Image see generate_qwen.py.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps

NEGATIVE = "photo, gradient, shading, 3d render, text, watermark"
ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["sdxl", "sd15"])
ap.add_argument("outline")
ap.add_argument("prompt")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="outputs")
args = ap.parse_args()
dtype = torch.float16
if args.model == "sd15":
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
    MODEL, CN, RES, SCALE, STEPS, CFG = ("stable-diffusion-v1-5/stable-diffusion-v1-5",
                                         "lllyasviel/control_v11p_sd15_lineart", 768, 1.0, 50, 7.5)
    cn = ControlNetModel.from_pretrained(CN, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(MODEL, controlnet=cn, torch_dtype=dtype,
                                                             safety_checker=None, requires_safety_checker=False)
else:
    from diffusers import AutoencoderKL, ControlNetModel, StableDiffusionXLControlNetPipeline
    MODEL, CN, RES, SCALE, STEPS, CFG = ("stabilityai/stable-diffusion-xl-base-1.0",
                                         "diffusers/controlnet-canny-sdxl-1.0", 1024, 0.7, 50, 5.0)
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype)
    cn = ControlNetModel.from_pretrained(CN, torch_dtype=dtype)
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(MODEL, controlnet=cn, vae=vae, torch_dtype=dtype,
                                                               variant="fp16", use_safetensors=True)
pipe.enable_model_cpu_offload()
ctrl = ImageOps.invert(Image.open(args.outline).convert("L")).convert("RGB").resize((RES, RES), Image.LANCZOS)
ntok = len(pipe.tokenizer(args.prompt).input_ids)
if ntok > pipe.tokenizer.model_max_length:
    print(f"warning: the prompt has {ntok} tokens; the text encoder reads {pipe.tokenizer.model_max_length}")
img = pipe(prompt=args.prompt, negative_prompt=NEGATIVE, image=ctrl, controlnet_conditioning_scale=SCALE,
           num_inference_steps=STEPS, guidance_scale=CFG, height=RES, width=RES,
           generator=torch.Generator("cpu").manual_seed(args.seed)).images[0]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
f = out / f"{Path(args.outline).stem}_{args.model}_seed{args.seed}.png"
img.save(f)
f.with_suffix(".json").write_text(json.dumps(
    {"prompt": args.prompt, "negative_prompt": NEGATIVE, "seed": args.seed, "method": f"{MODEL} + {CN}",
     "controlnet_scale": SCALE, "steps": STEPS, "guidance_scale": CFG, "resolution": RES, "prompt_tokens": ntok},
    ensure_ascii=False, indent=1), encoding="utf-8")
print(f)
