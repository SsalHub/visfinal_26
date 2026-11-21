import os, torch
from diffusers import StableDiffusionXLPipeline

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
).to("cuda")
pipe.load_lora_weights("runs/e1")

os.makedirs("outputs/E1_plain", exist_ok=True)
for s in range(4):
    g = torch.Generator("cuda").manual_seed(s)
    img = pipe("a photo of jalja plush toy", num_inference_steps=30,
               guidance_scale=7.5, generator=g, height=1024, width=1024).images[0]
    img.save(f"outputs/E1_plain/plain_seed{s}.png")