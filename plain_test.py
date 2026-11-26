"""학습 문장 그대로(장면 없음) 생성해서 LoRA가 인형을 기억하는지 확인하는 진단 스크립트.

사용법 (경로를 파일 안에서 고치지 않고 명령어 인자로 준다):
    python plain_test.py --lora runs/e1_v2 --out outputs/E1v2_plain
    python plain_test.py --lora runs/e1/checkpoint-300 --out outputs/E1_300_plain --seeds 0 1 2 3

안전장치: --out 폴더에 이미 plain_seed*.png 가 있으면 덮어쓰지 않고 멈춘다 (--force 로만 덮어쓰기).
"""
import argparse
import glob
import os
import sys

import torch
from diffusers import StableDiffusionXLPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--lora", required=True, help="LoRA 폴더 (pytorch_lora_weights.safetensors 가 있는 곳)")
ap.add_argument("--out", required=True, help="결과 저장 폴더")
ap.add_argument("--prompt", default="a photo of jalja plush toy")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--guidance", type=float, default=7.5)
ap.add_argument("--force", action="store_true", help="기존 결과를 덮어쓴다")
args = ap.parse_args()

# 시작 전에 확인 (모델 로딩 전에 실패하면 시간 낭비가 없다)
if not os.path.isfile(os.path.join(args.lora, "pytorch_lora_weights.safetensors")):
    sys.exit(f"[오류] {args.lora} 에 pytorch_lora_weights.safetensors 가 없습니다.")
existing = glob.glob(os.path.join(args.out, "plain_seed*.png"))
if existing and not args.force:
    sys.exit(f"[중단] {args.out} 에 이미 결과 {len(existing)}장이 있습니다. 다른 --out 을 쓰거나 --force 를 주세요.")

os.makedirs(args.out, exist_ok=True)
print(f"LoRA: {args.lora}\nOUT : {args.out}\nPROMPT: {args.prompt}\nSEEDS: {args.seeds}")

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
).to("cuda")
pipe.load_lora_weights(args.lora)

for s in args.seeds:
    g = torch.Generator("cuda").manual_seed(s)
    img = pipe(args.prompt, num_inference_steps=args.steps, guidance_scale=args.guidance,
               generator=g, height=1024, width=1024).images[0]
    img.save(os.path.join(args.out, f"plain_seed{s}.png"))
    print("saved", s)