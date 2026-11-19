"""SDXL 베이스라인(E0) 생성 테스트. 나중에 LoRA 실험(E1/E2)에서도 같은 스크립트를 재사용한다.

사용법 (가상환경 활성화 후):
    # 1) 빠른 동작 확인: 프롬프트 전부, 시드 1개
    python sdxl_baseline_test.py --keyword "jalja plush toy" --out outputs/E0_kw --seeds 0

    # 2) 본 실행: 시드 4개 (프롬프트 10개 x 4 = 40장)
    python sdxl_baseline_test.py --keyword "jalja plush toy" --out outputs/E0_kw

    # 3) 대조군: 키워드 없이 일반 명사만
    python sdxl_baseline_test.py --keyword "plush toy" --out outputs/E0_ctrl

    # 4) 나중에 LoRA 평가: 같은 프롬프트/시드로 LoRA만 얹어서 생성
    python sdxl_baseline_test.py --keyword "jalja plush toy" --out outputs/E1 --lora path/to/lora_dir

핵심: 프롬프트 목록, 시드, 스텝 수를 모든 실험에서 똑같이 고정해야 비교가 공정하다.
"""
import argparse
import os

import torch
from diffusers import StableDiffusionXLPipeline

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

# {kw} 자리에 키워드가 들어간다. 학습 때 본 장면(내 방, 책상)과 다른 장면을 섞어 둔다.
PROMPTS = [
    "a photo of {kw} on a sandy beach at sunset",
    "a photo of {kw} sitting on a wooden desk, soft window light",
    "a photo of {kw} in a snowy forest",
    "a photo of {kw} in a modern kitchen",
    "a photo of {kw} floating in outer space, stars in the background",
    "a watercolor painting of {kw}",
    "a studio product photo of {kw}, plain white background",
    "a photo of {kw} on a picnic blanket in a green park",
    "a photo of {kw} on a bookshelf in a child's room",
    "a photo of {kw} lying on a bed with a white blanket",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keyword", required=True, help='예: "jalja plush toy"')
    ap.add_argument("--out", required=True, help="결과 저장 폴더")
    ap.add_argument("--lora", default=None, help="LoRA 가중치 폴더(선택)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--guidance", type=float, default=7.5)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 첫 실행 때 모델을 내려받는다 (용량이 수 GB라 시간이 걸릴 수 있음)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    ).to("cuda")

    if args.lora:
        pipe.load_lora_weights(args.lora)
        print(f"LoRA loaded: {args.lora}")

    # 키워드가 토큰으로 어떻게 쪼개지는지 확인 (SDXL은 텍스트 인코더가 2개)
    print("tokenizer  :", pipe.tokenizer.tokenize(args.keyword))
    print("tokenizer_2:", pipe.tokenizer_2.tokenize(args.keyword))

    # 어떤 프롬프트로 생성했는지 기록
    with open(os.path.join(args.out, "prompts.txt"), "w", encoding="utf-8") as f:
        f.write(f"keyword={args.keyword} lora={args.lora} steps={args.steps} "
                f"guidance={args.guidance} size={args.size} seeds={args.seeds}\n")
        for i, tpl in enumerate(PROMPTS):
            f.write(f"p{i:02d}: {tpl.format(kw=args.keyword)}\n")

    for i, tpl in enumerate(PROMPTS):
        prompt = tpl.format(kw=args.keyword)
        for seed in args.seeds:
            gen = torch.Generator(device="cuda").manual_seed(seed)
            image = pipe(
                prompt,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                height=args.size,
                width=args.size,
                generator=gen,
            ).images[0]
            path = os.path.join(args.out, f"p{i:02d}_seed{seed}.png")
            image.save(path)
            print(f"saved {path}")

    print("done.")


if __name__ == "__main__":
    main()