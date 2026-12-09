"""발표 영상용 결과 데모: 모델을 한 번만 불러 두고, 문장을 넣을 때마다 한 장씩 바로 생성한다.

사용법 (conda activate visfinal_train 후):
    # 대화형: 장면 문장을 입력하면 한 장 생성 후 이미지 창을 연다. 빈 줄 Enter 로 종료
    python demo_generate.py

    # 문장을 미리 지정 (녹화 중 타이핑 없이)
    python demo_generate.py --prompt "a photo of {kw} on a rooftop at night, city lights"

빠르게 만드는 방법:
    - 모델·LoRA 로딩(약 30초)은 시작할 때 한 번만 한다. 녹화는 "준비 완료" 문구가 뜬 뒤 시작하면 된다.
    - LoRA 를 모델 가중치에 합쳐(fuse) 매 스텝의 LoRA 추가 계산을 없앤다. 결과는 같다.
    - 준비 단계에서 짧은 예열 생성을 한 번 해서, 첫 장이 유독 느린 현상을 녹화 전에 끝낸다.
    - 스텝 수는 평가와 같은 30 이 기본. --steps 로 줄이면 더 빠르지만 평가 조건과 달라진다.
"""
import argparse
import os
import time
from datetime import datetime

import warnings

import torch
from diffusers import StableDiffusionXLPipeline
from diffusers.utils import logging as diffusers_logging

# 녹화 화면을 깔끔하게: VAE 형 변환 안내 같은 경고 문구를 숨김 (생성 결과에는 영향 없음)
warnings.filterwarnings("ignore")
diffusers_logging.set_verbosity_error()

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default="runs/e2_mask_bg02", help="LoRA 폴더 (기본: E2)")
    ap.add_argument("--keyword", default="jalja black plush toy", help="문장 속 {kw} 자리에 들어갈 키워드")
    ap.add_argument("--prompt", nargs="*", default=None, help="미리 정한 문장들. 없으면 대화형")
    ap.add_argument("--out", default="outputs/demo_live", help="저장 폴더 (파일 이름에 시각이 붙어 덮어쓰지 않음)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--no-open", action="store_true", help="생성 후 이미지 창을 열지 않음")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    ).to("cuda")
    pipe.load_lora_weights(args.lora)
    pipe.fuse_lora()  # LoRA 를 원래 가중치에 더해 둠 → 생성 중 추가 계산 없음
    pipe.set_progress_bar_config(desc="생성 중")

    # 예열: 첫 호출의 GPU 초기화 비용을 녹화 전에 치른다
    pipe("warmup", num_inference_steps=2, height=1024, width=1024,
         output_type="latent", generator=torch.Generator("cuda").manual_seed(0))
    print(f"\n준비 완료 ({time.time() - t0:.0f}초). LoRA={args.lora}, 키워드='{args.keyword}'\n")

    def generate(text: str) -> None:
        prompt = text.format(kw=args.keyword) if "{kw}" in text else f"a photo of {args.keyword} {text}"
        print(f"프롬프트: {prompt}")
        t = time.time()
        image = pipe(
            prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            height=1024,
            width=1024,
            generator=torch.Generator("cuda").manual_seed(args.seed),
        ).images[0]
        path = os.path.join(args.out, datetime.now().strftime("demo_%H%M%S.png"))
        image.save(path)
        print(f"저장: {path} ({time.time() - t:.1f}초)\n")
        if not args.no_open:
            os.startfile(os.path.abspath(path))  # Windows 기본 사진 뷰어로 열기

    if args.prompt:
        for text in args.prompt:
            generate(text)
        return

    print("장면을 영어로 입력하세요. 예: on a rooftop at night, city lights")
    print("({kw} 를 넣으면 그 자리에 키워드가 들어가고, 없으면 'a photo of 키워드' 뒤에 붙습니다. 빈 줄 = 종료)")
    while True:
        text = input("> ").strip()
        if not text:
            break
        generate(text)


if __name__ == "__main__":
    main()
