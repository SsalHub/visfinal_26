# SAM 3 마스크를 활용한 SDXL 개인화 생성 — 소스코드 및 데이터셋

시각지능학습 기말 개인 프로젝트.
내 검은 고양이 인형을 짧은 영상으로 촬영하고 → SAM 3로 인형 마스크를 자동 생성한 뒤 → SDXL base 1.0에 DreamBooth-LoRA로 학습해 `jalja plush toy` 키워드로 새 장면의 인형 이미지를 생성한다.
핵심 실험은 **배경 부분의 loss 비중을 낮추는 마스크 반영 학습(E2)** 이 일반 학습(E1)보다 배경 유출을 줄이는지 확인하는 것이다.

- GitHub: https://github.com/SsalHub/visfinal_26
- 자세한 실험 기록(명령어, 결과 표, 문제와 해결): `notes.md`

## 폴더 구성

```
README_제출.md                   이 파일
notes.md                         실험 노트 (모든 실험의 명령어·설정·결과·판정 표)

[데이터셋 만들기]
extract_and_mask.py              영상 → 프레임 추출 → SAM 3 텍스트 프롬프트로 인형 마스크 생성
check_dataset.py                 프레임-마스크 짝, 크기, 면적 비율 점검
make_square_dataset.py           학습용 정사각형 이미지·마스크 생성 (--mode bbox | pad | crop)
sam3_smoke_test.py               SAM 3 동작 확인용 예제

[학습]
patches/train_dreambooth_lora_sdxl.py      수정한 diffusers 학습 스크립트 (E2 마스크 loss 옵션 포함)
patches/train_dreambooth_lora_sdxl.patch   diffusers 원본 대비 수정 내용
patches/README.md                          수정 내용 설명
train_with_report.py             학습 실행 + 종료 후 시간·VRAM·loss 요약 리포트

[생성·평가]
sdxl_baseline_test.py            평가 프롬프트 10개 × 시드로 SDXL(+LoRA) 이미지 생성
plain_test.py                    학습 문장 그대로 생성 (진단용)
demo_generate.py                 발표 영상 결과 데모용: 모델을 한 번 불러 두고 문장마다 한 장씩 생성 (제출 zip 이후 추가, 저장소에만 있음)

[데이터셋]
videos/clip1.mp4 ~ clip3.mp4     직접 촬영한 원본 영상 3개 (장소: 의자 · 침대 · 소파), 데이터셋 v1 의 출처
data/v1/frames/                  원본 프레임 60장 (영상 3개 × 20프레임)
data/v1/masks/                   SAM 3 마스크 60장 (프롬프트 "black plush toy", threshold 0.5)
data/v1/review/                  프레임·마스크 겹침 이미지 (육안 검수용)
data/v1/mask_report.csv          프레임별 검출 수, 점수, 면적 비율
data/v1_sq2/train_images/        학습용 1024×1024 이미지 60장 (crop 모드, 패딩 없음) ← E1_v2, E2 학습에 사용
data/v1_sq2/train_masks/         위 이미지와 같은 변환을 적용한 마스크 60장 ← E2 마스크 loss 에 사용
data/v1_sq2/preprocess_log.csv   전처리 기록 (창 크기, 면적 비율, cut_risk)
```

데이터셋은 외부에서 가져오지 않고 직접 촬영한 영상으로 만들었기 때문에 원본 영상도 함께 넣었다. 용량 때문에 학습 결과 가중치(`runs/`)와 생성 이미지(`outputs/`)는 포함하지 않았다.

## 실행 환경

- Windows 11, RTX 3090 24GB, Python 3.12 (conda)
- torch 2.15.0+cu132 / transformers 5.22.2 / diffusers 0.44.0.dev0 (소스 설치) / peft 0.22.0 / accelerate 1.15.0
- 모델: `facebook/sam3` (접근 승인 필요), `stabilityai/stable-diffusion-xl-base-1.0`

## 실행 순서

```powershell
# 1. 데이터셋: 영상 → 프레임 + SAM 3 마스크 → 점검 → 정사각형 학습 데이터
python extract_and_mask.py videos/clip1.mp4 data/v1 "black plush toy" --prefix clip1 --num-frames 20
python check_dataset.py data/v1 --move-orphans
python make_square_dataset.py data/v1 data/v1_sq2 --size 1024 --mode crop --margin 1.3

# 2. 학습 스크립트 준비: diffusers 소스를 설치하고 수정본을 덮어쓴다
#    (patches/train_dreambooth_lora_sdxl.py -> diffusers/examples/dreambooth/)

# 3. 학습 (E1_v2: 일반 학습 / E2: 마스크 반영 학습, 나머지 설정은 동일)
python train_with_report.py -- .\diffusers\examples\dreambooth\train_dreambooth_lora_sdxl.py --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" --variant="fp16" --instance_data_dir="data/v1_sq2/train_images" --output_dir="runs/e1_v2" --instance_prompt="a photo of jalja plush toy" --mixed_precision="bf16" --resolution=1024 --center_crop --train_batch_size=1 --gradient_accumulation_steps=4 --learning_rate=1e-4 --lr_scheduler="constant" --lr_warmup_steps=0 --rank=4 --max_train_steps=500 --checkpointing_steps=100 --seed=0
python train_with_report.py -- (위와 같은 인자, --output_dir="runs/e2_mask_bg02") --use_mask_loss --bg_weight=0.2

# 4. 생성 (평가 프롬프트 10개 × 시드 0~3)
python sdxl_baseline_test.py --keyword "jalja black plush toy" --lora runs/e2_mask_bg02 --out outputs/E2_blackkw --seeds 0 1 2 3
```

학습은 약 25분(스텝당 약 2.8초), VRAM 최대 약 17GB.

## E2 마스크 반영 loss

- 마스크를 latent 크기(1024 → 128)로 평균 보간
- 픽셀 가중치 `w = bg_weight + (1 - bg_weight) × mask` (배경 0.2, 인형 1)
- `loss = Σ(w × 오차²) / Σw`
- `--use_mask_loss` 를 끄면 원래 학습과 같다. `bg_weight=1.0` 으로 돌리면 일반 학습과 loss 가 일치함을 확인했다 (최대 차이 0.00002).

## 주요 결과 (실험당 40장, 수동 판정)

| 조건 | 몸 색 검정 | 배경 유출 "있음 + 약함" (36장) |
|---|---|---|
| E1_v2, 키워드 `jalja plush toy` | 8/40 | 26/36 |
| E2, 키워드 `jalja plush toy` | 11/40 | 16/36 |
| E1_v2, 키워드 `jalja black plush toy` | 34/40 | 20/36 |
| E2, 키워드 `jalja black plush toy` | 38/40 | 11/36 |

- 마스크 반영 학습(E2)은 키워드와 관계없이 배경 유출을 줄였다.
- 인형 색 문제는 학습 방식이 아니라 텍스트 조건 문제였고, 키워드에 "black"을 넣어 해결됐다.
- 판정 방법과 한계는 `notes.md` 5절 참고.

## 참고 자료

- SAM 3: https://huggingface.co/facebook/sam3
- SDXL base 1.0: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0
- diffusers (DreamBooth LoRA SDXL 학습 스크립트): https://github.com/huggingface/diffusers
- DreamBooth: https://dreambooth.github.io/
- LoRA: arXiv 2106.09685

## AI 활용

이 프로젝트는 Claude(AI)의 도움을 받아 진행했다 (스크립트 초안, E2 패치 코드와 검증, 이미지 1차 판정 등). 자세한 내용은 `notes.md` 10절에 기록했다.
