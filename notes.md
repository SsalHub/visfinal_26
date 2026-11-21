# 시각지능학습 기말 개인 프로젝트 — 진행 노트

> 작성 원칙: **날짜 / 한 일 / 설정·명령어 / 결과 숫자 / 문제와 해결** 을 그때그때 적는다.
> ⟨ ⟩ 로 표시한 곳은 내가 직접 채워야 하는 값(확인 필요)이다.

---

## 0. 프로젝트 개요
- **주제**: SAM 3 로 만든 마스크 데이터를 이용한 SDXL 개인화(DreamBooth-LoRA) 이미지 생성
- **한 줄 요약**: 내가 가진 검은 인형을 짧은 영상으로 촬영 → SAM 3 로 인형 마스크 자동 생성 → SDXL 에 LoRA 로 학습 → `jalja plush toy` 키워드로 새 장면의 인형 이미지를 생성
- **핵심 질문(가설)**: 배경 부분의 loss 비중을 낮추는 **마스크 반영 학습(E2)** 이, 마스크 없는 일반 학습(E1)보다 **배경 유출을 줄이고 인형의 모습을 더 잘 유지**하는가?
- **사용 모델/도구**: SAM 3(마스크 생성), Stable Diffusion XL base 1.0(생성 모델), LoRA(경량 fine-tuning), diffusers 의 DreamBooth-LoRA SDXL 학습 스크립트, accelerate
- **제출 시 필요한 링크**: 아래 "9. 참고 자료" 참고

## 1. 환경
| 항목 | 내용                                                                                                                  |
|---|---------------------------------------------------------------------------------------------------------------------|
| GPU | RTX 3090 (24GB)                                                                                                     |
| OS | Windows (Windows11)                                                                                                 |
| Python | 3.12 (conda env: `visfinal`)                                                                                        |
| PyTorch | ⟨`python -c "import torch;print(torch.__version__)"` 결과⟩                                                            |
| transformers / diffusers / peft / accelerate | ⟨각 버전⟩                                                                                                              |
| 학습 스크립트 | diffusers `examples/dreambooth/train_dreambooth_lora_sdxl.py` (⟨받은 날짜/버전⟩)                                          |
| 학습 환경 | conda env `visfinal_train` (SAM3용 `visfinal`을 clone). 단, `accelerate.exe`가 원래 환경 파이썬을 가리켜 실제 실행은 `visfinal` 파이썬으로 됨 |
| 버전 (torch / transformers / diffusers / peft / accelerate) | 2.15.0+cu132 / 5.22.2 / 0.44.0.dev0(소스 설치, `D:\...\visfinal\diffusers`) / 0.22.0 / 1.15.0                           |
| 학습 옵션 공통 | bf16 mixed precision, `--variant fp16`, 해상도 1024, center_crop                                                       |

## 2. 실험 설계 (미리 정해 둔 것)
| ID | 설정 | 확인하려는 것 |
|---|---|---|
| E0 | 학습 없음 (SDXL 그대로) | 학습 전 기준선. 모델이 내 인형을 모른다는 증거 |
| E1 | LoRA, 일반 loss (공식 스크립트 그대로) | 학습만으로 인형을 얼마나 기억하는가 |
| E2 | LoRA, 마스크 반영 loss | 배경 유출이 줄어드는가 |
| E3 (선택) | rank 4 vs 16 또는 학습 이미지 수 | 설정의 영향 |

- **고정 조건**: 평가 프롬프트 10개, 시드 ⟨0,1,2,3⟩, 스텝 수 30, guidance 7.5, 해상도 1024 → 모든 실험에서 동일 (`sdxl_baseline_test.py`)
- **평가 지표(예정)**: 인형 유사도(DINO/CLIP 이미지), 프롬프트 반영도(CLIP 텍스트), **배경 유출 비율(직접 세기)**, 단계별 생성 그리드, loss 곡선(보조)

## 3. 데이터셋
### 3-1. 수집
- 인형 영상 3개(clip1, clip2, clip3), 각각 배경/각도가 다름: ⟨clip별 배경·길이·촬영 조건⟩
- 평가용 별도 사진: ⟨장수, 촬영 장소⟩ (학습에 쓰지 않음)
- 정사각형 전처리 결과: 60장 중 56장에 패딩이 들어감 (bbox 모드, margin 1.3). 변환 후 물체 면적 비율 min 0.150 / median 0.216 / max 0.253
- 반사 패딩 때문에 인형 얼굴이 복제된 이미지 5장 발견 → 제외: clip2_00098, clip2_00130, clip2_00359, clip2_00392, clip2_00424
- **최종 학습 데이터: 55장** (이미지-마스크 쌍). 제외한 파일은 ⟨보관 폴더⟩에 보관
- 나머지 55장 육안 검수: ⟨추가로 제외한 장수, 없으면 "추가 제외 없음"⟩
- 
### 3-2. SAM 3 마스크 생성 — 프롬프트 실험
| # | 프롬프트 | threshold | 결과 |
|---|---|---|---|
| 1 | `doll` | 0.5 | 마스크 검출 안 됨 |
| 2 | `doll` | 0.15 | 일부만 검출, 신뢰도 0.15~0.35 수준 |
| 3 | `black doll` | 0.5 | 모든 프레임에서 검출 (점수 ⟨범위⟩) |
| 4 | `black doll wearing a black sleep mask` | 0.5 | 모두 검출, 점수 0.79~0.97. 그러나 **40프레임 중 11장에서 안대/귀 부분이 빠진 마스크**. 자동 표시(`low_score` 등)로는 거의 못 잡음 (270번은 점수 0.891인데 머리가 빠짐) |
| 5 | `black plush toy` | 0.5 | 모든 프레임 검출, 눈으로 본 결함 0장 (⟨확인한 프레임 수⟩) |
- **해석(가설)**: 안대 같은 부속품을 프롬프트에 넣으면 모델이 "인형 본체"와 "안대"를 따로 취급해 본체만 잡는 것으로 보임. 부속품 없이 전체를 가리키는 짧은 명사구가 안정적.
- **결론**: 최종 프롬프트 `black plush toy`, threshold 0.5 로 통일

### 3-3. 데이터셋 v1
- 총 60장 (clip1 20 / clip2 20 / clip3 20), 프레임-마스크 1:1 짝 확인(`check_dataset.py` 통과)
- 물체 면적 비율: min 0.115 / median 0.225 / max 0.345
- 검수: `review/` 겹침 이미지를 눈으로 확인. 경미한 결함(윤곽 살짝 파임/번짐) ⟨몇 장⟩, 제거한 프레임 ⟨장수와 이유⟩
- 마스크가 정확한지는 점수·면적이 아니라 **눈으로 본 검수**가 기준 (자동 표시의 한계를 확인함)

### 3-4. 학습용 전처리 (정사각형)
- 이유: 학습 스크립트가 이미지를 정사각형으로 크롭하는데 프레임이 세로로 길어 인형이 잘릴 수 있음
- 방법: `make_square_dataset.py` (mode ⟨bbox/pad⟩, margin ⟨값⟩, size 1024), 프레임과 마스크에 같은 변환
- 결과: ⟨장수, ghost_risk 프레임 처리, 인형 면적 비율⟩

## 4. 사용한 기술 — 내가 이해한 내용 (본인 말로 고쳐 쓸 것)
> 발표에서 "원리를 설명하라"는 질문에 답할 수 있어야 하는 부분이다. 아래는 초안이므로 직접 읽고 이해한 뒤 내 말로 바꿔 적는다.

### 4-1. SAM 3
- 입력: 이미지(또는 영상) + 텍스트 프롬프트(짧은 명사구) / 출력: 물체별 마스크, 박스, 신뢰도 점수
- 신뢰도 점수는 "마스크가 얼마나 정확한가"보다 "프롬프트 개념과 얼마나 일치하는가"에 가까운 값으로 해석 (실험 3-2 에서 확인한 현상)
- `processor` = 전처리/후처리, `model` = 신경망 계산. `threshold` = 물체 단위 컷오프, `mask_threshold` = 픽셀 단위 컷오프

### 4-2. DreamBooth
- 소량의 사진으로 텍스트→이미지 모델에 "특정한 내 물체"를 가르치는 방법
- 학습 문장 `a photo of jalja plush toy` : `jalja` = 내 인형 전용 이름표, `plush toy` = 클래스 단어
- prior preservation(`--with_prior_preservation`): 일반 개념이 망가지지 않게 클래스 이미지를 함께 학습하는 옵션 → 이번엔 사용하지 않음

### 4-3. LoRA
- 큰 모델은 고정(freeze)하고 옆에 붙인 작은 가중치(rank r)만 학습 → 메모리/시간 절약
- 이 스크립트에서는 SDXL UNet 어텐션(`to_k,to_q,to_v,to_out.0`)에 LoRA 적용, `lora_alpha = rank`
- 수업 연결: lec02 전이학습의 "일부만 학습"을 더 가볍게 만든 형태

### 4-4. 디퓨전 학습의 한 스텝 (코드에서 확인한 내용)
1. 이미지를 VAE 로 latent 로 압축 → 2. 랜덤 timestep 과 노이즈를 뽑아 섞음 → 3. UNet 이 섞인 노이즈를 예측 → 4. 예측과 실제 노이즈의 차이(MSE)가 loss → 5. LoRA 가중치만 갱신
- 스텝마다 timestep/노이즈가 랜덤이라 loss 곡선이 많이 출렁임
- E2 에서는 4번의 MSE 를 **마스크로 가중 평균**으로 바꾼다 (배경 가중치는 0 이 아닌 작은 값 예정)

### 4-5. accelerate
- 같은 학습 코드를 CPU/GPU 1장/여러 장에서 수정 없이 돌리게 해 주는 HuggingFace 라이브러리
- 이 스크립트에서 쓰는 것: `Accelerator`(환경 설정), `prepare`(모델·옵티마이저·데이터로더 감싸기), `accumulate`(gradient accumulation), `backward`, `save_state`(체크포인트)
- 실행: `accelerate config default` 로 설정 후 `accelerate launch train_dreambooth_lora_sdxl.py ...`

## 5. 실험 로그
> 형식 (실험마다 하나씩 복사해서 채운다)
```
### [날짜 시각] 실험ID — 한 줄 목적
- 명령어:
- 설정(바꾼 것만 강조):
- 소요 시간 / VRAM:
- 출력 위치:
- 결과(숫자·관찰):
- 문제/의문:
```
### [11/19] E0_kw — 학습 전 베이스라인 (키워드 포함)
- 명령어: `python sdxl_baseline_test.py --keyword "jalja plush toy" --out outputs/E0_kw`
- 설정: SDXL base 1.0, 프롬프트 10개 × 시드 ⟨개수⟩, 30 steps, guidance 7.5, 1024
- 소요 시간: 약 15분 (⟨장수⟩ 기준)
- 결과: 우리 인형과 비슷한 이미지 ⟨N⟩/⟨전체⟩장. 대부분 흰색/갈색 곰·사슴 같은 일반 인형 → **모델이 내 인형을 모름**. 반복되는 특징 없음 → 키워드 충돌 징후 없음(`jalja`)
- 토큰 분해: ⟨`tokenizer` 출력⟩

### [11/19] E0_ctrl — 대조군 (`plush toy`)
- 결과: E0_kw와 비슷하게 내 인형과 전혀 다른 인형들에 대한 이미지가 생성됨
- 소요 시간: 약 15분

### [11/19] E0_desc — 글로 자세히 묘사 (`black plush toy with big yellow eyes wearing a black sleep mask`)
- 결과: 검은 몸, 노란 눈·코 같은 **색 인상은 비슷**하지만 뾰족한 귀, 매끈한 질감, 안대 없음, 눈 모양 다름 → **글 설명만으로는 정체성을 재현하지 못함** (LoRA 필요성의 근거)

### [11/21] sanity run — 학습 환경 점검 (10스텝)
- 명령어: `accelerate launch .\diffusers\examples\dreambooth\train_dreambooth_lora_sdxl.py --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" --variant="fp16" --instance_data_dir="data/v1_sq/train_images" --output_dir="runs/sanity" --instance_prompt="a photo of jalja plush toy" --mixed_precision="bf16" --resolution=1024 --center_crop --train_batch_size=1 --gradient_accumulation_steps=4 --learning_rate=1e-4 --lr_scheduler="constant" --lr_warmup_steps=0 --rank=4 --max_train_steps=10 --checkpointing_steps=5 --seed=0`
- 설정: 이미지 55장, batch 1 × grad accum 4 (유효 batch 4), rank 4, lr 1e-4, bf16
- 소요 시간: 스텝당 약 2.84초 (10스텝 약 30초), 모델 로딩 약 1분. 
- 출력: `runs/sanity/checkpoint-5`, `checkpoint-10`, `pytorch_lora_weights.safetensors`
- 결과: 10스텝 완료, loss 0.217 → 0.0145 → 0.0746 (스텝마다 timestep/노이즈가 랜덤이라 크게 출렁임, 정상). 학습 후 마지막 추론 단계에서 프로세스 크래시 (6번 표 #10 참고)
- LoRA 로드 테스트(`sdxl_baseline_test.py --lora runs/sanity`): ⟨성공⟩
- 다음: E1 본 학습 (500스텝). 예상 소요 시간은 약 24분 (500 × 2.84초 기준 추정)

### [11/21] E1 본 학습 — 일반 DreamBooth-LoRA (마스크 미사용), E2의 비교 기준
- 명령어: `python -m accelerate.commands.launch .\diffusers\examples\dreambooth\train_dreambooth_lora_sdxl.py --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" --variant="fp16" --instance_data_dir="data/v1_sq/train_images" --output_dir="runs/e1" --instance_prompt="a photo of jalja plush toy" --mixed_precision="bf16" --resolution=1024 --center_crop --train_batch_size=1 --gradient_accumulation_steps=4 --learning_rate=1e-4 --lr_scheduler="constant" --lr_warmup_steps=0 --rank=4 --max_train_steps=500 --checkpointing_steps=100 --seed=0`
- 설정: 이미지 55장, 유효 batch 4, 500스텝(약 36 epoch), rank 4, lr 1e-4 고정, bf16, variant fp16
- 소요 시간: ⟨시작~종료 시각, 스텝당 시간⟩ / 마지막 loss: ⟨값⟩ (loss는 스텝마다 랜덤이라 크게 흔들림)
- VRAM: (기존 nvidia-smi 문장 그대로)
- 학습 프로세스: (기존 문장 그대로)
- 종료: 에러 없이 즉시 종료 (스크립트에 마지막 추론 건너뛰기 3줄 추가 효과 확인)
- 출력: `runs/e1/checkpoint-100 … 500`, `runs/e1/pytorch_lora_weights.safetensors`

### [11/21] E1_500_quick — 시드 0, 프롬프트 10개로 학습 효과 빠르게 확인
- 명령어: python sdxl_baseline_test.py --keyword "jalja plush toy" --lora runs/e1 --out outputs/E1_500_quick --seeds 0
- 소요 시간: 약 4분(모델 로딩 약 30초) / VRAM: 16,809 / 24,576 MiB (생성 시 사용량)
- 결과 요약: 10장 중 닮음 ⟨N⟩ / 일부 닮음 ⟨N⟩ / 안 닮음 ⟨N⟩
- 관찰:
  - 요약: 닮음 = 몸 색·눈·안대 중 2개 이상이 원본과 같음
        - 공통 패턴: 전체적으로 형태는 거의 비슷하지만 색이 배경의 색을 따라가는 경우가 잦음
  - p00(해변): 안대와 눈 형태는 학습된 것으로 보이나 몸 색이 흰색, 안대는 주황색으로 다름 → 정체성이 부분적으로만 학습됨, 거의 안 닮음
  - p00(해변): 모래 해변 프롬프트인데 왼쪽에 흰 베개/이불 → 학습 사진의 배경이 따라옴 (배경 유출 후보)
  - p00(해변): 오른쪽 모래, p01 오른쪽 벽에 좌우대칭처럼 보이는 반복 무늬 → 반사 패딩 영향 의심(가설)
  - p01(책상): 검은 몸, 노란 테두리 눈, 안대가 재현되어 가장 닮음
  - p02(설산): 안대와 인형 형태, 눈 색깔은 매우 비슷함, 하지만 전체적인 색이 흰색으로 전혀 다름
  - p03(주방): 검은 몸, 노란 테두리 눈은 재현되었지만 안대가 재현되지 않음, 몸 절반이 주방 탁상에 가려진 모습, 많이 닮음
  - p04(우주공간): 형태만 비슷하고, 눈 모양과 인형 색이 전혀 다름. 배경도 우주공간같은 느낌이 없음. 거의 안 닮음
  - p05(watercolor?): 형태만 비슷하고 색이 노란색으로 전혀 다름, 눈 색도 다름, 원본에 없는 홍조가 생김, 거의 안 닮음
  - p06(촬영스튜디오): 인형 색이 하얀색으로 전혀 다름, 안대 색 전혀 다름, 눈 살짝 비슷함, 하얀 배경이 반영되지 않음, 거의 안 닮음
  - p07(산책): 인형 색이 연녹색으로 전혀 다름, 인형 가슴 부근이 튀어나온 듯하여 형태도 살짝 다름, 눈 색 비슷함, 안대 색 다름, 거의 안 닮음
  - p08(어린이방?): 인형 색이 노란색으로 전혀 다름, 눈 색 비슷함, 안대 색 다름, 배경을 알아보기 어려움, 거의 안 닮음
  - p09(하얀 침대): 인형 색이 하얀색으로 전혀 다름, 눈 색에 노란색이 없음, 안대 색 다름, 거의 안 닮음
- 해석(가설): ⟨예: 500스텝/rank 4/lr 1e-4는 색·세부를 완전히 학습하기에 부족할 수 있음. 'plush toy'의 사전지식(흰색 곰/고양이)이 색을 끌어당긴 것으로 보임⟩
- 저장 위치: `outputs/E1_500_quick/` (발표용 이미지는 p00, p01 등 파일명 기록)
  

### [날짜] E2 본 학습
- ⟨설정(bg_weight 등), 결과⟩

## 6. 문제와 해결 (발표 "문제 해결" 슬라이드 재료 — 사소한 것도 적기)
| # | 증상                                    | 원인                                        | 해결                                                                                                       | 배운 점                             |
|---|---------------------------------------|-------------------------------------------|----------------------------------------------------------------------------------------------------------|----------------------------------|
| 1 | SAM 3 가중치를 바로 못 받음                    | 게이트(접근 승인) 모델                             | HF 에서 접근 요청 후 승인 대기                                                                                      | 승인 지연에 대비해 대체 모델(SAM 2)을 준비      |
| 2 | `doll` 프롬프트에서 threshold 0.5 일 때 검출 0건 | 프롬프트가 물체를 충분히 설명하지 못함, 점수가 0.15~0.35 로 낮음 | 프롬프트를 `black doll`, `black plush toy` 로 개선                                                               | threshold 를 낮추는 건 임시방편, 프롬프트가 근본 |
| 3 | 안대/귀가 빠진 마스크 11/40                    | 부속품을 넣은 프롬프트가 본체만 분할하게 만든 것으로 보임          | 부속품 없는 짧은 프롬프트 `black plush toy`                                                                         | 높은 점수 ≠ 좋은 마스크. 눈으로 검수 필수        |
| 4 | 자동 표시가 결함을 못 잡음                       | 점수·면적 기준은 모양 결함을 감지하지 못함                  | 검수 단계를 필수로 유지                                                                                            | 자동 지표의 한계 인식                     |
| 5 | 재실행하면 CSV 에 결과가 중복으로 쌓임               | CSV 를 이어붙이기 방식으로 저장                       | 실행 전 CSV 삭제 또는 출력 폴더 분리                                                                                  | 재실행 시 출력 폴더 정리                   |
| 6 | 마스크 없는 프레임이 `frames/` 에 남음            | `no_mask` 프레임은 사진만 저장                     | `check_dataset.py --move-orphans` 로 분리                                                                   | 데이터 짝 맞춤 검사 자동화                  |
| 7 | (사전 발견) 세로 프레임이 학습 때 인형이 잘릴 수 있음      | 학습 스크립트가 정사각형으로 크롭                        | 정사각형 전처리 스크립트 작성                                                                                         | 학습 코드의 전처리를 먼저 읽어야 함             |
| 8 | 학습 이미지 좌우에 인형 얼굴 또는 일부가 복제됨 | 정사각형 전처리 과정에서 인형이 프레임 가장자리에 닿은 채로 반사 패딩 처리됨 | 전체 이미지 60장 중 해당 이미지 5장을 학습 이미지에서 제외함 (55장 사용)                                                            | 학습 이미지 검수의 중요성                   |
| 9 | 학습 스크립트 최초 실행 시 UNet 로드 직후 프로세스가 파이썬 에러 없이 종료 (exit status 3221225477 = 0xC0000005) | 확정 아님. 약 10GB인 fp32 UNet 로딩 중 메모리 부족으로 추정 | `--variant="fp16"` 추가 (이미 받아 둔 fp16 파일 사용)                                                               | 파이썬 Traceback 없이 죽는 오류는 메모리/네이티브 크래시를 의심 |
| 10 | 학습(10스텝)과 가중치 저장은 끝났는데, 마지막에 같은 코드로 종료 | 스크립트 끝의 "Final inference"가 파이프라인을 다시 로드하는데, 학습 모델이 올라간 상태라 메모리 부족으로 추정(확정 아님). `--validation_prompt`를 안 주므로 그 결과는 쓰이지 않음 | 해당 구간을 건너뛰도록 스크립트에 3줄 추가(학습 로직은 불변). 적용 후 정상적으로 종료됨                                                      | 에러 위치가 학습 본체인지 후처리인지 로그로 구분하기 |
| 11 | `--help` 출력 시 UnicodeEncodeError (cp949) | 도움말의 이모지를 한글 Windows 콘솔이 출력하지 못함 | 학습과 무관하므로 스크립트 소스에서 옵션 존재 여부를 확인                                                                         | 인코딩 오류와 실제 오류 구분 |
| 12 | conda clone한 환경인데 실행되는 파이썬이 원래 환경(`visfinal`)임 | pip로 설치한 `accelerate.exe`가 원래 환경의 경로를 가리킴 | `python -m accelerate.commands.launch`로 실행 → nvidia-smi 프로세스 목록에서 `visfinal_train\python.exe`가 사용된 것을 확인 | 복제한 환경이 완전히 분리되었는지 확인 필요 |
| 13 | E1 생성 이미지의 배경이 좌우대칭 거울 무늬이고, 가장자리에 인형이 복제됨 (학습 문장 그대로 생성한 4장 모두) | 정사각형 전처리의 반사 패딩이 56/60장에 들어가 모델이 대칭 구도를 학습한 것으로 추정 (E0에는 없던 현상). 학습 이미지 직접 확인: ⟨결과⟩ | 패딩 없는 `--mode crop`으로 데이터셋 v2 재생성(`data/v1_sq2`), E1 재학습 | 데이터 전처리의 부작용은 학습 결과로 드러남. 학습 이미지를 눈으로 검수해야 함 |

## 7. 결정 기록 (왜 그렇게 했는가)
- Python 3.12: SAM 3 설치 요구사항(3.12 이상 권장)
- Windows 에서 먼저 시도, 막히면 WSL: 설치 환경 부담 최소화
- 생성 모델 SDXL base 1.0: 3090 에서 LoRA 학습이 여유 있고, LoRA 학습 자료와 공식 스크립트가 풍부
- 키워드 `jalja plush toy`: 희귀 식별자(`jalja`) + 클래스 단어(`plush toy`) 관례. E0 에서 충돌 징후 없음 확인
- E1 은 공식 스크립트 그대로, E2 는 같은 코드에 옵션으로 마스크 loss 추가 → 비교 공정성
- 학습 환경 분리 시도: SAM3 추론 환경(visfinal)과 diffusers 학습 환경(visfinal_train)을 분리해 패키지 버전 충돌을 줄이려 함 (복제 환경의 accelerate 경로 문제는 6번 #12 참고)
- 학습 스크립트에 3줄 추가: 마지막 "Final inference"를 건너뜀 (validation_prompt가 없으면 사용되지 않는 구간). 학습 로직은 변경하지 않아 E1/E2 비교 공정성에 영향 없음
- E1 설정: 500스텝, 체크포인트 100스텝마다 저장 (단계별 변화를 보기 위함). 근거: 55장 × 유효 batch 4 → 약 36 epoch
- validation_prompt가 없으면 마지막 추론 단계를 건너뛰도록 train_dreambooth_lora_sdxl.py 수정 (line 1974~1980)

## 8. 결과와 분석 (작성 예정)
- E0 vs E1 vs E2 비교 그리드(같은 프롬프트, 같은 시드):
- 지표 표:
- 배경 유출 비율(40장 중 몇 장):
- 단계별 변화(체크포인트 100/200/…):
- 실패 사례와 원인 분석:
- 활용 방안:
- 한계와 향후 과제:

## 9. 참고 자료 (링크는 발표자료에도 넣을 것)
- SAM 3 모델: https://huggingface.co/facebook/sam3 (Transformers 문서: https://huggingface.co/docs/transformers/model_doc/sam3)
- SDXL base 1.0: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0
- diffusers 저장소(DreamBooth LoRA SDXL 스크립트): https://github.com/huggingface/diffusers
- DreamBooth: https://dreambooth.github.io/
- LoRA 논문: arXiv 2106.09685
- 내 코드/데이터 경로: ⟨제출 압축파일, 데이터셋 경로⟩

## 10. 느낀 점 / AI 활용 기록
- 이 프로젝트는 Claude(AI)의 도움을 받아 진행함: 프로젝트 구조 설계, 스크립트 초안 작성, 개념 설명
- 내가 직접 한 것: 영상 촬영, 실행과 결과 검수(마스크를 눈으로 확인), 프롬프트 실험, 오류 보고, 코드 읽고 이해하기
- 코드를 읽으며 이해한 것: ⟨예: `with torch.no_grad()` 의 의미, processor 의 역할, 불리언 인덱싱 등⟩
- 어려웠던 점: ⟨ ⟩
- 새로 알게 된 점: ⟨ ⟩

## 11. 남은 일 (TODO)
- [ ] `make_square_dataset.py` 실행, 결과 이미지 확인
- [ ] 학습 환경 점검(diffusers 버전, tensorboard)
- [ ] sanity run
- [ ] E1 학습 + 평가 생성
- [ ] E2 패치 + 학습 + 평가 생성
- [ ] 지표 계산, 비교 그리드, 실패 사례 정리
- [ ] 발표자료, 5분 영상, 제출 파일(소스코드 압축, 데이터셋 경로 포함)