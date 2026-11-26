# 프로젝트 인수인계 (Claude Code 새 세션용)

> 이 파일을 프로젝트 루트(`D:\programming\python\workspace\visfinal`)에 `CLAUDE.md`로 저장하면 Claude Code가 세션 시작 때 자동으로 읽는다.
> 작성 시점: 2026-11-26 15:30 (KST). 이전 세션(claude.ai)은 GPU/로컬 실행이 불가능했고, 모든 학습·생성은 사용자가 직접 돌려서 결과를 알려 줬다. 새 세션은 사용자의 컴퓨터에서 직접 명령을 실행할 수 있다.

---

## 0. 사용자와 협업 방식 (중요)
- 사용자: 한성대 AI 전공 학부생, 과목 "시각지능학습" 기말 개인 프로젝트. **딥러닝 입문 수준**. 한국어로 대화한다.
- 코드는 Claude가 쓰되, **사용자가 이해하며 따라올 수 있게** 무엇을 왜 하는지 설명한다 (스크립트 줄 단위 설명 요청이 잦았다).
- **확인된 사실 / 추정(가설) / 모르는 것**을 구분해서 말한다. 사용자가 노트에 그대로 옮겨 쓰기 때문에 추정을 사실처럼 말하면 안 된다.
- 프로젝트 범위는 의도적으로 **가볍게** 유지한다 (다른 개인 과제, 팀 프로젝트, 시험이 겹쳐 있음).
- `notes.md`는 사용자가 쓰는 실험 노트이자 보고서 재료다. 사용자가 요청할 때만 수정하고, 수정하기 전에 어느 부분을 바꿀지 말한다. 노트의 "AI 활용 기록"(10번)에 AI 도움을 사실대로 적는 중이다.
- **기존 결과물(runs/, outputs/, data/)을 절대 덮어쓰거나 삭제하지 않는다.** 새 실험은 항상 새 폴더 이름을 쓴다. (한 번 plain_test.py 경로 실수로 E1 결과가 덮어써질 뻔했다.)
- 25분 이상 걸리는 학습을 시작하기 전에는 사용자에게 알리고 시작한다 (GPU를 점유하면 PC가 느려진다).

## 1. 과제 개요
- 마감: **2026-12-09(수) 23:55** (e-class 제출)
- 요구: 컴퓨터 비전/시각 지능 프로젝트, 이미지·영상 모달리티 포함, 단순 분류·검출 제외, HuggingFace 시스템 카드 또는 GitHub 링크 필수. 파운데이션 모델 사용, 자체 데이터셋 구축, 학습/LoRA 파인튜닝일수록 가산점.
- 제출물: ① 발표 슬라이드(데이터셋 경로와 소스 zip 정보 포함) ② 소스코드 zip ③ 5분 데모 영상
- 평가: 주제 타당성·창의성 20 / 데이터셋 구축 20 / 기술 설명 30 / 결과·분석·활용 20 / 문제와 해결 10
- 일정(계획): 11/27–30 E2 / 12/1–3 지표·비교 그리드 (**12/3 코드 동결**) / 12/4–8 슬라이드·영상·zip / 12/9 예비

## 2. 프로젝트 주제
**"내 검은 인형 개인화 생성"**: 인형 영상 3개 촬영 → SAM 3로 인형 마스크 자동 생성 → SDXL base 1.0에 DreamBooth-LoRA로 학습(키워드 `jalja plush toy`) → 새 장면의 인형 이미지 생성.

핵심 질문(가설): 배경 loss 비중을 낮추는 **마스크 반영 학습(E2)**이 일반 학습(E1)보다 **배경 유출을 줄이고 인형을 더 잘 유지**하는가?

## 3. 환경
- Windows 11, RTX 3090 24GB, PowerShell, Anaconda
- 프로젝트 폴더: `D:\programming\python\workspace\visfinal`
- conda env `visfinal`: SAM3 추론용 (Python 3.12). conda env `visfinal_train`: 학습용 (visfinal을 clone).
  - **`accelerate launch`는 clone 환경에서도 원래 환경(`visfinal`)의 파이썬을 가리켜서, 학습은 반드시 `python -m accelerate.commands.launch ...`로 실행한다** (nvidia-smi로 `visfinal_train\python.exe` 확인함).
- 버전(학습 환경): torch 2.15.0+cu132 / transformers 5.22.2 / diffusers 0.44.0.dev0(소스, 프로젝트 안 `diffusers/`) / peft 0.22.0 / accelerate 1.15.0
- SAM3는 gated 모델(`facebook/sam3`), 사용자는 이미 접근 승인됨. SDXL: `stabilityai/stable-diffusion-xl-base-1.0` (`--variant fp16` 사용, 캐시에 받아져 있음)
- Windows 한글 콘솔(cp949)에서 `--help` 출력 시 이모지 때문에 UnicodeEncodeError 발생 (학습과 무관). 옵션은 소스에서 확인할 것.

## 4. 폴더/파일 현황
```
visfinal/
  notes.md                      사용자 실험 노트 (보고서 재료)
  extract_and_mask.py           영상→프레임→SAM3 마스크 (프롬프트 `black plush toy`)
  check_dataset.py              프레임-마스크 짝/크기/면적 점검 (--move-orphans)
  make_square_dataset.py        정사각형 학습 데이터 생성 (--mode bbox|pad|crop). make_square_dataset_2.py 는 같은 크기의 복사본
  sdxl_baseline_test.py         고정 프롬프트 10개로 SDXL(+LoRA) 생성. outputs/<out>/pXX_seedY.png + prompts.txt
  plain_test.py                 학습 문장 그대로 생성(진단). 인자: --lora --out [--seeds] [--force], 기존 결과가 있으면 중단
  sam3_smoke_test.py            SAM3 동작 확인 (sam3_smoke_test_1.py, extract_and_mask_1.py 는 이전 버전)
  data/v1, v1_sq, v1_sq2        데이터셋 (아래 5번)
  diffusers/                    diffusers 소스. 학습 스크립트: diffusers/examples/dreambooth/train_dreambooth_lora_sdxl.py
  runs/  sanity, e1, e1_v2      학습 결과 (checkpoint-100…500, pytorch_lora_weights.safetensors)
  outputs/ E0_kw, E0_ctrl, E0_desc, E1_500_quick, E1_plain, E1_v2_plain, E1v2_500(+zip), sanity
  videos/, logs/                원본 영상, SAM3 로그/검수 이미지
```
- 학습 스크립트는 diffusers 원본에서 **딱 하나만 수정**했다: `# Final inference` 바로 위(약 1980번째 줄)에
  ```python
  if not (args.validation_prompt and args.num_validation_images > 0):
      accelerator.end_training()
      return
  ```
  (LoRA 저장 후 파이프라인을 다시 로드하다 메모리 부족으로 프로세스가 죽는 것을 피하기 위함. 학습 로직은 불변.) 이 줄 앞 부분의 줄 번호는 원본과 같다.
- 노트와 폴더 이름 불일치 주의: 실제 폴더는 `outputs/E1_v2_plain` (밑줄 있음), 노트는 `E1v2_plain`으로 적혀 있다.

## 5. 데이터셋 (현재 상태)
| 버전 | 폴더 | 전처리 | 장수 | 사용 |
|---|---|---|---|---|
| v1 | data/v1 | 영상 3개(clip1/2/3) 각 20프레임 + SAM3 마스크 (frames/, masks/) | 60 | 원본 |
| v1_sq | data/v1_sq | bbox, margin 1.3, **반사 패딩 56/60장** | 55 (유령 인형 5장 제외: clip2_00098, 00130, 00359, 00392, 00424) | E1 (폐기 수준, 비교용 보존) |
| v1_sq2 | data/v1_sq2 | `--mode crop --margin 1.3`, 패딩 0 | **60** (제외했던 5장 포함) | E1_v2, **E2에 사용 예정** |

- SAM3 프롬프트 실험: `doll`(검출 실패/저점수) → `black doll` → `black doll wearing a black sleep mask`(점수 높은데 40장 중 11장 안대/귀 누락) → **`black plush toy`(최종, threshold 0.5, 육안 검수 결함 0)**. 높은 점수 ≠ 좋은 마스크.
- v1_sq2 통계: 면적 비율 min 0.209 / median 0.395 / max 0.533, 마스크-이미지 파일명 일치(.jpg/.png).
- **알려진 문제: v1_sq2의 60장 중 37장이 `cut_risk`** (마스크가 창의 위/아래 가장자리에 닿음, 닿은 폭 100px 이상 32장, 300px 이상 24장; 가장자리 띠 내 마스크 비율은 약 1~1.5%). 인형이 세로로 길어 프레임 폭(약 576)의 정사각형 창에 다 안 들어가서 머리/다리가 잘림. 생성 결과가 클로즈업·잘린 구도가 되는 원인으로 추정(미확정).
  - **결정(사용자와 합의한 기본값)**: E1_v2와 E2 모두 v1_sq2를 그대로 쓴다 (같은 데이터라 비교는 공정). 한계로 기록한다. 시간이 남으면 v3(`--mode pad`: 인형 전체가 보이지만 좌우 띠 생김, 또는 cut_risk 37장 제외 시 23장)를 시도.
- 정사각형 전처리가 필요한 이유: 학습 스크립트가 짧은 변을 1024로 리사이즈한 뒤 정사각형으로 크롭하는데, 원본 프레임이 세로(약 576x1024)라 인형이 잘린다. 마스크에도 **이미지와 똑같은 변환**을 적용해야 E2에서 위치가 맞는다.

## 6. 실험 이력과 결과 (확정된 것)
| ID | 내용 | 결과 |
|---|---|---|
| E0_kw / E0_ctrl / E0_desc | 학습 없음. 프롬프트 `jalja plush toy` / `plush toy` / 긴 묘사 | SDXL은 이 인형을 모른다. `jalja`는 충돌 징후 없음. 글 묘사는 색 인상만 비슷하고 정체성은 재현 못함 |
| sanity | 10스텝 | 스텝당 2.84초, 체크포인트 저장·LoRA 로드 성공 |
| E1 (v1_sq, 55장) | 500스텝 | E1_500_quick 10장: 닮음 2 / 일부 4 / 안 닮음 4. 몸 색 ○ 2/10(p01, p03), 안대 색(검정) 0/10. 장면/프롬프트의 색이 인형 색을 끌고 감 |
| E1_plain (v1) | 학습 문장 그대로 4장 | 1/4만 검은 몸. **4장 모두 좌우대칭 거울 무늬, 2장은 가장자리에 인형 복제** → 반사 패딩이 원인으로 추정 |
| E1_v2 (v1_sq2, 60장) | 같은 설정, 데이터만 변경 | E1v2_plain 4장: 2/4 검은 몸·노란 눈·안대 재현(seed1, seed2), 2장은 노랑/베이지 몸+흰 안대. **대칭 무늬·복제 소멸**(데이터 원인 확정). 인형이 프레임 가득한 클로즈업 |
| E1v2_500 | E1_v2로 프롬프트 10개 × seed 0 생성 | **생성 완료, 아직 표로 분석 안 함** (할 일 8-1) |

E1/E1_v2 학습 명령어(실제 사용):
```powershell
python -m accelerate.commands.launch .\diffusers\examples\dreambooth\train_dreambooth_lora_sdxl.py `
  --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" --variant="fp16" `
  --instance_data_dir="data/v1_sq2/train_images" --output_dir="runs/e1_v2" `
  --instance_prompt="a photo of jalja plush toy" --mixed_precision="bf16" `
  --resolution=1024 --center_crop --train_batch_size=1 --gradient_accumulation_steps=4 `
  --learning_rate=1e-4 --lr_scheduler="constant" --lr_warmup_steps=0 `
  --rank=4 --max_train_steps=500 --checkpointing_steps=100 --seed=0
```
- 소요 약 25분(스텝당 2.84초), VRAM 스냅샷 약 16.4GB/24.5GB(다른 프로그램 사용분 포함, 최대값 미측정). 끝에 에러 없이 종료됨.
- 학습 시 파라미터의 의미: 유효 batch 4(1×grad accum 4), 500스텝≈36 epoch(55~60장), rank 4, `lora_alpha=rank`, UNet 어텐션(`to_k,to_q,to_v,to_out.0`)에만 LoRA, 텍스트 인코더는 학습 안 함, VAE는 fp32 유지.

## 7. 사용 매뉴얼
**생성(평가용 고정 조건)** — 프롬프트 10개 × 시드, 30스텝, guidance 7.5, 1024. 약 4분(시드 1개 기준).
```powershell
python sdxl_baseline_test.py --keyword "jalja plush toy" --lora runs/e1_v2 --out outputs/E1v2_500 --seeds 0
python sdxl_baseline_test.py --keyword "jalja plush toy" --lora runs/e1_v2/checkpoint-200 --out outputs/E1v2_200 --seeds 0
```
평가 프롬프트(p00~p09, `outputs/*/prompts.txt`): 해변(석양) / 책상(창가 빛) / 설산 숲 / 주방 / 우주 / 수채화 / 스튜디오 흰 배경 / 공원 피크닉 담요 / 아이방 책장 / 흰 이불 침대. (모든 템플릿은 `a photo of {kw} ...` 형태, p05는 `a watercolor painting of {kw}`, p06은 `a studio product photo of {kw}, plain white background`.)

**진단(학습 문장 그대로)**
```powershell
python plain_test.py --lora runs/e1_v2 --out outputs/E1v2_plain2     # 이미 plain_seed*.png 가 있는 폴더면 중단됨
```

**결과 판정 방식(노트 5번 표 형식)** — 이미지당 3개 특징 ○/△/×: 몸 색(○=검은색), 눈(○=큰 눈+노란 테두리), 안대(○=검은 안대, △=안대는 있으나 색 다름, ×=없음). ○가 2개 이상=닮음, 1개=일부 닮음, 0개=안 닮음. 추가 열: 장면 반영, 배경 유출(없음/약함/있음), 메모. E1_500_quick 표가 이미 노트에 있다 — E1v2_500, E2도 같은 형식으로 만들어 비교한다.

**데이터 만들기/점검**
```powershell
python extract_and_mask.py videos/clipN.mp4 <out_dir> "black plush toy" --prefix clipN --num-frames 20   # (실제 사용한 인자 확인할 것)
python check_dataset.py data/v1 --move-orphans
python make_square_dataset.py data/v1 data/v1_sq2 --size 1024 --mode crop --margin 1.3
```
(주의: `extract_and_mask.py`는 CSV를 이어붙이므로 재실행 시 출력 폴더를 분리하거나 CSV를 지운다.)

## 8. 예정된 작업 (우선순위 순)
**8-1. E1v2_500 결과 분석 (약 10분)**: `outputs/E1v2_500/p00~p09_seed0.png`를 보고 위 표 형식으로 정리, E1_500_quick(v1 데이터)과 비교. 클로즈업/잘림, 장면 반영, 색 유지, 배경 유출 확인.

**8-2. E2 패치 작성 + 학습 (핵심 실험)** — `train_dreambooth_lora_sdxl.py`에 옵션 추가 (E1과 학습 로직을 최대한 같게):
- 인자: `--use_mask_loss`(flag), `--bg_weight`(float, 기본 0.2), `--instance_mask_dir`(기본: instance_data_dir의 형제 폴더 `train_masks`).
- `DreamBoothDataset`(약 796~840번째 줄): 같은 파일명(확장자만 .png)의 마스크를 읽어 **이미지와 같은 Resize/Crop/flip 변환**을 적용(마스크는 nearest 또는 bilinear 후 0~1로). 이미지는 이미 1024 정사각형이라 resize/center_crop은 사실상 항등이지만, 코드 경로는 동일하게 적용할 것. 반환 dict에 `"mask"` 추가, `collate_fn`에서 stack.
- 학습 루프(손실 계산부, 약 1835번째 줄 `loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")`): 마스크를 latent 크기(1024/8=128)로 **area(평균) 보간**으로 줄임 → `w = bg_weight + (1-bg_weight)*mask` → `loss = ((model_pred.float()-target.float())**2 * w).sum() / (w.expand_as(model_pred).sum())` 형태로 **가중치 합으로 정규화**. snr_gamma/EDM 등 다른 분기는 건드리지 않고 기본 분기에서만 마스크 loss를 쓴다(미사용 옵션이면 기존 동작 그대로). `--cache_latents` 같은 옵션이 켜져 있으면 마스크와 충돌하는지 확인.
- 검증: 합성 텐서로 (a) 마스크 전부 1이면 기존 MSE와 같은지, (b) bg_weight=1이면 기존 MSE와 같은지 단위 테스트 후 10스텝 sanity run.
- 실행(E1_v2와 **같은 설정**, 데이터·시드·스텝 동일, 출력만 변경):
  `--instance_data_dir="data/v1_sq2/train_images" --output_dir="runs/e2_bg02" --use_mask_loss --bg_weight=0.2 --max_train_steps=500 --checkpointing_steps=100 --seed=0`
  시간이 되면 `bg_weight` 0.1 / 0.3도 비교. 모든 변경 사항은 노트 7번(결정 기록)에 적도록 사용자에게 안내.
- E2 생성: `python sdxl_baseline_test.py --keyword "jalja plush toy" --lora runs/e2_bg02 --out outputs/E2_500 --seeds 0` (+ plain_test), 같은 표로 정리.
- **기대에 대한 정직한 입장**: E2의 주 효과는 배경 유출 감소다. 인형 색 불안정(몸 색이 장면 색을 따라감)이 개선될지는 **불확실**(v2는 인형이 이미 화면의 약 40%라 효과가 작을 수 있고, 색 결합은 텍스트 조건/학습량 문제일 수 있음). 개선이 없어도 유효한 결과로 기록한다.

**8-3. (선택, 시간이 남을 때)**: 색 불안정에 대한 공통 추가 실험 — `--train_text_encoder`, 스텝 1000 등을 E1과 E2에 똑같이 적용(E1b/E2b). 한 번에 하나만 바꿔 원인을 분리한다. 데이터 v3(pad 모드 또는 cut_risk 제외) 시도도 같은 우선순위.

**8-4. 평가 지표 (12/3까지)**: 학습에 쓰지 않은 **다른 장소에서 찍은 인형 사진 5~10장**(eval_ref, 사용자가 촬영해야 함) 준비 → DINO/CLIP 이미지 유사도, CLIP-T(프롬프트 반영), 수동 배경 유출 개수(40장 기준), 체크포인트별(100~500) 비교 그리드, loss 곡선(보조, 노이즈 큼). 필요한 패키지/가중치는 로컬 네트워크로 설치·다운로드 가능한지 확인.

**8-5. 노트(notes.md) 정리 — 사용자가 하는 중, 요청 시 도와줄 것**
- 3번: v2 숫자(60장, cut_risk 37, 면적 비율) 반영, 3-1/3-3/3-4의 ⟨ ⟩ 채우기, 43~46번째 줄 위치(3-4로 이동) 정리, 버전 표
- 5번: E1 `마지막 loss`, `학습 프로세스: (기존 문장 그대로)` 같은 안내문 잔재 제거, E1_v2 항목에 명령어/설정/소요 시간 추가("메모리 사용률"→"사용량"), E0 항목 ⟨N⟩·토큰 분해·`--seeds 0` 반영, E1v2_plain/E1v2_500 항목 추가
- 6번: #8과 #13 연결(같은 원인), #13 원인/확인 분리, #14(plain_test 덮어쓰기 위험) 추가, 미해결 문제(색 불안정) 한 줄
- 1번 환경 표 stale 문구("실제 실행은 visfinal 파이썬") 수정, 7번 중복 줄 정리
- 4번 "기술 이해"(SAM3, DreamBooth, LoRA, 디퓨전 한 스텝, accelerate)는 **사용자가 본인 말로 다시 써야** 한다 (발표 질문 대비). 초안만 제공.

**8-6. 제출물 (12/4~12/8)**: 슬라이드(구성: 주제 → 데이터셋(경로, zip 정보) → 기술 설명 → 실험 설계 E0/E1/E1_v2/E2 → 결과 비교 그리드와 표 → 실패 사례와 문제 해결(반사 패딩 사건이 좋은 스토리) → 활용·한계), 5분 영상, 소스코드 zip(스크립트 + 수정한 학습 스크립트 + notes.md, 대용량 runs/checkpoint는 제외), 링크(SAM3, SDXL, diffusers, DreamBooth/LoRA 논문). 과제 안내에 AI 사용 규정이 보이지 않았으므로 교수님께 확인하도록 권했다.

## 9. 자주 겪은 함정 모음
- 학습 프로세스가 UNet 로드 직후 `exit status 3221225477(0xC0000005)`로 죽음 → `--variant="fp16"`으로 해결(메모리 문제로 추정, 확정 아님). 파이썬 Traceback이 없는 종료는 메모리/네이티브 크래시를 의심.
- SAM3: score는 마스크 정확도가 아니라 프롬프트 개념과의 일치도에 가깝다. 점수가 높아도 마스크가 틀릴 수 있으니 육안 검수 필수. 후처리(morphology)는 작은 구멍·잡티만 고치고 큰 누락은 못 고친다.
- 반사 패딩은 대칭 배경과 인형 복제를 학습시킨다. 패딩이 필요한 전처리는 피하거나 눈으로 검수.
- `train_images/` 폴더에는 이미지 파일만 둔다 (학습 스크립트가 폴더 안 모든 파일을 이미지로 읽음).
- 학습 loss는 timestep/노이즈가 랜덤이라 스텝마다 크게 출렁인다 (정상). 학습 성공 여부는 loss가 아니라 생성 이미지로 판단.
- 체크포인트 폴더마다 optimizer.bin이 들어 디스크를 많이 쓴다.