# 학습 스크립트 수정본

`diffusers/` 폴더는 별도 git 저장소(huggingface/diffusers 소스)라 이 저장소에 포함하지 않았다.
대신 수정한 학습 스크립트를 여기에 보관한다.

- 기준 커밋: huggingface/diffusers `ed3267270` (원본). 패치에는 아래 두 수정이 모두 들어 있음
- `train_dreambooth_lora_sdxl.py`: 수정이 반영된 전체 파일 (`diffusers/examples/dreambooth/` 에 놓고 사용)
- `train_dreambooth_lora_sdxl.patch`: 원본과의 차이 (`git -C diffusers apply ../patches/train_dreambooth_lora_sdxl.patch`)

수정 내용
1. `# Final inference` 바로 위: validation_prompt 가 없으면 마지막 추론을 건너뛰고 종료 (메모리 부족 크래시 방지, 학습 로직 불변)
2. `# [E2]` 표시: 마스크 반영 loss 옵션 `--use_mask_loss`, `--bg_weight`, `--instance_mask_dir` (옵션을 끄면 원래 학습과 같음)
