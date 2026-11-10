"""SAM 3 스모크 테스트: 사진 1장 + 텍스트 프롬프트 -> 마스크 오버레이 저장.

사용법 (Windows Anaconda Prompt, 가상환경 활성화 후):
    python sam3_smoke_test.py 내컵사진.jpg cup

결과: <입력파일명>_sam3_overlay.png 와 <입력파일명>_mask0.png 가 저장됨.
"""
import sys

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor


def main(image_path: str, prompt: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    # 첫 실행 때 가중치를 다운로드한다 (hf auth login 필요, 접근 승인된 계정)
    model = Sam3Model.from_pretrained("facebook/sam3").to(device)
    processor = Sam3Processor.from_pretrained("facebook/sam3")

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=0.5,
        mask_threshold=0.5,
        target_sizes=inputs.get("original_sizes").tolist(),
    )[0]

    masks = results["masks"]
    scores = results["scores"]
    print(f"Found {len(masks)} objects for prompt '{prompt}'")
    for i, s in enumerate(scores):
        print(f"  object {i}: score={float(s):.3f}")

    if len(masks) == 0:
        print("마스크가 없습니다. threshold를 낮추거나 프롬프트를 바꿔보세요.")
        return

    # 마스크를 빨간색으로 원본 위에 겹쳐서 저장
    base = np.array(image).astype(np.float32)
    overlay = base.copy()
    for m in masks:
        m = m.cpu().numpy().astype(bool)
        overlay[m] = 0.5 * overlay[m] + 0.5 * np.array([255, 0, 0], dtype=np.float32)

    stem = image_path.rsplit(".", 1)[0]
    Image.fromarray(overlay.astype(np.uint8)).save(f"{stem}_sam3_overlay.png")
    Image.fromarray((masks[0].cpu().numpy().astype(np.uint8)) * 255).save(f"{stem}_mask0.png")
    print(f"saved: {stem}_sam3_overlay.png, {stem}_mask0.png")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python sam3_smoke_test.py <image_path> <text_prompt>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])