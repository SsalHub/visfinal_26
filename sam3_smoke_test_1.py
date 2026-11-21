import sys
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

def main(image_path: str, prompt: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    model = Sam3Model.from_pretrained("facebook/sam3").to(device)
    processor = Sam3Processor.from_pretrained("facebook/sam3")

    image = Image.open(image_path).convert("RGB")   # SAM3의 입력으로 넣기 위해서는 RGB여야 하는듯
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)

    with torch.no_grad():   # with 구문을 통해 기울기 기록 off 상태
        outputs = model(**inputs)   # SAM3 추론 수행

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=0.5,  # 오브젝트 단위 컷오프 (신뢰도 0.5 이상만)
        mask_threshold=0.5,     # 픽셀 단위 컷오프 (신뢰도 0.5 이상만)
        target_sizes=inputs.get("original_sizes").tolist(),     # 마스크를 되돌릴 원본 사진 크기
    )[0]

    masks = results["masks"]
    scores = results["scores"]
    print(f"Found {len(results["masks"])} objects for prompt '{prompt}'")
    for i, s in enumerate(scores):
        print(f"\tobject {i}: score={float(s):.3f}")
    if(len(results["masks"])) == 0:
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
    Image.fromarray((masks[0].cpu().numpy.astype(np.uint8)) * 255).save(f"{stem}_mask0.png")
    print(f"saved: {stem}_sam3_overlay.png, {stem}_mask0_png")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python sam3_smoke_test.py <image_path> <text_prompt>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])