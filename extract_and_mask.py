"""영상 -> 프레임 추출 -> SAM 3 마스크 생성 -> 검수용 표(CSV) 저장.

사용법 (가상환경 활성화 후):
    python extract_and_mask.py videos/clip1.mp4 data cup --prefix clip1 --num-frames 40

결과 폴더 구조:
    data/frames/clip1_00000.jpg      학습용 프레임
    data/masks/clip1_00000.png       마스크 (물체=255, 배경=0)
    data/review/clip1_00000.jpg      마스크를 빨갛게 겹친 검수용 이미지
    data/mask_report.csv             프레임별 점수/면적/상태 (검수 대상 표시)

opencv가 없으면: pip install opencv-python
"""
import argparse
import csv
import os

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

MAX_SIDE = 1024          # 긴 변이 이보다 크면 줄여서 저장 (메모리/시간 절약)
LOW_SCORE = 0.6          # 이보다 낮으면 검수 대상
MIN_AREA, MAX_AREA = 0.02, 0.80   # 물체 면적 비율이 이 범위를 벗어나면 의심


def pick_frame_indices(total: int, n: int) -> list[int]:
    n = min(n, total)
    return sorted(set(np.linspace(0, total - 1, n).astype(int).tolist()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("prompt", help="SAM 3 텍스트 프롬프트 (예: cup)")
    ap.add_argument("--prefix", default="clip")
    ap.add_argument("--num-frames", type=int, default=40)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    frames_dir = os.path.join(args.out_dir, "frames")
    masks_dir = os.path.join(args.out_dir, "masks")
    review_dir = os.path.join(args.out_dir, "review")
    for d in (frames_dir, masks_dir, review_dir):
        os.makedirs(d, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    model = Sam3Model.from_pretrained("facebook/sam3").to(device)
    processor = Sam3Processor.from_pretrained("facebook/sam3")

    cap = cv2.VideoCapture(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise SystemExit(f"영상을 읽을 수 없습니다: {args.video}")
    indices = pick_frame_indices(total, args.num_frames)
    print(f"total frames: {total}, extracting {len(indices)} frames")

    report_path = os.path.join(args.out_dir, "mask_report.csv")
    new_file = not os.path.exists(report_path)
    with open(report_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow([f"prompt: {args.prompt}"])
            writer.writerow(["name", "n_objects", "best_score", "area_ratio", "status"])

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok:
                print(f"frame {idx}: 읽기 실패, 건너뜀")
                continue
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if max(image.size) > MAX_SIDE:
                scale = MAX_SIDE / max(image.size)
                image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)

            name = f"{args.prefix}_{idx:05d}"
            image.save(os.path.join(frames_dir, name + ".jpg"), quality=95)

            inputs = processor(images=image, text=args.prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            res = processor.post_process_instance_segmentation(
                outputs,
                threshold=args.threshold,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]

            n_obj = len(res["masks"])
            if n_obj == 0:
                writer.writerow([name, 0, "", "", "no_mask"])
                print(f"{name}: no mask")
                continue

            best = int(torch.argmax(res["scores"]))
            score = float(res["scores"][best])
            mask = res["masks"][best].cpu().numpy().astype(bool)
            area = float(mask.mean())

            Image.fromarray(mask.astype(np.uint8) * 255).save(os.path.join(masks_dir, name + ".png"))
            overlay = np.array(image).astype(np.float32)
            overlay[mask] = 0.5 * overlay[mask] + 0.5 * np.array([255, 0, 0], dtype=np.float32)
            Image.fromarray(overlay.astype(np.uint8)).save(os.path.join(review_dir, name + ".jpg"), quality=90)

            flags = []
            if score < LOW_SCORE:
                flags.append("low_score")
            if not (MIN_AREA <= area <= MAX_AREA):
                flags.append("area_suspicious")
            if n_obj > 1:
                flags.append("multi_object")
            status = "ok" if not flags else "|".join(flags)
            writer.writerow([name, n_obj, f"{score:.3f}", f"{area:.3f}", status])
            print(f"{name}: objs={n_obj} score={score:.3f} area={area:.3f} [{status}]")

    cap.release()
    print(f"done. report: {report_path}")
    print("review 폴더의 겹침 이미지를 직접 훑어보고, 틀린 프레임은 frames/masks에서 함께 삭제하세요.")


if __name__ == "__main__":
    main()