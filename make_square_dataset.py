"""학습용 정사각형 데이터셋 만들기 (프레임 + 마스크에 똑같은 변환 적용).

왜 필요한가:
  diffusers의 train_dreambooth_lora_sdxl.py 는 이미지를 '짧은 변이 resolution(1024)이 되도록 리사이즈 → 정사각형으로 크롭'한다.
  우리 프레임은 세로로 긴 사진(예: 576x1024)이라 그대로 넣으면 1024x1820 으로 커진 뒤 1024x1024 창으로 잘려서
  인형의 머리나 다리가 잘릴 수 있다. 그래서 학습 전에 인형이 온전히 들어오는 정사각형으로 미리 만든다.
  마스크도 같은 변환을 거쳐야 E2(마스크 반영 loss)에서 위치가 어긋나지 않는다.

사용법:
    python make_square_dataset.py data/v1 data/v1_sq --size 1024 --mode bbox --margin 1.3
    python make_square_dataset.py data/v1 data/v1_sq_pad --mode pad      # 프레임 전체를 정사각형으로 패딩
    python make_square_dataset.py data/v1 data/v1_sq2 --mode crop --margin 1.3   # 패딩 없이 프레임 안에서만 자르기 (권장)

입력:  data/v1/frames/*.jpg, data/v1/masks/*.png  (이름이 같은 것끼리 짝)
출력:  out_dir/train_images/*.jpg, out_dir/train_masks/*.png, out_dir/preprocess_log.csv

모드:
  bbox : 마스크의 바운딩 박스 중심으로 (긴 변 x margin) 크기의 정사각형 창을 잘라낸다. 인형이 크게 보여 디테일 학습에 유리.
  pad  : 프레임 전체를 유지한 채 짧은 변 쪽을 패딩해서 정사각형으로 만든다. 인형이 작게 보이지만 원본 구도를 보존.
  crop : bbox 와 같지만 창 크기를 프레임의 짧은 변 이하로 제한해 '패딩을 전혀 넣지 않는다'. 반사 패딩이 만드는
         좌우대칭 배경/유령 인형을 원천 차단. 대신 인형이 창보다 크면 잘리므로 cut_risk 로 표시한다(눈으로 보고 제외).
bbox/pad 모드에서 창이 프레임 밖으로 나가면 프레임 가장자리를 반사(reflect)해서 채운다. 마스크의 패딩 영역은 0(배경).
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image


def window_for(mask_bool: np.ndarray, mode: str, margin: float, min_side: int):
    h, w = mask_bool.shape
    if mode == "pad":
        side = max(h, w)
        cx, cy = w / 2.0, h / 2.0
        return side, cx, cy, None
    ys, xs = np.where(mask_bool)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bh, bw = y1 - y0, x1 - x0
    side = int(round(max(bh, bw) * margin))
    side = max(side, min_side)
    if mode == "crop":
        side = min(side, h, w)  # 프레임 밖으로 나가지 않도록 제한 → 패딩 없음
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return side, cx, cy, (int(x0), int(y0), int(x1), int(y1))


def crop_square(img: np.ndarray, side: int, cx: float, cy: float, pad_mode: str):
    """img: (H,W) 또는 (H,W,C). 중심 (cx,cy), 한 변 side 인 정사각형 창을 잘라낸다. 밖으로 나가면 패딩."""
    h, w = img.shape[:2]
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    # 창이 프레임 안에 들어갈 수 있으면 안쪽으로 밀어 넣는다 (패딩 최소화)
    if side <= w:
        x0 = min(max(x0, 0), w - side)
    if side <= h:
        y0 = min(max(y0, 0), h - side)
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x0 + side - w), max(0, y0 + side - h)
    if pl or pt or pr or pb:
        pad_width = [(pt, pb), (pl, pr)] + [(0, 0)] * (img.ndim - 2)
        if pad_mode == "constant":
            img = np.pad(img, pad_width, mode="constant", constant_values=0)
        else:
            img = np.pad(img, pad_width, mode="reflect")
        x0 += pl
        y0 += pt
    out = img[y0:y0 + side, x0:x0 + side]
    pad_frac = 1.0 - ((w * h) - 0) / float(max(1, (w + pl + pr) * (h + pt + pb))) if (pl or pt or pr or pb) else 0.0
    return out, (pl, pt, pr, pb), pad_frac


def ghost_risk(mask_bool: np.ndarray, pads) -> bool:
    """패딩(반사)이 들어간 쪽의 프레임 가장자리에 물체가 닿아 있으면, 반사된 '유령 인형'이 생길 수 있다."""
    pl, pt, pr, pb = pads
    edge = 2  # 가장자리에서 2픽셀 이내
    return bool(
        (pl and mask_bool[:, :edge].any())
        or (pr and mask_bool[:, -edge:].any())
        or (pt and mask_bool[:edge, :].any())
        or (pb and mask_bool[-edge:, :].any())
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--mode", choices=["bbox", "pad", "crop"], default="bbox")
    ap.add_argument("--margin", type=float, default=1.3, help="bbox 모드: 물체 긴 변 대비 창 크기 배수")
    ap.add_argument("--min-side", type=int, default=256)
    args = ap.parse_args()

    frames_dir = os.path.join(args.data_dir, "frames")
    masks_dir = os.path.join(args.data_dir, "masks")
    img_out = os.path.join(args.out_dir, "train_images")
    mask_out = os.path.join(args.out_dir, "train_masks")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(mask_out, exist_ok=True)

    frame_files = {os.path.splitext(f)[0]: f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))}
    mask_files = {os.path.splitext(f)[0]: f for f in os.listdir(masks_dir) if f.lower().endswith(".png")}
    names = sorted(set(frame_files) & set(mask_files))
    print(f"paired: {len(names)}")

    rows, ratios, padded, ghosts, cuts = [], [], 0, [], []
    for name in names:
        frame = np.array(Image.open(os.path.join(frames_dir, frame_files[name])).convert("RGB"))
        mask = np.array(Image.open(os.path.join(masks_dir, mask_files[name])).convert("L"))
        mb = mask > 127
        res = window_for(mb, args.mode, args.margin, args.min_side)
        if res is None:
            print(f"skip (empty mask): {name}")
            continue
        side, cx, cy, bbox = res

        f_crop, pads, _ = crop_square(frame, side, cx, cy, "reflect")
        m_crop, _, _ = crop_square(mask, side, cx, cy, "constant")   # 마스크 패딩은 항상 0

        f_img = Image.fromarray(f_crop).resize((args.size, args.size), Image.LANCZOS)
        m_img = Image.fromarray(m_crop).resize((args.size, args.size), Image.BILINEAR)
        f_img.save(os.path.join(img_out, name + ".jpg"), quality=95)
        m_img.save(os.path.join(mask_out, name + ".png"))

        ratio = float((np.array(m_img) > 127).mean())
        ratios.append(ratio)
        if any(pads):
            padded += 1
        gr = ghost_risk(mb, pads)
        if gr:
            ghosts.append(name)
        # crop 모드: 마스크가 잘라낸 창의 가장자리에 닿으면 인형이 잘렸을 가능성
        mc = m_crop > 127
        cut = args.mode == "crop" and bool(mc[0, :].any() or mc[-1, :].any() or mc[:, 0].any() or mc[:, -1].any())
        if cut:
            cuts.append(name)
        flag = "ghost_risk" if gr else ("cut_risk" if cut else "")
        rows.append([name, side, f"{cx:.0f}", f"{cy:.0f}", pads, f"{ratio:.3f}", flag])

    with open(os.path.join(args.out_dir, "preprocess_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "window_side", "cx", "cy", "pad_left_top_right_bottom", "object_area_ratio_after", "flag"])
        w.writerows(rows)

    if ratios:
        r = np.array(ratios)
        print(f"saved {len(rows)} pairs to {args.out_dir}")
        print(f"패딩이 들어간 프레임: {padded}/{len(rows)}")
        print(f"변환 후 물체 면적 비율: min={r.min():.3f} median={np.median(r):.3f} max={r.max():.3f}")
    if ghosts:
        print(f"[주의] 물체가 가장자리에 닿은 채 반사 패딩이 들어간 프레임 {len(ghosts)}장 (유령 인형 위험): {ghosts[:5]}{' ...' if len(ghosts) > 5 else ''}")
        print("       이 프레임은 preprocess_log.csv 의 flag 열로 확인하고, 눈으로 보고 제외하는 것을 권장.")
    if cuts:
        print(f"[주의] 인형이 창 가장자리에 닿은(잘렸을 수 있는) 프레임 {len(cuts)}장: {cuts[:8]}{' ...' if len(cuts) > 8 else ''}")
        print("       preprocess_log.csv 의 flag=cut_risk 를 눈으로 확인하고, 인형이 잘렸으면 제외하세요.")
    print("train_images/ 폴더에는 이미지 파일만 있어야 한다 (학습 스크립트가 폴더 안 모든 파일을 이미지로 읽음).")


if __name__ == "__main__":
    main()