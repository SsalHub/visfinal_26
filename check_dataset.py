"""데이터셋 무결성 점검: frames/ 와 masks/ 가 1:1로 짝지어져 있는지 확인한다.

사용법:
    python check_dataset.py data/v1            # 점검만 (파일을 건드리지 않음)
    python check_dataset.py data/v1 --move-orphans   # 짝 없는 파일을 data/v1/_orphans/ 로 이동 (삭제 아님)

점검 항목:
  1) 마스크 없는 프레임 / 프레임 없는 마스크 (짝이 안 맞는 파일)
  2) 프레임과 마스크의 이미지 크기가 같은지
  3) 마스크가 0/255 두 값으로만 이루어졌는지, 물체 면적 비율이 정상 범위인지
  4) 클립(prefix)별 장수 (배경 다양성이 한쪽으로 쏠리지 않았는지 확인용)
"""
import argparse
import os
import shutil
from collections import Counter

import numpy as np
from PIL import Image


def stems(folder: str, exts: tuple[str, ...]) -> dict[str, str]:
    out = {}
    if not os.path.isdir(folder):
        return out
    for fn in os.listdir(folder):
        base, ext = os.path.splitext(fn)
        if ext.lower() in exts:
            out[base] = os.path.join(folder, fn)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--move-orphans", action="store_true")
    args = ap.parse_args()

    frames = stems(os.path.join(args.data_dir, "frames"), (".jpg", ".jpeg", ".png"))
    masks = stems(os.path.join(args.data_dir, "masks"), (".png",))

    paired = sorted(set(frames) & set(masks))
    frame_only = sorted(set(frames) - set(masks))
    mask_only = sorted(set(masks) - set(frames))

    print(f"frames: {len(frames)}, masks: {len(masks)}, paired: {len(paired)}")
    print(f"마스크 없는 프레임: {len(frame_only)}  {frame_only[:5]}{' ...' if len(frame_only) > 5 else ''}")
    print(f"프레임 없는 마스크: {len(mask_only)}  {mask_only[:5]}{' ...' if len(mask_only) > 5 else ''}")

    size_mismatch, bad_values, areas = [], [], {}
    for name in paired:
        fi = Image.open(frames[name])
        mi = Image.open(masks[name])
        if fi.size != mi.size:
            size_mismatch.append((name, fi.size, mi.size))
        arr = np.array(mi.convert("L"))
        if not set(np.unique(arr).tolist()) <= {0, 255}:
            bad_values.append(name)
        areas[name] = float((arr > 127).mean())

    print(f"크기 불일치: {len(size_mismatch)}  {size_mismatch[:3]}")
    print(f"0/255 이외의 값이 있는 마스크: {len(bad_values)}  {bad_values[:5]}")

    if areas:
        vals = np.array(list(areas.values()))
        print(f"물체 면적 비율: min={vals.min():.3f} median={np.median(vals):.3f} max={vals.max():.3f}")

    # 클립(prefix)별 장수: 이름에서 마지막 '_숫자'를 뗀 부분을 prefix로 본다
    cnt = Counter(n.rsplit("_", 1)[0] for n in paired)
    print("클립별 장수:", dict(cnt))

    if args.move_orphans and (frame_only or mask_only):
        orphan_dir = os.path.join(args.data_dir, "_orphans")
        os.makedirs(orphan_dir, exist_ok=True)
        for n in frame_only:
            shutil.move(frames[n], os.path.join(orphan_dir, os.path.basename(frames[n])))
        for n in mask_only:
            shutil.move(masks[n], os.path.join(orphan_dir, os.path.basename(masks[n])))
        print(f"짝 없는 파일 {len(frame_only) + len(mask_only)}개를 {orphan_dir} 로 이동했습니다.")


if __name__ == "__main__":
    main()