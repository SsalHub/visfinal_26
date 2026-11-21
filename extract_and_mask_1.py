import argparse
import csv
import os

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

MAX_SIDE = 1024     # 긴 변이 이보다 크면 줄여서 저장
LOW_SCORE = 0.6     # 이보다 낮으면 검수 대상
MIN_AREA, MAX_AREA = 0.02, 0.80     # 물체 면적 비율이 이 범위를 벗어나면 의심

def pick_frame_indices(total: int, n: int) -> list[int]:
    n = min(n, total)
    return sorted(set(np.linspace(0, total - 1, n).astype(int).tolist()))
