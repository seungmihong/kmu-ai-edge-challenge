#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ViT + 과거 state 주행 모델 - 학습/추론 공통 전처리 (numpy + cv2 만 사용)

이 파일은 학습 노트북과 차량 추론 노드가 *똑같이* 써야 합니다.
숫자 하나라도 다르면 모델이 학습 때와 다른 입력을 받습니다.

입력 규약
  image : 현재 시각 t 의 카메라 원본 (640x480 BGR) -> 224x224 RGB, ImageNet 정규화
  state : [S[t-4], A[t-4], S[t-3], A[t-3], S[t-2], A[t-2], S[t-1], A[t-1]]
          S = speed / SPEED_NORM,  A = angle / MAX_ANGLE
출력 규약
  pred  : [A[t], S[t]]  (정규화값, tanh 범위 -1..1)
"""

import numpy as np

# ---- 스케일 (데이터 metadata.yaml: normalized_percent_v1, command ±100) ----
MAX_ANGLE = 100.0          # angle 라벨 스케일 (±100)
SPEED_NORM = 50.0          # XycarMotor speed 범위 ±50. speed 35 데이터도 0.7 로 여유 있게 들어감
                           # (25 로 두면 speed35 데이터가 25 에서 잘림)

# ---- 과거 state ----
HIST = 4                   # t-4 .. t-1
STATE_DIM = HIST * 2       # 8

# ---- 이미지 ----
IMG_SIZE = 224             # ViT-S/16 기본 입력
CROP_TOP = 0               # 위쪽을 잘라낼 픽셀 수 (0 = 전체 화면. 신호등이 위쪽에 있어서 기본 0)
CROP_BOTTOM = 0            # 아래쪽(범퍼)을 잘라낼 픽셀 수

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(bgr):
    """BGR uint8 (H,W,3) -> float32 (3,224,224)"""
    import cv2

    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a non-empty BGR image")
    h = bgr.shape[0]
    img = bgr[CROP_TOP:h - CROP_BOTTOM] if (CROP_TOP or CROP_BOTTOM) else bgr
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)), dtype=np.float32)


def build_state(past_angles, past_speeds):
    """
    past_angles, past_speeds : 길이 HIST, 오래된 것 -> 최근 것 순서
                               (index 0 = t-4, index 3 = t-1), 원래 단위
    반환 : float32 (8,)  [S[t-4], A[t-4], ..., S[t-1], A[t-1]]
    """
    a = np.asarray(past_angles, dtype=np.float32) / MAX_ANGLE
    s = np.asarray(past_speeds, dtype=np.float32) / SPEED_NORM
    if a.shape != (HIST,) or s.shape != (HIST,) or not np.isfinite(a).all() or not np.isfinite(s).all():
        raise ValueError("Expected four finite angles and speeds")
    out = np.empty(STATE_DIM, dtype=np.float32)
    out[0::2] = s
    out[1::2] = a
    return out


def decode_pred(pred):
    """모델 출력 (2,) 정규화값 -> (angle, speed) 원래 단위"""
    pred = np.asarray(pred, dtype=np.float32)
    if pred.shape != (2,) or not np.isfinite(pred).all():
        raise ValueError("Expected two finite regression outputs")
    pred = np.clip(pred, -1.0, 1.0)
    return float(pred[0]) * MAX_ANGLE, float(pred[1]) * SPEED_NORM


def meta_dict():
    """ONNX 옆에 같이 저장해서 추론 노드가 상수를 검증하도록"""
    return {
        'MAX_ANGLE': MAX_ANGLE,
        'SPEED_NORM': SPEED_NORM,
        'HIST': HIST,
        'STATE_DIM': STATE_DIM,
        'IMG_SIZE': IMG_SIZE,
        'CROP_TOP': CROP_TOP,
        'CROP_BOTTOM': CROP_BOTTOM,
        'state_order': 'S[t-4],A[t-4],S[t-3],A[t-3],S[t-2],A[t-2],S[t-1],A[t-1]',
        'output_order': 'A[t],S[t]',
    }
