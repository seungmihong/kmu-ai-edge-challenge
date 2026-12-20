#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ViT + 과거 state 주행 - ROS 없는 핵심 로직 (오프라인 테스트 가능)

  StateDriver  : ONNX 추론 + 과거 4스텝 state 관리 + 출력 필터
  TrafficGate  : 신호등 YOLO(1단계) -> CNN(2단계) -> 연속 투표 래치
                 (xycar_yolo_cnn_2stage/shared_pipeline 그대로 사용)
"""

import json
import os
import sys
import time
from collections import deque

import numpy as np

try:
    from . import vit_state_common as C
except ImportError:
    import vit_state_common as C


def _providers(ort):
    avail = set(ort.get_available_providers())
    p = [n for n in ('CUDAExecutionProvider', 'CPUExecutionProvider') if n in avail]
    return p or ['CPUExecutionProvider']


# ==========================================================
class StateDriver:
    """
    매 카메라 프레임마다 step() 한 번.
    과거 state 에는 '실제로 낸 명령' 을 넣습니다 (학습 때 사람이 낸 명령과 같은 의미).
    신호등 정지 중에는 history 를 얼려서, 출발할 때 '정지 직전 주행 상태' 에서 이어가게 합니다.
    (얼리지 않으면 speed 0 이 4개 쌓여서 모델이 계속 0 을 따라할 수 있음)
    """

    def __init__(self, model_path, init_angle=0.0, init_speed=18.0,
                 lpf_alpha=0.0, max_delta=0.0, speed_override=None,
                 min_speed=None, max_speed=None):
        import onnxruntime as ort

        meta_path = os.path.splitext(model_path)[0] + '.json'
        self.meta = None
        if os.path.exists(meta_path):
            with open(meta_path, encoding='utf-8') as stream:
                self.meta = json.load(stream)
            mine = C.meta_dict()
            bad = [k for k, value in mine.items() if self.meta.get(k) != value]
            if bad:
                raise RuntimeError('학습/추론 전처리 상수 불일치: %s  (json=%s, code=%s)'
                                   % (bad, {k: self.meta.get(k) for k in bad}, {k: mine[k] for k in bad}))

        self.sess = ort.InferenceSession(model_path, providers=_providers(ort))
        expected = {'image', 'state'}
        if {i.name for i in self.sess.get_inputs()} != expected:
            raise ValueError('ONNX inputs must be image and state')
        self.providers = self.sess.get_providers()

        self.init_angle = float(init_angle)
        self.init_speed = float(init_speed)
        self.lpf_alpha = float(lpf_alpha)          # 0 = 필터 없음
        self.max_delta = float(max_delta)          # 0 = 변화량 제한 없음
        self.speed_override = speed_override       # None = 모델 speed 사용
        self.min_speed = min_speed
        self.max_speed = max_speed
        if not 0 <= self.lpf_alpha <= 1 or self.max_delta < 0:
            raise ValueError("Invalid angle filter parameters")
        if max_speed is not None and (not np.isfinite(max_speed) or max_speed < 0 or (min_speed is not None and max_speed < min_speed)):
            raise ValueError("Invalid speed bounds")
        self.reset()

    def reset(self):
        self.hist_a = deque([self.init_angle] * C.HIST, maxlen=C.HIST)   # 0 = t-4 ... 3 = t-1
        self.hist_s = deque([self.init_speed] * C.HIST, maxlen=C.HIST)
        self.prev_angle = self.init_angle
        self.last_raw = (self.init_angle, self.init_speed)
        self.last_ms = 0.0

    def infer(self, bgr):
        x = C.preprocess(bgr)[None]
        st = C.build_state(list(self.hist_a), list(self.hist_s))[None]
        t0 = time.perf_counter()
        out = self.sess.run(None, {'image': x, 'state': st})[0][0]
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return C.decode_pred(out)

    def record_command(self, angle, speed):
        """Record the command applied during this camera frame."""
        self.prev_angle = float(angle)
        self.hist_a.append(float(angle))
        self.hist_s.append(float(speed))

    def bound_command(self, angle, speed):
        if not np.isfinite([angle, speed]).all():
            raise ValueError("Non-finite drive command")
        angle = float(np.clip(angle, -C.MAX_ANGLE, C.MAX_ANGLE))
        speed = float(speed)
        if self.min_speed is not None:
            speed = max(self.min_speed, speed)
        if self.max_speed is not None:
            speed = min(self.max_speed, speed)
        return angle, speed

    def step(self, bgr, hold_stop=False, override=None, commit=True):
        """Predict once per frame; the ROS node records the command actually sent."""
        raw_a, raw_s = self.infer(bgr)
        self.last_raw = (raw_a, raw_s)
        if override is not None:
            a, s = self.bound_command(*override)
        else:
            a = raw_a
            if self.lpf_alpha > 0:
                a = self.lpf_alpha * self.prev_angle + (1 - self.lpf_alpha) * a
            if self.max_delta > 0:
                a = self.prev_angle + float(np.clip(a - self.prev_angle, -self.max_delta, self.max_delta))
            s = raw_s if self.speed_override is None else self.speed_override
            a, s = self.bound_command(a, s)
        if hold_stop:
            return a, 0.0
        if commit:
            self.record_command(a, s)
        return a, s


# ==========================================================
class TrafficGate:
    """
    배포했던 신호등 파이프라인 그대로:
      YOLO 3프레임마다 / 사이 프레임은 캐시된 bbox 로 CNN만
      CNN 클래스 (STOP, STRAIGHT, LEFT), 확률 0.5 미만 UNKNOWN
      bbox 폭 40~225 px, 연속 N회 같은 판정이어야 확정, STOP 은 래치
    """

    def __init__(self, pipeline_dir, yolo_path=None, cls_path=None,
                 detector_every=3, red_reads=5, go_reads=1,
                 bbox_w_min=45, bbox_w_max=225, prob_threshold=0.5):
        import onnxruntime as ort
        if pipeline_dir not in sys.path:
            sys.path.insert(0, pipeline_dir)
        from shared_pipeline import traffic_light_detector as T
        self.T = T

        yolo_path = yolo_path or os.path.join(pipeline_dir, '01_YOLO_detection', 'traffic_light.onnx')
        cls_path = cls_path or os.path.join(pipeline_dir, '02_CNN_classification', 'tl_cls.onnx')
        prov = _providers(ort)
        self.yolo = ort.InferenceSession(yolo_path, providers=prov)
        self.det = T.TrafficClassifierDetector(
            yolo_session=self.yolo,
            classifier_session=ort.InferenceSession(cls_path, providers=prov),
            confidence_threshold=0.25,
            crop_padding=0.15,
            detector_preprocessing='letterbox_640_center_pad114_bgr_to_rgb_float32_nchw_div255',
            classifier_input_height=128,
            classifier_input_width=416,
            classifier_classes=('STOP', 'STRAIGHT', 'LEFT'),
            classifier_probability_threshold=prob_threshold,
            classifier_interpolation='pillow_bilinear_antialias',
        )
        self.cadence = T.TrafficClassifierCadence(
            detector_every_n_frames=detector_every,
            classification_every_n_frames_after_detection=1,
            reuse_detected_bbox_between_yolo_frames=True,
        )
        # 예전 번들: red5first-go1  (빨강은 5번 연속, 출발 신호는 1번)
        self.latch = T.TrafficSignalLatch(
            bbox_width_min=bbox_w_min, bbox_width_max=bbox_w_max,
            red_consecutive_reads=red_reads,
            left_consecutive_reads=go_reads,
            straight_consecutive_reads=go_reads,
        )
        self.seq = 0
        self.action = T.LampAction.UNKNOWN
        self.last_inspection = None

    def _yolo_box(self, bgr):
        T = self.T
        import cv2
        h, w = bgr.shape[:2]
        lb, tr = T.letterbox_640_bgr_frame(bgr)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        out = self.yolo.run(None, {'images': np.expand_dims(np.transpose(rgb, (2, 0, 1)), 0)})
        return T.decode_detection_box(out[0], frame_height=h, frame_width=w,
                                      confidence_threshold=0.25, letterbox_transform=tr)

    def update(self, bgr):
        """반환: LampAction (RED / LEFT / STRAIGHT / UNKNOWN)"""
        self.seq += 1
        plan = self.cadence.plan(frame_sequence=self.seq)
        inspection = None
        observed = False
        if plan.run_detector:
            box = self._yolo_box(bgr)
            self.cadence.observe_detection(frame_sequence=self.seq, box=box)
            inspection = None if box is None else self.det.classify_signal_box(bgr, box)
            observed = True
        elif plan.classification_box is not None:
            inspection = self.det.classify_signal_box(bgr, plan.classification_box)
            self.cadence.observe_classification(frame_sequence=self.seq)
            observed = True

        if observed:
            self.last_inspection = inspection
            self.action = self.latch.observe(None if inspection is None else inspection.reading)
        return self.action

    @property
    def stop(self):
        return self.action == self.T.LampAction.RED


# ==========================================================
class ShortcutPolicy:
    """
    좌회전 숏컷 전용 정책 (shortcut_v2.onnx / steer_nice.onnx 형식 = ResNet18 SteerNet)
      입력 image : BEV 워핑 200x160, ImageNet 정규화   (xycar_train_sumin.ipynb 의 preprocess 그대로)
      입력 speed : speed / 25  (그 노트북의 SPEED_NORM, 이 파일의 SPEED_NORM 50 과 다름 주의)
      출력 angle : tanh -> x100
    입력이 image 하나뿐인 onnx 도 자동 대응
    """
    WARP_SRC = [[-60, 440], [700, 440], [252, 260], [388, 260]]
    WARP_W, WARP_H = 200, 160
    SPEED_NORM = 25.0
    MAX_ANGLE = 100.0

    def __init__(self, model_path, speed_input=23.0):
        import onnxruntime as ort
        import cv2
        self.cv2 = cv2
        self.sess = ort.InferenceSession(model_path, providers=_providers(ort))
        self.inputs = [i.name for i in self.sess.get_inputs()]
        shp = self.sess.get_inputs()[0].shape                 # [1,3,H,W]
        if isinstance(shp[2], int) and isinstance(shp[3], int):
            self.WARP_H, self.WARP_W = shp[2], shp[3]
        self.M = cv2.getPerspectiveTransform(
            np.float32(self.WARP_SRC),
            np.float32([[0, self.WARP_H], [self.WARP_W, self.WARP_H], [0, 0], [self.WARP_W, 0]]))
        self.speed_input = float(speed_input)

    def angle(self, bgr):
        cv2 = self.cv2
        w = cv2.warpPerspective(bgr, self.M, (self.WARP_W, self.WARP_H), flags=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(w, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - C.IMAGENET_MEAN) / C.IMAGENET_STD
        feed = {self.inputs[0]: np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)}
        if len(self.inputs) > 1:
            feed[self.inputs[1]] = np.array([[self.speed_input / self.SPEED_NORM]], np.float32)
        out = self.sess.run(None, feed)[0]
        return float(np.ravel(out)[0]) * self.MAX_ANGLE


# ==========================================================
class Mission:
    """
    신호등 미션 상태기계 (예전 번들 옵션 재현)
      DRIVE    : AR(ViT) 정책
      STOP     : 빨강 확정 -> speed 0. 최소 signal_stop_wait_sec 지나고 출발 신호 오면 해제
      SHORTCUT : LEFT 확정 -> shortcut_duration_sec 동안 숏컷 정책이 운전, AR 은 shadow
      stop_once : 한 번 정지-출발 한 뒤로는 빨강 무시
    """
    DRIVE, STOP, SHORTCUT = 'DRIVE', 'STOP', 'SHORTCUT'

    def __init__(self, stop_wait_sec=1.0, shortcut_duration_sec=5.0,
                 stop_once=True, shortcut_once=True, has_shortcut=True, clock=time.monotonic):
        self.stop_wait = float(stop_wait_sec)
        self.shortcut_dur = float(shortcut_duration_sec)
        self.stop_once = stop_once
        self.shortcut_once = shortcut_once
        self.has_shortcut = has_shortcut
        self.clock = clock
        self.state = self.DRIVE
        self.t_enter = clock()
        self.stopped_before = False
        self.shortcut_done = False

    def _go(self, st):
        self.state, self.t_enter = st, self.clock()

    def _left_ok(self):
        return self.has_shortcut and not (self.shortcut_once and self.shortcut_done)

    def update(self, action):
        """action: 'RED' | 'LEFT' | 'STRAIGHT' | 'UNKNOWN'  -> 현재 state"""
        now = self.clock()
        if self.state == self.DRIVE:
            if action == 'RED' and not (self.stop_once and self.stopped_before):
                self._go(self.STOP)
            elif action == 'LEFT' and self._left_ok():
                self._go(self.SHORTCUT)
        elif self.state == self.STOP:
            if action in ('LEFT', 'STRAIGHT') and now - self.t_enter >= self.stop_wait:
                self.stopped_before = True
                self._go(self.SHORTCUT if (action == 'LEFT' and self._left_ok()) else self.DRIVE)
        elif self.state == self.SHORTCUT:
            if now - self.t_enter >= self.shortcut_dur:
                self.shortcut_done = True
                self._go(self.DRIVE)
        return self.state
