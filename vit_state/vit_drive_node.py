#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# vit_drive_node.py  -  ViT-S + 과거 state End-to-End 주행 노드 (실차용)
# ROS2 camera-to-motor node
#
#   /image_raw (sensor_msgs/Image)
#        |
#        +--> ViT [image(t) + S,A(t-4..t-1)] --> angle(t), speed(t)
#        |
#        +--> 신호등 YOLO -> CNN (STOP / STRAIGHT / LEFT)
#        |       RED   -> 정지 (stop once, 최소 signal_stop_wait_sec)
#        |       LEFT  -> shortcut_duration_sec 동안 숏컷 모델이 운전, ViT 는 shadow (history 계속 채움)
#        v
#   xycar_motor   (기본 std_msgs/Float32MultiArray [angle, speed])
#
# 토픽은 상대이름 -> ROS_NAMESPACE=xycar 면 /xycar/image_raw, /xycar/xycar_motor
#
# 안전장치
#   allow_motion:=false  -> 모터 토픽에 아무것도 안 보냄. 예측만 /vit_drive/cmd 로 확인
#   카메라 CAM_TIMEOUT 초 끊기면 정지, 종료 시 [0,0] 반복 발행

import time
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String

try:
    from .vit_drive_core import Mission, ShortcutPolicy, StateDriver, TrafficGate
except ImportError:
    from vit_drive_core import Mission, ShortcutPolicy, StateDriver, TrafficGate

DEFAULT_MODEL = str(Path('models/drive_vit_state.onnx').resolve())
DEFAULT_TL_DIR = str(Path('models/xycar_yolo_cnn_2stage').resolve())
DEFAULT_SHORTCUT = str(Path('models/shortcut_v2.onnx').resolve())


class ViTDriveNode(Node):

    def __init__(self):
        super().__init__('vit_drive')
        P = self.declare_parameter
        P('allow_motion', False)
        P('model_path', DEFAULT_MODEL)
        P('image_topic', 'image_raw')       # 상대이름 (namespace 적용)
        P('motor_topic', 'xycar_motor')
        P('motor_msg_type', 'float32multiarray')   # 'float32multiarray' | 'xycarmotor'
        P('angle_out_scale', 1.0)    # 모델 angle(±100) 에 곱해서 발행. 드라이버가 ±40 직접이면 0.4
        P('init_speed', 35.0)        # 시작 시 history 에 채울 speed (예전 정책 init35 = 수집 속도)
        P('speed_override', -1.0)    # >=0 이면 모델 speed 대신 이 값 (첫 주행 때 낮게)
        P('max_speed', 35.0)         # 예전 speed_cap 35
        P('lpf_alpha', 0.0)          # 각도 저역통과 (0 = 끔). history 에도 반영되므로 처음엔 0 권장
        P('max_delta', 0.0)          # 프레임당 각도 변화 제한 (0 = 끔)
        P('publish_hz', 20.0)
        P('cam_timeout', 0.5)
        P('enable_traffic', True)
        P('traffic_pipeline_dir', DEFAULT_TL_DIR)
        P('signal_bbox_width_min_px', 45)
        P('signal_bbox_width_max_px', 225)
        P('signal_red_reads', 5)         # red5first
        P('signal_go_reads', 1)          # go1
        P('signal_stop_wait_sec', 1.0)
        P('stop_once', True)
        P('enable_shortcut', True)
        P('shortcut_model_path', DEFAULT_SHORTCUT)
        P('shortcut_duration_sec', 5.0)
        P('shortcut_speed', -1.0)        # 숏컷 중 발행 speed (<0 = AR 모델 speed 그대로)
        P('shortcut_speed_input', 23.0)  # 숏컷 모델 speed 입력 (그 모델 학습 데이터 속도)
        P('show_debug', False)
        g = lambda n: self.get_parameter(n).value

        self.allow_motion = bool(g('allow_motion'))
        self.angle_out_scale = float(g('angle_out_scale'))
        self.publish_period = 1.0 / max(1.0, float(g('publish_hz')))
        self.cam_timeout = float(g('cam_timeout'))
        if self.cam_timeout <= 0 or not 0 < self.angle_out_scale <= 1:
            raise ValueError('Invalid timeout or steering scale')
        self.show_debug = bool(g('show_debug'))
        so = float(g('speed_override'))

        self.driver = StateDriver(
            g('model_path'),
            init_speed=float(g('init_speed')),
            lpf_alpha=float(g('lpf_alpha')),
            max_delta=float(g('max_delta')),
            speed_override=(so if so >= 0 else None),
            min_speed=0.0,
            max_speed=float(g('max_speed')),
        )
        self.get_logger().info('ViT model: %s  providers=%s'
                               % (g('model_path'), self.driver.providers))
        if self.driver.meta is None:
            if self.allow_motion:
                raise ValueError('Model metadata JSON is required for motion')
            self.get_logger().warn('모델 메타데이터 JSON 없음')

        self.traffic = None
        if bool(g('enable_traffic')):
            self.traffic = TrafficGate(g('traffic_pipeline_dir'),
                                       red_reads=int(g('signal_red_reads')),
                                       go_reads=int(g('signal_go_reads')),
                                       bbox_w_min=int(g('signal_bbox_width_min_px')),
                                       bbox_w_max=int(g('signal_bbox_width_max_px')))
            self.get_logger().info('traffic light YOLO->CNN ON')

        self.shortcut = None
        if bool(g('enable_shortcut')):
            self.shortcut = ShortcutPolicy(g('shortcut_model_path'),
                                           speed_input=float(g('shortcut_speed_input')))
            self.get_logger().info('shortcut model: %s inputs=%s'
                                   % (g('shortcut_model_path'), self.shortcut.inputs))
        self.shortcut_speed = float(g('shortcut_speed'))
        self.mission = Mission(stop_wait_sec=float(g('signal_stop_wait_sec')),
                               shortcut_duration_sec=float(g('shortcut_duration_sec')),
                               stop_once=bool(g('stop_once')),
                               has_shortcut=self.shortcut is not None)

        # ---- motor ----
        self.msg_type = str(g('motor_msg_type')).lower()
        if self.msg_type not in ('xycarmotor', 'float32multiarray'):
            raise ValueError('Unknown motor message type')
        if self.msg_type == 'xycarmotor':
            from xycar_msgs.msg import XycarMotor
            self._XycarMotor = XycarMotor
            self.motor_pub = self.create_publisher(XycarMotor, g('motor_topic'), 1)
        else:
            self.motor_pub = self.create_publisher(Float32MultiArray, g('motor_topic'), 1)
        self.cmd_pub = self.create_publisher(Float32MultiArray, '/vit_drive/cmd', 1)
        self.sig_pub = self.create_publisher(String, '/vit_drive/traffic', 1)

        self.bridge = CvBridge()
        self.image = None
        self.new_image = False
        self.last_image_time = 0.0
        self.last_pub_time = 0.0
        self.applied_cmd = (0.0, 0.0)
        self.frames = 0
        self.t_stat = time.time()
        self.create_subscription(Image, g('image_topic'), self.cam_cb, qos_profile_sensor_data)

        self.get_logger().info('===== vit_drive [%s] ====='
                               % ('MOTION' if self.allow_motion else 'DRY-RUN (allow_motion=false)'))

    # ------------------------------------------------------
    def cam_cb(self, msg):
        try:
            self.image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            self.new_image = True
            self.last_image_time = time.monotonic()
        except Exception as exc:
            self.get_logger().warn('image decode fail: %s' % exc)

    def publish_motor(self, angle, speed, force=False):
        now = time.monotonic()
        if not force and (now - self.last_pub_time) < self.publish_period:
            return False
        self.last_pub_time = now
        if not self.allow_motion:
            return False
        out_angle = float(angle) * self.angle_out_scale
        if self.msg_type == 'xycarmotor':
            m = self._XycarMotor()
            m.angle = out_angle
            m.speed = float(speed)
        else:
            m = Float32MultiArray()
            m.data = [out_angle, float(speed)]
        self.motor_pub.publish(m)
        self.applied_cmd = (float(angle), float(speed))
        return True

    def stop_car(self, sec=1.0):
        for _ in range(max(1, int(sec * 10))):
            self.publish_motor(0.0, 0.0, force=True)
            time.sleep(0.1)

    # ------------------------------------------------------
    def draw(self, img, angle, speed, action, state):
        stop = state == Mission.STOP
        d = img.copy()
        h, w = d.shape[:2]
        ra, rs = self.driver.last_raw
        cv2.putText(d, 'angle %+6.1f (raw %+6.1f)  speed %4.1f (raw %4.1f)' % (angle, ra, speed, rs),
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        ha = ' '.join('%+.0f' % v for v in self.driver.hist_a)
        hs = ' '.join('%.0f' % v for v in self.driver.hist_s)
        cv2.putText(d, 'hist A[%s] S[%s]  %.0fms' % (ha, hs, self.driver.last_ms),
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        col = (0, 0, 255) if stop else (0, 255, 0)
        cv2.putText(d, 'TL %s  [%s]' % (action, state), (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if self.traffic is not None and self.traffic.last_inspection is not None:
            b = self.traffic.last_inspection.bbox
            cv2.rectangle(d, (int(b.x), int(b.y)), (int(b.x + b.width), int(b.y + b.height)), col, 2)
        cx = int(w / 2 + angle / 100.0 * (w / 2 - 20))
        cv2.line(d, (w // 2, h - 10), (cx, h - 80), (0, 200, 255), 3)
        if not self.allow_motion:
            cv2.putText(d, 'DRY-RUN', (w - 120, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow('vit_drive', d)
        cv2.waitKey(1)

    # ------------------------------------------------------
    def main_loop(self):
        self.get_logger().info('카메라 대기 중...')
        while self.image is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().info('카메라 OK')
        if self.allow_motion:
            self.stop_car(1.0)
            self.get_logger().info('주행 시작')

        prev_state = self.mission.state
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.02)

            if (time.monotonic() - self.last_image_time) > self.cam_timeout:
                self.get_logger().error('카메라 신호 끊김 - 정지', throttle_duration_sec=1.0)
                self.publish_motor(0.0, 0.0, force=True)
                if self.allow_motion:
                    break  # require restart after camera loss
                continue
            if not self.new_image:
                continue
            self.new_image = False
            img = self.image
            frame_time = self.last_image_time

            action = 'OFF'
            if self.traffic is not None:
                try:
                    action = self.traffic.update(img).value
                except Exception as exc:
                    self.get_logger().warn('traffic fail: %s' % exc, throttle_duration_sec=1.0)
                    if self.allow_motion:
                        self.publish_motor(0.0, 0.0, force=True)
                        raise RuntimeError('Traffic inference failed') from exc
                    action = 'UNKNOWN'
            state = self.mission.update(action)
            self.sig_pub.publish(String(data='%s %s' % (action, state)))
            if state != prev_state:
                self.get_logger().info('미션 %s -> %s (신호 %s)' % (prev_state, state, action))
                prev_state = state

            override = None
            if state == Mission.SHORTCUT:
                sa = self.shortcut.angle(img)
                ss = self.shortcut_speed if self.shortcut_speed >= 0 else self.driver.hist_s[-1]
                override = (sa, ss)
            stop = state == Mission.STOP
            angle, speed = self.driver.step(img, hold_stop=stop, override=override, commit=False)
            if time.monotonic() - frame_time > self.cam_timeout:
                self.publish_motor(0.0, 0.0, force=True)
                if self.allow_motion:
                    break
                continue
            self.cmd_pub.publish(Float32MultiArray(data=[angle, speed]))
            self.publish_motor(angle, speed, force=stop)
            if not stop:
                applied = self.applied_cmd if self.allow_motion else (angle, speed)
                self.driver.record_command(*applied)

            self.frames += 1
            if time.time() - self.t_stat > 2.0:
                fps = self.frames / (time.time() - self.t_stat)
                self.get_logger().info('%.1f fps  infer %.0fms  angle %+.1f speed %.1f  TL %s [%s]'
                                       % (fps, self.driver.last_ms, angle, speed, action, state))
                if fps < 20.0:
                    self.get_logger().warn('처리 fps 가 카메라(~30)보다 낮음 -> history 간격이 학습(33ms)보다 길어짐')
                self.frames, self.t_stat = 0, time.time()

            if self.show_debug:
                try:
                    self.draw(img, angle, speed, action, state)
                except cv2.error as exc:
                    self.get_logger().warn('Debug window disabled: %s' % exc)
                    self.show_debug = False


def main(args=None):
    rclpy.init(args=args)
    node = ViTDriveNode()
    try:
        node.main_loop()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop_car(0.5)
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        allow, topic, mtype = node.allow_motion, node.motor_pub.topic_name, node.msg_type
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()

        # 확실한 정지 (v8 방식): 새 context 로 [0,0] 재발행
        if allow:
            try:
                ctx = rclpy.context.Context()
                rclpy.init(context=ctx)
                n = rclpy.create_node('vit_drive_emergency_stop', context=ctx)
                if mtype == 'xycarmotor':
                    from xycar_msgs.msg import XycarMotor
                    pub = n.create_publisher(XycarMotor, topic, 1)
                    msg = XycarMotor(); msg.angle = 0.0; msg.speed = 0.0
                else:
                    pub = n.create_publisher(Float32MultiArray, topic, 1)
                    msg = Float32MultiArray(data=[0.0, 0.0])
                for _ in range(10):
                    pub.publish(msg)
                    time.sleep(0.05)
                n.destroy_node()
                rclpy.shutdown(context=ctx)
            except Exception:
                pass


if __name__ == '__main__':
    main()
