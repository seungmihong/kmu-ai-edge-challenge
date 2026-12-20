# 학습 및 실행

## 데이터 수집

Xycar의 gamepad 설정 YAML에서 전진/후진 속도와 recording_root_dir을 세션별로 설정한다.

```bash
ros2 launch xycar_data gamepad_teleop.launch.py \
  params_file:=<gamepad_yaml> use_camera:=true use_lidar:=false
```

카메라 이미지와 samples.csv를 함께 준비해 Colab 노트북의 DATA_ROOTS에 데이터셋 경로를 지정한다. CSV만으로 이미지 모델을 학습할 수 없다. 노트북의 ONNX export 셀에서 drive_vit_state.onnx와 메타데이터 JSON을 생성한다.

## ROS2

이 패키지를 ROS2 워크스페이스의 src 디렉터리에 복사한 후 빌드한다.

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select xycar_vit_drive
source install/setup.bash

export ROS_DOMAIN_ID=7
export ROS_NAMESPACE=xycar
export ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

차량의 ONNX Runtime(GPU 또는 CPU), cv_bridge와 카메라 드라이버가 필요하다. 아래 명령은 모터 명령을 보내지 않고 ViT 예측만 확인한다.

```bash
ros2 launch xycar_vit_drive vit_drive.launch.py \
  model_path:=<drive_vit_state.onnx> \
  enable_traffic:=false enable_shortcut:=false allow_motion:=false
```

신호등을 사용하는 경우 기존 xycar_yolo_cnn_2stage 모듈과 YOLO/CNN ONNX, shortcut_v2.onnx를 준비해 경로를 지정한다.

```bash
ros2 launch xycar_vit_drive vit_drive.launch.py \
  model_path:=<drive_vit_state.onnx> \
  traffic_pipeline_dir:=<xycar_yolo_cnn_2stage> \
  shortcut_model_path:=<shortcut_v2.onnx> \
  signal_bbox_width_min_px:=45 signal_stop_wait_sec:=1.0 \
  shortcut_duration_sec:=5.0 max_speed:=35.0 allow_motion:=false
```

모터 메시지 타입, 조향 스케일, 모델 메타데이터, 카메라 연결을 확인한 뒤 통제된 트랙에서만 구동한다. 기존 정책 노드와 동시에 모터 토픽에 명령을 보내지 않는다. 소프트웨어 정지는 독립적인 비상정지 장치와 함께 사용한다.

## Tests

```bash
python -m unittest discover -s tests -v
```

state 순서, 출력 범위, history 갱신 및 신호등 상태 전환을 검사한다.
