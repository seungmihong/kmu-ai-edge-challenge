#!/usr/bin/env python3
# ROS2 launch entrypoint
#
#   ros2 launch xycar_vit_drive vit_drive.launch.py allow_motion:=false     # 차 안 움직임, 예측만 확인
#   ros2 launch xycar_vit_drive vit_drive.launch.py allow_motion:=true speed_override:=12.0
#   ros2 launch xycar_vit_drive vit_drive.launch.py allow_motion:=true signal_stop_wait_sec:=1.0 shortcut_duration_sec:=5.0

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

MODELS = 'models'

ARGS = [
    # name, default, type
    ('allow_motion', 'false', bool),
    ('model_path', MODELS + '/drive_vit_state.onnx', str),
    ('traffic_pipeline_dir', MODELS + '/xycar_yolo_cnn_2stage', str),
    ('image_topic', 'image_raw', str),
    ('motor_topic', 'xycar_motor', str),
    ('motor_msg_type', 'float32multiarray', str),
    ('angle_out_scale', '1.0', float),
    ('init_speed', '35.0', float),
    ('speed_override', '-1.0', float),
    ('max_speed', '35.0', float),
    ('lpf_alpha', '0.0', float),
    ('max_delta', '0.0', float),
    ('enable_traffic', 'true', bool),
    ('signal_bbox_width_min_px', '45', int),
    ('signal_stop_wait_sec', '1.0', float),
    ('stop_once', 'true', bool),
    ('enable_shortcut', 'true', bool),
    ('shortcut_model_path', MODELS + '/shortcut_v2.onnx', str),
    ('shortcut_duration_sec', '5.0', float),
    ('shortcut_speed', '-1.0', float),
    ('shortcut_speed_input', '23.0', float),
    ('show_debug', 'false', bool),
]


def generate_launch_description():
    decl = [DeclareLaunchArgument(n, default_value=d) for n, d, _ in ARGS]
    # ROS2 는 ROS_NAMESPACE 환경변수를 자동으로 안 씀 -> 여기서 읽어서 적용 (export ROS_NAMESPACE=xycar)
    decl.append(DeclareLaunchArgument('namespace', default_value=EnvironmentVariable('ROS_NAMESPACE', default_value='')))
    params = {n: ParameterValue(LaunchConfiguration(n), value_type=t) for n, _, t in ARGS}
    node = Node(
        package='xycar_vit_drive',
        executable='vit_drive',
        name='vit_drive',
        namespace=LaunchConfiguration('namespace'),
        output='screen',
        emulate_tty=True,
        parameters=[params],
    )
    return LaunchDescription(decl + [node])
