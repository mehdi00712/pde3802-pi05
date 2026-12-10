"""Start everything:  ros2 launch pde3802_vision vision.launch.py

Useful overrides:
  model_path:=/path/to/best_ncnn_model   (default: the model inside this package)
  image_topic:=/image_raw        (if a separate camera node already publishes images)
  use_picamera2:=true            (Raspberry Pi OS + Picamera2 instead of /dev/video0)
  rviz:=false                    (run RViz on your laptop instead of the Pi)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("pde3802_vision")
    default_model = os.path.join(share, "models", "best_ncnn_model")   # installed by setup.py

    args = [
        DeclareLaunchArgument("model_path", default_value=default_model),
        DeclareLaunchArgument("objects_config", default_value=os.path.join(share, "config", "objects.yaml")),
        DeclareLaunchArgument("camera_config", default_value=os.path.join(share, "config", "camera_calibration.yaml")),
        DeclareLaunchArgument("image_topic", default_value="none"),
        DeclareLaunchArgument("camera_index", default_value="0"),
        DeclareLaunchArgument("use_picamera2", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="true"),
    ]

    vision = Node(
        package="pde3802_vision",
        executable="vision_node",
        output="screen",
        parameters=[{
            "model_path": LaunchConfiguration("model_path"),
            "objects_config": LaunchConfiguration("objects_config"),
            "camera_config": LaunchConfiguration("camera_config"),
            "image_topic": LaunchConfiguration("image_topic"),
            "camera_index": LaunchConfiguration("camera_index"),
            "use_picamera2": LaunchConfiguration("use_picamera2"),
            "camera_frame": "camera_optical_frame",
        }],
    )

    # camera_link (ROS: x forward, y left, z up) -> camera_optical_frame (OpenCV: x right, y down, z forward)
    optical_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        arguments=["--x", "0", "--y", "0", "--z", "0",
                   "--qx", "-0.5", "--qy", "0.5", "--qz", "-0.5", "--qw", "0.5",
                   "--frame-id", "camera_link", "--child-frame-id", "camera_optical_frame"],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", os.path.join(share, "rviz", "vision.rviz")],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    return LaunchDescription(args + [optical_tf, vision, rviz])
