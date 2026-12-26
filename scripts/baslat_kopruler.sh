#!/usr/bin/env bash
DUNYA=${1:-demo_cim}
source /opt/ros/humble/setup.bash

trap 'kill $(jobs -p) 2>/dev/null' EXIT INT TERM

echo ">>> MicroXRCEAgent ve ros_gz_bridge baslatiliyor (Dunya: ${DUNYA})..."
MicroXRCEAgent udp4 -p 8888 &
sleep 1

ros2 run ros_gz_bridge parameter_bridge \
  /world/${DUNYA}/model/x500_mono_cam_down_0/link/camera_link/sensor/camera/image@sensor_msgs/msg/Image[gz.msgs.Image \
  /world/${DUNYA}/model/x500_mono_cam_down_0/link/camera_link/sensor/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo \
  --ros-args \
  -r /world/${DUNYA}/model/x500_mono_cam_down_0/link/camera_link/sensor/camera/image:=/camera/image_raw \
  -r /world/${DUNYA}/model/x500_mono_cam_down_0/link/camera_link/sensor/camera/camera_info:=/camera/camera_info
