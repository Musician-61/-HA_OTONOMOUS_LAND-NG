#!/usr/bin/env bash
set -e
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_GZ=~/PX4-Autopilot/Tools/simulation/gz

if [ ! -d "$PX4_GZ" ]; then
  echo "HATA: ~/PX4-Autopilot bulunamadi! Once PX4-Autopilot kurulu olmali."
  exit 1
fi

mkdir -p ~/drone_ws/src
cp -r "$REPO_DIR/ros2_ws/src/drone_kontrol" ~/drone_ws/src/
cp -r "$REPO_DIR/ros2_ws/src/px4_msgs" ~/drone_ws/src/
cp -r "$REPO_DIR/gz_assets/models/"* "$PX4_GZ/models/"
cp "$REPO_DIR/gz_assets/worlds/"* "$PX4_GZ/worlds/"
cp "$REPO_DIR/scripts/baslat_gazebo.sh" "$REPO_DIR/scripts/baslat_kopruler.sh" ~/drone_ws/
chmod +x ~/drone_ws/baslat_gazebo.sh ~/drone_ws/baslat_kopruler.sh

cd ~/drone_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select px4_msgs drone_kontrol
echo "KURULUM TAMAMLANDI!"
