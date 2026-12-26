#!/usr/bin/env bash
DUNYA=${1:-demo_asfalt}
PX4_GZ=~/PX4-Autopilot/Tools/simulation/gz

export GZ_IP=127.0.0.1
export GZ_SIM_RESOURCE_PATH="${PX4_GZ}/models:${PX4_GZ}/worlds:${GZ_SIM_RESOURCE_PATH}"
if [ -f "${PX4_GZ}/server.config" ]; then
  export GZ_SIM_SERVER_CONFIG_PATH="${PX4_GZ}/server.config"
fi

echo ">>> Gazebo sahnesi yukleniyor: ${DUNYA}.sdf"
exec gz sim -r "${DUNYA}.sdf"
