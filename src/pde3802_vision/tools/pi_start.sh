#!/bin/bash
# PDE3802 - one command to start everything on the Raspberry Pi (run as pde3802, NOT inside Docker)
#
#   bash ~/ros2_ws/src/pde3802-pi05/src/pde3802_vision/tools/pi_start.sh ros     # ROS node + RViz (the demo)
#   bash ~/ros2_ws/src/pde3802-pi05/src/pde3802_vision/tools/pi_start.sh test    # camera test window, no ROS
#   bash ~/ros2_ws/src/pde3802-pi05/src/pde3802_vision/tools/pi_start.sh shell   # terminal inside Docker
#
# It does the three things that are easy to forget after a reboot:
#   1. lets Docker draw windows on the Pi screen (xhost + xauth key in ~/ros2_ws)
#   2. starts the ros_dev container (lab compose file) if it is not running
#   3. runs the chosen command inside the container
MODE="${1:-ros}"
export DISPLAY="${DISPLAY:-:0}"

if [ -f /.dockerenv ]; then
    echo "You are INSIDE Docker (root@...). Type 'exit' and run this from the Pi terminal (pde3802@...)."
    exit 1
fi

# 1) screen access for Docker
xhost +SI:localuser:root >/dev/null 2>&1 || echo "warning: xhost failed (run this from a terminal on the Pi desktop)"
rm -f ~/ros2_ws/.docker.xauth
touch ~/ros2_ws/.docker.xauth
xauth nlist "$DISPLAY" 2>/dev/null | sed -e 's/^..../ffff/' | xauth -f ~/ros2_ws/.docker.xauth nmerge - 2>/dev/null

# 2) container
if ! docker ps --format '{{.Names}}' | grep -qx ros_dev; then
    if docker ps -a --format '{{.Names}}' | grep -qx ros_dev; then
        echo "Starting existing ros_dev container..."
        docker start ros_dev >/dev/null
    else
        echo "Creating ros_dev from ~/pde3802_docker/compose.yaml..."
        (cd ~/pde3802_docker && docker compose up -d)
    fi
fi

PKG=/root/ros2_ws/src/pde3802-pi05/src/pde3802_vision
in_docker() {
    docker exec -it -e DISPLAY="$DISPLAY" -e XAUTHORITY=/root/ros2_ws/.docker.xauth ros_dev bash -c "$1"
}

# 3) run
case "$MODE" in
    test)
        in_docker "cd $PKG && python3 tools/kp_pnp_check.py" ;;
    ros)
        in_docker "source /opt/ros/jazzy/setup.bash && cd /root/ros2_ws && \
                   colcon build --symlink-install --packages-select pde3802_vision && \
                   source install/setup.bash && ros2 launch pde3802_vision vision.launch.py" ;;
    shell)
        in_docker "source /opt/ros/jazzy/setup.bash; source /root/ros2_ws/install/setup.bash 2>/dev/null; cd /root/ros2_ws; exec bash" ;;
    *)
        echo "usage: pi_start.sh [ros|test|shell]"; exit 1 ;;
esac
