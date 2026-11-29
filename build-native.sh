#!/usr/bin/env bash
set -eo pipefail
bundle_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f /opt/ros/humble/setup.bash ]]; then
    source /opt/ros/humble/setup.bash
fi
if [[ -n "${ACTIVE_RELOC_ROS_OVERLAY:-}" ]]; then
    source "$ACTIVE_RELOC_ROS_OVERLAY"
fi
cmake -S "$bundle_root/native" -B "$bundle_root/build" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$bundle_root/build" -j2
