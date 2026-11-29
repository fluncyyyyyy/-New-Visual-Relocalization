#!/usr/bin/env bash
set -eo pipefail
bundle_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f /opt/ros/humble/setup.bash ]]; then
    source /opt/ros/humble/setup.bash
fi
if [[ -n "${ACTIVE_RELOC_ROS_OVERLAY:-}" ]]; then
    source "$ACTIVE_RELOC_ROS_OVERLAY"
fi
export PYTHONPATH="$bundle_root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${ACTIVE_RELOC_THREADS:-2}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
case "${1:-}" in
    check) script=check.py; shift ;;
    export-s1) script=export_s1.py; shift ;;
    prepare-s1) script=prepare_s1.py; shift ;;
    *) script=live_node.py ;;
esac
exec "${ACTIVE_RELOC_PYTHON:-python3}" "$bundle_root/$script" "$@"
