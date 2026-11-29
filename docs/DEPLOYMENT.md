# 优化版视觉重定位上车实验

适用于能操作机载 Linux 和 ROS 2 的同事。流程是准备离线包与目标机依赖、用本轮 S1 构建参考地图、预检、启动独立 ROS 2 节点并验证首锁和后续更新。统一控制台可以按现场流程继续管理相机、探索、建图和保存 S1。本文用 ROS 2 服务触发实验。

## 1. 在联网电脑准备离线包

固定版本为 `v2026.11.29-optimized`。在联网 Linux 或 WSL 可执行下面的命令，或从发布页直接下载两个文件。 [GitHub Release](https://github.com/fluncyyyyyy/-New-Visual-Relocalization/releases/tag/v2026.11.29-optimized)

```bash
TAG=v2026.11.29-optimized
RELEASE="https://github.com/fluncyyyyyy/-New-Visual-Relocalization/releases/download/$TAG"
BUNDLE="New-Visual-Relocalization-$TAG-offline.tar.gz"
curl -fL --retry 3 "$RELEASE/$BUNDLE" -o "$BUNDLE"
curl -fL --retry 3 "$RELEASE/SHA256SUMS" -o SHA256SUMS
sha256sum -c SHA256SUMS
```

离线包内含部署源码、两个 C++ 后端、EigenPlaces 权重和本手册。确认校验通过后，用 U 盘或已有授权的局域网方式把两个文件转运到小车。小车现场下载工具与 GitHub 账号可留在联网端。

## 2. 核对目标机环境

Ubuntu 22.04、ROS 2 Humble、Python 3.10、RTAB-Map core 0.23.14 已在本机 WSL 做过构建和功能检查。目标车需有可用的 ROS 2 相机、里程计、TF、C++ 编译环境和 CPU PyTorch。现场按实际 CPU 架构和 Python 版本准备安装文件。

```bash
uname -m
cat /etc/os-release
python3 --version
ls /opt/ros
dpkg-query -W ros-humble-ros-base ros-humble-rtabmap libopencv-dev 2>/dev/null || true
```

已有 ROS 工作区可通过 `ACTIVE_RELOC_ROS_OVERLAY` 沿用。Ubuntu 22.04 / Humble 缺依赖时，在匹配目标机架构、软件源和依赖状态的联网环境下载以下包和传递依赖。

```bash
DEB_DIR="$PWD/visual-reloc-debs"
mkdir -p "$DEB_DIR/partial"
sudo apt-get update
sudo apt-get -o "Dir::Cache::archives=$DEB_DIR" --download-only install \
  ros-humble-ros-base ros-humble-rtabmap ros-humble-message-filters \
  ros-humble-tf2-ros-py cmake build-essential libopencv-dev python3-opencv python3-venv
```

车上缺少、但联网环境已安装的依赖，也要取得相应的 `.deb`。将包一起转运，在机载机使用 `sudo apt-get --no-download install /实际路径/visual-reloc-debs/*.deb`。部署使用目标机已安装的兼容 RTAB-Map core；自编译版本可通过 `bash build-native.sh -DRTABMap_DIR=/实际路径` 指定其 CMake 配置目录。

Python 解释器要能加载目标车的 ROS 2 绑定。已有 PyTorch 可先试用。若新建环境，用与 ROS 一致的系统 Python 创建 `--system-site-packages` 虚拟环境。对于 Ubuntu 22.04、Python 3.10、x86_64 的联网准备机，先解开压缩包取得 `requirements.txt`，再用下面的命令下载经过本机验证的 CPU 版本及通用 Python 依赖。

```bash
WHEELHOUSE="$PWD/visual-reloc-wheelhouse"
python3 -m pip download --dest "$WHEELHOUSE" \
  --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1'
python3 -m pip download --dest "$WHEELHOUSE" -r requirements.txt
```

上面的 `requirements.txt` 位于源码目录。Jetson 或其他 ARM64 主机用与其系统、架构和 Python ABI 匹配的 CPU 可用 PyTorch wheel，并在联网端收齐依赖。EigenPlaces 有内置的 ResNet50 构建和预处理，`torchvision` 可选。若已有兼容的 `torchvision`，同一份 S1 的导出和在线运行使用同一套 Python 依赖。

## 3. 解包、编译和预检

在机载机的转运目录执行以下解包命令。

```bash
TAG=v2026.11.29-optimized
BUNDLE="New-Visual-Relocalization-$TAG-offline.tar.gz"
sha256sum -c SHA256SUMS || exit 1
INSTALL_DIR="$HOME/new-visual-reloc/$TAG"
mkdir -p "$INSTALL_DIR"
tar -xzf "$BUNDLE" -C "$INSTALL_DIR"
cd "$INSTALL_DIR/New-Visual-Relocalization"
(cd weights && sha256sum -c SHA256SUMS) || exit 1
```

如用转运来的 wheel 安装运行环境，在解包后的源码目录执行下面的命令。沿用已有 Python 时，直接设置 `ACTIVE_RELOC_PYTHON` 为该解释器。

```bash
python3 -m venv --system-site-packages "$HOME/visual-reloc-venv"
export ACTIVE_RELOC_PYTHON="$HOME/visual-reloc-venv/bin/python"
WHEELHOUSE=/实际路径/visual-reloc-wheelhouse
"$ACTIVE_RELOC_PYTHON" -m pip install --no-index --find-links "$WHEELHOUSE" \
  torch -r requirements.txt
```

然后编译和检查当前环境。

```bash
source /opt/ros/humble/setup.bash
# 需要时设置并加载现有车载 overlay。
# export ACTIVE_RELOC_ROS_OVERLAY=/path/to/robot_ws/install/setup.bash
if [ -n "${ACTIVE_RELOC_ROS_OVERLAY:-}" ]; then
  source "$ACTIVE_RELOC_ROS_OVERLAY"
fi
bash build-native.sh || exit 1
ldd build/active_reloc_geometry build/active_reloc_metric
"${ACTIVE_RELOC_PYTHON:-python3}" - <<'PY'
import cv2, message_filters, rclpy, tf2_ros, torch
print("OpenCV", cv2.__version__, "PyTorch", torch.__version__)
print(torch.ones(1, device="cpu"))
PY
```

校验文件须显示 OK，`ldd` 输出须无 `not found`，Python 预检应成功打印 CPU 张量。环境准备和每条命令的退出状态用于定位缺少的文件、库或架构不匹配。

## 4. 每次用新采的 S1 建参考地图

按统一控制台的现有流程采集本轮 S1，正常保存并关闭建图会话。找到本轮 RTAB-Map 的 SQLite 数据库，通常是会话目录下的 `mapping/session.db`。准备本车的相机外参文件。导出支持 `T_imu_base` OpenCV YAML 或 `forward_x`、`left_y`、`z`、`yaw_deg` 格式，其中位置用米，角度用度。

```bash
S1_DB=/实际路径/本轮会话/mapping/session.db
S1_MAP=/实际路径/本轮会话/visual-reference
EXTRINSIC=/实际路径/相机外参.yaml
bash run.sh export-s1 "$S1_DB" "$S1_MAP" --extrinsic "$EXTRINSIC"
bash run.sh prepare-s1 --reference-map "$S1_MAP"
bash run.sh check --reference-map "$S1_MAP"
```

`S1_MAP` 应指向本轮尚未创建的目录，数据库应保有优化位姿、同步 RGB-D 和彩色内参。已有本轮 schema-v2 地图库且 EigenPlaces 描述子与本包权重一致时，可从 `prepare-s1` 开始。预检会检查 EigenPlaces、局部 ORB 索引、两个几何后端和单帧锁定。地图更新后，用对应的新目录准备索引并重新启动节点。

## 5. 接入现有 ROS 2 环境

启动车上的相机、里程计和 TF。机载节点与监控终端使用相同的 ROS 域、发现配置和工作区。用 `ros2 topic list -t` 核对现场话题，并用实际光学 frame 执行 `ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame`。

| 输入 | 默认值 | 参数 |
|---|---|---|
| 彩色图 | `/camera/color/image_raw` | `rgb_topic` |
| 对齐到彩色的深度 | `/camera/depth/image_raw` | `depth_topic` |
| 彩色相机内参 | `/camera/color/camera_info` | `camera_info_topic` |
| 里程计 | `/odom` | `odom_topic` |
| 底盘与里程计坐标系 | `base_link`、`odom` | `base_frame`、`odom_frame` |

RGB、深度和 CameraInfo 需要同尺寸、同彩色光学 frame。深度支持毫米 `16UC1` 或米 `32FC1`。时钟与里程计需同步，图像时刻要有 `base_link` 到光学 frame 的 TF。相机发布的实际深度话题不同就覆盖参数。

```bash
ACTIVE_RELOC_THREADS=1 OMP_WAIT_POLICY=PASSIVE \
  bash run.sh --ros-args \
  -p "reference_map:=$S1_MAP" \
  -p torch_cpu_threads:=1
```

如机载 CPU 有余量，可在相同场景复测两线程设置。每次只启动一个提供同名 `/active_reloc` 服务的节点。用于对照测试时，也可追加 `-r __node:=visual_reloc_trial`，相应地将下方服务与话题的前缀替换为 `/visual_reloc_trial`。节点只输出位姿与提示，实车转动和短距离换视角仍由现有操控方式执行。

## 6. 实车实验与记录

先在监控终端订阅话题。每轮在新起点准备好后调用 `start`，以服务接受时刻开始计时。

```bash
ros2 topic echo /active_reloc/status
ros2 topic echo /active_reloc/pose
ros2 topic echo /active_reloc/refined_pose
# 另一个终端执行 start 和 stop。
ros2 service call /active_reloc/start std_srvs/srv/Trigger '{}'
ros2 service call /active_reloc/stop std_srvs/srv/Trigger '{}'
```

1. 在新起点用现有控制方式转动取景。首帧配准通过时，状态为 `locked`，`agreement=1`，同时在 `/active_reloc/pose` 发布 S1 坐标系的位姿，默认 frame 为 `ref_map`。
2. 保持会话，在可通行区域继续提供新视角。之后的有效更新会发布到 `/active_reloc/refined_pose`，状态为 `refined`。相同视角会在近期去重。持续缺乏可靠帧时可改变取景方向，再按现场操控换视角。`/active_reloc/next_view` 提供里程计坐标系下的转动提示。
3. 记录 `first_lock_elapsed_s`、`within_30_s` 和最终位姿，结合已知起点核对是否正确。状态日志默认写入 `~/.ros/new_visual_reloc.jsonl`，含 `descriptor_ms`、`verify_ms`、`local_ms`、候选内点及补救记录。`orb_search` 的 `quick` 或 `wide` 分别指快速和扩大探测，`null` 表示该帧未调用局部 ORB。候选记录中 `depth_recovery=true` 表示常规尝试后的额外深度配准。30 秒后仍正常运行。
4. 试验结束时显式调用 `stop`，下一次放置再调用 `start`。需要与探索、建图同时运行时，记录机载 CPU 负载和两者联跑的首锁时间。

实车验收可按前 30 秒正确首锁率和最终正确率两项分别统计。仿真的正确范围为平面位置误差 ≤25 cm 与朝向误差 ≤10°。现场应使用自己的已知点位和朝向复核。启动预检、单帧首锁与后续更新已在本机 ROS 环境验证，实车传感器和现场负载仍需实测。
