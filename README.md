# New Visual Relocalization

面向小车的 CPU 视觉重定位试验版。输入本轮 S1 的 RGB-D 地图，以及实时彩色、对齐深度、相机标定和里程计。第一张通过配准的关键帧立即发布位姿，后续可靠关键帧持续修正。30 秒用于统计首锁耗时。

- [机载机部署说明](docs/DEPLOYMENT.md)
- [离线部署包和校验文件](https://github.com/fluncyyyyyy/-New-Visual-Relocalization/releases/tag/v2026.11.29-optimized)

## 运行逻辑

1. EigenPlaces 在 S1 全图打分。常规路径最多验证 5 个相似度 ≥0.50 的主候选，以及最多 2 个相似度在 0.45 至 0.50 之间的补充候选。
2. 常规几何配准保留二维匹配、深度 PnP、符合条件时的 ARS 校验和 ICP 微调。二维匹配和 PnP 内点门槛各为 10。
3. 单帧通过即锁定。随后在同一会话处理新关键帧。与现有对齐差异较大的新估计需要后续一致证据，降低误配带来的位姿跳变。
4. 连续 3 帧没有有效位姿更新时，补救可介入。先验证主候选，主候选失败才为两个补充名额查局部 ORB。常规候选都失败后，再运行额外深度配准。局部 ORB 默认少探测哈希桶，连续漏配达到 12 帧后按帧序号适时扩大探测范围。每个候选仍要走几何验证。
5. 同一查询帧的 RGB-D 解码和 SIFT 特征可在多个候选之间复用，下一帧按新帧编号和时间戳读取本帧数据。

源码、CPU EigenPlaces checkpoint 和哈希在 Release 离线包里。每轮参考地图和局部索引由现场 S1 生成。运行依赖由目标 Ubuntu、ROS 2 和 RTAB-Map 环境提供，离线准备方式见部署说明。

同一组 100 个起点的本机连续仿真中，91 轮少于 30 秒正确首锁，87 轮在 25 秒内正确首锁，最终 100 轮正确。首锁耗时中位数 7.3 秒，1 轮首锁误判由后续帧修正。每轮最长观察 300 秒。机载相机、里程计和探索建图并行负载需要实车验收。

## 上游实现

图像检索使用 [EigenPlaces](https://github.com/gmberton/EigenPlaces) 的 ResNet50、2048 维 checkpoint。RGB-D 几何后端使用 [RTAB-Map](https://github.com/introlab/rtabmap)，跨会话适配代码沿用 RTAB-Map ROS 的许可声明。第三方许可位于 `licenses/`。
