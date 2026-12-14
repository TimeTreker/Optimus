# Optimus 项目交接

2026 年 12 月 14 日，当前工作集中在 CARLA 1.0 Town15 的多传感器感知和局部建图。先读[模型设计](MODEL_DESIGN.md)和[最近的局部地图实验](KEYFRAME_MEMORY_V4.md)。README 同时保留早期采集、训练和驾驶流程。

## 当前实验

- [多头场景模型](TOWN15_SCENE.md)和[同一批 5,000 帧的训练](FUSION5K.md)使用四路 RGB、DINOv3、LiDAR 和短时运动。六个隔离点不参与训练或调参。
- [局部记忆](LOCAL_MAP_MEMORY.md)和[道路级 SD 先验](SD_MEMORY.md)将局部几何提供给地图解码器。导航图可能过期。传感器证据和导航提示分开保存，虚拟分隔线独立输出。
- [定位服务](LOCATION_SERVICE.md)使用传统几何方法。修正位置只用于导航。[道路提示](LOCATION_V2.md)最多延续五秒，车道记忆最多 1.5 秒。
- [V3](VECTOR_MEMORY_V3.md) 与 [V4](KEYFRAME_MEMORY_V4.md) 使用同一批 50 段训练回放。自动判定遮挡时，完整 V4 的车道 F1 从 40.82% 提高到 43.30%，连接召回从 52.73% 降到 51.80%。保留连接版为 41.30% 和 52.98%。V4 仍需显式启用。
- 下一项候选实验是针对同一批帧训练时序拓扑一致性，比较仅多帧拟合与保留连接两组。当前范围不涉及规划、控制与闭环验收。

## 本机环境

使用 Docker 运行仿真、训练和测试。使用 GPU 前先检查其他项目占用情况，结束后释放本项目的资源。源码、路线和容器定义由 Git 管理。数据、权重、缓存和生成的查看器资源保留在本机。

本机工作目录为 `/home/chromie/github/Optimus`。`data` 是指向 `/home/chromie/Documents/ChatGPT/Optimus/data` 的本地符号链接。两个目录共用这些数据，修改数据会影响两处。较大的训练缓存和评估输出位于 `/mnt/DATA/optimus-town15`。其他机器克隆后需另行准备数据并调整挂载路径。文档中的 127.0.0.1 回放链接依赖本机查看器服务。

快速核验使用 [V4 Docker 脚本](src/run_geometry_v4.sh)，需要本机已有的挂载目录和 `optimus-local:bev-dinov3` 镜像。该命令只运行 CPU 回归测试。

```bash
bash src/run_geometry_v4.sh test
```
