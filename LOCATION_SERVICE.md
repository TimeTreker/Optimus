# Town15 传统几何定位服务

> 本页的定位修正只供导航使用。[目标时序](METIS_MAP.md#单帧时序)还将预测位姿用于 SD 先验裁剪，并从 MetisMap 的独立证据视图取得匹配输入。校正供后续周期使用。

当前版本见[局部建图与五秒遮挡测试](LOCATION_V2.md)。下文保留首版实现和测量基线。

[定位回放](http://127.0.0.1:32778/town15-align5k/#replay) · [拓扑遮挡](http://127.0.0.1:32778/town15-align5k/?occlusion=1#replay) · [单核耗时](/mnt/DATA/optimus-town15/town15-align5k-WugDHq/benchmark.json) · [逐场景评估](/mnt/DATA/optimus-town15/town15-align5k-WugDHq/location.json)

## 设计

```mermaid
flowchart LR
    A["四相机、LiDAR"] --> B["MetisBEV 独立观测"]
    B --> M["局部拓扑记忆<br/>有向车道、连接、可见区域、来源、年龄"]
    I["IMU 方位、短时里程计"] --> M
    M -->|"遮挡期间保留的拓扑先验"| B
    G["GNSS 与可选精度估计"] --> L["CPU 几何定位服务"]
    I --> L
    S["道路级 SD 导航图"] --> L
    M -->|"仅传感器来源的局部拓扑"| L
    L -->|"位置、来源、匹配质量和不确定性"| N["SD 导航"]
    S --> N
```

[定位服务](src/location_service.py)仅依赖 Python、NumPy 和 SciPy。服务不需要神经网络、训练检查点、GPU 或 HD Map。上游感知仍由原模型运行。导航位置不修改里程计、BEV、自车状态或规划。记忆模块上一版保留的 SD 道路层不进入定位匹配，避免用地图重复验证自身。箭头表示接口关系，本轮没有启动 CARLA 或执行规划。

1. 在 GNSS 附近裁剪道路级 OSM，根据 IMU 罗盘转换到自车坐标，x 向前、y 向右。服务一次加载 Town15 的 2,432 个简化路段及空间索引，不维护点云地图。
2. 从局部记忆读取有向车道、短连接和可见性栅格。已遮挡的车道权重随观测年龄递减。当前可见证据不足时，单靠历史不能建立位置匹配。
3. [几何匹配器](src/geometric_location.py)在 13 × 13 个平移候选上累加路面支持、方向一致性和路外惩罚。搜索范围是前后 6.75 米、左右 6 米，方位由 IMU 提供。对齐上帧得分时使用里程计的航向增量，异常时间和运动跳变清空状态。解算的是平移量，不做六自由度定位。
4. 得分提高足够、方向一致且连续三次支持才修正。输出的 `trust` 是启发式质量，`spread` 是候选位移的空间离散度，均未做概率标定。缺图或报告的 GNSS 精度半径不超过 1 米时保留 GNSS。暂时遮挡时对已有位置修正最多保留 1 秒并衰减质量。修正位置只传给 SD 导航。
5. [拓扑记忆](src/topology_memory.py)在独立观测中维护车道和连接。至少三次支持、最近置信度不低于 0.85 且遮挡覆盖车道至少六成时，车道保留时间可由 0.45 秒延长至 1.5 秒。仅保留两端仍有效的连接。遮挡中的车道不刷新支持次数。输出按 `sensor` 和 `history` 区分来源。

## 接入

[独立服务配置](compose.location.yaml)采用本地已有的 Docker 镜像，只挂载四个源文件和道路图。容器禁用 GPU、只读、限一个 CPU。单车单流，任务切换会清空状态，重复帧或时间倒退会被拒绝。

```bash
docker compose -f compose.location.yaml up -d location
curl -fsS http://127.0.0.1:32815/health
docker compose -f compose.location.yaml stop location
```

在独立导航工作线程中使用 [适配器](src/aligned_metis_bev.py)。相机和 LiDAR 输入经过原有感知和记忆后，只传送局部车道、连接和压缩的可见区域。传输协议及返回值见 [原始传感器接口测试](src/stream_location.py)。

```python
from aligned_metis_bev import packet, locate

# 每车一次
memory = net.new_stream(occlusion_aware=True)
# 每个观测时刻。step 是 dt、dx、dy、dyaw，单位秒、米、米、弧度
out = net.step(memory, step, rgb, lidar, motion, returns, calibration=calibration, roads=local_sd_roads)
msg = packet(out, mission_id, frame, sim_time_s, (latitude, longitude), compass_rad, step, gnss_accuracy_m)
result = locate("http://location:8081", msg)
navigation_fix = result["navigation_fix"]
```

同一 Docker 网络通过 `POST /locate` 获取定位结果，`navigation_fix` 可直接作为导航 `POST /observe` 的请求体。超时、服务不可用或返回帧号不匹配时，适配器回退至原始 GNSS。返回的 `shift` 为自车坐标中道路图的平移量，`correction_east_north_m` 为导航位置的东、北向修正，二者坐标轴和符号不同。没有改动路径计算或规划控制逻辑，未接管已有运行实例。

## 回放测量

与上一轮相同的 Town15 训练片段，50 段各 100 帧。原记录 GNSS 是人工偏差实验的基准，不是独立测绘真值。默认未提供 GNSS 精度，所有样本都参与统计，包括保留原始位置的帧。改善和变差门限均为 1 厘米。场景为合成扰动，未使用六个隔离点。

| 偏差或条件 | 平均残差（米） | P95（米） | 改善 | 变差 |
| --- | ---: | ---: | ---: | ---: |
| 无偏差 | 0.02 | 0.00 | 0.00% | 0.92% |
| 1 米 | 1.04 | 1.01 | 3.98% | 5.04% |
| 3 米 | 1.97 | 3.00 | 57.48% | 4.82% |
| 5 米 | 2.29 | 5.00 | 78.90% | 2.72% |
| 反向 5 米 | 2.58 | 5.24 | 75.28% | 5.52% |
| 正交方向 5 米 | 1.93 | 5.00 | 86.94% | 0.50% |
| 缺路与虚假支路 | 0.36 | 3.67 | 0.00% | 9.32% |
| 错向与错接 | 0.30 | 2.78 | 0.00% | 9.74% |

定位算法采用保守阈值，前三个观测完成连续确认前维持 GNSS。错图和小偏差下仍有误修正。旧图缺路或虚假支路是显著风险，不能据此认定满足实车要求。

在 Docker 内固定同一 CPU 核，1,000 次测试的核心计算中位数为 2.90 毫秒，P95 为 4.30 毫秒。本地 HTTP 往返中位数为 4.65 毫秒，P95 为 7.06 毫秒，包含请求传输、服务端解码及响应，不含感知、生成局部拓扑和客户端请求打包。基准服务没有加载 PyTorch，独立容器通过健康检查。

[原始传感器接口测试](/mnt/DATA/optimus-town15/town15-align5k-WugDHq/stream.json)覆盖 35 帧。放宽对未知区域的过滤后，独立路面概率足够高且没有明确占用的车道仍可进入记忆。35 帧均包含车道和连接。未经修正的早期版本中，5,000 帧有 1,360 帧没有车道。修正后该批次无空车道帧。车道是否可用仍需逐帧几何核验。

遮挡试验在每段 3.0–4.9 秒移除全部车道和路面观测，保留原相机便于观察。遮挡一秒时，旧记忆已无可用车道，新记忆保留 224 条，其中 48 条满足 1 米几何匹配，433 条标注对应召回率 11.09%、精确率 21.43%。有向连接召回率为 4.55%。在第 1.6 秒全部过期，观测恢复后第一帧车道召回率回升至 65.34%。这组结果衡量人工遮挡下的记忆保留，未验证真实遮挡场景中的感知性能。

先前训练的神经网络配准只保留为离线研究，未部署到定位进程。只复现几何定位、遮挡和接口实验可在项目目录执行以下脚本。旧感知模型缓存以只读方式挂载。为保留当前回放，建议指定新的输出目录。

```bash
export ALIGN_RUN=$(mktemp -d /mnt/DATA/optimus-town15/town15-geo-XXXXXX)
export ALIGN_VIEWER=$(mktemp -d "$ALIGN_RUN/replay-XXXXXX")
for stage in occlusion api stream export
do
  bash src/run_align5k.sh "$stage" || break
done
```
