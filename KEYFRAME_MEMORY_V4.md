# Town15 多关键帧局部地图 V4

[三处已证实拼接](http://127.0.0.1:32778/town15-geometry-v4/?mode=sensor&clip=34&at=67#replay) · [同一片段两帧后](http://127.0.0.1:32778/town15-geometry-v4/?mode=sensor&clip=34&at=69#replay) · [保留连接前后](http://127.0.0.1:32778/town15-geometry-v4/?mode=protected&clip=14&at=36#replay) · [人工遮挡一秒](http://127.0.0.1:32778/town15-geometry-v4/?mode=block&clip=8&at=39#replay) · [完整分组指标](http://127.0.0.1:32778/town15-geometry-v4/#why)

## 本轮决定

保留现有默认入口。建议下一轮以**仅做多帧拟合**为几何基线，同时对照保留连接的版本。当前完整过滤版的车道 F1 最高，但丢掉了部分真实连接。只做拟合时，0.5 米以内的命中增加 278 个，连接召回也有小幅提升。差异很小，尚不能证明驾驶性能提高。

本轮用同一份 5,000 帧 Town15 训练清单和缓存的原始感知输出，50 段，每段 100 帧，10 Hz。六个隔离点未使用。前 12 段用于探索可靠度阈值，另列其余 38 段作检查。两组都属于训练集。未更改感知权重、规划、控制、SD 路由或定位算法，未进行闭环驾驶。推理检查与评估使用 CPU Docker。

## 接口与数据来源

```python
memory = net.new_stream(keyframes=True, protect_links=True)
out = net.step(memory, step, rgb, lidar, motion, returns,
               calibration=calibration, roads=local_sd_roads)
lanes = out["corrected_map"].lanes
chains = out["map_chains"]
fragments = out["map_fragments"]
```

每条流独立创建记忆。完整 V4 使用 `net.new_stream(keyframes=True)`。只做几何拟合时，从 `keyframe_memory` 导入 `KeyframeMemory`，使用 `KeyframeMemory(net.base.cuts, threshold=0.)`。查看器中仅拟合对照只显示原始车道单元，拼接曲线不参与车道计数。

1. [记忆模块](src/keyframe_memory.py)沿用 [V3](VECTOR_MEMORY_V3.md) 的轨迹 ID。只为当前可见且整条中心采样线未被屏蔽的直接观测建立关键帧。关键帧至少相隔约 0.2 秒，最多 8 帧，最长保留 1.5 秒。里程计将历史点移动到当前自车坐标系。时钟或运动发生跳变会清空历史。
2. 匹配方向、距离和重叠范围。至少两个更早的关键帧通过检查后，按观测置信度、时间和距离残差加权，同时约束曲率，分别修正中心和左右边界。拟合点的改变量以 0.33 米为上限。历史片段需要两次相符的实测延伸才会补长，补长部分沿已有观测重采样。
3. 当前直接观测始终保留。完整版本按支持次数、几何不确定度和历史关键帧数量过滤弱历史候选。0.45 秒内的筛选阈值为 0.42，更久为 0.48。分数是经验值，未经概率标定。保留连接版豁免现有有向边的两个端点，仍执行上游过期和几何检查。
4. 拼接须有当前拓扑连接与至少两个关键帧的直接连接证据，接点间距不超过 0.65 米，方向相符，左右边界间距各不超过 1 米。遇到竞争分支、合流、反向和截断连接时不拼接。输出保留原始 ID 和单独的连续曲线。拟合结果和导航提示均不能刷新传感器观测次数。
5. [TemporalBEV 接口](src/sd_temporal_bev.py)将历史几何送给当前地图解码器，输出当前修正地图和单独的拼接曲线。定位器读传感器来源的拓扑。SD 图提供道路级参考，不能给车道补线。五秒上限只适用于独立的道路级导航提示。车道历史最长 1.5 秒，不以历史推断当前灯色和动态通行状态。

## 测量结果

按有向车道的 12 个点平均距离进行一对一分配，距离不超过 1 米计命中。在同一次分配上再统计不超过 0.5 米的命中。连接召回的分母是全部已知正向连接。横向误差只统计已匹配车道。以下均为模型根据路面与占用证据判断遮挡的连续回放。

| 方法 | 命中 / 输出 | 精确率 | 召回率 | 车道 F1 | 连接召回 | 0.5 米命中 | 横向误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 | 29,342 / 103,850 | 28.25% | 73.52% | 40.82% | 52.73% | 17,902 | 23.68 cm |
| 仅拟合 | 29,392 / 103,850 | 28.30% | 73.65% | 40.89% | 53.00% | 18,180 | 22.95 cm |
| 仅过滤 | 28,973 / 94,144 | 30.78% | 72.60% | 43.23% | 51.53% | 17,783 | 23.53 cm |
| 完整 V4 | 29,024 / 94,144 | 30.83% | 72.73% | 43.30% | 51.80% | 18,058 | 22.79 cm |
| 拟合并保留连接 | 29,347 / 102,197 | 28.72% | 73.53% | 41.30% | 52.98% | 18,159 | 22.93 cm |

完整 V4 共在 114 帧中产生 130 次拼接，126 次能由两端匹配和已知参考连接证实，4 次无法核对。它们可能重复经过同一位置。拼接满足率不能代替整张图的连接召回。完整版本相对 V3 少了 9,388 次未匹配输出，也少了 318 次命中。未匹配输出有可能包括参考缺失的车道。

保留连接版在 202 帧中找回 320 次 V3 已匹配而完整过滤版丢失的连接。由于其他连接也可能增减，净增为 304 次，即 13,624 减 13,320。查看器切到这一组时，左图改为完整 V4，右图为保留连接版，紫色只标出 V3 也匹配过的恢复连接。其余 38 段中，车道 F1 从 V3 的 42.14% 变为完整 V4 的 44.60% 或保留连接版的 42.59%。

人工遮挡从第 3 秒和第 6 秒分别开始，各屏蔽 20 帧的车道和路面观测。每次恢复 6 帧后回放切回正常观测流。两次遮挡满一秒合计 847 个参考实例，V3、仅拟合、完整 V4 分别命中 253、256、252 个，车道 F1 分别为 33.27%、33.66%、34.85%。完整 V4 匹配数在 6 个时刻增加、88 个不变、6 个减少。遮挡满一秒没有可用的历史端点延伸。不能据此承诺五秒车道连续性。

## 复现

[Docker 入口](src/run_geometry_v4.sh)只读挂载历史数据、检查点、代码和此前结果。默认重跑会更新本版输出。若需保留，先把 `GEO_RUN` 与 `GEO_VIEWER` 分别指向新的空目录。

```bash
bash src/run_geometry_v4.sh probe
bash src/run_geometry_v4.sh calibrate
bash src/run_geometry_v4.sh test
bash src/run_geometry_v4.sh audit
bash src/run_geometry_v4.sh automatic
bash src/run_geometry_v4.sh protected
bash src/run_geometry_v4.sh stream --keyframes
bash src/run_geometry_v4.sh stream --keyframes --protect-links
bash src/run_geometry_v4.sh export
```

[自动遮挡](/mnt/DATA/optimus-town15/town15-geometry-v4-xWjDrV/automatic.json) · [保留连接](/mnt/DATA/optimus-town15/town15-geometry-v4-xWjDrV/protected.json) · [人工遮挡和全可见](/mnt/DATA/optimus-town15/town15-geometry-v4-xWjDrV/results.json) · [35 帧原始传感器接口](/mnt/DATA/optimus-town15/town15-geometry-v4-xWjDrV/stream.json) · [保留连接接口](/mnt/DATA/optimus-town15/town15-geometry-v4-xWjDrV/stream_links.json)
