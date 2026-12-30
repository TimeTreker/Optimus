# Optimus · Town15 自动配送车

**METIS V1.57 · 持续等待与跟停**　[设计与数据审计](docs/acs-bev-v1.57.md) · [六轮训练与独立验收](docs/acs-bev-v1.57-final.md) · [本机训练与回放](http://127.0.0.1:32884/)

**2026 年 12 月 27 日 · METIS V1.33 全量感知训练完成**　[结果与局限](docs/acs-bev-v1.33-final.md) · [交互报告](http://127.0.0.1:32856/trial/results.html) · [系统架构图](docs/optimus-system-v1.33.svg) · [设计与验证方案](docs/acs-bev-v1.33.md) · [训练](http://127.0.0.1:32856/#training) · [回放](http://127.0.0.1:32856/#review)

相机和 LiDAR 按各自时刻独立写入记忆。METIS 从局部静态特征、短期运动与几何、只读 SD 先验中估计道路、障碍和自由空间。V1.33 已完成 440,756 帧感知训练。无同帧点云时路内召回上升，仍需验证边界连续性、运动识别和障碍物消失后的占用更新。

**2026 年 12 月 21 日 · METIS V1.6**　[车道头架构图](docs/acs-bev-v1.6.svg) · [设计和实验](docs/acs-bev-v1.6.md) · [训练与评估](http://127.0.0.1:32817/#training) · [同帧回放](http://127.0.0.1:32817/)。保留 V1.5 共享输入，独立监督长度、起终点、几何质量和连接端点连续性。沿用第 001 组 10,000 帧，固定 V1.5 万帧权重作对照。第 002 至 045 组继续同一轮，累计到 444,877 帧停止。[全量训练进度](http://127.0.0.1:32819/#training) · [全量片段回放](http://127.0.0.1:32819/)

**2026 年 12 月 21 日 · METIS V1.5**　[架构图](docs/acs-bev-v1.5.svg) · [共享输入与定位校准](docs/acs-bev-v1.5.md) · [万帧训练和快评](http://127.0.0.1:32815/#training) · [同帧回放](http://127.0.0.1:32815/)。从第一层起，各层自行决定如何利用车体坐标系下的 SD 道路分区、上一周期的定位结果和三轴不确定度。第 001 组共 10,000 帧，V1.4 同组末权重作为对照。

**2026 年 12 月 21 日 · V1.4 共享输入对照**　[对照架构图](docs/acs-bev-v1.4.svg) · [V1.4 设计](docs/acs-bev-v1.4.md) · [分阶段训练](docs/acs-bev-staged.md) · [训练与评估](http://127.0.0.1:32813/#training) · [同帧回放](http://127.0.0.1:32813/) · [V1.2 基线](http://127.0.0.1:32809/)。首个共享层起即可读取各路可用信息，每层学习独立门控。感知阶段不训练轨迹。444,877 帧按连续片段分为 45 组，保留 9,598 帧开发集。旧感知分支保留第 518 步断点，V1.3 保留为历史对照。

**2026 年 12 月 20 日 · V1.3 小规模对照**　[Optimus 整车图](docs/optimus-system-v1.3.svg) · [METIS 模型图](docs/acs-bev-v1.3.svg) · [空间融合、六时刻查询与右偏验证](docs/acs-bev-v1.3.md)。V1.2 整模继续训练，V1.3 使用独立入口和输出目录。

**2026 年 12 月 19 日 · V1.2 已启动**　[架构与训练记录](ACS_BEV_V12.md) · [训练与回放](http://127.0.0.1:32809/) · [V1.1 冻结基线](http://127.0.0.1:32808/log/nav-v1/)。当前模型只接收车体相对任务点、局部运动与传感器。训练集每轮 444,877 帧，最多 88 轮。保留全部六处隔离及独立的 9,598 帧开发集。

[架构图](docs/acs-bev-v1.2.svg) · [设计与消融方案](docs/acs-bev-v1.2.md)。V1.1 首轮统一坐标后开发集 ADE 为 0.7049 米，匀速参考为 0.5700 米。V1.2 每轮结束后同帧比较。

[ACS-BEV 技术方案 V1.1](docs/acs-bev-v1.1.md) · [Optimus 接入设计与实验对照](ACS_BEV_DESIGN.md) · [架构图](docs/acs-bev-architecture.svg)

[系统与模型设计](MODEL_DESIGN.md) · [整模训练与回放](METIS_JOINT.md) · [MetisMap 实时建图](METIS_MAP.md) · [代码、训练和回放](METIS_MAP_V1.md) · [项目交接](STATUS.md) · [全域在线建图与来源回放](METIS_HORIZON.md) · [V11 训练与复核](TEMPORAL_TOPOLOGY_V11.md)

## ACS-BEV V1.1 · Town15 离线训练

[设计与验收](ACS_BEV_DESIGN.md) · [架构总图](docs/acs-bev-architecture.svg) · [交互评审](docs/acs-bev-review.html)

新方案从独立相机特征与 LiDAR 点柱直接更新 200 × 100 格、128 通道的 BEV 记忆，通过单个规划查询输出未来 3 秒的六个定时位置。保留独立的 SD 地图、定位和导航服务。每路相机读取时，全部 20,000 个 BEV 格子参与场景关联，当前观测按投影与可见性局部写入。[原生整模训练](ACS_BEV_NATIVE.md) · [训练与回放](http://127.0.0.1:32808/)。

## 历史 METIS 架构与实施顺序

下文为已有实验、旧配置及运行方式的存档。

**Optimus** 面向园区、校园和城市低速配送。**METIS** 是整车系统中的端到端驾驶模型，目标是从车载观测、地图上下文、导航意图和车辆状态生成自车坐标下的局部轨迹与速度。CARLA 1.0 Town15 是首个实验环境。

### 运行架构

[![METIS 目标架构。规划结合导航选中的路线、MetisMap 局部地图记忆、当前占用、可行驶空间和未来四秒占用。定位、导航和控制在模型外。](docs/metis-architecture.svg)](docs/metis-architecture.svg)

**沿图读一帧。** 四路相机经 DINOv3 与跨相机注意力编码，LiDAR 引导相机特征投影到 BEV。METIS 从共享传感器特征估计标线、路缘等本帧交通要素，另行推断车道几何与有向连接，保留各自的可见性与证据来源。**MetisBEV** 同时读取这些证据与候选、按里程计对齐的历史融合地图和按预测位姿裁剪的 SD 道路先验，结合时序传感器特征生成共享表示。

**MetisMap** 是 METIS 内部的实时语义与拓扑建图组件。它将三类地图信息与共享表示融合成新快照。本帧轨迹解码器读取该快照，下一帧 MetisBEV 再读取它的对齐结果。单个地图对象分别保存传感器证据、SD 来源和融合估计。定位服务只提取独立证据，校正从后续周期生效。

**规划读取什么。** 导航服务从 SD 路网选出任务路线。METIS 用本帧 MetisMap 的车道几何与有向连接判断分支是否可达，用当前占用栅格和可行驶空闲空间判断哪些路面有观测支持。解码器再对照车辆预计到达的时刻，结合未来占用、交通规则和车况输出局部轨迹与速度。目标在未来 **4 秒**内每 0.5 秒预测一层占用，未知区域始终单列。[规划输入](MODEL_DESIGN.md#规划怎样使用地图与栅格) · [四秒时间轴](MODEL_DESIGN.md#四秒未来占用与轨迹对齐)

> **实现进度**　上图描述目标设计。现有[场景模型](TOWN15_SCENE.md)、[SD 先验解码](SD_MEMORY.md)、[时序车道修正](TEMPORAL_TOPOLOGY_V11.md)、[几何定位](LOCATION_V2.md)和早期驾驶原型各有独立入口。[MetisMap V1](METIS_MAP_V1.md) 已实现三路地图融合、带来源的跨帧读写、独立定位证据与分阶段校正。该入口只运行建图。当前场景头只预测第 1 秒的占用。八层未来占用、轨迹头读取新快照、完整语义关联及全系统集成仍待完成。V11 的 18 轮训练只更新车道修正头。

### 模块与职责

| 模块 | 目标输入、输出与边界 |
|---|---|
| 仿真与传感器适配 | CARLA 提供观测与车辆动力学。统一时钟、标定版本、采样时刻、有效掩码和有界队列。Chrono 为可选的后续动力学后端。 |
| 时间同步与健康监测 | 按时刻对齐相机、LiDAR、IMU 和车辆状态，发布 `Observation` 及 `fresh / degraded / lost`。分别报告缺失、过期与校准异常，区分局部观测可用性和全局定位质量。 |
| 相对里程计与车辆状态 | IMU、轮速和实际转角提供连续相对运动及质量。现有 Town15 录制以仿真车速模长和 IMU 偏航角速度积分。 |
| 定位服务（Location Service） | 融合上次可信状态、相对运动、GNSS 和航向，提供本帧预测位姿。以独立局部几何与 SD 路网匹配，异步修正后续定位。 |
| 导航服务（Navigation Service） | 用有版本的 SD 路网、全局位置与配送任务计算路线及重路由，发布路线意图和任务阶段。支持起步、在途、接近、停靠、暂停、完成和中止，接收停车与接管反馈。 |
| METIS 内部的 MetisBEV | 生成共享 BEV 与细节特征，分别处理传感器历史、当前局部观测、历史地图及 SD 先验的质量。 |
| METIS 内部的 MetisMap | 维护几何、拓扑、语义和动态四层，发布当前融合地图与独立证据视图。虚拟分隔线单独输出。 |
| METIS 内部的空间与占用输出 | 分别表达物理占用、可行驶空闲空间与未来 0.5 至 4 秒的占用风险。静态道路、未知区域和动态预测保留各自来源与时刻。 |
| METIS 内部的轨迹解码器 | 结合导航选中的路线、本帧融合地图、共享特征、空间与占用输出、交通约束和车辆状态，输出带参考时刻与有效期的四秒轨迹及速度。 |
| 跟踪、仲裁与执行 | 跟踪器将有效轨迹转换为转向与纵向请求，并限制变化率。独立检查近场障碍及观测与轨迹的时效。仲裁负责急停、失效和低速恢复，是唯一执行器写入端。 |
| 离线训练、评估与查看器 | 同帧对照传感器、先验、独立观测和融合地图。参考标注、未来观测和仿真真值只用于离线监督与核验，OpenDRIVE 还用于仿真和专家采集。 |

### 导航定位校正

以下是目标接口及验收条件。当前 [CPU 定位服务](LOCATION_SERVICE.md)依赖有效 GNSS，已具备局部平移校正和短时偏差保持。完整的预测与异步校正流程见 [MetisMap 单帧时序](METIS_MAP.md#单帧时序)。

1. **候选检索**。用 SD 道路段的粗几何建立二维空间网格索引。GNSS 质量和最近可靠路段决定查询范围。每轮只评估少量道路段及连接，保存短时间的多候选历史。附近无合理候选时降低定位质量并扩大后续搜索。
2. **拓扑匹配**。从 MetisMap 的独立证据视图读取当前可见的几何点、有向连接、方位和置信度，聚合为道路级分支。按候选位姿比较局部几何。屏蔽历史补全和 SD 推断部分，遮挡区域保留未知。
3. **时序消歧**。比较 GNSS 残差、航向、里程计增量、道路可达性和拓扑相似度。多解时保留候选及其质量。路线意图不参与传感器观测确认。
4. **输出与降级**。`matched` 表示可信匹配，`coarse` 表示仅有粗位置与连续道路支持，`ambiguous` 保留多解，`lost` 表示无有效解。位置不确定时降低或禁用 SD 先验，导航标注指令有效期。定位恢复时重新裁剪道路，局部 `odom` 和已对齐的传感器几何保持连续。

V1 以 **5 Hz** 更新校正，目标 **P95 ≤ 10 ms** 单次匹配耗时。验收同时报告可匹配覆盖率、接受结果的道路段正确率、错误转向、GNSS 恢复时间和内存占用。初始门槛为无歧义路段覆盖率至少 90%、已接受匹配的道路段正确率至少 95%，预设歧义场景不得发出未经确认的新转向。评估使用原始 GNSS 基线，并注入 5–20 m 偏移、短时失锁、平行道路和迟到拓扑。门槛是实施时的第一版目标。

### 坐标、消息与控制频率

| 契约 | 目标字段与频率 |
|---|---|
| 所有运行消息 | `run_id`、`seq`、`stamp_ns`、`frame_id`、`schema_version`。仿真内按同一单调仿真时间解释。记录时另存墙钟时间以区分卡顿和模拟时间。坐标变换、标定和模型版本随运行登记。 |
| `EgoMotion` / `VehicleState` | `odom` 下的连续相对位姿、增量、速度、加速度、横摆速率、实际转角、挡位、执行反馈和质量。`odom` 在每趟初始化。模型及规划统一采用自车 `x` 朝前、`y` 朝右、`z` 朝上，其他坐标由适配层转换。 |
| `MetisMap` 快照 | 流与快照序号、观测时刻、局部坐标系、地图版本、融合对象及独立传感器证据。轨迹头读本帧，MetisBEV 读上一份已发布的快照。 |
| `LocalTopology` | MetisMap 的独立观测视图，含 `observation_seq`、局部节点与有向边、逐点可见性、路面支持、来源、时间和不确定度。定位匹配只消费尚未使用的有效证据。 |
| `NavigationFix` / `RouteCue` | 位置提供地图版本、候选道路、方向、沿路进度、质量及有效期。导航提供路线版本、下一分支、粗方向、路口距离、任务阶段和时效。SD 先验另行按位姿裁剪。 |
| `LocalPlan` / `Actuation` | `LocalPlan` 引用观测时刻和自车坐标，发布 0.5、1、2、3、4 秒的位置和速度及有效期。控制把计划从观测时自车坐标经 `odom` 重投影到当前自车坐标。V1 以 10 Hz 规划起步，控制按 CARLA 物理步执行。指令记录仲裁来源和有效期。 |

配送点先由 SD 导航圈定接近区，再由局部感知确定可停车位置。停靠区证据或观测失效时，本地规划可在可见范围内减速停车并标记需接管。独立制动层使用近场障碍及车辆速度，具备覆盖模型控制请求的权限。传感器或规划超时触发受控停车。GNSS 失效时保留局部避障和已确认的路线进度，导航指令到期时请求减速，直到可确认下一段路线。任务完成采用持续低速、停靠区和控制反馈联合判断，发布失败或中止原因供验收。

### 道路边界、标线与信号灯

规划需要三种局部观测。道路外边界约束自车车身包络，车道标线提供车道分隔和跨线约束，停止线和适用信号灯提供路口通行条件。目标轨迹解码器使用随时间更新的传感器预测，包括实体边界与未知区、虚实标线、停止线几何、信号灯灯态及其控制车道的关联置信度。信号灯位置和信号灯对自车的适用性分别估计。若路口通行许可不确定，计划应在可见范围内减速并在停止线前保留停车能力。

`export_road_context.py` 在 CPU 容器里离线读取 CARLA OpenDRIVE。它从行驶车道的宽度和几何合并出可行驶区外边界，并提取道路标线和交通要素，输出带地图哈希和帧关联的 `road-context-reference/v1`。同帧模型道路概率可另外提取预测轮廓，裁去由 BEV 窗口截断形成的伪边界，供离线对照。地图提供的几何用于可视化和离线监督。灯态需在采集时与相机帧同步记录，并用实际控制车道关联作为监督。OpenDRIVE 派生的信号灯点位标为 `unknown`。个别采集入口可以另存同帧灯态，当前矢量解码器没有输出完整的灯色与受控车道关系。

提供 `--vector-map` 可同时导出全镇交通矢量 GeoJSON。车道面带方向后继，路口连接和信号适用范围保留源地图关系。停止线使用 OpenDRIVE 对象记录的端点，人行横道使用原始轮廓，信号灯按记录的面板宽度导出。仅有定位点的标志保留在属性里，几何为 `null`。`--camera-sample /data/bev-v1/05 212109` 附带同步前视帧、局部地图和 `camera_projection` 像素矢量。前视叠加使用记录的相机标定，并通过 GNSS、里程计、罗盘及 LiDAR 路面估计自车位姿，便于目视核对投影偏差。包含车道、交通管制和标线几何的地图用于离线参考和监督，目标轨迹头使用传感器特征、MetisMap 融合地图和 SD 导航意图。

### Docker 与实施顺序

目标运行环境通过 Docker 内网连接仿真、METIS、定位、导航、控制和查看器。采集、标注、训练、评估独立运行。当前 [运行演示](compose.runtime.yaml)使用 [BehaviorAgent](src/drive_service.py)，[几何定位服务](compose.location.yaml)单独提供。下面的实施顺序描述全系统目标，近期工作范围见 [STATUS.md](STATUS.md)。

Chrono 接入时单独运行，自车的物理状态由 Chrono 推进，CARLA 中自车作为同步显示和车载传感器的载体。桥接服务施加带时间戳的仲裁控制，将 Chrono 位姿同步到对应的 CARLA 传感器时刻。Chrono 用固定子步生成 **100 Hz IMU**、轮速和实际转角，GNSS 仍发布带噪声的地理观测。物理真值仅供桥接和评估。切换后先验证路面接触、高差、静态障碍与时间对齐，再启用动态交通闭环。单独测 IMU 的仿真时基频率、墙钟频率与抖动。CARLA 实际渲染以 **30 FPS** 为独立性能目标。

| 顺序 | 交付与验收 |
|---|---|
| 1. 契约、回放和基线 | 固化时基、坐标、消息与标定版本。先用 CPU 和已有日志跑通传感器、导航、计划、执行的确定性回放。建立路线 07 直路、06 路口行人和独立配送停靠场景的基线。 |
| 2. 相对里程计、车辆状态和导航 | 校核 `odom` 连续性、打滑和丢帧处理。把道路级 OSM 路由、任务及 `RouteCue` 接进同一 Docker 运行编排，独立验证路线进度和重路由。 |
| 3. 定位校正的旁路验证 | 先用预标注拓扑建立上限，再用录制的真实模型输出回放。比较原始 GNSS 与校正结果，通过噪声、失锁、歧义及运行预算门槛后，才接入全局导航。 |
| 4. MetisMap 与先验反馈 | 用同帧对照验证来源隔离、记忆读写顺序、错图冲突、局部遮挡与恢复。核对车道几何、有向连接及置信度后再集成下游。 |
| 5. 拓扑和端到端规划 | 扩充弯道、路口、行人让行、配送停靠数据，按路线分训练、验证、未见测试。验收道路区域、连通关系、轨迹连续性、停靠和让行。保留拓扑与导航独立消融。 |
| 6. 闭环、保护和诊断 | 在 Town15 用多种子逐场景验证完成率、碰撞、驶离车道、合理让行、持续停车以及故障触发后的控制状态。以路线 06 已有失败作为回归用例。查看器显示地图匹配证据、有效期和保护触发原因。 |
| 7. Chrono 与性能 | 完成基线闭环后切换独立动力学，验证自车状态及地面交互一致性，测 100 Hz IMU 和 30 FPS 图形，分别记录采样抖动、推理耗时及仿真速率。 |

早期驾驶原型已包含 OSM 路由、`LocalOdometry`、轨迹与诊断拓扑头、基础跟踪、LiDAR 制动和查看器。早期拓扑连接在留出路线上的逐格 F1 约 0.37，与当前有向车道的连接召回分开报告。位置偏差校正及场景建图实验分别验证。所有训练、仿真和测试使用 Docker。使用 GPU 前检查其他项目，尤其是 Chromie，忙时继续 CPU 工作，结束后释放本项目资源。

## 时序 BEV 训练与闭环测试

以下保留历次原型的运行和复现方法。旧代码中的 `MetisBEV` 类还包含驾驶解码逻辑。模型配置、里程计开关和评估口径以各自的检查点及实验记录为准。
`compose.bev.yaml` 配置 CARLA 直接启动到 Town15、限制渲染内存，并提供 PyTorch CPU 容器 `optimus-local:bev-v1`。每条路线只有四个 GNSS 导航锚点，行人场景的放置标记也仅供场景脚本使用。实际首个模型使用 `01`、`02` 训练，扩展版加入了 `05`。两版均用 `03` 离线验证。`06` 和 `07` 分别是路口行人和直路闭环测试，均不参与训练或选取模型。`04` 的专家示范未通过停车和碰撞检查。

```bash
docker compose -f compose.yaml -f compose.bev.yaml build learner
docker compose -f compose.yaml -f compose.bev.yaml up -d carla
docker compose -f compose.yaml -f compose.bev.yaml run --rm --no-deps --entrypoint bash collector /project/run_bev_collection.sh 01 02 03 05
docker compose -f compose.yaml -f compose.bev.yaml run --rm --no-deps learner train_bev.py \
  --train /data/bev-v1/{01,02} --validation /data/bev-v1/03 --unstructured --output /data/bev-v1/model-repeat
docker compose -f compose.yaml -f compose.bev.yaml run --rm --no-deps learner test_bev.py \
  --checkpoint /data/bev-v1/model-repeat/policy.pt --route /routes/bev-suite-v1/town15-bev-07.json \
  --output /data/bev-v1/eval-07-repeat.json
docker compose -f compose.yaml -f compose.bev.yaml stop carla
```

上面的基线模型在内部把四路相机特征投影到与 LiDAR 网格共享的自车 BEV，用短时里程计对齐前后帧，结合车速、实际转角和稀疏导航指令，联合拟合专家动作与未来轨迹。闭环测试执行模型预测，经轨迹跟踪和独立 LiDAR 制动保护后下发。评估器使用仿真真值来计算终点误差和驶离道路。`eval-*.jsonl` 保存实际下发的控制、模型预测和制动保护来源。

专家驾驶会查阅 CARLA 自带道路拓扑来生成示范。场景脚本只控制行人，记录专家是否确实减速让行并恢复。采集和推理均不制作、不加载外部 HD 地图或预建点云地图。启用默认的受约束解码器时，前向距离由预测的速度积分得到，BEV 网络预测横向路径。

复训扩展版时，在 `--train` 中加入 `/data/bev-v1/05`，去掉 `--unstructured`，并换用新的模型输出目录。然后把 `test_bev.py` 的检查点换成该目录下的 `policy.pt`。路口测试使用 `town15-bev-06.json`，并加上 `--crossing`。

首轮结果保存在 `data/bev-v1/`。四条合格的专家路线共有 2,654 组观测，包含两次明确的行人让行和四次配送停车。扩展版权重位于 `model-expanded/policy.pt`。它在路线 `07` 上行驶 103.3 米并停在终点 2.25 米内，无碰撞；路线 `06` 在行驶 11.8 米后驶离车道，未到达行人过街处。对应报告是 `eval-expanded-07.json` 与 `eval-expanded-06.json`。原始模型的直路通过记录保存在 `eval-07-launch.json`。

实时诊断使用以下命令启动。

```bash
docker compose -f compose.yaml -f compose.bev.yaml -f compose.viewer.yaml up -d carla viewer
docker compose -f compose.yaml -f compose.bev.yaml -f compose.viewer.yaml exec -T viewer \
  /opt/carla-venv/bin/python /project/export_maps.py \
  --route /routes/bev-suite-v1/town15-bev-07.json --output /data/bev-v1/maps
```

打开 [本机查看器](http://127.0.0.1:8786/#maps) 并点击「开始驾驶」。导航在导出的道路级有向 OSM 路网上计算配送路线与路口指令。左图可切换到场景 OpenDRIVE 显示行驶车道和路口连接，OpenSCENARIO 区域描述通过 `RoadNetwork/LogicFile` 引用同目录的 `Town15.xodr`。这些坐标来自 Town15 仿真，OSM 文件用于本地导航。

左图默认以自车为中心，显示前后左右各 42 m 的 OSM 或场景路网，点击「全程」回到北向上的全路线视图。右图默认显示 `MetisBEV` 拓扑头预测的道路区域与主要中心线连接，叠加同一观测帧的模型轨迹。图上合并显示时优先保留并行候选中的置信度峰值。「LiDAR 连通」显示 0.5 m 网格的独立几何重建，可用来与模型预测对照。局部输出的坐标单位为米，x 朝前，y 朝右，JSON 在 `bev.topology` 下给出候选节点、边和置信度。

拓扑头训练冻结已有的时序编码器和驾驶权重。CARLA 车道几何仅用于生成离线标签，通过录制的 GNSS、罗盘和短程里程计对齐。推理从相机、LiDAR 和相对运动计算拓扑，单独输出供诊断。可在 Docker 内复训。

```bash
docker compose -f compose.yaml -f compose.bev.yaml -f compose.viewer.yaml run --rm --no-deps learner \
  train_topology.py --checkpoint /data/bev-v1/model-expanded/policy.pt \
  --train /data/bev-v1/{01,02,05} --validation /data/bev-v1/03 \
  --output /data/bev-v1/model-topology
```

页面保留相机、未来速度、控制和推理时延。每次实跑的最后一帧、诊断和运行记录保存在 `data/bev-v1/live/`。区域样例写入该次运行的 `map-example.json`，可使用 `?sample=1&run=<运行编号>#maps` 定位。

### 语义矢量地图

MetisBEV 的语义矢量头输出自车坐标中的道路边界、分线型的车道标线、停止线和人行横道。每个要素包含类别、连续坐标和置信分数。道路边界和标线是折线，停止线有两个端点，人行横道是闭合多边形。训练冻结原有编码器和驾驶头，从 OpenDRIVE 连续几何生成监督。旧校区录制的全局朝向通过 GNSS 与里程计轨迹离线配准。

```bash
docker compose -f compose.yaml -f compose.bev.yaml -f compose.viewer.yaml run --rm --no-deps learner \
  train_bev_vectors.py --checkpoint /data/bev-v1/model-topology/policy.pt \
  --map /data/bev-v1/maps/Town15.xodr \
  --train /data/bev-v1/{01,02,05} /data/town15-campus --validation /data/bev-v1/03 \
  --output /data/bev-v1/model-semantic-vectors

docker compose -f compose.yaml -f compose.bev.yaml -f compose.viewer.yaml run --rm --no-deps learner \
  export_bev_replay.py --checkpoint /data/bev-v1/model-semantic-vectors/policy.pt \
  --recording /data/bev-v1/05 --frame 212109 --stride 2 \
  --output /data/bev-v1/model-semantic-vectors/route05-replay.json
```

回放推理只使用录制的相机、LiDAR 和短时里程计。提供 `--map /data/bev-v1/maps/Town15.xodr` 时，回放额外导出同帧地图参考，供判断漏检、位置偏差和线型错误。训练报告按要素类别记录 1.5 米点序列误差门槛下的匹配精度、召回率和 F1。现有标线训练样本覆盖单实线与单虚线。

`collect_semantic_sites.py` 可补采稀有要素。它在 Town15 里沿多段车道轨迹采集四路相机和 LiDAR，优先经过停止线、人行横道及双实线。轨迹的相对位移用作短程里程计，同帧绝对位姿只用于离线地图标注。它输出 `sites.json` 和各路段的同步传感器录制。不同划分之间保持至少 68 米的规划轨迹间距，验证与测试也与提供的历史录制隔离。

`train_bev_vectors.py --warm-start --spatial-augmentation` 可从已有矢量头继续训练。`--ground-detail` 训练一个增加相机近地投影和 LiDAR 局部几何特征的候选头。选型与置信阈值只使用验证数据。`evaluate_bev_vectors.py` 在预先圈定的测试路段上固定门槛比较检查点，记录实际轨迹间距及各线型的匹配数。

对 Town15 的第 6 轮矢量模型，可在 `export_bev_replay.py` 加上 `--stop-filter-config /data/bev-semantic-sites-v2/stop-line-filter.json` 复现回放中的停止线筛选。默认使用验证集选定的置信度门槛。`--stop-filter-mode temporal` 使用里程计对齐近期预测，供回放对照。筛选只用于当前导出的停止线，OpenDRIVE 仅供离线比对。

`train_traffic_vectors.py` 从原始环视图像训练稠密 BEV 矢量头，增加方向箭头、让行与停车字样、限速地面标记、停车位边界以及灯位和路牌位置。地面符号用轮廓表示，灯和路牌用位置表示。录制没有交通灯逐帧状态标签。可用 `--temporal` 对齐近期图像，并用 `--extra-validation` 给稀有要素增加与训练不重叠的验证路段。

`select_traffic_checkpoint.py` 根据验证结果将已有语义矢量头与新的图像矢量头保存到同一个检查点。可直接用 `export_bev_replay.py --checkpoint /data/bev-semantic-sites-v2/model-semantic-vectors-v4-selected/policy.pt` 导出组合模型，在 `evaluate_bev_vectors.py` 加 `--traffic-elements` 可检查全部类别。只有出现验证命中的新增类别才会进入组合模型。推理使用录制传感器，OpenDRIVE 用于训练标签与离线对照。

### 交通要素的可见性标注

`collect_traffic_supervision.py` 在独立的 CARLA 1.0 Town15 Docker 项目中，按指定路段记录同帧 RGB、深度、像素语义、车辆六自由度位姿与附近交通灯状态。选择相机和采样数量后，将新录制写入单独目录。`audit_traffic_supervision.py` 用同帧深度标出被遮挡的 OpenDRIVE 几何。深度用于核对遮挡，RGB 仍需确认各类漆面标记。试采中的像素语义检测到了灯和路牌，未产生道路标线标签。

### 联合训练 BEV、驾驶和地图矢量头

`train_joint_bev.py` 用行为克隆和地图向量损失共同更新相机编码器及相机／LiDAR 融合层。道路矢量头与交通要素头都接收共享时序 BEV 特征。训练报告记录仅由地图损失产生的编码器梯度、逐类地图指标和驾驶验证。可用 `--map-raster-weight` 加入空间占据监督，输出仍是连续矢量。分配给训练与验证的录制互相独立。用 `evaluate_bev_vectors.py --traffic-elements --tight-match-m 0.5` 对冻结模型同时报告 1.5 米与 0.5 米匹配结果。

CUDA 镜像由 `Dockerfile.bev-joint` 从本机已有 PyTorch/CUDA 镜像和 CARLA 客户端构建。CPU 训练可用现有 learner 镜像与 `--device cpu`。训练与回放推理读取录像，OpenDRIVE 仅用于离线标签和评估。

`Dockerfile.bev-dinov3` 提供 DINOv3 的训练和离线推理镜像。`train_joint_bev.py --dinov3-weights /data/pretrained/dinov3-vits16-timm/model.safetensors --dinov3-finetune-blocks 2` 将相机编码器换成 timm 发布的 DINOv3 ViT-S/16。四路相机共享权重。每张图以 384×216 输入，补齐到 384×224。第 6 和第 12 块的空间 token 经过轻量颈部融合后，根据标定投影到米制 BEV。交通要素头在 64×56 网格上融合共享 BEV 与原尺寸 RGB 的投影。检查点保存模型结构、权重和输入尺寸，回放与评估据此选择正确的相机尺寸。

从 DINOv3 检查点继续训练时，`--learn-camera-lift --learn-temporal-fusion` 启用跨相机注意力、LiDAR 引导的 BEV 查询和基于传感器的历史匹配。相机分支从图像学习与自车 BEV 的对应关系。里程计仅在训练前半程提供粗对齐候选，训练后半程、验证和默认推理均由传感器特征完成时序匹配。`--odometry-warmup-epochs 0` 可在同一结构上检验里程计候选对收敛的贡献。

在学习式 BEV 上设置 `--camera-only-epochs 4 --lidar-dropout .65 --odometry-warmup-epochs 0`，可先用相机训练四轮，再训练融合。第一阶段清零 LiDAR 输入及地图融合中读取 LiDAR 的初始权重，按相机输入验证并保存 `camera-only.pt`。后续每组观测以 65% 的概率同时遮蔽当前帧和历史帧的 LiDAR。融合阶段恢复全传感器验证，并在训练报告中记录两个阶段的实际遮蔽样本数。

`--depth-captures` 可用训练地点同帧采集的 CARLA RGB 和深度监督相机特征。辅助头在像素坐标预测对数深度，只监督近场拥有有效深度的区域，梯度进入生成 BEV 的共享图像特征。部署检查点只保存常规 BEV 与地图矢量头。标定参数有安装误差和随车身变化的偏差，若作为学习式融合的输入，应随可信度使用。基于标定得到的粗几何可用于诊断，地图矢量的验收使用独立的参考标注。

`--learn-calibration-hint` 将每路粗标定和图像特征输入一个残差模块，由矢量地图和驾驶任务监督学习参数修正及置信权重。单位视线方向只作为注意力键的附加特征，BEV 查询仍学习对应关系。训练时向相机位置、角度、视场和光心加入有界噪声，并随机去除部分或整组标定。同一对历史帧和当前帧使用一致的粗标定。评估时可加 `--calibration-stress`，在同样的帧上对比原始标定、偏置标定和缺失标定。

`--calibration-loss-weight` 给修正分支增加直接监督。注入扰动后保留对应的模拟器标定作为训练目标，按每个参数的扰动量程归一化误差，遮蔽的相机不计入损失。`--calibration-lr` 可为修正分支设置独立学习率。评估分别报告预先固定的偏置和独立随机扰动下的参数误差，再用同一匹配尺度验收矢量地图。

`train_marking_resolution_probe.py` 冻结 V8 的图像编码器，用相同的像素头比较 14×24 池化特征和 28×48 预池化特征。离线标注使用 Town15 道路轮廓、实际像素和深度或稀疏 LiDAR 筛查，不确定的局部区域忽略。`train_joint_bev.py --high-res-detail --freeze-image-backbone` 让 BEV 细节分支通过注意力读取 28×48 图像特征。停止线等矢量头使用细节特征，驾驶分支沿用共享 BEV。训练和验证的图像诊断与 209 帧独立几何测试分别报告。

联合训练更新相机编码器可训练层、融合与历史匹配层、地图矢量头及驾驶头。按场地划分训练、验证与六个独立测试地点。常见类别在四个验证地点选阈值，稀有类别可使用另行标记的补充选阈样本。补充样本可能已用于初始头的训练，独立测试点与其隔离。对旧 DINOv3 基线和新模型在相同测试帧上报告 0.5 米及 1.5 米的逐类匹配结果，同时用固定图像平移与滚转评估对像素扰动的敏感度。几何向量的离线得分、驾驶轨迹误差及闭环表现分别验收。

## 运行自动配送车

独立的运行编排使用 `compose.runtime.yaml`。启动后，系统会在 Town15 执行一次 `campus-pilot-v1` 配送，最后停车、保存任务报告并退出驾驶容器。

| 镜像 | 职责 |
|---|---|
| `carla-local:1.0-ubuntu24.04` | CARLA 1.0、Town15、车辆物理和仿真传感器 |
| `optimus-local:navigation-v1` | 读取四个 GNSS 锚点，发布目标、转向指令和路线进度 |
| `optimus-local:autonomy-v1` | 接收导航和仿真传感器，执行驾驶策略、控制、停车与状态上报 |
| `optimus-local:carla-bc` | 独立的数据采集、验证和离线训练 |

```bash
docker compose build collector
docker compose -f compose.runtime.yaml up --build --abort-on-container-exit --exit-code-from autonomy
```

驾驶时，可读取 [本机任务状态](http://127.0.0.1:8785/status)。完成后的报告写到 `data/runtime/`，文件名为任务 ID。CARLA RPC 和导航接口只在运行编排的 Docker 网络中使用。

本版策略由 CARLA `BehaviorAgent` 执行，导航服务提供任务路线和最新导航状态。导航超过 1 秒仿真时间未更新时，驾驶容器制动等待。系统模拟 GNSS、IMU、LiDAR 和碰撞传感器。无图形启动用于验证驾驶链路；四路 RGB 仍由下面的采集编排生成。正式的 BEV 策略会接入驾驶容器，当前数据训练的岭回归基线用于离线比较。

## 采集与检查

采集编排使用 CARLA 1.0 和 Ubuntu 24.04。服务器健康后，采集程序自行确认 Town15 和两端的 CARLA 版本。`routes/town15-campus.json` 包含出发、路口出口、配送接近点和终点四个稀疏 GNSS 锚点。采集结束后会释放本轮车辆和传感器，并恢复世界设置。

```bash
docker compose build collector
docker compose up -d carla
docker compose run --rm --no-deps collector
docker compose run --rm --no-deps collector check_dataset.py /data/town15-campus
docker compose run --rm --no-deps collector train_bc.py /data/town15-campus /data/bc-baseline
docker compose stop carla
```

默认数据集路径为 `data/town15-campus`。采集先写暂存目录，成功完成路线、停车且没有碰撞后才发布数据集。重新采集时传入新的输出目录，例如：

```bash
docker compose run --rm --no-deps collector collect.py \
  --route /routes/town15-campus.json --output /data/town15-campus-repeat
```

## 数据格式

| 内容 | 路径或字段 |
|---|---|
| 车辆、路线、传感器外参和采集结果 | `manifest.json` |
| 同帧传感器引用、时间戳、车辆状态、导航、局部里程计、GNSS 和 IMU | `samples.jsonl` |
| 四路环视 RGB 图像 | `front/`、`left/`、`right/`、`rear/`，480 × 270 JPEG |
| 车载激光雷达 | `lidar/`，每帧 `N × 4` 的 NumPy 数组，列为 `x, y, z, intensity` |
| 专家控制和实测未来轨迹监督 | `labels.jsonl`，用 `frame` 与输入配对 |
| 完整性检查与四路图像预览 | `validation.json` 和 `preview.jpg` |

世界以 20 Hz 固定步长运行，按 10 Hz 保存完整输入。采集器限制现实时间里的推进速度以减少相机积压。偶发的不完整帧整组丢弃并写入报告，缺帧超过 1% 或连续缺帧的片段不发布。专家输出的指令属于当前观测帧，执行于下一仿真步。未来轨迹使用以观测时刻自车为原点的坐标，`x` 朝前、`y` 朝右、`z` 朝上；片段边缘缺失的未来点标为无效。局部 `odom` 从该局起点初始化，通过车速和陀螺仪积分得到。GNSS 用于稀疏导航，训练基线读取的是导航指令和粗略目标距离。

内置 `BehaviorAgent` 为连接稀疏锚点，在内存中读取 CARLA 自带道路拓扑。数据集不包含 HD 地图、点云地图、密集车道中心线或全局真值位姿。停车目标是道路上的配送终点。本轮验证到点停车，专门的路缘停靠和让行场景留给后续采集。

`train_bc.py` 是一个可复现的离线行为克隆基线，用稀疏导航、四路 RGB、激光雷达网格、车辆状态和短时里程计拟合转向、油门和制动。它是数据链路的第一轮检查。评估在同一条路线的留出区间进行，完整 BEV 模型及其闭环表现需要后续训练与验证。
