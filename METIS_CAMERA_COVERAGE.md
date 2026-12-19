# 量产车的相机共视范围

[量产配置与来源](http://127.0.0.1:32789/?tab=vehicles) · [Town15 车架覆盖与标定](http://127.0.0.1:32789/?tab=calibration)

下列 24 项包括量产车型配置和跨车型系统，覆盖中、美、欧、日、韩厂商。每行限定为所链接的版本。车型年款、市场和选装包会改变硬件。公开资料不足以覆盖所有量产车，也不足以按同一口径计算各车的真实路面重叠率。

## 哪些证据能判断重叠

- 立体测距在共同视野内工作。同一方向多焦段、相邻方向部分重叠、周向拼接是三种不同问题。[斯巴鲁 Crosstrek](https://www.subaru.co.jp/pdf/news-en/en2022_0915_2_2022-09-14-174238.pdf#page=4)的前向广角单目补充双目视野，不能据此推算车身侧面的重叠。
- [Mobileye 的传感器列表](https://ir.mobileye.com/static-files/245c9e7c-db18-443e-ba65-3613ad260873#page=18)和[奔驰的系统说明](https://group.mercedes-benz.com/dokumente/investoren/praesentationen/mercedes-benz-ir-equityroadshowpresentation-fy-2023.pdf#page=80)都把行车摄像头和近距环视分列。即使同车共用计算平台，也应分组审查有效像素、标定来源和时间同步。
- [TI 的参考设计](https://www.ti.com/jp/lit/wp/spry270a/spry270a.pdf#page=4)明确在相邻相机的交集内处理拼接。[沃尔沃的手册](https://www.volvocars.com/us/support/car/xc90/16w46/article/3ba5e843aab4cfe4c0a801e8008db80c/2a308afecd535c03c0a80151455290d2/bbeceac0df01e1f5c0a801513c14a1f7/)则明确指出盲区。展示周向图像无法证明每块地面都有两路观测。

只有已知有效水平视场、安装朝向并设定观察距离，角度比较才有物理意义。以下只作远处的方向示例，假设相邻光轴夹角 90°，光心平移可忽略，标称视场均为水平有效角。两个等角度视锥的相邻交集宽度在此例为 max(0, 视场角 − 90°)。105°、180° 和 195° 对应 15°、90°、105°。厂商表中的开角不一定指有效水平视场，鱼眼还需专门的畸变和裁切模型。这些推算不能换算为车型的地面重叠百分比。

## 车型资料

| 证据 | 车型或系统 | 公开配置 | 可以判断到哪里 | 来源 |
| --- | --- | --- | --- | --- |
| 角度 | 极氪 001 · SuperVision | 平台前向主摄 120°、窄角 28°，前后向角部各两路 100°，后向 60°，另有四路 195° 近距环视。 | 同向前摄可共享远处目标。195° 属于近距镜头，不能套到角部行车相机。具体车辆的镜头版本仍需核实。 | [装车公告](https://ir.mobileye.com/news-releases/news-release-details/mobileye-supervisiontm-pilot-functions-added-110000-zeekr) [传感器表](https://ir.mobileye.com/static-files/245c9e7c-db18-443e-ba65-3613ad260873#page=18) |
| 角度 | 奔驰 S 级 / EQS · DRIVE PILOT | 2023 财年资料列出前向立体相机 70°、后向相机 50°，泊车包四路各 180°。 | 立体测距需要前向共视。泊车与行车镜头分工不同，资料未给出有效地面交集。 | [厂商资料](https://group.mercedes-benz.com/dokumente/investoren/praesentationen/mercedes-benz-ir-equityroadshowpresentation-fy-2023.pdf#page=80) |
| 盲区 | 沃尔沃 XC90 · PAC | 格栅、后牌照上方、两侧后视镜各一路。 | 车主手册明确标出了相机视野之间的盲区。四画面合成后仍可能有物体看不见。 | [安装位置](https://www.volvocars.com/uk/support/car/xc90/21w22/article/3ecaabd4c7ea7793c0a81f6f0b7a9421_1d8dded48c2446fbc0a8cc7248022308_4b48936ac7ee3f2cc0a81f6f1d2bd796_3305be548e537218c0a801517a9cf4d3/) [盲区说明](https://www.volvocars.com/us/support/car/xc90/16w46/article/3ba5e843aab4cfe4c0a801e8008db80c/2a308afecd535c03c0a80151455290d2/bbeceac0df01e1f5c0a801513c14a1f7/) |
| 前视 | 斯巴鲁 Crosstrek · 日规 EyeSight | 新双目单元搭配一台前向广角单目相机。 | 双目在共同视野内测距，广角扩展低速侧前方识别。不能外推车身四角重叠。 | [斯巴鲁](https://www.subaru.co.jp/pdf/news-en/en2022_0915_2_2022-09-14-174238.pdf#page=4) |
| 前视 | 小鹏 G9 · 首发 XPILOT 4.0 方案 | 前向 800 万像素双目，另有 290 万像素侧向相机。 | 双目依赖前方共同视野，前侧交界位置没有完整参数。 | [小鹏](https://www.xpeng.com/news/017f633f682a7f4f58e62c9e206e0151) |
| 前视 | 比亚迪 秦 L DM-i 智驾版 / 夏 | 天神之眼 C 使用前视三目及 5R12V 配置。 | 三个前向镜头不能用来推算四角处同时可见的路面。 | [架构](https://www.news.cn/auto/20250211/08aa3e356c8340d19badebae13c0c138/c.html) [车型](https://www.news.cn/auto/20250221/a5aa825e36f14bdfadbac61070943f69/c.html) |
| 前视 | 宝马 3 系 Touring · 2019 选装 | Driving Assistant Professional 提供前视三焦相机。 | 多焦段服务于不同距离，无法据此判断与侧相机的重叠。 | [宝马](https://www.press.bmwgroup.com/global/article/attachment/T0296372DE/437573#page=29) |
| 布局 | 特斯拉 Model Y · 美版手册所示 | 风挡上方两路、门柱两路、前翼子板两路，前保险杠和后牌照上方各一路。 | 有多路前向与侧向视角。不同年份配置有差异，手册未量化相交区域。 | [车主手册](https://www.tesla.com/ownersmanual/modely/en_us/GUID-682FF4A7-D083-4C95-925A-5EE3752F4865.html) |
| 布局 | 问界 M9 纯电 · 2024 手册 | 手册分别标注前视、侧视、后视和全景环视相机。 | 侧视与环视需分开核对，不能把所有图像当作相同朝向和焦距。 | [车主手册](https://aito.auto/dam/content/dam/aito/cn/service/pdf/m9ev-product-manual-20240611.pdf#page=134) |
| 布局 | 极星 4 · 阿联酋版 | 驾驶辅助列出 11 台外部相机。环视画面使用前后及两个后视镜相机。 | 明确了四路环视来源，没有逐镜头视场和标定。 | [极星](https://www.polestar.com/en-ae/polestar-4/safety/) |
| 布局 | 小米 SU7 · 首发参数表 | 表列三个版本均有 11 个车外摄像头。 | 数量明确，表中未给出每一路的有效水平视场和安装姿态。 | [小米](https://s1.xiaomiev.com/activity-outer-assets/0328/env/SU7%E5%8F%82%E6%95%B0%E9%85%8D%E7%BD%AE%E8%A1%A8328.pdf#page=6) |
| 布局 | 蔚来 ET7 · 首发 Aquila | 发布资料列出 11 台 800 万像素高清相机，并有 LiDAR 与雷达。 | 像素数和相机数无法确定车外地面共视面积。 | [蔚来](https://ir.nio.com/static-files/a69d7cd0-ef1e-43bf-a395-1e39f9c68a91#page=7) |
| 布局 | 理想 L9 · 首发 AD Max | 6 台 800 万和 5 台 200 万像素相机，另含前向 LiDAR 等传感器。 | 整套传感器的周向检测能力无法折算为双相机共视比例。 | [理想](https://ir.lixiang.com/static-files/14e38a9f-8f95-429f-b385-f0696b69620f#page=3) |
| 布局 | 日产 ProPILOT 2.0 | 技术报告列出七台相机与五个雷达，给出传感器布局示意。 | 示意图可供检查方向，缺少逐像素有效范围和精确位姿。 | [日产技术报告](https://www2.nissan-global.com/EN/TECHNICALREVIEW/pdf/topic/NISSAN_TECHINICAL_REVIEW_87_En_SP1.pdf#page=5) |
| 布局 | 本田第十一代雅阁 · SENSING 360 | 前方感知相机水平视场约 100°，前中与四角共五个毫米波雷达。 | 周向感知包含雷达。单从这套描述无法认定环车存在相机间重叠。 | [本田技术](https://global.honda/en/tech/serial/ACCORD_50th_part03/?from=ACCORD_50th_part02) |
| 布局 | Lucid Air · DreamDrive Pro | 厂商列出的套件包括 14 台相机、1 台 LiDAR、5 个雷达和 12 个超声波传感器。 | 套件总数不等于可同时参与车外建图的路数。 | [Lucid](https://ir.lucidmotors.com/news-releases/news-release-details/lucid-announces-integration-its-proprietary-dreamdrive-pro) |
| 环视 | 本田 Multi-View Camera System | 车头、车尾、左右后视镜共四路。前方广角显示约 180°。 | 前方显示范围无法代表其余镜头的水平视场。 | [本田技术](https://global.honda/en/tech/Multi-View_Camera_System_MVCS/) |
| 环视 | 日产 Intelligent Around View Monitor | 四路广角合成俯视图，部分版本支持前方 180° 画面。 | 只公开前方显示角，无法推算四路地面交集。 | [日产技术](https://www.nissan-global.com/EN/INNOVATION/TECHNOLOGY/ARCHIVE/IAVM/) |
| 环视 | 丰田 RAV4 · 2016 款 Bird’s Eye View | 车头、两侧后视镜和车尾四路画面。 | 公开了安装区域，未提供完整光学参数。 | [丰田](https://pressroom.toyota.com/2015-nyias-toyota-rav4-hybrid-reveal-release/) |
| 环视 | 现代 IONIQ 5 N · SVM | 一台前广角、两台外后视镜下方侧广角和一台后广角。 | 位置和数量明确，交界处共视面积未知。 | [用户手册](https://dmassets.hyundai.com/is/content/hyundaiautoever/IONIQ_5N_MY25pdf#page=442) |
| 环视 | 大众 Golf · Area View | 四台相机合成车辆周围的画面。 | 拼接方式不能给出未裁切前的共视范围。 | [大众](https://www.volkswagen-newsroom.com/en/the-new-golf-world-premiere-18074/the-new-assist-systems-18078) |
| 环视 | 福特 F-150 · 2019 选装环视 | 四台相机组成低速前进与倒车使用的俯视画面。 | 无法由泊车画面推断高速行车相机的共视。 | [福特](https://www.ford.com/cmslibs/content/dam/brand_ford/en_us/brand/resources/general/pdf/brochures/19_F150_Accessiblity_full.pdf#page=12) |
| 环视 | 雪佛兰 HD Surround Vision | 车辆后方、车头格栅或标志处以及左右后视镜共四路。 | 四路合成俯视图。资料未给出相邻镜头的交集。 | [雪佛兰](https://www.chevrolet.com/support/vehicle/driving-safety/mirrors-and-cameras/surround-vision) |
| 环视 | 马自达 CX-5 · 美版 2026 | 用户手册列出两侧镜位相机、前格栅区域相机和后相机。 | 车身安装示意未标注地面交叠尺度。 | [用户手册](https://www.mazdausa.com/siteassets/global-resources/vehicle-resources/owner-manuals/2026/cx-5/2026-cx-5-owners-manual.pdf) |

## 对本项目的含义

[覆盖计算](src/metis_camera_coverage.py)只使用 Town15 已有的内外参和 256 × 256 个核心格中心，取车体 z = 0、高于投影深度阈值且落在图像边界内的视锥。单格前后约 14.06 厘米，横向 12.5 厘米。地面按车体原点计算半径，不剔除车体下方。统计不包含高出地面的物体，也未做遮挡检测。

| 投影条件 | 无覆盖 | 单路 | 多路 |
| --- | ---: | ---: | ---: |
| 105° 录制参数 | 7.97% | 86.41% | 5.62% |
| 105°，仅半径 8 米内 | 45.66% | 54.34% | 0.00% |
| 90° 模拟 | 17.18% | 82.82% | 0.00% |
| 80° 模拟 | 27.28% | 72.72% | 0.00% |

### 历史共视机会

[跨帧统计](src/metis_camera_history.py)以录制的 105° 车架为准，时间容差 25 毫秒。43 段 9,598 帧中，9,168 帧可在同一段内同时回看三个时距。用轮速和陀螺仪恢复相对运动，按平地投影到历史相机。前三项覆盖率以当帧仅一路可投影的格为分母，同相机和其他相机可能同时覆盖。最后一项的分母是当帧四路都投不到的格。统计包含车体下方，未剔除遮挡或动态物体。

| 区域 | 回看 | 平均平移 | 同相机 | 其他相机 | 仅其他相机 | 当帧盲区有历史 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 核心区 | 0.1 s | 0.38 m | 99.47% | 1.13% | 0.11% | 4.87% |
| 核心区 | 0.5 s | 1.89 m | 96.29% | 6.36% | 2.05% | 18.76% |
| 核心区 | 1 s | 3.76 m | 90.23% | 13.81% | 6.57% | 35.54% |
| 8 m 以内 | 0.1 s | 0.38 m | 95.57% | 0.74% | 0.69% | 4.87% |
| 8 m 以内 | 0.5 s | 1.89 m | 79.61% | 6.92% | 6.40% | 18.76% |
| 8 m 以内 | 1 s | 3.76 m | 69.27% | 16.03% | 14.44% | 35.54% |

核心区距离车体原点 8 米以外的格都在至少一路当前相机的几何范围内，所以表中两个区域的最后一项相同。回看 1 秒，近处有 14.44% 的单路格只在其他相机的历史中有理论对应。该数值衡量几何可投影性，未判定纹理相似、运动一致或模型是否实际选中。

同一帧多视图几何可以约束共视区域。其余区域需要用单相机与 LiDAR 的对应、不同时间的重复观测和里程计建立联系。近处无遮挡与有足够特征是两件事。建议按相机分别记录旋转、位移、内参与时间偏移的残差，在有足够运动和静态结构的时间段输出建议，并报告哪些分量缺少约束。保留原始车架参数供复核。

本次只比较公开配置并诊断现有模型。未采集其他车辆的数据，未将模拟视场当作新训练样本，未回写标定。
