# FaceHandVision 技术调研综述与架构论证（基于 635 项真实检索资料）

## 1. 调研规模与数据来源全景

为给本机（AMD Ryzen 7 7840HS / 16 线程 CPU、无独立 NVIDIA GPU）约 **1.5 小时训练预算**下的“实时人脸表情 + 手势识别交互系统”奠定扎实的学术与工程依据，本项目通过三大公开 API（GitHub REST Search API、arXiv Atom API、HuggingFace Hub REST API）进行系统化检索、去重与主题分类，共获取 **664 条原始记录，严格去重后保留 635 项有效资料**（超过 ≥300 篇要求的 2 倍以上）。

完整结构化清单见：[resources_catalog.md](literature/resources_catalog.md)、[resources_catalog.json](literature/resources_catalog.json)、[resources_catalog.csv](literature/resources_catalog.csv)，统计快照见 [literature_stats.json](literature/literature_stats.json)。

### 1.1 来源构成

| 数据源 | 条目数 | 占比 | 代表用途 |
| :--- | ---: | ---: | :--- |
| **GitHub 开源仓库** | 288 | 45.4% | SOTA 复现代码、MediaPipe 流水线、Grad-CAM 工具库、PySide6/OpenCV 实时应用 |
| **arXiv 学术论文** | 205 | 32.3% | 前沿表情/手势算法、软标签/不均衡损失、几何与视觉融合、多任务视觉研究 |
| **HuggingFace 数据集** | 76 | 12.0% | RAF-DB、FER2013、HaGRID-30k、ASL/手势基准数据集评估与获取 |
| **HuggingFace 预训练模型** | 66 | 10.4% | EfficientNetV2/B0、MobileNetV3、表情分类基准模型 |
| **总计（去重）** | **635** | **100.0%** | 全流程闭环支撑 |

### 1.2 六大主题覆盖分布

| 主题方向 | 条目数 | 核心关注点 |
| :--- | ---: | :--- |
| 人脸表情识别 (`facial_expression`) | 270 | 真实场景噪声、类不均衡、FACS 动作单元、软标签校准 |
| 手势与手部关键点识别 (`hand_gesture`) | 184 | HaGRID 大规模手势基准、MediaPipe 21 点 3D 骨架与几何特征 |
| 轻量化骨干与边缘推理 (`lightweight_backbone_edge`) | 58 | EfficientNet-B0/V2、MobileNetV3、ONNX Runtime CPU 加速 |
| 实时摄像头 GUI 与桌面封装 (`cv_gui_deployment`) | 56 | OpenCV + PySide6 深色工作台、跨模态视频流交互、PyInstaller 打包 |
| 可解释性可视化 (`xai_visualization_realtime`) | 47 | Grad-CAM / CAM 热力图实时叠加以验证模型关注区域 |
| 多任务视觉与情感计算融合 (`multitask_affective`) | 20 | 共享骨干网络、任务解耦适配器、人脸+手势联合表征 |

![文献与开源生态全景分析](figures/literature_overview.png)

从年份分布来看，检索到的有效资料从 2017 年持续增长至 **2025 年（128 项）与 2026 年（268 项）**，表明人脸表情与手势识别正快速向**真实场景鲁棒性、轻量化边缘实时推理、几何-视觉双模态融合以及可解释性交互**演进。

---

## 2. 人脸表情识别（FER）演进与关键设计决策

### 2.1 代表性开源工作与基准
在 GitHub 高星标项目中，[WuJie1010/Facial-Expression-Recognition.Pytorch](https://github.com/WuJie1010/Facial-Expression-Recognition.Pytorch)（1,976 ⭐）、[phamquiluan/ResidualMaskingNetwork](https://github.com/phamquiluan/ResidualMaskingNetwork)（520 ⭐）、[omarsayed7/Deep-Emotion](https://github.com/omarsayed7/Deep-Emotion)（286 ⭐）、[usef-kh/fer](https://github.com/usef-kh/fer)（111 ⭐）以及 [LetheSec/Fer2013-Facial-Emotion-Recognition-Pytorch](https://github.com/LetheSec/Fer2013-Facial-Emotion-Recognition-Pytorch)（106 ⭐）奠定了基于 CNN/注意力机制的经典基线，但**单一使用 FER2013（48×48 灰度低清图）的上限长期卡在 73%~74%**，且在真人彩色摄像头下域偏移明显。

### 2.2 2026 最新研究启示
1. **标签模糊性与软标签/平滑正则**：`SoftFER`（[arXiv:2612.04568](https://arxiv.org/abs/2612.04568)）与 `RACR`（[arXiv:2612.07072](https://arxiv.org/abs/2612.07072)）指出，人类表情天然存在复合情绪与标注分歧，硬标签 one-hot 交叉熵极易导致过拟合与过度自信。因此本项目采用 **Label Smoothing（`0.08`）+ Mixup（`α=0.20`）+ EMA 权重平均**来提升校准度与泛化稳定性。
2. **少数类召回坍塌与局部肌肉线索**：`AU-MambaFER`（[arXiv:2612.20571](https://arxiv.org/abs/2612.20571)）与 `SRE-FER`（[arXiv:2608.08702](https://arxiv.org/abs/2608.08702)）强调 Disgust（厌恶）、Fear（恐惧）在真实数据集中占比极低，容易被 Happy/Neutral 吞没。本项目在工程上采取双管齐下的缓解策略：
   - **主验证/测试严格使用真实 RGB 的 RAF-DB 官方基准**（官方测试集 3,068 张零污染留出）；
   - **训练集引入 FER2013 少数类补充采样**（以 `sample_weight=1.0` 辅助 `raf_db` `sample_weight=2.0`），并叠加温和逆平方根类别权重（截断至 `[0.65, 2.3]`）。
3. **光照/分辨率域偏移与对齐裁剪**：`Input-Space vs Feature-Level Conditioning`（[arXiv:2611.19754](https://arxiv.org/abs/2611.19754)）与 `STAR-FER`（[arXiv:2610.41310](https://arxiv.org/abs/2610.41310)）验证了实时摄像头输入与训练图一致的裁剪对齐对精度至关重要。因此运行时使用 MediaPipe `FaceLandmarker`（478 点）提取带 15% 边距的方形人脸 ROI，配合随机亮度/对比度/色相抖动与随机擦除增强。
4. **隐私友好与轻量几何表达趋势**：[arXiv:2611.10097](https://arxiv.org/abs/2611.10097) 探讨了基于 478 关键点的轻量化隐私保护管道，验证了全本地离线推理的重要价值。

---

## 3. 手势与手部关键点识别演进与双模态融合

### 3.1 代表性数据集与开源生态
- **HaGRID 生态**：[hukenovs/hagrid](https://github.com/hukenovs/hagrid)（1,114 ⭐）是当前最贴近真实摄像头场景的开源手势数据集（复杂室内外背景、多肤色、多光照、自然手型），在 HuggingFace 上的下采样版本 [cj-mills/hagrid-sample-30k-384p](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p)（9,340 次下载）提供了 31,833 张高质量标注样本及 `user_id` 元信息。
- **关键点 MLP 路线**：[Kazuhito00/hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe)（782 ⭐）及 [kinivi/tello-gesture-control](https://github.com/kinivi/tello-gesture-control)（345 ⭐）证明了“MediaPipe 21 关键点 → 归一化几何向量 → 轻量 MLP”具备**极低延迟（<0.5 ms）与高光照不变性**。

### 3.2 为什么采用“RGB 视觉 CNN + 91-D 几何关键点 MLP”双模态融合？
- **纯 RGB CNN 的优势与短板**：在轻微关键点检测抖动或部分遮挡下仍能依靠轮廓纹理判断，但对复杂背景与旋转角度更敏感；
- **纯关键点 MLP 的优势与短板**：对背景、肤色、光照完全免疫，但依赖 MediaPipe 检测到完整的 21 个点（在握拳侧面、快速运动模糊时偶尔失检或关键点漂移）；
- **本项目融合方案**：
  - 使用与训练严格一致的 **25% 方形扩展手部裁剪**（`BORDER_REPLICATE` 补边）送入 `FaceHandNet` 的手势分支；
  - 同步提取 **91 维归一化几何特征**（63 维腕部平移+掌长缩放+左右手镜像归一化的 3D 坐标 + 15 维指尖/掌心距离 + 12 维指节弯曲/拇指展开余弦角 + 1 维左右手标志），送入 3 层残差 `GestureLandmarkMLP`；
  - 支持运行时可切换 **融合（默认 0.55 CNN + 0.45 MLP）/ 仅视觉 CNN / 仅关键点 MLP**，并严格采用 **HaGRID `user_id` 用户级互斥切分（80% / 10% / 10%）** 防止同一用户泄露到测试集。

---

## 4. 系统架构与 ~1.5 小时 CPU 训练方案论证

### 4.1 多任务骨干网络：`FaceHandNet`
借鉴 [lxq1000/SwinFace](https://github.com/lxq1000/SwinFace)（145 ⭐）等共享表征多任务思想，以及 HuggingFace 下载量最高的轻量化骨干家族 `timm/efficientnet_b0.ra_in1k`（669K+ 次下载）与 `mobilenetv3_large_100.ra_in1k`，本项目设计了专为 **CPU 训练与实时 Grad-CAM** 优化的 `FaceHandNet`：

1. **共享骨干**：`EfficientNet-B0`（ImageNet 预训练，160×160 RGB 输入输出 `[B, 1280, 5, 5]` 空间特征图），兼顾精度与本机 Ryzen 7840HS CPU 吞吐。
2. **任务解耦 SE 适配器（`TaskSEAdapter`）**：在共享特征图后分别设立表情与手势两条独立通道注意力分支（Squeeze-and-Excitation + `1×1 Conv(1280→384) + BN + SiLU`），减少表情微纹理与手势宏观几何之间的负迁移。
3. **零反传精确实时 Grad-CAM / CAM 设计**：参考 [utkuozbulak/pytorch-cnn-visualizations](https://github.com/utkuozbulak/pytorch-cnn-visualizations)（8,237 ⭐）与 [kazuto1011/grad-cam-pytorch](https://github.com/kazuto1011/grad-cam-pytorch)（804 ⭐），将 `1×1 Conv` 空间特征图直接送入 `GAP → Dropout → Linear FC`。由于 `FC` 紧跟全局平均池化，对类别 `c` 的精确类激活图满足：
   $$\mathrm{CAM}_c(h, w) = \mathrm{ReLU}\!\left(\sum_{k=1}^{384} W_{c,k} \cdot S_k(h, w)\right)$$
   该公式无需在推理端执行反向传播，可直接从 ONNX 导出的空间特征张量与静态权重矩阵在 **< 0.1 ms 内用纯 NumPy 计算**，实现真正流畅的实时摄像头热力图叠加。

![FaceHandVision 系统架构图](figures/system_architecture.png)

### 4.2 三阶段硬件自适应 ~1.5 小时训练策略
针对本机无独立 CUDA GPU 的特点，训练脚本 `src/training/train_multitask.py` 在正式训练前先对 `(8, 12, 16)` 线程数与 `FP32 / BF16 autocast` 进行实测吞吐基准校准，自动反推对应 **~86 分钟** 的最佳 epoch 数并执行三阶段学习率调度（另加 ~3–4 分钟 `GestureLandmarkMLP` 残差网络训练，合计约 **90 分钟 / 1.5 小时**）：
- **Stage 1（头预热，约 12% Epochs）**：冻结早期卷积层，仅解冻最后 2 个 MBConv 阶段与双任务头，快速对齐新分类头（`lr: 1.5e-3 → 6e-4`）。
- **Stage 2（全量联合微调，约 68% Epochs）**：解冻全部参数，启用 Mixup（`α=0.20`）与强增强（随机裁剪/旋转/颜色抖动/擦除），同步维护 **EMA（`decay=0.995`）** 影子模型（`lr: 4.2e-4 → 5.5e-5`）。
- **Stage 3（低增强精调，约 20% Epochs）**：关闭 Mixup 与强擦除，在贴近真实摄像头分布的数据上余弦退火收敛（`lr: 5.5e-5 → 2.0e-6`）。

---

## 5. 实时可视化交互与独立桌面封装

结合调研中 `cv_gui_deployment` 类别的工程实践（OpenCV + ONNX Runtime + PySide6 + PyInstaller），本应用设计了以下核心交互能力：
1. **现代深色工作台 UI**：基于 `PySide6`（Qt6），内嵌提取后的完整中文+ASCII 字体 `NotoSansCJKSC-Medium.otf`，彻底避免中文方块乱码。
2. **多源输入与实时叠加**：支持 `/dev/video0` 实时摄像头（含镜像切换）、本地图片/视频文件分析，支持开关人脸 478 点轮廓网格、手部 21 点彩色骨架与主画面实时 Grad-CAM 热力图。
3. **四大交互标签页**：
   - **实时分析**：表情/手势双主卡片、ROI 热力图并排预览、CNN vs MLP 融合诊断、7 表情 & Top-8 手势动态概率条；
   - **趋势统计**：20 秒滚动置信度双曲线、会话主导情绪/手势统计、一键导出 JSON/CSV 报告；
   - **交互控制**：融合模式切换、置信度阈值与 EMA 滤波滑块、手势长按指令（比耶抓拍 / OK 切换热力图 / 张掌暂停 / 点赞标记）；
   - **模型看板**：内嵌本机实际训练收敛曲线、混淆矩阵与测试集指标。
4. **完全自包含封装**：使用 `PyInstaller onedir` 模式打包为独立桌面应用 `packaging/dist/FaceHandVision/FaceHandVision`，剔除 `torch`/`timm`/`datasets` 等仅训练依赖，运行时仅依赖轻量 `onnxruntime` + `mediapipe` + `PySide6`，且所有缓存、模型、字体与输出文件均严格限定在项目目录内部。
