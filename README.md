# FaceHandVision Studio

**实时多目标人脸跟踪、表情识别与手势识别多任务视觉分析系统**  
*Real-time Multi-Face Tracking, Facial Expression & Hand Gesture Recognition Studio*

[![Python](https://img.shields.io/badge/Python-3.10--3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6%20(Qt6)-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/MCKCZY/FaceHandVision?label=Windows%20Portable)](https://github.com/MCKCZY/FaceHandVision/releases)

FaceHandVision Studio 是一个端到端自包含的桌面端计算机视觉项目，融合 **EfficientNet-B0 多任务共享骨干**、**91 维归一化手部关键点 MLP**、**8 维 Kalman 多目标人脸跟踪器**、**零反传实时 Grad-CAM 热力图** 与 **PySide6 深色分析工作台**。支持在普通 CPU 笔记本上以 `1280×720 MJPG` 高帧率流畅运行，并提供 Linux 独立封装与 Windows x64 绿色便携版。

---

## 界面预览 / Preview

<p align="center">
  <img src="docs/figures/app_preview.png" alt="FaceHandVision Studio GUI Preview" width="92%" />
</p>

## 系统架构 / Architecture

<p align="center">
  <img src="docs/figures/system_architecture.png" alt="FaceHandVision System Architecture" width="92%" />
</p>

---

## 核心特性 / Key Features

- **多任务双模态视觉引擎**：
  - `FaceHandNet`（`5,821,904` 参数）：共享 `EfficientNet-B0` 骨干 + 双任务通道注意力适配器 `TaskSEAdapter` + **零反传精确实时 CAM 头**（7 类人脸表情 + 13 类手势）。
  - `GestureLandmarkMLP`（`356,547` 参数）：基于 MediaPipe 21 关键点提取的 **91 维归一化几何特征**残差网络，与 CNN 概率动态融合（支持融合 / 仅 CNN / 仅 MLP 三模式实时切换）。
- **多目标人脸跟踪与智能云台跟随**：
  - **8 维 Kalman 滤波多目标追踪**（支持最多 12 帧遮挡惯性预测并保持 ID）、IoU + 中心距离 + 48-D HSV 外观关联。
  - **3D 头部姿态估计**（PnP 求解 `Yaw / Pitch / Roll` 与鼻尖朝向箭头）、运动轨迹尾迹、停留时长与移动速度统计。
  - **鼠标点击锁定目标**、Center-Stage **智能云台平滑跟随** 与右下角全景雷达小窗（PiP Minimap）。
- **高性能多线程推理与零拷贝渲染**：
  - `CameraCaptureThread`（V4L2 `MJPG` + `CAP_PROP_BUFFERSIZE=1`）与 `InferenceWorkerThread` 完全解耦，零陈旧帧堆积。
  - 并行 `ThreadPoolExecutor(2)` 运行 MediaPipe Face + Hand `VIDEO` 时序模式，单次**批处理 ONNX**（`B = n_faces + n_hands`）前向推理。
  - 原生 `QImage.Format_BGR888` 零拷贝 `QPainter` 矢量叠加渲染。
- **镜像模式解剖学左右手精准校准**：
  - 针对 MediaPipe Tasks `HandLandmarker` 在水平翻转镜像帧上左右手标签反转的问题，在推理管线中原子记录每帧 `is_mirrored` 状态：**特征归一化继续使用图像空间原始标签**（保证 91-D MLP 精度不降），**仅交换展示用解剖学左右手标签**，切换镜像时在推理线程安全重置时序追踪器（20 张真实 HaGRID 图像双向实测：镜像关/开左右手与真值、MLP Top-1 与融合 Top-1 全部 **20/20** 一致）。
- **交互分析与手势指令**：
  - 实时 7 表情 & Top-8 手势动态概率条、ROI 与主画面 Grad-CAM 热力图、20 秒置信度趋势曲线、会话统计及 JSON/CSV 报告导出。
  - **手势长按指令（1.2s 触发）**：`✌️` 自动抓拍 / `👌` 切换热力图 / `🖐️` 暂停恢复 / `👍` 记录精彩时刻。
  - **快捷键**：`Space` 暂停/恢复、`F` 智能跟随、`G` 热力图、`T` 轨迹尾迹、`M` 镜像、`S` 高清矢量抓拍、`Esc` 解除目标锁定。
- **635 项真实文献与开源资料调研**：
  - GitHub 开源仓库 **288** 项、arXiv 论文 **205** 篇、HuggingFace 数据集 **76** 个、预训练模型 **66** 个。
  - 详见 [docs/research_summary.md](docs/research_summary.md) 与 [docs/literature/resources_catalog.md](docs/literature/resources_catalog.md)。

---

## 实验评估与性能基准 / Benchmarks

### 独立留出测试集指标

训练硬件：AMD Ryzen 7 7840HS CPU（`threads=8, bf16=True`），总训练耗时 **`87.16` 分钟（≈ 1.45 小时）**。

| 任务 / 分支 | 测试集 | 样本数 | Accuracy | Macro-F1 | ONNX 最大误差 | CPU 单帧延迟 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **人脸表情（7 类）** | RAF-DB 官方测试集（纯真实 RGB） | 3,068 | **81.78%** | **73.43%** | `1.63e-05` | **3.36 ms** |
| **手势识别（仅 CNN）** | HaGRID-30k 用户级互斥测试集 | 2,644 | 98.64% | 98.67% | `1.63e-05` | 3.36 ms |
| **手势识别（仅 MLP）** | HaGRID-30k（MediaPipe 检出子集） | 1,960 | 93.83% | 93.48% | `6.56e-07` | **0.035 ms** |
| **手势识别（双模态融合）** | HaGRID-30k（`0.55 CNN + 0.45 MLP`） | 2,644 | **98.83%** | **98.83%** | — | **~3.4 ms** |

<p align="center">
  <img src="models/training_runs/training_curves.png" alt="Training Curves" width="49%" />
  <img src="models/training_runs/confusion_matrices.png" alt="Confusion Matrices" width="49%" />
</p>

### Linux 实时管线深度优化前后对比

| 对比维度 | 优化前 | **深度优化后** | 提升幅度 |
| :--- | :---: | :---: | :---: |
| 摄像头采集格式 | `640×480 YUYV @ 20 FPS` | **`1280×720 MJPG @ 30 FPS`** | **3× 像素面积** |
| 单帧总耗时（实测） | `67.88 ms` | **`28.00 ms`**（检测 `20.41` + 追踪 `1.02` + ONNX `6.57`） | **2.42× 提速** |
| 理论管线 / 端到端帧率 | `14.7 FPS` | **`35.7 FPS` / `26.2 FPS`（720p）** | **+78% ~ +143%** |
| 渲染与线程架构 | 单线程 `QTimer` + 串行 `IMAGE` | **双线程采集/推理 + 并行 `VIDEO` + 批处理 ONNX + 零拷贝 `QPainter`** | **流畅无卡顿** |

*(注：启用镜像左右手校准及打包后再次实测 `1280×720 MJPG` 30 帧平均耗时 `36.46 ms`，管线吞吐 `27.4 FPS`。)*

---

## 快速开始 / Quick Start

### 方式 1：Windows 绿色便携版（免安装 Python，解压即用）

前往 [**GitHub Releases**](https://github.com/MCKCZY/FaceHandVision/releases) 下载 `FaceHandVision-Windows-x64-Portable.zip`（274.6 MB）：
1. 完整解压到任意目录（支持中文路径）。
2. 双击 `启动FaceHandVision.vbs` 静默启动（或 `启动FaceHandVision_日志模式.bat` 排查问题）。
3. 无摄像头时可使用 `离线演示模式.bat` 或 `摄像头自检.bat`。

> 提示：当前 `v1.0.0-win64` Release 构建于镜像左右手修复之前，如需要最新修复可直接从本仓库源码运行或使用 `./scripts/run_build_windows.sh` 重新构建。

### 方式 2：从源码快速运行（使用仓库自带的 ONNX 模型）

```bash
git clone https://github.com/MCKCZY/FaceHandVision.git
cd FaceHandVision

# 1. 创建隔离虚拟环境并安装依赖
./scripts/setup_env.sh

# 2. 下载官方 MediaPipe 任务模型 (.task) 与中文字体至 data/assets/
./env/venv/bin/python -m src.data.download_assets

# 3. 启动实时桌面应用
./env/venv/bin/python -m src.app.main
```

### 方式 3：打包独立桌面应用

```bash
# Linux (PyInstaller onedir -> packaging/dist/FaceHandVision/)
./scripts/run_package.sh
./scripts/launch_app.sh

# Linux 摄像头采集与帧率自检
./scripts/launch_app.sh --camera-check 0

# Windows 便携版交叉构建（在 Linux 主机上）
./scripts/run_build_windows.sh
```

### 方式 4：从头复现调研、数据准备与 ~1.5h 训练

```bash
./scripts/run_collect_literature.sh   # 采集 >=330 项文献并生成调研图表
./scripts/run_prepare_data.sh         # 下载并预处理 RAF-DB、FER2013、HaGRID-30k
./scripts/run_train.sh 86             # CPU 校准训练 + 评估 + 导出 ONNX
./scripts/run_package.sh              # 打包桌面应用
```

---

## 目录结构 / Repository Structure

```text
FaceHandVision/
├── LICENSE                      # MIT 开源协议
├── README.md                    # 项目说明文档
├── requirements.txt             # Python 依赖清单
├── docs/                        # 文献调研报告、635 项目录与架构/预览图
│   ├── research_summary.md
│   ├── literature/              # resources_catalog.{json,csv,md}, literature_stats.json
│   └── figures/                 # app_preview.png, system_architecture.png, literature_overview.png
├── models/
│   ├── exported/                # 预训练 ONNX 模型、CAM 权重与 metadata.json
│   └── training_runs/           # 训练日志、评估指标与曲线/混淆矩阵/Grad-CAM 图表
├── packaging/
│   ├── FaceHandVision.spec      # Linux PyInstaller 构建配置
│   └── windows/                 # Windows 打包脚本、spec 与运行时依赖清单
├── scripts/                     # 环境配置、调研、数据、训练、打包与启动脚本
└── src/
    ├── common/                  # 路径隔离、标签定义、摄像头与图像 IO
    ├── research/                # 文献采集与可视化分析脚本
    ├── data/                    # 资源下载与数据集预处理（含 91-D 关键点提取）
    ├── training/                # FaceHandNet、GestureLandmarkMLP、训练评估与 ONNX 导出
    ├── inference/               # 并行 MediaPipe 检测、Kalman 多目标跟踪与批处理 ONNX 引擎
    └── app/                     # PySide6 深色工作台、零拷贝画布、双线程采集与推理
```

> 说明：项目默认将虚拟环境（`env/`）、缓存（`cache/`）、原始与处理后数据集（`data/raw/`、`data/processed/`、`data/assets/`）、大体积 PyTorch 检查点（`models/checkpoints/`）以及构建产物/压缩包排除在 Git 仓库之外，保持仓库精简整洁。

---

## 开源协议与致谢 / License & Acknowledgements

- 本项目源代码与文档基于 [**MIT License**](LICENSE) 开源。
- 本项目使用或参考了以下公开数据集与开源组件（请遵循各自原始协议）：
  - **RAF-DB**（Real-world Affective Faces Database）
  - **FER2013**（Facial Expression Recognition 2013）
  - **HaGRID**（HAnd Gesture Recognition Image Dataset）
  - **Google MediaPipe Tasks**（`face_landmarker.task` & `hand_landmarker.task`）
  - **PyTorch / timm (`efficientnet_b0`) / ONNX Runtime / PySide6 / OpenCV**
  - **Noto Sans CJK SC** 字体
