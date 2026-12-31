# EVAIS：证据驱动的空中视觉实例搜索框架

**城镇环境下的无人机自主视觉实例搜索：跨天气评测基准集 CW-AVIS 与证据驱动推理框架 EVAIS**

[![许可证：MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![数据集](https://img.shields.io/badge/Dataset-CW--AVIS-blue)](https://huggingface.co/datasets/Zoith/CW-AVIS)

EVAIS 是论文《城镇环境下的无人机自主视觉实例搜索：跨天气评测基准集 CW-AVIS 与证据驱动推理框架 EVAIS》的官方开源实现。

给定在目标所在地拍摄的参考图像和文本描述，EVAIS 使无人机能够在未知城镇环境中自主搜索、从外观相似的物体中辨认指定实例，并提交估计的目标位置。框架结合开放词汇检测（Grounding DINO + SAM）、异步视觉-语言推理（Qwen3-VL-Plus）、实例证据场与多视角主动验证，在 CARLA 仿真环境中运行。

![EVAIS 搜索与验证过程](assets/evais_search_process.jpg)

## 主要特点

- **跨天气评测基准集（CW-AVIS）：** 包含 6 个城镇场景、61 个目标实例、21 种天气与光照条件下的 2,470 张参考图像、1,093 个实例配置和 3,279 个搜索任务。参考图像采集时的天气与搜索执行时的天气可以分别设定。
- **异步双通路感知：** 开放词汇检测持续运行，VLM 推理在选定关键帧上异步执行，使无人机在推理期间仍能继续飞行。
- **证据驱动的导航：** 实例证据场（IEF）在三维体素中累积实例证据，探索需求场（ROF）记录仍需补充观测的区域，两者共同引导航点选择。
- **主动验证与否决记录（AVRM）：** 无人机从多个方位观察候选物体以核对其身份，并记录未通过验证的候选位置，抑制对已排除物体的重复追踪。
- **评测指标：** 提供单任务与汇总的 SR、SPL、ST 和 AUC 指标。

### 主要结果

论文在 CW-AVIS 上报告的总体结果如下：

| 方法 | SR（%） | SPL（%） | ST（s） | AUC（%） |
|---|---:|---:|---:|---:|
| EVAIS | **59.4** | **48.7** | **43.5** | **52.5** |
| 最强基线方法（PRPSearcher） | 48.8 | 36.9 | 53.0 | 41.9 |

与最强基线方法相比，EVAIS 的成功率相对提高了 21.7%，平均搜索时间缩短了 17.9%。

## 方法概述

![EVAIS 系统架构](assets/evais_architecture.jpg)

- **OVDP（开放词汇检测通路）：** VLM 根据参考信息生成带权重的检测短语；Grounding DINO 检测候选物体，SAM 分割对应掩码，再反投影到世界坐标系。
- **VRGP（视觉-语言模型推理定位通路）：** VLM 异步地在关键帧中定位可能的实例和相关地物，推理结果按拍摄该帧时的位姿与深度写回。
- **IEF / ROF：** 实例证据在体素中累积并划分为候选簇；探索需求场记录剩余观测需求，在没有值得追踪的候选物体时引导探索。
- **AVRM：** 从多个环绕视角验证候选物体；未通过验证的候选被记入否决记录，框架清除并阻止该否决范围内的后续证据写入。

## 仓库结构

| 文件 | 说明 |
|---|---|
| `run_evais.py` | 批量入口：任务选择、任务执行与结果写入 |
| `benchmark.py` | CW-AVIS 数据加载、任务选择、评测与汇总指标 |
| `search_engine.py` | EVAIS 决策循环、调用与时间预算、异步关键帧、主动验证 |
| `maps.py` | IEF 证据累积、ROF 更新、候选簇划分、探索增益与否决掩码 |
| `grounded_sam.py` | Grounding DINO 检测器与共用 SAM 分割接口 |
| `vlm.py` | Qwen3-VL-Plus 接口：短语生成、关键帧定位与环绕验证 |
| `geometry.py` | 位姿变换、深度解码、反投影、可见性判断与环绕视点 |
| `simulator.py` | CARLA 世界、同步 RGB/深度传感器与无人机运动 |
| `config.py`、`params.example.json` | 公开任务常量、私有参数与参数校验 |
| `assets/` | 本 README 使用的配图 |

## 安装

### 1. Python 环境

建议使用 Python 3.10。请先安装与本机 CUDA 版本匹配的 PyTorch，然后执行：

```bash
pip install -r requirements.txt
pip install git+https://github.com/IDEA-Research/GroundingDINO.git
pip install git+https://github.com/facebookresearch/segment-anything.git
```

Grounding DINO 与 Segment Anything 请按其官方仓库说明安装。Grounding DINO 还需要自身的依赖（如 `supervision`、`transformers`、`timm`）以及 BERT 文本编码器，请确保运行环境中已准备好。

### 2. CARLA

从 [carla-simulator/carla](https://github.com/carla-simulator/carla) 安装 CARLA（0.9.x），并确保 CARLA 的 Python API 可以导入，例如：

```bash
export PYTHONPATH=$CARLA_ROOT/PythonAPI/carla:$PYTHONPATH
```

运行 EVAIS 前需要先启动 CARLA 服务端。仿真器会连接 `--host`/`--port`，在需要时切换到任务对应的城镇，启用同步模式，并在每个任务结束后恢复世界设置与天气。

### 3. 模型权重与 Grounding DINO 配置

将以下权重文件放入权重目录（或通过 `REF_AVS_WEIGHTS_DIR` 指定）：

```text
groundingdino_swint_ogc.pth
sam_vit_h_4b8939.pth
```

通过 `--dino-config` 传入 Grounding DINO 的 Swin-T 配置文件，例如：

```text
GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py
```

### 4. CW-AVIS 数据集

从 Hugging Face 下载 CW-AVIS：

https://huggingface.co/datasets/Zoith/CW-AVIS

解压到 `data/CW-AVIS`，或通过 `REF_AVS_DATASET_DIR` 指定其路径。目录结构如下：

```text
CW-AVIS/
  targets_Town01/
    101_Bus_Stop_in_Front_of_Terrace_Restaurant_by_Bridge/
      target.json
      ref_Clear Noon/
        *.png
      ref_Wet Night/
        *.png
      ...
  targets_Town02/
  ...
  targets_Town10HD/
```

每个 `target.json` 包含目标编号与名称、场景描述、目标标注位置、`easy`/`medium`/`hard` 三个难度的初始位姿，以及各天气下的参考图像数量。

### 5. VLM 接口

EVAIS 通过阿里云百炼平台的 DashScope 接口调用 Qwen3-VL-Plus。请设置环境变量：

```bash
export DASHSCOPE_API_KEY=your_key_here
```

运行过程中，参考图像、目标描述、选中的观测图像以及环绕验证拼图会发送至 DashScope。请勿将不允许发送至该外部服务的数据用于运行。

### 6. 参数配置

将 `params.example.json` 复制为私有配置文件（例如 `params.json`），并填写所有字段。模板中的 `null` 表示该值必须由运行者提供。请勿将私有配置文件提交到版本库；`.gitignore` 已忽略 `params.json`。

公开任务常量固定在 `config.py` 中：1280 × 720 图像、300 秒任务时间上限、30 次 VLM 调用上限以及 12 m/s 的常规仿真速度。`delta` 仅由评测器用于判断提交位置的水平误差是否在允许范围内。

| 参数 | 含义 |
|---|---|
| `rho`、`k` | 证据累积指数与重访抑制指数（正数） |
| `alpha`、`beta` | 候选簇效用中最高体素分数与平均体素分数的权重（非负，和为 1） |
| `tau_E`、`tau_U`、`tau_V`、`tau_f` | 成簇、追踪、验证触发与最终匹配阈值 |
| `R_orbit`、`n_orbit`、`n_min`、`r_H` | 环绕半径、环绕视图数、最少居中视图数与三维否决半径 |
| `delta` | 评测器判定提交位置是否成功时使用的水平误差容限（米） |
| `temperature`、`phrase_tokens`、`locate_tokens`、`verify_tokens` | VLM 生成温度与各类调用的输出令牌上限 |
| `box_threshold`、`text_threshold` | Grounding DINO 的检测框阈值与文本阈值 |
| `keyframe_m`、`keyframe_deg` | 关键帧的位移与朝向变化阈值 |
| `center_fraction` | 判定候选物体在环绕视图中是否居中的中心矩形比例 |
| `voxel_m`、`map_half_cells`、`connectivity` | 体素边长、水平网格半宽与三维邻接方式（6、18 或 26） |
| `ground_z`、`coverage_samples`、`coverage_drop` | 探索参考平面高度、覆盖采样数与全覆盖时的需求下降量 |
| `near_m`、`far_m`、`fov_deg`、`pitch_deg` | 有效深度范围、相机水平视场角与探索俯仰角 |
| `cruise_z`、`explore_m`、`headings` | 探索高度、备选航点距离与候选方向数 |
| `standoff_m`、`track_height_m`、`orbit_height_m` | 追踪水平间距、追踪与环绕相对候选点的高度 |
| `step_s` | CARLA 固定时间步长（秒） |

## 使用方法

### 查看数据集

以下命令只读取元数据与文件名，不需要 CARLA、模型权重或 API Key：

```bash
python run_evais.py --inspect --dataset data/CW-AVIS
```

### 运行单个任务

每次运行请使用新的结果目录：

```bash
python run_evais.py \
  --dataset data/CW-AVIS \
  --config params.json \
  --weights models/GroundedSAM/weights \
  --dino-config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
  --host 127.0.0.1 --port 2000 --device cuda:0 \
  --results results/demo \
  --town Town01 --target 101 --difficulty easy \
  --reference-weather "Clear Noon" --search-weather "Wet Night"
```

### 任务筛选

一个搜索任务由目标实例、参考图像采集天气、任务难度与搜索执行天气共同确定。实际运行必须指定 `--search-weather`，其余筛选参数可选：

| 参数 | 说明 |
|---|---|
| `--town Town01` | 只运行指定城镇的任务 |
| `--target 101` | 只运行指定目标实例的任务 |
| `--reference-weather "Clear Noon"` | 只运行参考图像在指定天气下采集的任务 |
| `--search-weather "Wet Night"` | 搜索执行时的天气（实际运行必填） |
| `--difficulty easy` | 只运行指定难度的任务（`easy`、`medium` 或 `hard`） |

不指定筛选参数时，将运行该搜索天气下的全部任务。可配合 `--inspect`、`--search-weather` 与筛选参数，在正式运行前核对选中的任务数量。

### 输出与指标

- `episodes.jsonl`：每个任务一行 JSON，包含 `SR`、`SPL`、`ST`、`AUC`、`length_m`、`reason`、`calls`、`submitted_xyz`、`final_xyz`，以及城镇、目标、难度、参考天气和搜索天气。
- `summary.json`：任务数量、各难度平均值、总体平均值、各天气组合的 SR 以及累计成功率曲线 `F`。

指标定义：

- **SR：** 在预算内主动停止并提交位置，且提交位置与目标标注位置的水平距离不超过 `delta` 的任务比例。
- **SPL：** 以起点至目标标注位置的水平直线距离 `d0` 与实际航程 `L` 的比值对成功任务加权；`L` 包含环绕验证时的飞行距离。
- **ST：** 全部任务（包括失败任务）的平均搜索耗时，单位为秒。
- **AUC：** 全部任务上 `S_i * (1 - T_i / 300)` 的平均值，同时反映成功率与成功任务的完成速度。

## 结果

![累计成功率曲线](assets/evais_auc_curves.jpg)

*根据论文汇总指标绘制的累计成功率示意曲线，完整表格与分析见论文。*

## 实现约定

- 坐标采用 CARLA 约定：X 向前、Y 向右、Z 向上。以相机光心作为无人机位置，水平网格以起点为中心。
- 一个掩码对同一体素至多写入一次。写入证据前查询当前任务的否决记录；被否决的区域在任务剩余时间内被清除并阻止写入。
- 调用预算涵盖短语生成、异步关键帧定位与环绕验证；最后一次调用留给验证。时间与调用上限按单个任务计算。
- 搜索策略只接收参考信息与机载观测；目标标注位置仅供评测器使用。

## 许可证与致谢

本项目采用 [MIT 许可证](LICENSE)。项目使用或参考了以下开源项目，请遵守各自的许可证：

- [CARLA](https://github.com/carla-simulator/carla)
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [Segment Anything](https://github.com/facebookresearch/segment-anything)
- [Grounded-Segment-Anything](https://github.com/IDEA-Research/Grounded-Segment-Anything)

Qwen3-VL-Plus 通过阿里云百炼 DashScope 接口调用，不随本仓库分发。CW-AVIS 数据集通过 Hugging Face 发布，许可证以数据集页面说明为准。

本研究得到国家自然科学基金（编号：62372190）资助。

## 引用

如果使用 EVAIS 或 CW-AVIS，请引用论文：

```bibtex
@article{zhao2026evais,
  title  = {城镇环境下的无人机自主视觉实例搜索：跨天气评测基准集 CW-AVIS 与证据驱动推理框架 EVAIS},
  author = {赵胤植 and 吴雨欣 and 黄旭 and 高振国 and 李洋 and 游政贤},
  year   = {2026},
  note   = {待发表}
}
```

论文正式发表信息确定后将更新 BibTeX 条目。
