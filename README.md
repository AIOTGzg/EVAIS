## 📖 项目简介 (Introduction)
本项目是一个基于**多注意力融合机制**（Multi-Attention Fusion）的疲劳驾驶检测模型。代码库包含了在公开数据集（RLDD）以及自建数据集（Self-Dataset）上的完整实现，包括模型的网络结构、训练脚本以及多种可视化工具（CAM类激活图、注意力矩阵、t-SNE特征分布图）。

## 📂 项目结构 (Project Structure)
项目主要由两个文件夹构成，分别对应不同的数据集实验：

```text
📦 Project Root
 ├── 📂 code-Multi-Attention Fusion Drowsy Driving Detection Model-RLDD/   # RLDD公开数据集代码模块
 │    ├── 📂 Lamodel/                 # 模型核心网络结构代码
 │    ├── 📜 Train.py                 # RLDD数据集模型训练脚本
 │    └── 📜 get_attention_map.py     # CAM及注意力矩阵可视化脚本
 │
 └── 📂 code-Multi-Attention Fusion Drowsy Driving Detection Model-selfdataset/ # 自建数据集代码模块
      ├── 📂 lamodel/                 # 模型核心网络结构代码
      ├── 📜 Trainit.py               # 自建数据集模型训练脚本
      ├── 📜 detection_sne.py         # t-SNE 特征降维聚类可视化脚本
      └── 📜 get_attention_map.py     # CAM类激活图生成脚本
```

## 🛠️ 详细文件说明 (Detailed File Description)

### 1. RLDD 数据集模块 (`...-RLDD`)
此文件夹包含了模型在 **RLDD (Real-Life Drowsiness Dataset)** 数据集上的实验代码：
*   **`Train.py`**: 模型训练的主函数。运行此脚本以在RLDD数据集上训练多注意力融合模型。
*   **`Lamodel/`**: 包含模型架构定义的核心文件夹，实现了多注意力融合的网络层及相关组件。
*   **`get_attention_map.py`**: 结果可视化脚本。用于提取模型特征，并生成 **CAM (Class Activation Mapping) 图** 以及 **注意力矩阵 (Attention Matrix)** 的可视化结果，帮助分析模型关注的面部区域。

### 2. 自建数据集模块 (`...-selfdataset`)
此文件夹包含了模型在 **自建数据集 (Self-Dataset)** 上的实验代码：
*   **`Trainit.py`**: 自建数据集的模型训练主脚本。
*   **`lamodel/`**: 包含适配自建数据集的模型架构代码文件夹。
*   **`detection_sne.py`**: 特征分布可视化脚本。使用 **t-SNE (t-Distributed Stochastic Neighbor Embedding)** 算法，将高维特征降维并生成聚类散点图，用于验证模型特征提取的有效性和类间区分度。
*   **`get_attention_map.py`**: 结果可视化脚本。用于生成模型在自建数据集上的 **CAM 图**，直观展示模型在判断疲劳状态时的视觉关注点。

## 📌 论文关联：此代码库包含论文的官方实现
“MAF: A Multi-Attention Fusion Framework for Robust Drowsy Driving Detection Under Challenging Visual Conditions”
正在投稿至The Visual Computer。
如果您使用此代码，请在发表时引用该论文。
