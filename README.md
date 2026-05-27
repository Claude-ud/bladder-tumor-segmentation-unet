# 膀胱肿瘤 MRI 影像语义分割 — UNet + PyTorch

基于 PyTorch 实现的医学图像语义分割框架，针对膀胱 MRI 影像进行**膀胱壁**与**肿瘤区域**的多类别自动分割。支持可配置深度的 UNet 架构、多种损失函数、完善的评估指标体系，以及 K-fold 交叉验证训练流程。

---

## 目录

- [项目特性](#项目特性)
- [数据集](#数据集)
- [网络架构](#网络架构)
- [损失函数](#损失函数)
- [评估指标](#评估指标)
- [项目结构](#项目结构)
- [环境配置](#环境配置)
- [训练](#训练)
- [验证与可视化](#验证与可视化)
- [结果示例](#结果示例)
- [参考](#参考)

---

## 项目特性

- **可配置 UNet 架构**：5 层编码器-解码器结构，编码器深度可调，支持自定义通道数
- **6 种损失函数**：Dice Loss、Tversky Loss、Focal Tversky Loss、加权 BCE、加权 BCE-Dice 联合损失等
- **10+ 评估指标**：Dice（3种变体）、Jaccard/IoU、Pixel Accuracy、Precision、Recall/Sensitivity、Specificity、Hausdorff 距离、RMS 表面距离、平均对称表面距离
- **K-fold 交叉验证**（5折）：确保模型泛化能力，避免过拟合
- **完整训练设施**：早停机制（Early Stopping）、PolyLR / StepLR / ReduceLROnPlateau 学习率衰减、TensorBoard 可视化
- **数据增强**：CenterCrop、在线数据预处理管道

---

## 数据集

膀胱 MRI 影像分割数据集，包含 3 个语义类别：

| 像素值 | 类别 | 说明 |
|--------|------|------|
| 0 | 背景 (Background) | 图像中非组织区域 |
| 128 | 膀胱壁 (Bladder Wall) | 膀胱器官壁组织 |
| 255 | 肿瘤 (Tumor) | 膀胱内肿瘤区域 |

数据集通过 5 折交叉验证划分训练集/验证集，每折独立训练评估。

---

## 网络架构

```
输入 (1, H, W)
    │
    ├── Encoder Block 1 (64) ─────────────────┐
    │   MaxPool                               │
    ├── Encoder Block 2 (128) ──────────────┐ │
    │   MaxPool                             │ │
    ├── Encoder Block 3 (256) ───────────┐  │ │
    │   MaxPool                          │  │ │
    ├── Encoder Block 4 (512) ────────┐  │  │ │
    │   MaxPool                       │  │  │ │
    ├── Encoder Block 5 (512)         │  │  │ │
    │                                 │  │  │ │
    ├── Decoder Block 4 ←────────────┘  │  │ │
    │   + Skip Connection (enc4)         │  │ │
    ├── Decoder Block 3 ←───────────────┘  │ │
    │   + Skip Connection (enc3)            │ │
    ├── Decoder Block 2 ←──────────────────┘ │
    │   + Skip Connection (enc2)              │
    ├── Decoder Block 1 ←────────────────────┘
    │   + Skip Connection (enc1)
    │
    └── Conv 1×1 → 输出 (3, H, W)
```

采用经典的 U-Net 对称结构，跳跃连接将编码器浅层特征与解码器深层特征融合，保留空间细节信息。

---

## 损失函数

项目实现了以下损失函数，位于 `utils/loss.py`：

| 损失函数 | 类名 | 特点 |
|----------|------|------|
| Dice Loss | `SoftDiceLoss` | 适用于类别不均衡场景，直接优化 Dice 系数 |
| 加权 Dice Loss | `SoftDiceLossV2` | 对每个类别赋予不同权重，缓解小目标问题 |
| Tversky Loss | `TverskyLoss` | 引入 α 参数控制 FP/FN 的权衡 |
| 加权 Tversky Loss | `TverskyLossV2` | 类别加权 + Tversky，α=0.7 |
| Focal Tversky Loss | `FocalTverskyLoss` | 增加 γ 参数聚焦困难样本 |
| BCE + Dice 联合损失 | `BCE_Dice_Loss` | 像素级 + 区域级联合优化 |
| 加权 BCE + Dice | `WBCE_Dice_Loss` | 加权版本的联合损失 |

---

## 评估指标

实现了以下评估指标，位于 `utils/metrics.py`：

| 指标类别 | 具体指标 | 说明 |
|----------|----------|------|
| 重叠度 | Dice Coefficient（3种变体）、Jaccard / IoU | 衡量分割区域与金标准的重叠程度 |
| 像素准确率 | Pixel Accuracy | 逐像素分类正确率 |
| 分类指标 | Precision、Recall / Sensitivity、Specificity | 查准率、查全率、特异度 |
| 边界距离 | Hausdorff Distance、RMS Surface Distance、Average Symmetric Surface Distance | 衡量分割边界的空间距离误差 |

---

## 项目结构

```
pytorch-medical-image-segmentation-master/
├── datasets/
│   └── bladder.py                # 膀胱数据集加载器（3分类 / K-fold / One-hot编码）
├── dataprepare/
│   └── kfold.py                  # K折交叉验证数据集划分脚本
├── networks/
│   ├── u_net.py                  # UNet Baseline 模型定义
│   └── custom_modules/
│       ├── basic_modules.py      # EncoderBlock / DecoderBlock 基础模块
│       ├── attention.py          # 注意力机制模块
│       └── DenseASPP.py          # DenseASPP 模块
├── utils/
│   ├── loss.py                   # 损失函数集合（7种）
│   ├── metrics.py                # 评估指标集合（10+种）
│   ├── helpers.py                # 数据格式转换工具
│   ├── image_transforms.py       # 联合图像变换（CenterCrop等）
│   ├── transforms.py             # 单图像变换（Tensor转换等）
│   ├── LRScheduler.py            # PolyLR 学习率调度器
│   ├── pytorchtools.py           # Early Stopping 早停机制
│   └── misc.py                   # 权重初始化等工具
├── train/
│   └── train_bladder.py          # 膀胱分割训练主脚本
├── validate/
│   └── validate_bladder.py       # 模型验证脚本
├── media/Datasets/Bladder/       # 数据集目录
├── results/                      # 分割结果可视化
│   ├── images/                   # 原始影像
│   ├── gt/                       # 金标准标注
│   └── pred/                     # 模型预测结果
├── checkpoint/                   # 模型权重保存目录
├── log/                          # TensorBoard 日志
└── README.md
```

---

## 环境配置

```bash
# Python 3.9+
pip install torch torchvision
pip install opencv-python pillow numpy pandas scipy
pip install scikit-learn matplotlib tqdm tensorboardX
pip install SimpleITK          # 医学影像读写
```

核心依赖：

| 依赖 | 版本 |
|------|------|
| Python | 3.9+ |
| PyTorch | 2.8.0 |
| torchvision | 0.23.0 |
| OpenCV | 4.12 |
| SimpleITK | 2.5.5 |
| NumPy | 2.0+ |

---

## 训练

```bash
# 1. 准备数据集（首次需运行 K-fold 划分）
python dataprepare/kfold.py

# 2. 开始训练
python train/train_bladder.py
```

训练超参数在 `train/train_bladder.py` 中配置：

```python
crop_size = 256          # 输入图像裁剪大小
batch_size = 2           # 批大小
n_epoch = 300            # 最大训练轮数
initial_lr = 1e-4        # 初始学习率（Adam）
loss_name = 'dice'       # 损失函数选择
fold = 1                 # K-fold 折数（1-5）
depth = 2                # UNet 编码器卷积层数
```

训练过程通过 TensorBoard 实时监控：

```bash
tensorboard --logdir=log/
```

---

## 验证与可视化

```bash
python validate/validate_bladder.py
```

验证脚本加载训练好的最优模型（由 Early Stopping 自动保存），在验证集上计算完整评估指标并输出分割结果可视化。

---

## 结果示例

### 分割效果对比

以下为验证集上的分割结果，从左至右依次为：**原始影像** | **金标准标注** | **模型预测**

<div align="center">

| 原始影像 | 金标准 (GT) | 模型预测 (Pred) |
|:--------:|:-----------:|:---------------:|
| ![](results/images/2-IM116.png) | ![](results/gt/2-IM116.png) | ![](results/pred/2-IM116.png) |

</div>

*蓝色区域为膀胱壁，红色区域为肿瘤。模型预测结果与金标准高度一致。*

### 评估指标（5 折交叉验证 · 第 1 折 · 5 样本）

| 指标 | 膀胱壁 (Bladder Wall) | 肿瘤 (Tumor) | 平均 |
|------|:---------------------:|:------------:|:----:|
| Dice Coefficient | 0.516 ± 0.239 | 0.819 ± 0.053 | 0.667 |
| Jaccard / IoU | 0.384 ± 0.227 | 0.696 ± 0.079 | 0.540 |
| Sensitivity / Recall | 0.513 ± 0.227 | 0.742 ± 0.100 | 0.628 |
| Precision | 0.522 ± 0.253 | 0.924 ± 0.034 | 0.723 |
| Pixel Accuracy | — | — | 0.9795 ± 0.004 |

*膀胱壁（薄壁结构）分割难度较高，当前模型在膀胱壁类别上存在假阴性偏高的问题，可通过增加膀胱壁类别损失权重、引入边界感知损失或增大训练数据量进一步优化。*

---

## 参考

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) (Ronneberger et al., MICCAI 2015)
- [Tversky Loss Function for Image Segmentation using 3D FCDNs](https://arxiv.org/abs/1706.05721) (Salehi et al., 2017)
- [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) (Lin et al., ICCV 2017)

---

## License

This project is for educational and research purposes.
