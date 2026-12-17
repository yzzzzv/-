# 实验六：基于 Inception-v3 迁移学习的 FashionMNIST 图像分类

> **图片说明**：本文档的截图存放在同目录的 `exp6_images` 文件夹中，使用相对路径引用。
> 上传到 GitHub 时，请把 `exp6_images` 文件夹和本 Markdown 文件一起放在仓库的同一目录（例如仓库根目录）下，
> 这样在 GitHub 页面和本地 Typora / VS Code 中都能正常显示图片。

## 一、实验目的

1. 理解迁移学习（Transfer Learning）的基本思想，掌握把在大型数据集（ImageNet）上预训练好的卷积神经网络迁移到新分类任务上的方法。
2. 熟悉 torchvision 中 Inception-v3 预训练模型的加载方法，掌握替换分类头（`fc` 全连接层）的操作。
3. 掌握 FashionMNIST 数据集的读取与预处理（`Resize`、灰度图转三通道、`ToTensor`），以及按比例抽样构造训练/测试子集（`Subset`）的方法。
4. 掌握 PyTorch 中模型训练、测试与准确率统计的完整流程：`model.train()` / `model.eval()`、交叉熵损失、反向传播、Adam 优化器更新参数等。

## 二、实验环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.12 |
| 深度学习框架 | PyTorch 2.15.0+cpu、torchvision 0.29.2+cpu |
| 计算设备 | CPU（无可用 CUDA） |
| 数据集 | FashionMNIST（训练集 60000 张，测试集 10000 张） |
| 模型 | torchvision 官方 Inception-v3（`models.inception_v3`） |

> **说明**：本机能够正常导入 PyTorch / torchvision 并读取 FashionMNIST 数据集，完成了模型结构与数据管线的真实运行验证。
> Inception-v3 的预训练权重（约 104 MB）需要联网下载，本次实验未下载预训练权重，因此第 4.3 节的 10 轮训练未在本机执行，
> 文档中也没有给出训练准确率数据；如需完整的训练结果，在联网环境下运行第五节的参考代码即可。

## 三、实验原理

### 3.1 迁移学习

迁移学习是把在一个任务（源域）上学习到的知识迁移到另一个相关任务（目标域）上的方法。在图像分类中，常用的做法是直接使用
在大规模数据集 ImageNet 上训练好的卷积神经网络权重作为初始参数：网络前面的卷积层学到的是边缘、纹理、形状等通用特征，
对新的分类任务同样有效，只需要把最后的分类层替换成适合目标类别数的新层，再在目标数据集上训练即可。

本实验的目标数据集是 FashionMNIST（10 类），源模型 Inception-v3 的输出是 1000 类，因此只需把最后的全连接层
`model.fc` 从 `Linear(2048, 1000)` 换成 `Linear(2048, 10)`，其余层全部保留预训练权重。

### 3.2 Inception-v3 网络

Inception-v3 是 Google 于 2015 年提出的卷积神经网络，其核心是 Inception 模块：在同一层中并行使用 1×1、3×3、5×5 卷积和池化分支，
再把各分支的输出沿通道维拼接，从而在不同尺度上同时提取特征；网络中还用到了 1×1 卷积降维、卷积分解、批归一化和辅助分类器（AuxLogits）等技巧。
Inception-v3 的输入为 3×299×299 的彩色图像，在 ImageNet 上的最后一层全连接层输出 1000 类。

### 3.3 FashionMNIST 数据集与预处理

FashionMNIST 是由 10 类衣物组成的图像分类数据集，类别依次为：T恤、裤子、套头衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包、短靴。
每张图片为 28×28 的灰度图。Inception-v3 要求输入 3 通道的 299×299 图像，因此参考代码中的预处理为：

- `transforms.Resize(299)`：把图像缩放到 299×299；
- `transforms.Grayscale(num_output_channels=3)`：把单通道灰度图复制成 3 个通道；
- `transforms.ToTensor()`：把 PIL 图像转换为 [0,1] 范围的张量，形状为 (3, 299, 299)。

### 3.4 数据子集划分

参考代码中 `n = 100`，表示从 60000 张训练图片中随机抽取 60000/100 = 600 张，从 10000 张测试图片中抽取 100 张。
抽样使用 `np.random.default_rng(42)` 固定随机种子，保证每次运行得到相同的子集。训练集 DataLoader 设置 `shuffle=True`，
测试集设置 `shuffle=False`，batch_size 为 16。

### 3.5 训练与测试

损失函数采用交叉熵 `F.cross_entropy`；优化器为 Adam，学习率 `1e-4`；训练轮数 `epochs = 10`。
每个 epoch 内：先在训练集上执行前向计算、求损失、反向传播和参数更新（`model.train()` 模式）；再在测试集上关闭梯度
（`torch.no_grad()`）、切换到 `model.eval()` 模式，累计交叉熵损失和预测正确的样本数，计算该轮的平均损失和准确率并打印。

## 四、实验内容与步骤

### 4.1 数据准备

1. 导入 `torch`、`torchvision`、`numpy` 等库，设置 `batch_size = 16`，并根据是否有 CUDA 选择运行设备。
2. 定义图像预处理流程 `transform`（`Resize(299)` → `Grayscale(num_output_channels=3)` → `ToTensor()`）。
3. 使用 `datasets.FashionMNIST` 读取训练集和测试集。
4. 设置 `n = 100`，用 `default_rng(42)` 随机抽取训练子集 600 张、测试子集 100 张，并用 `Subset` 构造子数据集。
5. 用 `DataLoader` 封装训练集（`shuffle=True`）和测试集（`shuffle=False`）。

### 4.2 模型构建

1. 调用 `models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)` 加载官方 Inception-v3 及其预训练权重。
2. 用 `model.fc = nn.Linear(model.fc.in_features, 10)` 把最后一层全连接层替换为输出 10 类的新层。
3. 用 `model.to(device)` 把模型移动到指定设备。
4. 创建优化器 `optim.Adam(model.parameters(), lr=1e-4)`。
5. 参考代码中保留了注释掉的 `summary(model, input_size=(3, 299, 299))`，用于查看网络结构。

### 4.3 训练与测试

1. 设置 `epochs = 10`，用列表 `accs`、`losses` 记录每轮的准确率和平均损失。
2. 训练阶段：遍历 `train_loader`，清空梯度 → 前向传播（训练模式返回带 `.logits` 的输出）→ 计算交叉熵损失 → 反向传播 → 更新参数。
3. 测试阶段：`model.eval()` + `torch.no_grad()`，遍历 `test_loader`，累计损失与正确个数。
4. 每轮结束计算 `acc = correct / len(test_loader.dataset)`、`avg_loss = total_loss / len(test_loader)` 并打印。

## 五、参考代码

### 5.1 参考代码原始页面截图

参考代码原始 PDF 共 2 页，原始页面截图如下（第 1 页为数据准备与模型加载，第 2 页为训练与测试循环）。

![实验六参考代码第1页](exp6_images/fig1_ref_page1.png)

*图 1　实验六参考代码第 1 页*

![实验六参考代码第2页](exp6_images/fig2_ref_page2.png)

*图 2　实验六参考代码第 2 页*

### 5.2 参考代码文本

```python
#%%
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
from torchsummary import summary
import numpy as np

batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---- 1. 数据：Fashion-MNIST 3×299×299，仅取 n % ----
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])
train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full  = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

n = 100  # 根据硬件实际情况选取不同比例的数据
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full)// n, replace=False)
test_idx  = rng.choice(len(test_full),  len(test_full)// n, replace=False)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                           batch_size=batch_size, shuffle=True)
test_loader  = torch.utils.data.DataLoader(Subset(test_full,  test_idx),
                                           batch_size=batch_size, shuffle=False)

# ---- 2. 导入官方 Inception-v3 和权重，只换 fc ----
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)
# summary(model, input_size=(3, 299, 299))

# ---- 3. 训练 / 测试 ----
epochs = 10
accs, losses = [], []
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x).logits
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, total_loss = 0, 0.
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f'epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}')
# %%
```

## 六、本机真实运行截图与结果

### 6.1 运行环境与数据管线验证

为确认代码在本机可以正常运行，编写了验证脚本：打印 PyTorch / torchvision 版本、运行设备，读取本地 FashionMNIST 数据集，
按参考代码相同的 `n = 100` 和随机种子 `42` 抽取训练/测试子集，构建 Inception-v3（为不下载权重，验证时用 `weights=None`）并替换 `fc`，最后用随机张量做一次前向传播验证。
真实运行的控制台截图如下：

![本机运行验证控制台截图](exp6_images/fig3_run_check.png)

*图 3　本机运行验证控制台截图*

从图 3 的输出可以得到以下结论（均为真实运行结果）：

- PyTorch 版本为 **2.15.0+cpu**，torchvision 版本为 **0.29.2+cpu**，运行设备为 **cpu**；
- 本地 FashionMNIST 训练集 **60000** 张、测试集 **10000** 张，可正常读取；
- `n = 100` 时训练子集为 **600** 张、测试子集为 **100** 张，与参考代码的抽样逻辑一致；
- 经预处理后单张样本形状为 **(3, 299, 299)**，标签为 **9**（短靴），满足 Inception-v3 的输入要求；
- `model.fc` 成功替换为 **Linear(2048, 10)**，模型参数量为 **25,132,754**；
- 输入形状为 **(4, 3, 299, 299)** 时，输出形状为 **(4, 10)**，前向传播验证 **OK**。

### 6.2 模型结构（torchsummary 输出）

参考代码中保留了 `summary(model, input_size=(3, 299, 299))` 用于打印网络结构。在 train 模式下运行该命令（与训练时的前向过程一致）的真实截图如下：

![Inception-v3 模型结构截图](exp6_images/fig4_model_summary.png)

*图 4　Inception-v3 模型结构（torchsummary 输出，中间层有省略）*

从图 4 可以看到：输入 3×299×299 的图像经过第一层卷积后特征图尺寸变为 32×149×149，随后通过批归一化、BasicConv2d、
最大池化等逐层下采样；网络末端为 `AdaptiveAvgPool2d-296`（输出 1×1）、`Dropout-297` 和替换后的 `Linear-298`（2048→10）。
模型总参数量为 **25,132,754**（Trainable params 25,132,754，Non-trainable params 0），与图 3 中用 `sum(p.numel() for p in model.parameters())`
统计的结果完全一致。图中只截取了开头和结尾部分，中间的大量 Inception 模块已省略。

### 6.3 FashionMNIST 测试子集样例

为了直观地确认预处理所使用的数据集内容，按参考代码相同的随机种子（42）和 `n = 100` 抽取测试子集，展示其中前 10 张图片及其真实标签，
真实显示的窗口截图如下：

![FashionMNIST 测试子集样例截图](exp6_images/fig5_samples.png)

*图 5　FashionMNIST 测试子集样例（n=100，随机种子 42，取前 10 张）*

图中每张图片下方标注了类别编号与类别名称（0 T恤、1 裤子、2 套头衫、3 连衣裙、4 外套、5 凉鞋、6 衬衫、7 运动鞋、8 包、9 短靴），
可以看到 FashionMNIST 的图片尺寸较小、细节比较简单，10 类的轮廓差异比较明显，适合作为迁移学习的入门数据集。

## 七、实验结果分析

1. **数据管线正确**：预处理后单张图片为 (3, 299, 299) 的张量，符合 Inception-v3 的输入要求；通过 `Subset` 和固定随机种子可以复现 600/100
   的数据子集划分，训练/测试子集互不重叠，可以用于检验模型泛化能力。
2. **模型结构正确**：Inception-v3 的特征提取部分保持不变，仅将 `fc` 由 1000 类替换为 10 类，总参数量 25,132,754；输入 (4, 3, 299, 299)
   时输出 (4, 10)，与 10 类分类任务匹配。
3. **迁移学习的作用**：只替换最后一层全连接层、保留在 ImageNet 上训练好的卷积层权重，可以复用通用的边缘/纹理/形状特征，在小数据集
   （本实验训练子集仅 600 张）上收敛更快、泛化更好；参考代码中优化器对全部参数更新（`optim.Adam(model.parameters(), lr=1e-4)`），
   属于整体微调（fine-tuning）。如果训练数据更少，也可以只训练 `fc`、冻结前面的卷积层，以降低过拟合风险。
4. **训练/测试细节**：`model.train()` 与 `model.eval()` 的切换会影响 BatchNorm、Dropout 等层的行为，测试时还需要 `torch.no_grad()`
   关闭梯度计算；训练模式下 Inception-v3 返回包含 `logits` 与辅助分类器输出的对象，因此用 `model(x).logits` 取主分类输出，而评估模式
   下 `model(x)` 直接返回张量。这些小细节在代码中都已正确处理。
5. **关于训练结果**：Inception-v3 预训练权重需要联网下载，本次实验环境未下载权重，因此没有执行 10 轮的训练循环，文档中没有给出
   最终的 loss 与准确率数值，也没有画出训练曲线。已经完成的是本机可执行部分的真实验证（图 3～图 5）。在联网环境下按参考代码运行
   即可得到每轮的 `epoch k: loss=..., acc=...` 输出，再根据这些输出分析 loss 是否下降、准确率是否提高。

## 八、实验总结

通过本次实验，我了解了迁移学习“借用预训练模型 + 替换分类头”的基本思路，掌握了用 torchvision 加载 Inception-v3、
替换 `fc` 层以及在 PyTorch 中组织数据加载、训练和测试循环的方法。实验中对数据预处理（Resize 到 299、灰度图转三通道、ToTensor）、
子集抽样（Subset + 固定随机种子）以及 `model.train()`/`eval()` 的用法有了具体的认识，并实际验证了模型的结构和前向传播的正确性：
输入 (4, 3, 299, 299) 时输出 (4, 10)，参数量 25,132,754。

本次实验也让我认识到，迁移学习虽然可以直接使用预训练权重，但仍需要注意输入尺寸、通道数、类别数与模型输出层的匹配；同时，
预训练权重需要额外下载，在无网络环境中无法直接运行完整的训练，只能做结构与数据管线的验证。后续若在联网环境下运行，
还可以对比“只训练 fc 层”和“整体微调”两种方式的训练速度与准确率差异，进一步理解迁移学习中冻结层的选择对结果的影响。
