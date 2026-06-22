# Baseline Plan for QPIGEON

本目录中的论文不应被统一视为“可直接忠实复现的 baseline 来源”。对于 QPIGEON，本项目更适合将 baseline 分为两组：

1. `Original-task / minimal-adaptation baselines`
2. `QPIGEON-aligned baselines`

这样做的目的是把两个不同的问题明确区分开：

- 原方法迁移到本任务上效果如何
- 在与 QPIGEON 完全相同的稀疏长间隔监督设定下，哪些架构更强


## 1. 总体原则

### 1.1 为什么不能全部叫“论文复现”

当前数据集与多数论文原始设定存在明显差异：

- 输入是 `Grain ID`，而不是 phase-field order parameter
- 当前主设定是 `单帧输入`
- 训练监督重点是 `长间隔两帧`
- QPIGEON 的关键卖点之一是：只用长间隔监督，仍能 rollout 出中间演化

因此：

- 如果沿用论文原结构和原训练协议，只能称为 `minimal adaptation`
- 如果为了和 QPIGEON 公平比较而统一训练协议，则不能再称为“论文复现”，应称为 `QPIGEON-aligned baseline`


### 1.2 推荐论文表述

建议在论文或报告中使用如下表述：

> We evaluate prior baselines under two settings:  
> (i) their original or minimally adapted training protocols when possible, to assess transferability from prior work; and  
> (ii) a QPIGEON-aligned sparse-supervision setting, where only long-gap frame pairs are used for training and models must support iterative rollout.  
> We do not treat the second setting as faithful reproduction of the original papers, but rather as architecture-matched baselines under the same supervision regime as QPIGEON.


## 2. Baseline 分组

### 2.1 Group A: Original-task / Minimal-Adaptation Baselines

用途：

- 评估已有方法原始范式迁移到本任务上的效果
- 强调 transferability

命名建议：

- `U-Net-min`
- `FNO-min`
- `DeepONet-min`
- `LatentRNN-min`
- `ConvLSTM-AE-min`

这里的 `min` 表示：

- 保留原文核心结构
- 尽量保留原文训练协议
- 允许输入表示从论文原始相场变量改成从 `Grain ID` 中提取的可学习表示
- 不强行改成 QPIGEON 的 sparse long-gap rollout 训练

注意：

- `minimal adaptation` 不等于 faithful reproduction
- 特别是没有相场 order parameter、取向场、工艺参数时，不应写作“忠实复现”


### 2.2 Group B: QPIGEON-Aligned Baselines

用途：

- 做最公平比较
- 所有模型在完全一致的信息约束下训练

统一约束：

- 单帧输入
- 训练只用长间隔两帧 `(x_t, x_{t+n})`
- 不提供中间帧监督
- 模型必须支持 rollout，或者等价地支持长间隔演化预测

命名建议：

- `U-Net-QA`
- `FNO-QA`
- `GraphNet-QA`
- `ConvLSTM-QA`

这里的 `QA` 表示 `QPIGEON-aligned`

建议在文中明确写：

> In the QPIGEON-aligned setting, all baselines are trained using only frame pairs separated by `n_step`, with no intermediate supervision. Each model is required to produce either an iterative one-step transition operator or a sparse-supervision-compatible long-horizon predictor that can be rolled out for long-interval evolution.


## 3. QPIGEON 的 n_step 训练逻辑

QPIGEON 当前实现里，`n_step` 不是简单的监督间隔，而是：

- 数据上：采样 `(x_t, x_{t+n})`
- 训练上：共享单步模型 rollout `n_step` 次
- 监督上：只在 rollout 末端与真实 `x_{t+n}` 比较

因此 QPIGEON 学到的是：

- 一个可迭代的单步转移算子 `f`
- 使得 `f^n(x_t) ≈ x_{t+n}`

而不是直接学习一个长跳跃映射 `g(x_t) ≈ x_{t+n}`

这也是 QPIGEON 能在仅用长间隔两帧监督时，仍然生成中间单帧推演效果的关键。


## 4. 公平比较时的统一训练协议

对于 `*-QA` baseline，建议统一为如下训练协议：

1. 输入为单帧 `x_t`
2. 目标为长间隔终点 `x_{t+n}`
3. 使用一个共享参数的单步模型 `f`
4. 训练时 rollout `n_step` 次
5. 只在最终 rollout 结果与 `x_{t+n}` 之间计算损失

这套协议与 QPIGEON 的本质保持一致。

不推荐的做法：

- 直接训练 `x_t -> x_{t+n}` 的 long-jump 映射

原因：

- 这种模型通常无法公平声称学到了中间单步动力学
- 也无法和 QPIGEON 的 rollout 能力做真正可比的比较


## 5. 推荐保留的三个主 baseline

当前最推荐用于后续实验的三类 baseline 为：

1. `GraphNet-QA`
2. `U-Net-QA`
3. `Fully-conv / FNO-QA`

它们分别覆盖：

- `最贴近 Grain ID 本体`
- `最容易实现、最稳定`
- `最适合长间隔演化`


## 6. 三个推荐 baseline 的具体修改方案

### 6.1 GraphNet-QA

定位：

- `GrainGNN-inspired`
- 不建议写成 `GrainGNN reproduction`

原因：

- 当前数据未必具有论文中的 orientation、process parameter、完整 graph-event 设定
- 更合理的说法是：从 Grain ID 直接构图的 grain-level baseline

#### 输入特征提取

从单帧 `Grain ID` 直接提取：

- 节点特征（每个 grain 一个节点）
  - 面积
  - 周长
  - 等效直径 / 等效半径
  - 质心 `(cx, cy)`
  - 长宽比
  - 主轴方向
  - 邻居数量
  - 是否接触边界

- 边特征（相邻 grain 一条边）
  - 共享边界长度
  - 质心距离
  - 面积比
  - 边界方向统计

- 全局特征
  - grain 总数
  - 平均 grain size
  - 边界总长度

#### 模型结构

建议结构：

- graph encoder / message passing / graph transformer
- 单步 graph update predictor
- 可选 topology event predictor

可分两级实现：

- 简化版：只预测下一步节点和边特征
- 完整版：额外预测 grain elimination / 邻接变化

#### 输入输出形式

- 输入：单帧 graph
- 输出：下一步 graph

#### 是否可 rollout

- 可以
- 这是该方法的核心优势

#### 是否适合长间隔演化

- 适合
- 尤其适合 grain coarsening、grain 消失、邻接变化这类拓扑演化


### 6.2 U-Net-QA

定位：

- 最直接、最稳、最适合做第一组公平对照

#### 输入特征提取

不建议直接把 `Grain ID` 当灰度图输入。

推荐从 `Grain ID` 提取连续场，多通道输入：

- `boundary map`
- `distance transform`
- `equivalent-radius map`

可选增强：

- centroid offset field `(dx, dy)`
- grain 主轴方向编码 `sin(theta), cos(theta)`

最小可行输入建议：

- 3 通道：
  - boundary
  - distance
  - radius

#### 模型结构

- 标准 2D U-Net
- encoder-decoder + skip connection
- 多头输出可选：
  - head 1: boundary
  - head 2: distance

#### 输入输出形式

- 输入：单帧连续表示
- 输出：下一帧连续表示

#### 训练协议

- 用 QPIGEON-aligned 协议
- 单步模型 rollout `n_step` 次
- 只在最终帧监督

#### rollout

- 可以
- 每一步先预测连续场，再重建 Grain ID，再重新提取输入特征

#### 是否适合长间隔演化

- 可以做
- 但长期 rollout 时误差会累积
- 适合作为基础 image baseline


### 6.3 FNO-QA 或 Fully-conv-QA

定位：

- 适合作为长间隔演化的强图像基线

在实际执行上可以有两种路线：

- `FNO-QA`
- `Fully-conv-QA`

如果希望尽量沿用现有仓库代码，优先从 `FNO-QA` 入手。

#### 输入特征提取

建议与 `U-Net-QA` 保持一致，便于公平比较：

- boundary
- distance
- radius

#### 模型结构

两种可选策略：

1. 共享单步算子
   - 单步输入
   - 单步输出
   - rollout `n_step`

2. 多步预测器
   - 单帧输入
   - 一次输出未来 `K` 帧
   - 更适合长时间范围

如果目标是最严格对齐 QPIGEON，优先方案 1。  
如果目标是更强长间隔表现，优先方案 2。

#### 输入输出形式

- 可做单帧到单帧
- 也可做单帧到多帧

#### rollout

- 可以
- 对长间隔演化比 U-Net 更有潜力

#### 是否适合长间隔演化

- 适合
- 属于图像模型里更值得强调 long-horizon 能力的 baseline


## 7. 各 baseline 是否建议保留“原始迁移组”

### 7.1 U-Net

建议同时保留：

- `U-Net-min`
- `U-Net-QA`

这是最清晰、最稳的对照。


### 7.2 FNO

建议同时保留：

- `FNO-min`
- `FNO-QA`

但文中需要明确：

- `FNO-QA` 不是原论文复现
- 而是 operator architecture under sparse supervision


### 7.3 DeepONet

若算力紧张，可以不作为首要 QPIGEON-aligned baseline。

原因：

- DeepONet 原始范式更偏历史序列和 operator query
- 在单帧 Grain ID + sparse long-gap 设定下改动较大

建议：

- 可保留 `DeepONet-min`
- 暂不优先做 `DeepONet-QA`


### 7.4 Latent RNN

同样不建议作为首个 `QA` baseline。

原因：

- 其优势依赖历史信息
- 单帧设定下会削弱本体优势

建议：

- 如需保留，可做 `LatentRNN-min`
- 不优先进入第一批公平比较


### 7.5 ConvLSTM-AE

建议保留：

- `ConvLSTM-AE-min`
- `ConvLSTM-QA`（如算力允许）

因为它能帮助说明：

- QPIGEON 的优势不是“任何 rollout 模型都能做到”
- 而是在相同 sparse long-gap 监督下，QPIGEON 确实更强


## 8. 推荐的最小实验组合

如果不希望实验规模过大，建议保留如下最小组合：

- `U-Net-min`
- `FNO-min`
- `ConvLSTM-AE-min`
- `U-Net-QA`
- `FNO-QA`
- `GraphNet-QA`
- `QPIGEON`

这样可以同时覆盖：

- 原始方法迁移能力
- QPIGEON-aligned 公平比较
- grain-level 与 image-level 两类 baseline


## 9. 目录与命名建议

建议未来代码中采用统一命名，避免混淆：

- `baseline/unet_min/` 或保留 `baseline/unet/` 作为 `min`
- `baseline/unet_qa/`
- `baseline/fno/` 作为 `min`
- `baseline/fno_qa/`
- `baseline/graph_qa/`
- `baseline/convlstm/` 作为 `min`
- `baseline/convlstm_qa/`

如果暂时不想重构目录，也建议至少在脚本命名上区分：

- `train_unet.py` / `sweep_unet.py` 作为 `min`
- `train_unet_qa.py` / `sweep_unet_qa.py`
- `train_fno_qa.py` / `sweep_fno_qa.py`
- `train_graph_qa.py` / `sweep_graph_qa.py`


## 10. 最关键的边界说明

后续无论写代码、实验记录还是论文，都建议坚持这两条：

1. `minimal adaptation` 不等于 `faithful reproduction`
2. `QPIGEON-aligned` baseline 是为了公平比较而构造的统一训练协议 baseline

只要这两条写清楚，实验逻辑会非常顺，也不容易被 reviewer 抓表述问题。
