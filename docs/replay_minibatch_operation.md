# Q-PIGEON Replay / Mini-Batch 操作说明

本文说明当前代码中 Q-PIGEON 训练时的 replay 回放和 mini-batch 采样机制。这里的“replay”需要先澄清：当前实现没有一个持久化的 replay buffer，也没有把 transition 预先存进内存池再反复抽样；`agent.py` 顶部注释也明确写了 no replay buffer。代码实际做的是一种 replay-like 的随机回放训练：每个 epoch、每条训练序列都会重复随机抽取真实 frame pair，然后在该 pair 的 active boundary pixels 中随机抽取一个 mini-batch 做梯度更新。

换句话说，代码里大约 6w 的“pool”不是一个固定保存下来的样本池，而是每条序列每个 epoch 的像素曝光预算 `total_pixels_per_seq=60000`。它控制同一条序列在一个 epoch 内要经历多少次 mini-batch update。

## 相关代码入口

- `train.py`
  - `train(...)` 定义训练总流程。
  - 默认 `total_pixels_per_seq=60000`，`batch_size=5000`。
  - `n_updates_per_seq = ceil(total_pixels_per_seq / batch_size)`。
- `env.py`
  - `GrainDataset.sample_frame_pair(...)` 从一条真实序列中随机抽取 `(im_cur, im_next)`。
  - `GrainEnv.get_state(...)` 提取 active boundary pixels 的局部状态。
  - `GrainEnv.get_action_target(...)` 生成 active pixels 的 action-label / Q-target。
- `agent.py`
  - `QAgent.update(...)` 执行一次 gradient update。
  - 在 update 内部执行 multi-step rollout、zero-label filtering 和 active-pixel mini-batch sub-sampling。

## 训练数据怎样被加载

训练入口 `train.py` 使用：

```python
dataset = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=device)
```

`GrainDataset` 从 HDF5 文件读取 `ims_id`。每个样本是一条 grain ID 时间序列，形状会被整理成：

```text
(T, 1, H, W)
```

所有读取到的序列保存在：

```python
self.sequences
```

因此训练单位不是单张图，而是一条时间序列。`n_samples` 决定加载多少条序列，例如 `[5]` 表示从一个 HDF5 文件里加载 5 条序列。总序列数：

```text
total_seqs = sum(n_samples)
```

## 外层预算：total_budget 控制 epoch 数

`train.py` 中的外层训练轮数不是直接写死的，而是由 `total_budget` 和序列数共同决定：

```python
n_epochs = max(1, total_budget // total_seqs)
```

设计意图是让：

```text
n_epochs * total_seqs ~= total_budget
```

这样当训练序列数变多时，每条 sweep 配置的总体 sequence exposure 大致保持一致。例如：

```text
total_budget = 100
n_samples = [5]
total_seqs = 5
n_epochs = 100 // 5 = 20
```

在 `experiment_1.py` 和 `experiment_2.py` 中，Q-PIGEON sweep 使用：

```text
total_budget = 100
n_samples_list = [[1], [5], [10], [20]]
```

所以序列越多，epoch 越少，用来保持总训练预算可比。

## 内层预算：6w pixel pool 是怎样起作用的

当前主训练默认值：

```text
total_pixels_per_seq = 60000
batch_size = 5000
```

代码中对应：

```python
n_updates_per_seq = math.ceil(total_pixels_per_seq / batch_size)
```

因此默认：

```text
n_updates_per_seq = ceil(60000 / 5000) = 12
```

含义是：每个 epoch 里，每条训练序列会做 12 次 update。每次 update 使用一个 mini-batch，最多包含 5000 个 active boundary pixels。所以从预算角度看，每条序列每个 epoch 大约暴露：

```text
12 updates * 5000 pixels/update = 60000 pixels
```

这就是你提到的“6w 左右的 pool”。更精确地说，它是每条序列每个 epoch 的目标像素曝光量，而不是一个显式保存的 pool。实际每次 update 的 active pixels 来自当次随机抽到的 frame pair，并且只在当前 update 内存在。

## 每次 update 的完整流程

训练主循环在 `train.py` 中是：

```text
for epoch:
    shuffle(seq_indices)
    for seq_idx in seq_indices:
        for _ in range(n_updates_per_seq):
            im_cur, im_next = dataset.sample_frame_pair(...)
            loss = agent.update(im_cur, im_next, n_step, batch_size, ...)
```

也就是说，对于每一条序列，代码不会只抽一次 frame pair，而是在一个 epoch 内重复抽 `n_updates_per_seq` 次。每一次都会重新随机选择时间起点 `t`。

### 1. 随机抽真实 frame pair

`GrainDataset.sample_frame_pair(seq_idx, n_step, T_limit)` 会先取出某条序列：

```text
seq: (T, 1, H, W)
```

然后限制可用时间长度：

```text
T_use = min(T_full, T_limit)
```

再随机抽取起点：

```text
t ~ Uniform(0, T_use - 1 - n_step)
```

最后返回：

```text
im_cur  = seq[t]
im_next = seq[t + n_step]
```

这里 `n_step` 同时有两个含义：

- 数据监督中的时间间隔：`im_next` 是 `im_cur` 之后 `n_step` 帧。
- 模型训练中的 rollout 步数：模型从 `im_cur` 自己滚动预测 `n_step` 次，再和真实 `im_next` 建立最终监督。

这种设计保证训练时模型 rollout 的速度和数据帧间隔一致。

### 2. 提取 active boundary pixels

进入 `QAgent.update(...)` 后，首先调用：

```python
features, indx_use = self.env.get_state(im_rolling)
```

`GrainEnv.get_state(...)` 使用 `compute_features(...)` 计算局部 interfacial energy feature。随后只保留中心位置能量非零的像素：

```text
indx_use = active boundary pixel flat indices
features = features[indx_use]
```

因此网络不是对整张图的所有像素训练，而是只对 boundary / active pixels 训练。若当前图没有 active pixels，update 直接返回 `0.0`。

每个 active pixel 的输入特征是一个局部窗口：

```text
obs_dim = 17
feature shape per pixel = 17 * 17 = 289
```

网络输出每个 active pixel 对应的 action 值：

```text
act_dim = 17
q_values shape per pixel = 17 * 17 = 289
```

也就是每个像素可以选择其 17x17 邻域中的一个 grain ID 作为下一步动作。

### 3. Multi-step rollout 到最终监督点

`QAgent.update(...)` 内部维护：

```python
im_rolling = im_cur
```

如果 `n_step=1`，模型只在当前 frame 上 forward 一次，然后直接对 `im_next` 建 label。

如果 `n_step>1`，代码会让模型用自己的预测结果继续往前滚：

```text
step 0: im_cur -> model action -> im_rolling_1
step 1: im_rolling_1 -> model action -> im_rolling_2
...
final step: 在最后一个 rolled frame 上计算 label，对真实 im_next 做监督
```

中间 rollout 是在 `torch.no_grad()` 下通过 `select_action(...)` 完成的。也就是说，中间的离散 argmax action 不参与反向传播；最终 loss 只对最后一步的 `q_values` 反传。

这个行为与代码注释中的协议一致：

```text
multi-step rollout supervision
labels are computed between the rolled-out im_cur at the final step and the real im_next
```

### 4. 生成 action target / Q label

最后一步中，代码调用：

```python
labels = self.env.get_action_target(im_rolling, im_next, indx_use)
```

它本质上比较：

- 当前 rolled frame `im_rolling`
- 真实未来 frame `im_next`

对于每个 active pixel，`compute_labels(...)` 会查看该像素在真实未来帧里采用了哪个 grain ID，然后在当前帧的 `act_dim x act_dim` 邻域中找到对应 action，生成长度为 `act_dim^2` 的 label 向量。

默认 `act_dim=17`，所以 label 是：

```text
labels: (N_active, 289)
```

训练目标是让网络输出的 Q-values 逼近这个 hard action label。由于当前设计 `gamma=0`，没有 bootstrap target，也没有 target network。

### 5. 可选 zero-label filtering

当 `n_step > 1` 时，模型滚动预测的 `im_rolling` 可能已经偏离真实轨迹。某些 active pixel 的 grain ID 在它自己的 17x17 邻域里找不到真实未来所需的 grain ID，于是 label 可能变成全零：

```text
labels[i].sum() == 0
```

`QAgent.update(..., filter_zero_labels=True)` 会把这些像素过滤掉：

```python
valid = labels.sum(dim=1) > 0
q_values_use = q_values[valid]
labels_use = labels[valid]
```

如果不滤掉这些全零 label，MSE 会推动所有 Q-values 往 0 靠，训练信号会被污染。`experiment_1.py` 保持原始行为 `filter_zero_labels=False`；`experiment_2.py` 专门设置 `filter_zero_labels=True` 来比较过滤后的效果。

### 6. active-pixel mini-batch sub-sampling

真正的 mini-batch 发生在 `agent.py`：

```python
if batch_size is not None and batch_size < N_use:
    idx = torch.randperm(N_use, device=self.device)[:batch_size]
    loss = MSE(q_values_use[idx], labels_use[idx])
else:
    loss = MSE(q_values_use, labels_use)
```

这里的 `N_use` 是当前 frame pair 中可用于训练的 active pixels 数量；如果启用了 zero-label filtering，则是过滤后的 valid active pixels 数量。

因此 mini-batch 采样有几个重要特点：

- 每次 update 只从当前 frame pair 的 active pixels 中抽样。
- 抽样是无放回的随机子集：`torch.randperm(...)[:batch_size]`。
- 默认最多抽 5000 个 active pixels。
- 如果当前可用 active pixels 少于 5000，则使用全部可用 active pixels。
- 这个 mini-batch 不跨 update 保存；下一次 update 会重新抽 frame pair，也重新抽 active pixels。

## 损失与优化

Q-PIGEON 主模型使用：

```text
loss = MSE(q_values, labels)
optimizer = Adam
learning_rate = 5e-5
```

每次 `QAgent.update(...)` 最后执行：

```python
self.optimizer.zero_grad()
loss.backward()
self.optimizer.step()
```

所以一个 update 对应一次 optimizer step。默认配置下，每条序列每个 epoch 有 12 次 optimizer step。

总 optimizer step 数为：

```text
n_epochs * total_seqs * n_updates_per_seq
```

代入默认单次训练入口：

```text
total_budget = 100
total_seqs = 5
n_epochs = 20
total_pixels_per_seq = 60000
batch_size = 5000
n_updates_per_seq = 12
total gradient steps = 20 * 5 * 12 = 1200
```

## 为什么说这是 replay-like，而不是标准 replay buffer

标准 replay buffer 通常会：

1. 把 transition 存入一个 buffer。
2. buffer 有容量上限。
3. 每次训练从 buffer 中随机抽 batch。
4. transition 可以跨 epoch、跨 update 被重复采样。

当前 Q-PIGEON 代码没有这些结构。它的随机性来自：

- 每次 update 从原始 HDF5 序列里随机抽一个 frame pair。
- 每个 frame pair 内，从 active pixels 中随机抽 `batch_size` 个像素。
- 每个 epoch 打乱 sequence 顺序。

所以它更准确的描述是：

```text
online stochastic replay over raw simulation trajectories,
with a per-sequence pixel exposure budget of 60000 and per-update active-pixel mini-batches of 5000.
```

如果在组会或论文说明里要避免歧义，可以写成：

> We do not maintain a persistent replay buffer. Instead, for each sequence and each epoch, we allocate a fixed active-pixel exposure budget of 60,000. This budget is realized as repeated stochastic frame-pair sampling and active-pixel mini-batch updates, with a mini-batch size of 5,000.

## 输出记录

每次训练会在输出目录保存：

```text
config.json
loss_history.json
loss_curve.png
checkpoints/
    epoch_XXXX.pt
    final.pt
```

`config.json` 会记录：

- `total_budget`
- `n_epochs`
- `n_step`
- `total_pixels_per_seq`
- `batch_size`
- `n_updates_per_seq`
- `T_limit`
- `filter_zero_labels`
- 数据路径、样本数、网络结构、seed、device

因此后续分析 mini-batch / replay 设置时，优先查看每个 run 的 `config.json`，不要只看文件夹名。

## 一句话总结

Q-PIGEON 的 replay 回放操作不是持久 replay buffer，而是每条序列每个 epoch 分配约 60000 个 active-pixel 的训练曝光预算；代码把这个预算拆成 `ceil(60000 / 5000)=12` 次 update，每次随机抽一个真实 frame pair，执行模型 `n_step` rollout，再从该 frame pair 的 active boundary pixels 中随机抽最多 5000 个像素计算 MSE loss 并更新网络。
