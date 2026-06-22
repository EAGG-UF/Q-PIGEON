# Baseline 训练与评估流程说明

本文说明当前 `baseline/` 目录中的 baseline 是如何训练、评估、调度和保存结果的。这里讨论的是当前 sweep 入口实际使用的 baseline：

- `fullyconv`
- `unet`
- `convlstm`
- `primme`

代码中还有 `baseline/rnn/`，但当前 `baseline/job_specs.py` 的 `MODEL_ORDER` 和 `baseline/run_single_job.py` 没有把 RNN 纳入当前主 sweep 调度。因此本文把 RNN 视为保留/旁支实现，不作为当前 baseline 主流程的一部分。

## 总体入口

当前 baseline 的主入口有两层：

```text
baseline/run_all_baselines.py
    -> baseline/schedule_sweep.py
        -> baseline/run_single_job.py
            -> 各模型 train_xxx(...)
            -> 各模型 run_test_xxx(...)
```

如果直接运行：

```bash
python baseline/run_all_baselines.py
```

它会进入 `schedule_sweep.py`，根据 sweep grid 生成任务，并把任务分配到空闲 GPU 上。每一个具体任务最终都通过：

```bash
python baseline/run_single_job.py \
  --model <fullyconv|unet|convlstm|primme> \
  --feature <boundary|distance|ecr> \
  --n-samples <N> \
  --n-step <K> \
  --seed <S> \
  --cuda-device <GPU_ID>
```

其中 `primme` 不需要 `--feature`，因为它使用 raw PRIMME feature/action 机制；其他 image baseline 是 single-feature 预测模型，需要指定 `boundary`、`distance` 或 `ecr`。

## Sweep 配置

`baseline/job_specs.py` 定义了主 sweep 网格：

```text
FEATURES = ["boundary", "distance", "ecr"]
SWEEP_N_SAMPLES = [1, 5, 10, 20]
SWEEP_N_STEPS = [1, 5, 10, 15, 20]
SEED_LIST = [10, 20, 30, 40, 50]
TOTAL_BUDGET = 1000
H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
SEQ_IDX = -1
N_STEPS_TEST = 100
T_LIMIT = 100
```

`schedule_sweep.py` 的 one-click 默认值目前只跑 `boundary` feature：

```text
ONE_CLICK_FEATURES = ["boundary"]
```

但代码本身支持 `boundary`、`distance`、`ecr` 三种 feature。GPU 调度层会根据模型预估显存需求和 `nvidia-smi` 查询结果，优先尝试 small GPU，再使用 big GPU。任务状态写入：

```text
./data/result/baseline_scheduler_state.json
```

日志写入：

```text
./data/result/baseline_scheduler_logs/
```

## Baseline 的数据表示

除 `primme` 外，fullyconv、unet、convlstm 都训练 single-feature image-to-image 模型。它们不是直接预测 grain ID，而是把 grain ID 图转换成一个 feature channel。

转换逻辑在 `baseline/qa_common.py`：

```text
boundary -> boundary mask
distance -> boundary distance map
ecr      -> equivalent circle radius map
```

具体定义：

- `boundary`
  - 每个像素是否位于 grain boundary。
  - loss 使用 BCE。
- `distance`
  - grain interior 到 boundary 的归一化距离图。
  - loss 使用 L1。
- `ecr`
  - 每个 grain 的 equivalent circle radius，并归一化到 `[0, 1]`。
  - loss 使用 L1。

相关函数：

```text
ids_to_qa_channels(...)
ids_to_feature_channel(...)
single_feature_loss(...)
```

`SingleFeatureFrameDataset` 会调用主工程的 `GrainDataset` 加载原始 HDF5 序列，但把原始 grain ID frame pair 转换成 feature frame pair：

```text
current_ids   -> current_feature
future_ids    -> future_feature
```

每次训练抽样仍然是随机 frame pair：

```text
im_cur = seq[t]
im_next = seq[t + n_step]
```

只是 image baseline 学的是：

```text
feature(im_cur) -> feature(im_next)
```

而不是 Q-PIGEON 的 active-pixel action label。

## 共同训练预算

所有当前 baseline 都使用同一种 epoch budget 设计：

```python
n_epochs = max(1, total_budget // total_sequences)
```

baseline sweep 中 `TOTAL_BUDGET=1000`。所以如果 `n_samples=20`，则：

```text
total_sequences = 20
n_epochs = 1000 // 20 = 50
```

如果 `n_samples=1`：

```text
n_epochs = 1000
```

这与 Q-PIGEON 的主训练思路类似：改变训练序列数量时，保持大致固定的 total sequence exposure。

注意 baseline image models 没有 Q-PIGEON 那种 `total_pixels_per_seq=60000` 和 `batch_size=5000` 的 active-pixel mini-batch 机制。fullyconv、unet、convlstm 的一次 update 是整张 feature image 的一次监督；primme baseline 则沿用 active boundary pixel 的 PRIMME-style label 训练，但没有主 Q-PIGEON 训练里那个每序列 60000 pixel budget 的内层循环。

## fullyconv baseline

### 训练入口

```text
baseline/fullyconv/train_fullyconv_single.py
train_fullyconv_single(...)
```

`run_single_job.py` 中的默认配置：

```text
hidden_ch = 48
depth = 6
padding_mode = "circular"
lr = 3e-4
grad_clip = 1.0
save_every = 10
```

### 训练流程

每个 epoch：

1. 打乱 sequence 顺序。
2. 对每条 sequence 随机抽一个 frame pair。
3. 把 grain ID 转成指定 feature channel。
4. 从 `current_feature` 出发，把模型递归 rollout `n_step` 次。
5. 只用最终预测 `pred` 和 `future_feature` 计算 loss。
6. 反向传播，gradient clipping，AdamW 更新。

rollout 逻辑在 `qa_common.py`：

```python
def rollout_image_model(model, x_init, n_step):
    cur = x_init
    for _ in range(n_step):
        pred = model(cur)
        cur = pred
    return pred
```

这意味着训练协议是 final-step supervision：中间预测不单独算 loss，只监督第 `n_step` 步的输出。

### Loss

`single_feature_loss(...)` 根据 feature 类型选择：

```text
boundary -> binary_cross_entropy
distance -> l1_loss
ecr      -> l1_loss
```

### 输出

训练输出目录格式：

```text
<result_root>/fullyconv/<feature>/train/<run_name>/
    config.json
    loss_history.json
    epoch_mean_history.json
    loss_curve.png
    checkpoints/
        epoch_XXXX.pt
        final.pt
```

## U-Net baseline

### 训练入口

```text
baseline/unet/train_unet_single.py
train_unet_single(...)
```

`run_single_job.py` 中的默认配置：

```text
base_ch = 32
padding_mode = "circular"
lr = 3e-4
grad_clip = 1.0
save_every = 10
```

### 训练流程

U-Net 的训练协议与 fullyconv 完全一致：

```text
current feature image
    -> model rollout n_step times
    -> final pred
    -> compare with future feature image
```

每条 sequence 每个 epoch 抽一个随机 frame pair，整张 feature image 作为一个 update。loss 仍由 feature 类型决定：

```text
boundary -> BCE
distance/ecr -> L1
```

### 输出

```text
<result_root>/unet/<feature>/train/<run_name>/
    config.json
    loss_history.json
    epoch_mean_history.json
    loss_curve.png
    checkpoints/
        epoch_XXXX.pt
        final.pt
```

## ConvLSTM baseline

### 训练入口

```text
baseline/convlstm/train_convlstm_single.py
train_convlstm_single(...)
```

`run_single_job.py` 中的默认配置：

```text
base_ch = 32
lstm_hid = None
lstm_layers = 2
padding_mode = "circular"
lr = 1e-4
loss_t = 20
loss_e = 60
grad_clip = 1.0
save_every = 10
```

### 训练流程

ConvLSTM 同样使用 single-feature frame pair，但模型输入多一个时间维：

```text
current_feature.unsqueeze(1)
```

rollout 逻辑：

```python
for _ in range(n_step):
    pred = model(current, n_out=1)
    current = pred
return pred
```

训练时对最终预测和 `future_feature` 计算 adaptive loss。它使用 AMP：

```text
torch.amp.autocast(...)
torch.amp.GradScaler(...)
```

如果在 CUDA 上训练，会启用混合精度。

### Loss

ConvLSTM 使用 `AdaptiveLoss`，由三部分组成：

```text
loss = alpha * MSE + beta * (1 - SSIM) + gamma * boundary_preservation
```

权重由 epoch 和 `loss_t/loss_e` 控制，会随训练进度变化。训练时保存：

```text
detail_history.json
```

里面包含：

```text
l_mse
l_ssim
l_bp
```

### 输出

```text
<result_root>/convlstm/<feature>/train/<run_name>/
    config.json
    loss_history.json
    detail_history.json
    loss_curve.png
    checkpoints/
        epoch_XXXX.pt
        final.pt
```

## PRIMME baseline

### 训练入口

```text
baseline/primme/train_primme.py
train_primme(...)
```

`run_single_job.py` 中的默认配置：

```text
obs_dim = 17
act_dim = 17
lr = 5e-5
reg = 1.0
pad_mode = "circular"
grad_clip = 1.0
save_every = 20
```

PRIMME baseline 与 fullyconv/unet/convlstm 不同：它不是 single-feature image-to-image 预测，而是使用 raw PRIMME features 和 action labels。

### 训练数据

`PRIMMESequenceDataset.sample_sequence(seq_idx)` 会从某条序列中随机抽：

```text
seq[t : t + n_step + 1]
```

也就是长度为 `n_step + 1` 的真实序列片段。

### 训练流程

每个 update 中：

1. 取真实片段 `im_seq`。
2. `current = im_seq[0:1]`，`target = im_seq[-1:]`。
3. 如果 `n_step > 1`，先让模型在 `torch.no_grad()` 下 rollout `n_step - 1` 次。
4. 用 rolled `current` 和真实 `target` 构造 `label_seq`。
5. 调用 `compute_primme_labels_from_sequence(...)` 生成 action labels。
6. 用 `compute_features(...)` 提取 active boundary pixels。
7. 只对 active pixels 计算 MSE loss。
8. backward、gradient clipping、Adam 更新。
9. 额外计算一次 final-step pixel accuracy。

训练协议记录为：

```text
primme_multistep_rollout_final_supervision_detached
```

这里的 `detached` 指中间 rollout 不通过计算图反传。

### Loss 与指标

PRIMME baseline 使用：

```text
MSE(outputs, labels)
```

此外保存：

```text
accuracy_history.json
```

其中 accuracy 是最终一步预测 grain ID 与真实 `target` 的逐像素相等比例。

### 输出

```text
<result_root>/primme/train/<run_name>/
    config.json
    loss_history.json
    accuracy_history.json
    loss_curve.png
    checkpoints/
        epoch_XXXX.pt
        final.pt
```

## 训练结果复用：run_or_skip

`baseline/sweep_utils.py` 的 `build_run_or_skip(...)` 是当前 baseline 单任务的核心包装器。

它先根据 expected config 去 result root 下找已有训练：

```text
<result_root>/train/*/config.json
<result_root>/train/*/checkpoints/final.pt
```

如果存在 config 匹配且 `final.pt` 存在，则不重新训练：

```text
train_status = "reused"
```

否则调用对应的 `train_fn(...)`：

```text
train_status = "trained"
```

训练完成后，它再检查测试结果：

```text
<result_root>/test/<run_name>/metrics.json
```

如果存在，就复用：

```text
test_status = "reused"
```

否则调用对应的 `test_fn(...)`：

```text
test_status = "tested"
```

因此 baseline sweep 是 resume/cache-aware 的。重复运行不会盲目覆盖已有完成结果，而是根据 config 和 metrics 自动跳过。

## Baseline 评估流程

四类 baseline 的评估都从 `run_single_job.py` 调用对应 test 函数：

```text
fullyconv -> run_test_fullyconv_single(...)
unet      -> run_test_unet_single(...)
convlstm  -> run_test_convlstm_single(...)
primme    -> run_test_primme(...)
```

共同评估设置来自 `job_specs.py`：

```text
SEQ_IDX = -1
N_STEPS_TEST = 100
```

也就是说默认使用 HDF5 中最后一条序列作为测试参考，从其第 0 帧开始 rollout，最多 rollout 100 步。

### fullyconv / U-Net / ConvLSTM 评估

image baseline 评估步骤：

1. 加载 `final.pt`。
2. 从 checkpoint 的 `train_config` 重建模型。
3. 读取 ground-truth grain ID 序列。
4. 把 `gt_ids[0]` 转成对应 feature channel。
5. 自回归 rollout：
   - fullyconv/unet: `pred = model(current)`
   - convlstm: `pred = model(current, n_out=1)`
6. 每一步把预测 clamp 到 `[0, 1]`，作为下一步输入。
7. 保存 feature-level 结果和可视化。

输出目录：

```text
<result_root>/<model>/<feature>/test/<run_name>/
    metrics.json
    pred_feature.npy
    gt_feature.npy
    gt_ids.npy
    feature_curve.png
    <feature>_comparison.png
    <feature>_rollout.gif
```

`feature_curve.png` 比较预测 feature mean 和 GT feature mean。`<feature>_comparison.png` 展示若干时间点的预测/真实 feature 图。GIF 展示预测与 GT feature 的 side-by-side rollout。

注意：这些 image baseline 的评估主要是 feature-level evaluation，不是直接输出 grain ID 的物理演化。它们保留 `gt_ids.npy` 是为了从真实 grain ID 计算 GT feature。

### PRIMME baseline 评估

PRIMME baseline 评估步骤：

1. 加载 `final.pt`。
2. 从 `train_config` 重建 `PRIMMEModel`。
3. 读取 ground-truth grain ID 序列。
4. 用 `gt_ids[0]` 作为初始 grain ID image。
5. 自回归调用：

```python
current, _, _ = model.step(current.clone(), evaluate=False)
```

6. 每一步直接得到预测 grain ID。
7. 保存 grain-area curve、ID comparison、预测/真实 `.npy`。

输出目录：

```text
<result_root>/primme/test/<run_name>/
    metrics.json
    pred_ids.npy
    gt_ids.npy
    grain_area_curve.png
    id_comparison.png
```

PRIMME 的评估是 ID-level evaluation，和 Q-PIGEON 主模型评估更接近。

## Scheduler 如何避免重复任务

`schedule_sweep.py` 有两层避免重复：

1. 内存/状态文件层
   - 已完成任务记录在 `baseline_scheduler_state.json` 的 `done` 字段。
   - 失败任务记录在 `failed` 字段。
   - small GPU OOM 任务会记录在 `small_gpu_oom_jobs`，后续不再派到 small GPU。

2. 磁盘 cache 层
   - 启动时扫描已有训练和测试结果。
   - 如果 config 匹配且测试 `metrics.json` 存在，就把任务标记为 disk-cache complete。

这使得 baseline sweep 可以中断后重启，也可以在已有部分结果的情况下继续补跑。

## Baseline 与 Q-PIGEON 主训练的关键差异

主要差异如下：

1. 监督对象不同
   - Q-PIGEON：active boundary pixel 的 action/Q label。
   - fullyconv/unet/convlstm：整张 feature image 的下一步 feature。
   - PRIMME baseline：active boundary pixel 的 PRIMME raw action label。

2. mini-batch 机制不同
   - Q-PIGEON：每条序列每个 epoch 有 `total_pixels_per_seq=60000` 的 active-pixel exposure budget，每次 update 抽 `batch_size=5000` active pixels。
   - image baseline：每条序列每个 epoch 通常抽一个 frame pair，整张 feature image 作为一个 update。
   - PRIMME baseline：每条序列每个 epoch 抽一个 sequence segment，对 active pixels 算 loss，但没有 60000 pixel-budget 内层循环。

3. rollout 监督相似但实现不同
   - Q-PIGEON：模型通过 argmax action 更新 grain ID，最后一步对 action label 算 MSE。
   - image baseline：模型直接递归预测 feature image，最后一步对 feature image 算 BCE/L1/adaptive loss。
   - PRIMME：模型先 detached rollout，再对 final state 生成 action label 做 MSE。

4. 评估输出不同
   - Q-PIGEON / PRIMME：可以直接得到 grain ID rollout 和 grain area curve。
   - image baseline：主要得到 feature rollout、feature mean curve、feature comparison 和 GIF。

## 推荐阅读顺序

如果要从代码验证本文，推荐按下面顺序读：

1. `baseline/job_specs.py`
   - 看 sweep grid、budget、test steps。
2. `baseline/run_single_job.py`
   - 看每个模型的默认超参数和 train/test dispatch。
3. `baseline/sweep_utils.py`
   - 看结果复用逻辑。
4. `baseline/qa_common.py`
   - 看 feature 生成、dataset、loss、visualization。
5. 对应模型脚本：
   - `baseline/fullyconv/train_fullyconv_single.py`
   - `baseline/unet/train_unet_single.py`
   - `baseline/convlstm/train_convlstm_single.py`
   - `baseline/primme/train_primme.py`
6. 对应测试脚本：
   - `baseline/fullyconv/test_fullyconv_single.py`
   - `baseline/unet/test_unet_single.py`
   - `baseline/convlstm/test_convlstm_single.py`
   - `baseline/primme/test_primme.py`

## 一句话总结

当前 baseline sweep 通过 `schedule_sweep.py` 生成并调度 fullyconv、U-Net、ConvLSTM 和 PRIMME 四类任务；每个任务由 `run_single_job.py` 统一检查缓存、训练、评估。fullyconv/U-Net/ConvLSTM 学习 single-feature image rollout，默认用 final-step supervision；PRIMME baseline 使用 raw PRIMME action-label 训练。评估时 image baseline 保存 feature-level 曲线/对比/GIF，PRIMME 保存 grain-ID rollout 和 grain-area curve。
