# HiDDeN 实验全流程

这份文档把当前仓库里从主模型训练、评估、论文实验、独立 secrecy 实验到结果汇总的完整流程串起来，方便按顺序推进复现。

## 0. 开始前准备

### 0.1 环境

先安装依赖：

```bash
pip install -r requirements.txt
pip install tensorboard
```

### 0.2 数据

推荐目录结构：

```text
dataset/
  train2014/
  val2014/
```

默认逻辑：

- 有 `val2014` 时，直接作为验证集
- 没有 `val2014` 时，从 `train2014` 自动切一部分做验证

### 0.3 默认配置

主配置文件：

- [hidden_base.yaml](file:///D:/code/watermarking/HiDDeN/configs/hidden_base.yaml)

重点确认这些字段：

- `experiment.name`
- `dataset.image_size`
- `model.message_length`
- `noise.transmission_noise_type`
- `training.batch_size`
- `training.epochs`

## 1. 第一阶段：训练主 watermark 模型

先训练一版主模型，后续所有评估、鲁棒性实验和独立 stegalyzer 都依赖这个 checkpoint。

### 1.1 跑基础训练

```bash
python train.py --config configs/hidden_base.yaml
```

如果你只是先检查链路，建议先用：

- `noise.transmission_noise_type: identity`
- 较小 epoch

### 1.2 恢复训练

```bash
python train.py --config configs/hidden_base.yaml --resume run/hidden_lua_aligned/checkpoints/epoch_005.pt
```

### 1.3 训练产物

默认输出目录：

```text
run/<experiment_name>/
  logs/
  checkpoints/
  samples/
```

重点关注：

- `checkpoints/epoch_XXX.pt`
- `samples/train_epoch_XXX.png`
- `samples/val_epoch_XXX.png`

### 1.4 训练监控

```bash
tensorboard --logdir run
```

重点看：

- `train/*`
- `val/*`
- `train/images`
- `val/images`

## 2. 第二阶段：评估单个 checkpoint

训练出可用 checkpoint 后，先不要急着跑论文表格，先对单个模型做标准评估。

### 2.1 标准评估

```bash
python eval.py --config configs/hidden_base.yaml --checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt
```

### 2.2 常用变体

评估训练集：

```bash
python eval.py --config configs/hidden_base.yaml --checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt --split train
```

限制样本数快速检查：

```bash
python eval.py --config configs/hidden_base.yaml --checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt --limit 512
```

覆盖噪声类型评估：

```bash
python eval.py --config configs/hidden_base.yaml --checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt --noise-type jpegn
```

### 2.3 核心指标

先看这几项就够：

- `BPP`
- `PSNR`
- `image_PSNR_Y`
- `Bit_Accuracy`
- `message_BER`
- `message_NC`
- `Detection_Accuracy`
- `Detection_Error`

### 2.4 评估输出

```text
run/<experiment_name>/evaluation/<split>_metrics.json
```

## 3. 第三阶段：按论文实验线逐条跑

建议不要同时铺开所有实验，而是按下面顺序逐条推进。

### 3.1 Robustness 基线

先跑单噪声实验：

```bash
python exp/exp01_identity.py
python exp/exp02_dropout.py
python exp/exp03_crop.py
python exp/exp04_cropout.py
python exp/exp05_gaussian.py
python exp/exp06_jpegu.py
python exp/exp07_jpegq.py
python exp/exp08_jpegn.py
python exp/exp09_quantization.py
python exp/exp10_resize.py
```

每个实验训练完成后，都跑一次：

```bash
python eval.py --config configs/hidden_base.yaml --checkpoint <你的checkpoint路径>
```

### 3.2 Payload / BPP 扫描

```bash
python exp/exp11_payload_10.py
python exp/exp12_payload_50.py
python exp/exp13_payload_100.py
```

流程：

1. 分别训练
2. 分别评估
3. 汇总看 BPP 和 PSNR / BER 的关系

### 3.3 Adversarial training 消融

```bash
python exp/exp14_no_adv.py
python exp/exp15_with_adv.py
```

流程：

1. 用尽量一致的 epoch 和数据设置训练
2. 分别评估
3. 对比 `PSNR / BER / NC / Detection_Accuracy`

### 3.4 JPEG 近似训练 vs 真实 JPEG 测试

```bash
python exp/exp16_jpegu_train.py
python exp/exp17_jpegq_train.py
python exp/exp18_jpegn_eval.py --config configs/hidden_base.yaml --checkpoint <你的checkpoint路径>
```

流程：

1. 用 `jpegu` 或 `jpegq` 训练
2. 再用 `jpegn` 做真实 JPEG 测试
3. 对比训练噪声和测试噪声之间的差异

## 4. 第四阶段：独立 secrecy / stegalyzer 实验

这条线和主 watermark 指标分开汇报。

### 4.1 训练独立 stegalyzer

```bash
python train_stegalyzer.py --config configs/hidden_base.yaml --watermark-checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt
```

或者用实验包装脚本：

```bash
python exp/exp19_stegalyzer.py --watermark-checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt
```

如果你要让正类变成“经过 noiser 的图”，用：

```bash
python exp/exp19_stegalyzer.py --watermark-checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt --image-kind noised
```

### 4.2 评估独立 stegalyzer

```bash
python eval_stegalyzer.py --config configs/hidden_base.yaml --name hidden_exp_stegalyzer
```

重点指标：

- `Detection_Accuracy`
- `Detection_Error`
- `cover_TN`
- `stego_TP`

### 4.3 secrecy 输出位置

```text
run/<experiment_name>/stegalyzer/<name>/
  checkpoints/
  evaluation/
  metadata.json
```

## 5. 第五阶段：统一汇总结果

### 5.1 汇总 watermarking 实验

```bash
python summarize_results.py
python summarize_results.py --split val
python summarize_results.py --split val --sort-by split,bpp,label
```

默认输出：

```text
run/summary/robustness_table.md
run/summary/robustness_table.csv
```

### 5.2 汇总 secrecy 实验

```bash
python summarize_secrecy_results.py
python summarize_secrecy_results.py --split val
```

默认输出：

```text
run/summary/secrecy_table.md
run/summary/secrecy_table.csv
```

## 6. 推荐执行顺序

如果你是第一次完整复现，建议按这个顺序：

1. 先训练 `identity` 主模型，确认训练链路正常
2. 跑一次 `eval.py`，确认 checkpoint 能正常评估
3. 跑 robustness 单噪声实验
4. 跑 payload / BPP 扫描
5. 跑 adversarial 消融
6. 跑 JPEG 近似训练 vs 真实测试
7. 最后补独立 secrecy / stegalyzer
8. 分别汇总 watermarking 表和 secrecy 表

## 7. 每个实验建议记录什么

每次跑完一个实验，至少记录这些内容：

- 实验名
- 配置文件
- 关键覆盖参数
- 使用的 checkpoint
- 训练 epoch
- 评估 JSON 路径
- 主要指标结论
- 是否进入最终汇总表

可以按下面模板记：

```text
实验名:
checkpoint:
训练配置:
评估结果:
结论:
备注:
```

## 8. 一条最小闭环示例

如果你现在只想跑通一条完整链路，可以直接照这个顺序：

```bash
python train.py --config configs/hidden_base.yaml
python eval.py --config configs/hidden_base.yaml --checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt
python exp/exp19_stegalyzer.py --watermark-checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt
python eval_stegalyzer.py --config configs/hidden_base.yaml --name hidden_exp_stegalyzer
python summarize_results.py --split val
python summarize_secrecy_results.py --split val
```

这样你会同时得到：

- 主 watermark 模型评估结果
- 独立 secrecy 检测结果
- watermarking 汇总表
- secrecy 汇总表
