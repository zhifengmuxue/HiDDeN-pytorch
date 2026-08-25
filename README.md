# HiDDeN PyTorch 复现

基于 PyTorch 的 [HiDDeN: Hiding Data With Deep Networks](https://arxiv.org/abs/1807.09937) 论文复现。

## 环境依赖

```bash
pip install -r requirements.txt
```

## 数据准备

COCO 风格目录，放到 `dataset/` 下：

```text
dataset/
  train2014/
  val2014/        # 可选，不存在时自动从 train2014 切分
```

## 训练

```bash
python train.py --config configs/hidden_base.yaml
python train.py --config configs/hidden_combined.yaml   # 随机攻击层 + 多尺度训练
python train.py --config configs/hidden_base.yaml --resume run/<name>/checkpoints/best.pt
```

训练输出写入 `run/<experiment_name>/`：

- `logs/` — TensorBoard 日志
- `checkpoints/` — 模型权重（`best.pt` 按验证集 `message_BER` 最优保存）
- `samples/` — 每轮样例图

TensorBoard：

```bash
tensorboard --logdir run
```

## 多尺度训练

`hidden_combined.yaml` 开启了 `dataset.multi_scale: true`：训练时每个 batch 随机采样一个目标尺寸（常见宽高比 × 常见短边），batch 内统一缩放，使模型泛化到任意尺寸的输入图片。

```yaml
dataset:
  multi_scale: true
  short_sides: [128, 144, 160, 176, 192, 208, 224, 240, 256]  # 常见短边
  ratios: [[1, 1], [4, 3], [3, 2], [16, 9], [3, 4], [2, 3], [9, 16]]  # 常见宽高比
  max_long_side: 384  # 长边上限（控制显存）
```

验证集保持固定 `image_size` 尺寸评估，不受影响。

## 评估

```bash
python eval.py --config configs/hidden_base.yaml
python eval.py --config configs/hidden_base.yaml --checkpoint run/<name>/checkpoints/best.pt
```

## 推理

```bash
python infer.py --config configs/hidden_base.yaml --input path/to/image.jpg
python batch_infer.py --config configs/hidden_base.yaml --input-dir dataset/val2014 --limit 10
```

## 噪声层

`configs/hidden_base.yaml` 中 `noise.transmission_noise_type` 支持：

| 类型 | 说明 |
|------|------|
| `identity` | 无噪声基线 |
| `dropout` | 随机像素替换为原图 |
| `cropout` | 随机区域替换为原图 |
| `crop` | 随机裁剪 |
| `gaussian_blur` | 高斯模糊 |
| `jpegu` | DCT 域 Y/UV 分通道掩码 |
| `jpegq` | 量化矩阵概率频域 dropout |
| `jpegn` | 真实 JPEG 压缩（不可导） |
| `quantization` | 像素量化 |
| `resize` | 双线性缩放 |
| `combined` | 多种噪声随机选择（训练时） |
| `concatenated` | 两种噪声串联作用 |

### combined 模式

训练时从多种噪声中**随机选择**一种（匹配原文）：

```yaml
noise:
  transmission_noise_type: combined
  transmission_recipe: all_noise  # 默认
```

可用 recipe：`all_noise`、`crop_drop`、`jpeg_combined`、`gaussian_combined`、`crop+drop`、`resize`

## 配置

默认配置见 `configs/hidden_base.yaml`，主要参数：

- `noise.transmission_noise_type`：噪声类型
- `model.message_length`：消息长度（默认 30 bit）
- `training.batch_size`、`learning_rate`、`epochs`
- `loss.encoder_weight`、`decoder_weight`、`adversary_gradient_scale`
