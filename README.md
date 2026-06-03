# HiDDeN PyTorch 复现

基于 `PyTorch` 的 HiDDeN 论文复现项目，目标是复现论文《HiDDeN: Hiding Data With Deep Networks》中图像水印的训练、推理与鲁棒性实验流程，并尽量靠近作者公开 Lua 实现中的核心模型与噪声语义。

当前项目重点覆盖：

- HiDDeN 编码器、解码器、对抗判别器
- 单实验单噪声的 `transmission_noise_type` 流程
- `identity / dropout / crop / cropout / gaussian / jpeg*` 噪声
- 训练、验证、TensorBoard 监控、checkpoint 自动恢复
- 单图推理与批量推理
- `YUV + UV offset` 训练链路与 RGB 可视化输出

## 论文信息

- 论文：`HiDDeN: Hiding Data With Deep Networks`
- 任务：在图像中嵌入二进制消息，并在多种失真后恢复消息
- 主要模块：
  - Encoder：生成带水印图像
  - Noiser / Transmitter：模拟攻击与失真
  - Decoder：恢复嵌入消息
  - Discriminator：约束水印图像视觉真实性

## 项目结构

```text
HiDDeN/
  configs/                实验配置
  dataset/                数据集目录
  run/                    日志、checkpoint、样例图、推理结果
  src/
    datasets/             数据加载
    engine/               训练流程
    models/               HiDDeN 模型
    noise_layers/         噪声层 / transmitter
    utils/                工具函数
  train.py                训练入口
  infer.py                单图推理入口
  batch_infer.py          批量推理入口
```

## 环境依赖

建议使用 Python 3.10 及以上版本，并优先在带 NVIDIA GPU 的环境下运行训练。

安装依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 当前包含：

- `torch`
- `torchvision`
- `tensorboardX`
- `PyYAML`
- `Pillow`
- `tqdm`

如果你要查看 TensorBoard 页面，还需要额外安装：

```bash
pip install tensorboard
```

## 数据准备

推荐使用 COCO 风格目录。训练器按图片目录递归扫描，不依赖标注文件本身，所以即使没有 `annotations/` 也可以先训练。

推荐目录结构：

```text
dataset/
  train2014/
    COCO_train2014_000000000009.jpg
    ...
  val2014/
    COCO_val2014_000000000042.jpg
    ...
```

数据加载规则：

- 如果存在 `dataset/val2014`，训练器直接将其作为验证集
- 如果不存在 `dataset/val2014`，训练器会从 `dataset/train2014` 按 `dataset.val_split_ratio` 自动切出验证集
- 图像会在读取时统一缩放到配置中的 `image_size`
- 当 `color_mode: yuv` 时，训练输入会转到 `YUV` 空间，并对 `U/V` 通道加 `uv_offset`

## 默认配置说明

默认实验配置位于 `configs/hidden_base.yaml`。当前配置重点如下：

- 数据：
  - `image_size`
  - `color_mode`
  - `uv_offset`
  - `num_workers`
  - `persistent_workers`
  - `prefetch_factor`
- 模型：
  - `message_length`
  - `encoder_feature_depth`
  - `decoder_feature_depth`
  - `adversary_feature_depth`
- 噪声：
  - `transmission_noise_type`
  - `transmission_dropout`
  - `transmission_cropout`
  - `transmission_crop_size`
  - `transmission_gaussian_sigma`
  - `transmission_jpeg_quality`
  - `transmission_jpeg_cutoff`
  - `transmission_jpegu_yd`
  - `transmission_jpegu_yc`
  - `transmission_jpegu_uvd`
  - `transmission_jpegu_uvc`
- 训练：
  - `batch_size`
  - `learning_rate`
  - `use_amp`
  - `log_interval`
  - `save_interval`

## 训练

### 启动训练

```bash
python train.py --config configs/hidden_base.yaml
```

说明：

- 默认使用 `PyTorch DataLoader` 在线读图
- 已开启 `AMP` 混合精度训练
- `checkpoint` 默认每 `5` 个 epoch 保存一次
- 如果当前实验目录下存在旧 checkpoint，训练会自动恢复最新断点继续训练

### 手动指定断点恢复

```bash
python train.py --config configs/hidden_base.yaml --resume run/hidden_lua_aligned/checkpoints/epoch_005.pt
```

### 训练输出目录

训练产物默认写入：

```text
run/<experiment_name>/
  logs/                   TensorBoard 日志
  checkpoints/            模型权重
  samples/                每轮样例图
```

## TensorBoard 监控

启动方式：

```bash
tensorboard --logdir run
```

如果系统里没有 `tensorboard` 命令，也可以使用：

```bash
python -m tensorboard.main --logdir run
```

当前记录内容包括：

- `train_step/*`：按 step 记录的损失与误码率
- `val_step/*`：按 step 记录的验证指标
- `train/*`：按 epoch 汇总的训练指标
- `val/*`：按 epoch 汇总的验证指标
- `train/images` 与 `val/images`：原图 + 水印图 + 差分图拼接预览

主要标量项包括：

- `total_loss`
- `image_loss`
- `message_loss`
- `adversarial_loss`
- `discr_cover_loss`
- `discr_encoded_loss`
- `bitwise_error`

## 推理

### 单图推理

训练完成后，可以对单张图片嵌入消息并尝试解码：

```bash
python infer.py --config configs/hidden_base.yaml --input path/to/image.jpg
```

手动指定消息：

```bash
python infer.py --config configs/hidden_base.yaml --input path/to/image.jpg --message 010101010101010101010101010101
```

手动指定 checkpoint：

```bash
python infer.py --config configs/hidden_base.yaml --input path/to/image.jpg --checkpoint run/hidden_lua_aligned/checkpoints/epoch_010.pt
```

### 批量推理

```bash
python batch_infer.py --config configs/hidden_base.yaml --input-dir dataset/train2014 --limit 10
```

支持参数：

- `--pattern`：匹配文件类型
- `--limit`：限制处理张数
- `--message`：指定统一消息
- `--checkpoint`：指定模型权重

### 推理输出内容

推理脚本默认会自动加载当前实验目录下最新的 checkpoint，并把结果写入 `run/<实验名>/inference/` 或 `run/<实验名>/inference/batch/`。

输出包括：

- 水印图
- 差分图
- 原图 / 水印图 / 差分图拼接预览
- 输入消息与解码消息的 JSON 结果

## 噪声层说明

当前项目支持以下 `transmission_noise_type`：

- `identity`
- `dropout`
- `cropout`
- `crop`
- `gaussian_blur`
- `jpeg`
- `jpeg_test`
- `jpegn`
- `jpegu`
- `jpegq`
- `jpegq+`

其中：

- `identity`：无噪声基线
- `dropout`：按像素替换为原图
- `cropout`：随机区域替换为原图
- `crop`：随机裁剪
- `gaussian_blur`：高斯模糊
- `jpegn`：实际 JPEG 压缩路径，最慢
- `jpegu`：更接近作者 `DCT_layer.lua` 的 Y/UV 分通道 DCT 掩码
- `jpegq / jpegq+`：基于量化矩阵概率的频域 dropout

建议训练顺序：

1. 先用 `identity` 检查训练链路是否正常
2. 再尝试 `dropout / cropout / gaussian_blur`
3. 最后再上 `jpegu / jpegq / jpegn` 做更重的鲁棒性实验

## 致谢

感谢 HiDDeN 论文作者及其公开 Lua 实现，为本仓库的结构对齐与噪声路径实现提供了重要参考。
