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
  train_stegalyzer.py     独立 secrecy / steganalyzer 训练入口
  eval_stegalyzer.py      独立 secrecy / steganalyzer 评估入口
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
- `checkpoint` 保存频率由 `training.save_interval` 控制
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

其中：

- `epoch_XXX.pt`：按保存间隔保留的周期 checkpoint
- `best.pt`：当前验证集最优 checkpoint，默认按 `message_BER` 最低保存

主模型 `best.pt` 的具体规则：

- 比较对象是每个 epoch 结束后的验证集结果
- 选择指标是 `message_BER`
- 规则是越低越好，谁的 `message_BER` 更低就覆盖 `checkpoints/best.pt`
- 如果目录里已经有旧的 `best.pt`，恢复训练后会继续沿用这个 best 基线比较，不会重新从头计算
- `train.py` 自动续训时仍默认接着最新的 `epoch_XXX.pt`，不会默认从 `best.pt` 续训
- `eval.py` / `infer.py` / `batch_infer.py` 在不手动传 `--checkpoint` 时，会默认优先使用 `best.pt`，如果不存在再退回最新的 `epoch_XXX.pt`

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

## 实验脚本

`exp/` 目录下提供了一组可直接运行的论文复现实验入口，每个脚本顶部都有中文注释，说明该实验在验证什么。

当前提供的实验包括：

- `exp/exp01_identity.py`
- `exp/exp02_dropout.py`
- `exp/exp03_crop.py`
- `exp/exp04_cropout.py`
- `exp/exp05_gaussian.py`
- `exp/exp06_jpegu.py`
- `exp/exp07_jpegq.py`
- `exp/exp08_jpegn.py`
- `exp/exp09_quantization.py`
- `exp/exp10_resize.py`
- `exp/exp11_payload_10.py`
- `exp/exp12_payload_50.py`
- `exp/exp13_payload_100.py`
- `exp/exp14_no_adv.py`
- `exp/exp15_with_adv.py`
- `exp/exp16_jpegu_train.py`
- `exp/exp17_jpegq_train.py`
- `exp/exp18_jpegn_eval.py`
- `exp/exp19_stegalyzer.py`

运行示例：

```bash
python exp/exp01_identity.py
python exp/exp06_jpegu.py --resume run/hidden_exp_identity/checkpoints/epoch_005.pt
```

这些脚本会在基础配置上自动改写：

- `experiment.name`
- `noise.transmission_noise_type`

并支持通过参数覆盖：

- `--resume`
- `--epochs`
- `--batch-size`
- `--learning-rate`
- `--message-length`
- `--adversary-gradient-scale`
- `--device`

### Payload / BPP 扫描

如果你要复现论文里的 capacity 维度，可以直接跑下面几组 payload 扫描脚本：

```bash
python exp/exp11_payload_10.py
python exp/exp12_payload_50.py
python exp/exp13_payload_100.py
```

这几组实验当前默认都使用 `identity` transmitter，便于先聚焦容量变化本身。

推荐流程：

1. 先分别训练不同 payload
2. 对每个实验运行 `eval.py`
3. 再运行 `summarize_results.py --split val --sort-by split,bpp,label`

这样就可以直接得到按 `BPP` 排序的容量对照表。

### Adversarial training 消融

如果你要复现论文里“对抗训练是否改善视觉质量”的结论，可以直接跑下面两组脚本：

```bash
python exp/exp14_no_adv.py
python exp/exp15_with_adv.py
```

推荐流程：

1. 用相同训练轮数分别跑 `no_adv` 和 `with_adv`
2. 分别运行 `eval.py`
3. 再运行 `summarize_results.py --split val --sort-by split,adversary_gradient_scale,label`

这样就可以直接对比：

- `PSNR`
- `message_BER`
- `message_NC`
- `Detection_Accuracy`

### JPEG 近似训练 vs 真实 JPEG 测试

如果你要复现论文里“JPEG 不可导，但可以用近似训练，再用真实 JPEG 测试”的路线，可以用下面这组脚本：

```bash
python exp/exp16_jpegu_train.py
python exp/exp17_jpegq_train.py
python exp/exp18_jpegn_eval.py --config configs/hidden_base.yaml --checkpoint run/hidden_exp_jpegu_train/checkpoints/epoch_010.pt
```

推荐流程：

1. 先用 `exp16_jpegu_train.py` 或 `exp17_jpegq_train.py` 训练
2. 再用 `exp18_jpegn_eval.py` 在真实 `jpegn` 路径下评估
3. 最后运行 `summarize_results.py --split val --sort-by split,eval_noise_type,label`

这样就可以把：

- 近似训练结果
- 真实 JPEG 测试结果

放到一张表里对照。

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

## 评估

项目根目录新增了 [eval.py](file:///D:/code/watermarking/HiDDeN/eval.py)，用于按原版 `tester.lua` 风格评估当前 checkpoint。

示例：

```bash
python eval.py --config configs/hidden_base.yaml
python eval.py --config configs/hidden_base.yaml --checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt
python eval.py --config configs/hidden_base.yaml --split train --limit 512
python eval.py --config configs/hidden_base.yaml --checkpoint run/hidden_exp_jpegu_train/checkpoints/epoch_010.pt --noise-type jpegn
```

`eval.py` 当前输出的核心指标包括：

- `BPP`
- `loss`
- `PSNR`
- `rel_image_distortion`
- `image_diff_mean`
- `image_diff_max`
- `image_diff_var`
- `image_diff_L2`
- `image_PSNR_Y`
- `image_PSNR_U`
- `image_PSNR_V`
- `rel_message_distortion`
- `message_diff_mean`
- `message_diff_max`
- `message_diff_var`
- `message_diff_L2`
- `Bit_Accuracy`
- `message_BER`
- `message_NC`
- `Detection_Accuracy`
- `Detection_Error`
- `adv_loss`
- `adv_TP`
- `adv_TN`

其中 `PSNR` 当前与 `image_PSNR_Y` 一致，表示亮度通道的 `PSNR-Y`；如果使用默认 `yuv` 配置，还会额外输出 `image_PSNR_U` 和 `image_PSNR_V`。

同时还会输出原版 `confusion.lua` 风格的：

- `message_confusion`
- `image_confusion`

评估结果默认保存到：

```text
run/<experiment_name>/evaluation/<split>_metrics.json
```

## 独立 Stegalyzer

如果你不想复用主训练里的 discriminator，而是要补论文里更接近 secrecy / steganalysis 口径的独立检测器，可以直接使用新增的 [train_stegalyzer.py](file:///D:/code/watermarking/HiDDeN/train_stegalyzer.py) 和 [eval_stegalyzer.py](file:///D:/code/watermarking/HiDDeN/eval_stegalyzer.py)。

这条流程会：

- 冻结已经训练好的 watermark 模型
- 用 cover image 在线生成对应的 stego image
- 单独训练一个二分类检测器，而不是复用主模型里的 adversary
- 单独输出 `Detection_Accuracy / Detection_Error`

### 训练独立检测器

```bash
python train_stegalyzer.py --config configs/hidden_base.yaml --watermark-checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt
python train_stegalyzer.py --config configs/hidden_base.yaml --name secrecy_encoded --epochs 20
python train_stegalyzer.py --config configs/hidden_base.yaml --image-kind noised
```

如果你想和前面的 `exp/exp01~exp18` 一样，从 `exp/` 目录直接启动，也可以使用：

```bash
python exp/exp19_stegalyzer.py --watermark-checkpoint run/hidden_lua_aligned/checkpoints/epoch_001.pt
```

常用参数：

- `--watermark-checkpoint`：指定已经训练好的主模型权重
- `--name`：独立 stegalyzer 实验名
- `--image-kind encoded|noised`：正类使用编码图还是经过 noiser 的图
- `--feature-depth` / `--convolutions`：覆盖检测器结构，默认沿用主模型 adversary 配置
- `--train-limit` / `--val-limit`：只用一部分图片快速跑 secrecy 实验

训练输出默认写入：

```text
run/<experiment_name>/stegalyzer/<name>/
  logs/
  checkpoints/
  samples/
  evaluation/
  metadata.json
```

其中 `metadata.json` 会记录 watermark checkpoint、检测器结构和 `image_kind`，便于后续评估复用。
`checkpoints/best.pt` 默认按 `Detection_Error` 最低保存。

独立 stegalyzer `best.pt` 的具体规则：

- 比较对象是每个 epoch 结束后的验证集 secrecy 结果
- 选择指标是 `Detection_Error`
- 规则是越低越好，谁的 `Detection_Error` 更低就覆盖 `checkpoints/best.pt`
- 如果目录里已经有旧的 `best.pt`，恢复训练后会继续沿用这个 best 基线比较
- `train_stegalyzer.py` 自动续训时仍默认接着最新的 `epoch_XXX.pt`
- `eval_stegalyzer.py` 在不手动传 `--checkpoint` 时，会默认优先使用 stegalyzer 的 `best.pt`，如果不存在再退回最新的 `epoch_XXX.pt`
- 如果不手动传 `--watermark-checkpoint`，独立 stegalyzer 默认也会优先加载主 watermark 模型的 `best.pt`

### 评估独立检测器

```bash
python eval_stegalyzer.py --config configs/hidden_base.yaml --name independent_stegalyzer
python eval_stegalyzer.py --config configs/hidden_base.yaml --name secrecy_encoded --split train
python eval_stegalyzer.py --config configs/hidden_base.yaml --checkpoint run/hidden_lua_aligned/stegalyzer/independent_stegalyzer/checkpoints/epoch_010.pt
```

`eval_stegalyzer.py` 会输出：

- `Detection_Accuracy`
- `Detection_Error`
- `cover_TN`
- `stego_TP`

默认结果文件为：

```text
run/<experiment_name>/stegalyzer/<name>/evaluation/<split>_metrics.json
```

这部分结果和主 watermark `eval.py` 的鲁棒性指标分开存放，方便单独汇报 secrecy。

### 汇总 secrecy 结果

如果你已经跑了多个独立 stegalyzer 实验，可以使用新增的 [summarize_secrecy_results.py](file:///D:/code/watermarking/HiDDeN/summarize_secrecy_results.py) 单独汇总 secrecy 表，而不是和 watermarking 指标混在一起。

```bash
python summarize_secrecy_results.py
python summarize_secrecy_results.py --split val
python summarize_secrecy_results.py --output-md run/summary/secrecy_table.md --output-csv run/summary/secrecy_table.csv
```

默认扫描路径：

```text
run/*/stegalyzer/*/evaluation/*_metrics.json
```

默认输出：

```text
run/summary/secrecy_table.md
run/summary/secrecy_table.csv
```

默认列包括：

- `watermark_experiment`
- `stegalyzer_name`
- `split`
- `image_kind`
- `message_length`
- `image_size`
- `Detection_Accuracy`
- `Detection_Error`
- `cover_TN`
- `stego_TP`

## 结果汇总

项目根目录新增了 [summarize_results.py](file:///D:/code/watermarking/HiDDeN/summarize_results.py)，用于自动扫描多个实验目录下的评估结果，并生成论文风格的 Markdown/CSV 汇总表。

示例：

```bash
python summarize_results.py
python summarize_results.py --split val
python summarize_results.py --split val --sort-by split,bpp,label
python summarize_results.py --output-md run/summary/robustness_table.md --output-csv run/summary/robustness_table.csv
```

默认会扫描：

```text
run/*/evaluation/*_metrics.json
```

默认输出：

```text
run/summary/robustness_table.md
run/summary/robustness_table.csv
```

当前汇总表默认包含：

- `experiment`
- `label`
- `split`
- `eval_noise_type`
- `message_length`
- `image_size`
- `adversary_gradient_scale`
- `BPP`
- `PSNR`
- `image_PSNR_Y`
- `Bit_Accuracy`
- `message_BER`
- `message_NC`
- `Detection_Accuracy`
- `Detection_Error`
- `checkpoint`

其中 `--sort-by split,bpp,label` 适合查看 payload / BPP 扫描结果，常见可选字段有：

- `experiment`
- `label`
- `split`
- `eval_noise_type`
- `message_length`
- `image_size`
- `adversary_gradient_scale`
- `bpp`
- `psnr`
- `ber`
- `nc`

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
- `combined`
- `concatenated`

其中：

- `identity`：无噪声基线
- `dropout`：按像素替换为原图
- `cropout`：随机区域替换为原图
- `crop`：随机裁剪
- `gaussian_blur`：高斯模糊
- `jpegn`：实际 JPEG 压缩路径，最慢
- `jpegu`：更接近作者 `DCT_layer.lua` 的 Y/UV 分通道 DCT 掩码
- `jpegq / jpegq+`：基于量化矩阵概率的频域 dropout
- `combined`：按固定顺序轮换多种 transmitter，接近 Lua `CombinedTransmitter`
- `concatenated`：把两个 transmitter 串联后依次作用，接近 Lua `ConcatenatedTransmitter`

`combined` 示例：

```yaml
noise:
  transmission_noise_type: combined
  transmission_recipe: all_noise
```

当前支持的 `combined` recipe 包括：

- `all_noise`
- `crop_drop`
- `jpeg_combined`
- `gaussian_combined`
- `crop+drop`
- `resize`

`concatenated` 示例：

```yaml
noise:
  transmission_noise_type: concatenated
  transmission_recipe: dropout0.8_jpegn
```

当前支持的 `concatenated` 基础片段包括：

- `dropout0.8`
- `cropout0.8`
- `crop0.8`
- `gaussian2`
- `jpegn`

建议训练顺序：

1. 先用 `identity` 检查训练链路是否正常
2. 再尝试 `dropout / cropout / gaussian_blur`
3. 最后再上 `jpegu / jpegq / jpegn` 做更重的鲁棒性实验

## 致谢

感谢 HiDDeN 论文作者及其公开 Lua 实现，为本仓库的结构对齐与噪声路径实现提供了重要参考。
