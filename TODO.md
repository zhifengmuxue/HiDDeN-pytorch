# HiDDeN 未完成清单

本文档汇总当前仓库中相对于论文《HiDDeN: Hiding Data With Deep Networks》仍未完整补齐的内容，重点面向后续实验复现与结果整理。

## 1. 论文实验层面未完成

### 1.1 Steganography secrecy 实验

- [x] 增加独立 steganalyzer 训练与评估，而不是仅使用当前训练中的 discriminator
- [x] 输出独立的 detection accuracy / detection error 结果 JSON
- [ ] 整理 secrecy 结果表，和 watermarking 指标分开汇报

### 1.2 不同 BPP / payload 扫描实验

- [ ] 增加不同 `message_length` 的实验配置或脚本
- [ ] 跑出不同 `BPP` 下的 `PSNR`
- [ ] 跑出不同 `BPP` 下的 `BER / Bit Accuracy`
- [ ] 汇总 `BPP -> PSNR / BER / NC` 的论文风格对照表

### 1.3 Robustness 结果表

- [ ] 分别跑 `identity`
- [ ] 分别跑 `dropout`
- [ ] 分别跑 `crop`
- [ ] 分别跑 `cropout`
- [ ] 分别跑 `gaussian_blur`
- [ ] 分别跑 `jpegu`
- [ ] 分别跑 `jpegq`
- [ ] 分别跑 `jpegn`
- [ ] 将各噪声下的 `PSNR / BER / NC` 汇总成统一表格

### 1.4 JPEG 近似训练 vs 真实 JPEG 测试

- [x] 明确用哪一种 JPEG 路径训练（如 `jpegu` 或 `jpegq`）
- [x] 使用 `jpegn` 作为真实 JPEG 测试路径评估
- [ ] 整理“近似训练 / 真实测试”的对照结果

### 1.5 Adversarial training 消融实验

- [x] 增加无 adversary 的实验配置（如 `adversary_gradient_scale = 0`）
- [ ] 对比有 / 无 adversary 时的 `PSNR`
- [ ] 对比有 / 无 adversary 时的 `BER / NC`
- [ ] 形成单独的消融结论

### 1.6 论文对比方法 / baseline

- [ ] 确认论文里涉及的传统方法或已有方法对比项
- [ ] 评估是否复现或引用公开结果
- [ ] 整理和 HiDDeN 当前结果的横向对比表

当前备注：

- baseline 对比实验暂不继续补，优先保留独立 secrecy / steganalyzer 这条线

## 2. 代码与实验基础设施未完成

### 2.1 组合型 transmitter

- [x] 补齐 Lua 中 `combined_transmitter`
- [x] 补齐 Lua 中 `concatenated_transmitter`
- [ ] 评估是否需要为组合 transmitter 单独设计配置项

### 2.2 自动化结果汇总

- [x] 增加实验结果汇总脚本
- [x] 自动收集多个实验目录下的 `evaluation/*.json`
- [x] 自动生成 Markdown 或 CSV 表格

### 2.3 论文风格实验配置

- [ ] 为常见实验提供单独配置文件或标准化脚本
- [x] 为 payload 扫描提供配置模板
- [x] 为无 adversary / JPEG 对照实验提供配置模板

## 3. 文档与结果展示未完成

### 3.1 README 补充

- [ ] 增加“论文实验复现进度”章节
- [ ] 增加“推荐实验顺序”章节
- [ ] 增加“评价指标解释”章节，区分 BPP / PSNR / BER / NC / Detection Error

### 3.2 结果记录

- [ ] 建立统一结果记录模板
- [ ] 为每个实验记录 checkpoint、配置、评估结果和备注
- [ ] 整理当前已跑实验的阶段性结论

## 4. 当前建议优先级

优先建议按下面顺序推进：

1. [ ] 先补 robustness 结果表
2. [ ] 再做不同 BPP 扫描
3. [ ] 再做 adversarial training 消融
4. [ ] 最后补 secrecy 与 baseline 对比

