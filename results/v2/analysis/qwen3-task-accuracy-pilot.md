# qwen3_0.6b fp32 vs int8 · 任务准确率 pilot（2026-12-23）

数据：`accuracy/tasks_v1.tsv`，自撰 20 题中英混合填空式多选（数学/常识/语言/CS/中文等），答案位置打散。
评分：`task_eval.cpp` 对题干+每个选项做同一次全序列前向，取**选项新增 token 的平均 NLL**，最小者为预测答案；同题同 tokenizer/线程（CPU,8 threads）。这不是生成式准确率，也不是标准 benchmark。

| 模型 | 正确 | 准确率 | Wilson 95% CI | eval s |
|---|---:|---:|---|---:|
| fp32 | 13/20 | 65.0% | [43.3%, 81.9%] | 41.13 |
| int8_block64 | 15/20 | 75.0% | [53.1%, 88.8%] | 31.49 |

差值 int8−fp32：**+10.0 个百分点**；配对表：both_correct=13、both_wrong=5、fp32_only=0、int8_only=2；McNemar 精确双侧 p=0.500。

## 逐题

- 两者都对：en_math_01、en_math_02、en_geo_01、en_sci_01、en_sci_02、en_reason_01、en_cs_01、en_cs_02、en_hist_01、zh_geo_01、zh_math_01、zh_math_02、zh_life_01
- 两者都错：en_math_03、en_geo_02、en_seq_01、zh_lang_01、zh_cs_01
- 仅 fp32 对：无
- 仅 int8 对：en_lang_01、zh_sci_01

## 解读与边界

- 20题小样本：fp32 13/20=65.0%，int8 15/20=75.0%。int8 多对2题（`en_lang_01`、`zh_sci_01`），没有 fp32 独对题。
- **不能说 int8 更准**：McNemar 精确 p=0.5，两个模型正确率的 Wilson 区间大幅重叠；这只是20道自撰题的波动。也不能说任务准确率无损失——样本太小，需要标准/更大任务集与生成样例。
- 与 PPL pilot 对照：seq512 PPL int8 略高 +0.54%、seq128 略低 −0.09%；任务准确率反而 int8 +10pp。方向不一致、幅度都很小，说明“量化对精度的影响”依赖指标与小样本噪声，必须多指标+置信区间+更大样本后才能下结论。
- `eval_seconds` 是任务评分总耗时（fp32 41.13s vs int8 31.49s），含共同的词表 log-softmax 与80次前向，不是纯模型加速比。
- 原始结果：`results/v2/20261223-task-qwen3-fp32/task_result.json`、`results/v2/20261223-task-qwen3-int8/task_result.json`。
