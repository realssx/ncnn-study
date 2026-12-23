# qwen3_0.6b fp32 vs int8 · 生成样例 pilot（2026-12-23）

提示：`accuracy/gen_prompts_v1.txt` 3条（英文事实、算术、中文解释），每条附 `/no_think`；greedy（do_sample=0）、repetition_penalty=1.0、max_new_tokens=48、CPU threads=8、Qwen chat template；原始输出保留空 `<think>\n\n</think>` 标签。
这是**定性样例**，不是准确率评测。

| # | 提示 | fp32 答案（去空think） | int8 答案（去空think） | 完全一致? | 字符相似度 |
|---:|---|---|---|---:|---:|
| 1 | What is the capital of France? Answer in one short sentence. | The capital of France is Paris. | The capital of France is Paris. | 是 | 1.00 |
| 2 | Compute 17 * 23. Give only the final number. | 17 × 23 = 391.  <br>**Final answer:** 391. | 17 × 23 = 391.  <br>**Final answer:** 391. | 是 | 1.00 |
| 3 | 用一句话解释为什么笔记本长时间运行推理会变慢。 | 笔记本长时间运行推理会变慢，因为持续的计算需求会增加硬件的负担，导致性能下降。 | 长时间运行推理会使笔记本电脑的性能下降，因为处理器需要持续处理大量计算任务。 | 否 | 0.36 |

## 观察

- 前两条答案去除空 think 标签后 fp32/int8 **完全一致**：Paris；“17 × 23 = 391. Final answer: 391.”（两者都答对）。
- 第三条中文解释语义相同、措辞不同：fp32“持续的计算需求会增加硬件的负担，导致性能下降”；int8“处理器需要持续处理大量计算任务”。不能把措辞差异当成质量下降。
- 只有3条手写提示、未重复采样、未记录显式结束标志；生成速度 `gen_seconds` 只是同机同设置下的参考（fp32 总生成秒数 7.04/16.04/16.50，int8 6.14/13.64/12.11），不是正式加速比。
- 与 PPL/任务准确率一起看：三者都说明在该小样本上 int8 未见明显质量崩塌，但都没有足够统计功效宣称“量化无损/更准”。

原始 run：`results/v2/20261223-gen-qwen3-fp32`、`results/v2/20261223-gen-qwen3-int8`（各含 gen_result.json/manifest/原始日志）。
