# qwen3_0.6b int8 PPL 评测（accuracy/PPL）

本目录用于系统的 M4 精度评测：在不依赖 PyTorch 的情况下，通过 [nihui/ncnn_llm](https://github.com/nihui/ncnn_llm)（本地 commit `f2f29e41be164c788c36cc44bdbf2d0d4810477e`）加载 qwen3_0.6b 的 ncnn fp32/int8 模型，一次全序列前向取所有位置 logits，计算 token 级 NLL/PPL。

## 文件

- `ppl_eval.cpp`：C++ 评估器（链接 ncnn_llm 本地库）；
- `summarize_ppl.py`：把四次评估 run 汇成 `results/v2/analysis/qwen3-int8-ppl-pilot.{json,md}`；
- `summarize_ppl_v2.py`：把 corpus_v2 的四次复测 run 汇成 `results/v2/analysis/qwen3-int8-ppl-v2-pilot.{json,md}`；
- `task_eval.cpp` + `tasks_v1.tsv` + `summarize_task.py`：20题填空式多选任务准确率（选项续写平均 NLL 最小者），汇成 `results/v2/analysis/qwen3-task-accuracy-pilot.{json,md}`；
- `tasks_v2.tsv`（独立第二套20题）+ `summarize_task_v2.py`：复核 v1 并合并40题，汇成 `results/v2/analysis/qwen3-task-accuracy-v2-pilot.{json,md}`；
- `gen_samples.cpp` + `gen_prompts_v1.txt` + `summarize_gen.py`：3条提示 greedy `/no_think` 生成样例（定性），汇成 `results/v2/analysis/qwen3-generation-pilot.{json,md}`；
- `corpus_v1.txt`：本项目自撰的中英混合技术文本（348 tokens，1528 字节左右；固定版本，无版权问题）；
- `corpus_v2.txt`：更大的自撰跨领域技术文本（738 tokens：计算史/体系结构/浮点与量化/工程经济/中文科普等）；用于检查 v1 小语料结论是否稳健；
- `ncnn_llm_ppl.patch`：对 ncnn_llm 的最小本地修改（新增 `encode_raw_text` 与 `forward_logits_all`，其余不改）；
- 评估 run 目录：`results/v2/20261223-ppl-qwen3-{fp32,int8}`（seq_len=512）和 `...-{fp32,int8}-s128`（seq_len=128）。
- corpus_v2 run：`results/v2/20261223-ppl-qwen3-{fp32,int8}-v2`（seq_len=512）和 `...-v2-s256`（seq_len=256）。
- 任务 run 目录：`results/v2/20261223-task-qwen3-{fp32,int8}`（各含 `task_result.json`）。
- tasks_v2 run：`results/v2/20261223-task2-qwen3-{fp32,int8}`（各含 `task_result.json`）。
- 生成样例 run：`results/v2/20261223-gen-qwen3-{fp32,int8}`（各含 `gen_result.json`）。

## ncnn_llm 修改说明

原版 `ncnn_llm_gpt` 的 `prefill()` 只取 argmax 并丢弃 logits，且没有直接返回所有位置 logits 的接口。`ncnn_llm_ppl.patch` 仅添加两个 public 辅助方法：

- `encode_raw_text(text)`：调用现有 BPE tokenizer，不做聊天模板；
- `forward_logits_all(token_ids)`：用现有 embed/decoder/LM head 对整段 token 做一次前向，返回 `logits [vocab=151936, L]` 的 ncnn::Mat（内部会打印 `[ppl] ... dims` 调试信息到 stderr）。

这两处只用于评测，不修改原有推理/生成路径；上游 ncnn_llm 本身未被打补丁提交，本仓库保留 patch 供复现。

## 复现步骤

1. 取 ncnn_llm 并应用 patch（Windows MSVC + Ninja；路径按本机）：
   ```powershell
   git clone https://github.com/nihui/ncnn_llm.git D:\tools\ncnn_llm
   cd D:\tools\ncnn_llm
   git checkout f2f29e41be164c788c36cc44bdbf2d0d4810477e
   git apply D:\caozuoxitong\ncnn-study\accuracy\ncnn_llm_ppl.patch
   ```
2. 用本地 CMake 列表（`D:\tools\ncnn_llm_build\CMakeLists.txt`，同样内容见本目录 CMakeLists.txt）把 ncnn_llm 源文件编成静态库，再编译 `ppl_eval`；依赖 ncnn 的 Vulkan-enabled 静态库、OpenMP、`nlohmann/json.hpp`（本机复用既有 vendored 头）。
3. 运行（本机命令示例；实际应通过 `nninsight collect` 落 manifest/遥测）：
   ```powershell
   ppl_eval.exe --model D:\tools\ncnn-models\qwen3_0.6b --corpus D:\caozuoxitong\ncnn-study\accuracy\corpus_v1.txt \
     --out <run_dir>/ppl_result.json --threads 8 --seq-len 512
   ```
   对 int8 换 `--model D:\tools\ncnn-models\qwen3_0.6b_int8`。
4. 汇总：`python accuracy/summarize_ppl.py`。
5. 任务准确率：`task_eval.exe --model <model_dir> --tasks accuracy/tasks_v1.tsv --out <run_dir>/task_result.json --threads 8`；汇总 `python accuracy/summarize_task.py`。CMake 已把 `task_eval` 作为同库目标。

## 口径（v1）

- 语料 `corpus_v1.txt` 用 ncnn_llm Qwen3 tokenizer 编码，得到 348 tokens（无 BOS）；
- 按 `seq_len` 非重叠切窗；对每窗前 L−1 个位置，以位置 i 的 logits 预测 token[i+1]；
- 双精度 log-softmax（先减去该位置最大 logit）累加 NLL；`PPL=exp(NLL_sum/predicted_tokens)`；
- 每窗首个 token 无前文，不计入预测数；不填充/不跨窗借用前文。

## 当前结果（pilot）

| seq_len | 模型 | PPL | NLL sum | predicted tokens | windows |
|---:|---|---:|---:|---:|---:|
| 512 | fp32 | 68.833029 | 1468.394247 | 347 | 1 |
| 512 | int8_block64 | 69.207260 | 1470.275704 | 347 | 1 |
| 128 | fp32 | 93.375107 | 1565.135552 | 345 | 3 |
| 128 | int8_block64 | 93.289075 | 1564.817538 | 345 | 3 |

详细解读/逐窗口结果见 `results/v2/analysis/qwen3-int8-ppl-pilot.md`。

### 更大语料 corpus_v2 复测（738 tokens）

| seq_len | 模型 | PPL | NLL sum | predicted tokens | windows |
|---:|---|---:|---:|---:|---:|
| 512 | fp32 | 48.706732 | 2859.961505 | 736 | 2 |
| 512 | int8_block64 | 49.166922 | 2866.882712 | 736 | 2 |
| 256 | fp32 | 51.804329 | 2901.393189 | 735 | 3 |
| 256 | int8_block64 | 52.255171 | 2907.762050 | 735 | 3 |

seq512：int8 PPL +0.460190（**+0.9448%**），两窗均略高（+1.21%、+0.35%）；seq256：+0.450842（**+0.8703%**），三窗全部略高（+1.81%、+0.40%、+0.35%）。相比 v1 的方向翻转，**更大的自撰语料上 int8 有很小但一致的 PPL 代价**（约 +0.9%），仍不是“无损”，也不是显著崩塌；仅一份自撰语料、窗口数少、未做重复/任务/生成，不能外推到其他数据/模型。详见 `results/v2/analysis/qwen3-int8-ppl-v2-pilot.md`。

## 任务准确率（20题 pilot）

`accuracy/tasks_v1.tsv` 是自撰的20题中英混合填空式多选（数学/常识/语言/CS/中文等，答案位置打散 A-D）。对每题4个选项分别把题干+选项做一次前向，取选项新增 token 的平均 NLL，最小者作为预测；这是选项续写似然评分，不是生成式评测。

| 模型 | 正确/总数 | 准确率 | Wilson 95% CI | eval s（80次前向，含公共 log-softmax） |
|---|---:|---:|---|---:|
| fp32 | 13/20 | 65.0% | 43.3%–81.9% | 41.13 |
| int8_block64 | 15/20 | 75.0% | 53.1%–88.8% | 31.49 |

配对：both_correct=13，both_wrong=5，fp32_only=0，int8_only=2；McNemar 精确双侧 p=0.5。**不能说 int8 更准**（差2题、样本20、区间重叠）；也不能说任务准确率无损失（样本太小）。与 PPL 的方向不一致（PPL +0.54%@512 / −0.09%@128 vs 任务 +10pp）说明精度结论依赖指标与小样本噪声，必须多指标+更大样本。详见 `results/v2/analysis/qwen3-task-accuracy-pilot.md`。

### 独立第二套20题与合并40题（复核）

`tasks_v2.tsv` 是独立新写的20题（地理/科学/语言/推理/CS/中文等，答案位置 A–D=5/8/3/4）。同评分器/同CPU设置：

| 题集 | fp32 | int8_block64 | Δ(int8−fp32) | McNemar 精确双侧 |
|---|---:|---:|---:|---:|
| v1（20题） | 13/20 = 65.0% | 15/20 = 75.0% | +10.0pp | p=0.50 |
| v2（新20题） | 13/20 = 65.0% | 12/20 = 60.0% | −5.0pp | p=1.00 |
| 合并40题 | 26/40 = 65.0% | 27/40 = 67.5% | +2.5pp | p=1.00 |

配对：v2 中 fp32_only=1（`zh_life_02` 一周天数）、int8_only=0；合并40题 both_correct=25、both_wrong=12、fp32_only=1、int8_only=2；合并 Wilson 95% 区间 49.5%–77.9% vs 52.0%–79.9% 大幅重叠。**方向随题集翻转**：v1 偏 int8 +2题、v2 偏 fp32 +1题，合计算术差仅1题（+2.5pp）且完全不显著；不能说 int8 更准或有损失。仍是自撰小样本/续写评分，不是标准任务集。详见 `results/v2/analysis/qwen3-task-accuracy-v2-pilot.md`。

## 生成样例（3条提示，定性）

`gen_prompts_v1.txt` 含英文事实、算术、中文解释3条提示，每条加 `/no_think`；greedy `do_sample=0`、`repetition_penalty=1.0`、`max_new_tokens=48`、CPU threads=8、Qwen chat template；原始输出保留空 `<think>...</think>` 标签。去空 think 后：

- 前2条 fp32/int8 答案**完全一致**：`The capital of France is Paris.`；`17 × 23 = 391. Final answer: 391.`（均答对）；
- 第3条中文解释语义相同但措辞不同（fp32：“持续的计算需求会增加硬件的负担，导致性能下降”；int8：“处理器需要持续处理大量计算任务”）。

只有3条手写提示、无重复采样、未记录显式结束标志；**定性样例，不是准确率基准，不能把措辞差异当质量下降**。`gen_seconds` 只是参考。详见 `results/v2/analysis/qwen3-generation-pilot.md`。

## 重要边界

- 实际下载的 int8 模型是 **weight_block_quant bits=8 block_size=64 minmax**（模型 `model.json`），不是 benchmark 内嵌的 int8g32/int8g128 两个变体；本表只声称对这份实际 int8 模型的结果。
- v1 仅 348-token 自撰语料（512 +0.54%、128 −0.09% 方向翻转）；v2 738-token 更大自撰语料在 seq512/256 的所有窗口方向一致略高约 +0.9%。**两者都不是标准 benchmark，幅度很小且受语料/窗口影响，不能宣称“量化无损/显著退化”**；应把 v2 作为更有信息量的主证据并继续扩大样本。
- 已测 PPL（v1+v2语料）、两套独立20题任务（合并40题）与3条生成样例，但都是自撰小样本/定性样例；标准任务集、更大样本/重复采样未做。`eval_seconds` 包含对 151936 词表做 log-softmax 的公共开销，不是纯模型速度。
- 结果不代表 GPU/Vulkan 后端；当前 CPU only。下一步：更大/多领域语料、任务指标、生成样例与重复/置信区间。
