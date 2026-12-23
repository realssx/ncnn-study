# LRN 偶数 local_size 窗口手算练习（学生自练）

> 用途：练“读源码 → 手算边界 → 写最小测试/验算”的基本功。**仅学习，不提交 PR**：上游 issue #7069 的问题已由 PR #7070（commit `f4e86ad88f6fdd9dbaa6ab22a49d974446350738`，2026-10-11）修复，我们只做理解与验算，不重复提修。当前 `D:\tools\ncnn-src\src\layer\lrn.cpp` 已是修复后的代码。

## 1. 背景

ncnn 的 LRN（Local Response Normalization）支持两种区域：

- `region_type=0`：**ACROSS_CHANNELS**（跨通道归一化，本文练习对象）；
- `region_type=1`：WITHIN_CHANNEL（空间窗口，本次上游修复未改它，不混为一谈）。

对 ACROSS_CHANNELS，输出通道 q 的归一化要用它附近若干通道的平方和。偶 `local_size`（如4）时，原来代码：

```cpp
// 修复前
for (int p = q - local_size / 2; p <= q + local_size / 2; p++)
```

`local_size=4` 时上界是 `q+2`、下界 `q−2`（闭区间），中间 q 会覆盖 **5个通道**，比声明的4多1个。上游修复：

```cpp
// 修复后
for (int p = q - local_size / 2; p <= q + (local_size - 1) / 2; p++)
```

`local_size=4` → `p ∈ [q−2, q+1]`，恰好4个通道；`local_size=6` → `[q−3,q+2]`，恰好6个；奇数时 `(local_size-1)/2 == local_size/2`，与原行为一致。

## 2. 练习一：窗口表（先自己填，再看答案）

取通道数 C=5（通道0..4），`local_size=4`。越界 p 不计入 square_sum。请写出每个 q 修复前后包含的通道 p，并数个数。

答案：

| q | 修复前 p（闭区间，越界跳过） | 个数 | 修复后 p | 个数 |
|---:|---|---:|---|---:|
| 0 | 0,1,2 | 3 | 0,1 | 2 |
| 1 | 0,1,2,3 | 4 | 0,1,2 | 3 |
| 2 | 0,1,2,3,4 | **5** | 0,1,2,3 | **4** |
| 3 | 1,2,3,4 | 4 | 1,2,3,4 | 4 |
| 4 | 2,3,4 | 3 | 2,3,4 | 3 |

观察：边界 q=0,1 因左侧越界被截短；内部 q=2 最明显（修复前5个、修复后4个）；q=3,4 在 C=5 时碰巧一致。可再拿 `local_size=6`、`C=9` 自练，确认内部 q 修复前7个、修复后6个。

## 3. 练习二：数值前向（与上游新增测试同参数）

输入只有 1×1 空间点、5个通道：`x=[1,2,3,4,5]`（平方 `[1,4,9,16,25]`）。
参数：`region_type=0, local_size=4, alpha=1, beta=1, bias=1`。ncnn ACROSS_CHANNELS 的公式（在该层源码中）：

```
out[q] = x[q] * (bias + alpha / local_size * sum_{p in window(q)} x[p]^2)^(-beta)
       = x[q] / (1 + sum / 4)          （本题 beta=1,bias=1,alpha=1）
```

| q | 修复前 window 平方和 | 修复前 out[q] | 修复后 window 平方和 | 修复后 out[q] |
|---:|---:|---:|---:|---:|
| 0 | 1+4+9=14 | 1/(1+14/4)=0.222222 | 1+4=5 | 1/(1+5/4)=0.444444 |
| 1 | 1+4+9+16=30 | 2/(1+30/4)=0.235294 | 1+4+9=14 | 2/(1+14/4)=0.444444 |
| 2 | 1+4+9+16+25=55 | 3/(1+55/4)=0.203390 | 1+4+9+16=30 | 3/(1+30/4)=0.352941 |
| 3 | 4+9+16+25=54 | 4/(1+54/4)=0.275862 | 同左54 | 同左0.275862 |
| 4 | 9+16+25=50 | 5/(1+50/4)=0.370370 | 同左50 | 同左0.370370 |

修复后平方和向量 `[5,14,30,54,50]` 与上游 `tests/test_lrn.cpp::test_lrn_even_window` 中 `local_sizes=4` 的 `square_sums` 行一致；该测试还覆盖 `local_size=2,8`，用 `CompareMat(expected, actual, 1e-6)` 做数值对照。注意该测试的 `alpha=1,beta=1,bias=1` 与上面练习一致；不要把不同 alpha 的输出混比。

## 4. 练习三：为什么只改一行就够 / 怎么写最小测试

1. 上界由 `q + local_size/2` 改为 `q + (local_size-1)/2` 后，偶数的窗口宽度从 `2*(local_size/2)+1 = local_size+1` 变成 `local_size`；奇数两者相同。
2. 最小测试应覆盖：①偶 `local_size` 内部 q（能暴露多算一个通道）；②边界 q（p越界不崩、clamp正确）；③奇 `local_size`（回归不改变）；④小 C 不足以容纳完整窗口；⑤数值与参考公式在容差内。
3. 若在错误版本上跑上游 `test_lrn_even_window`：`local_size=4` 的 q=0,1,2 期望/实际会不一致（对应上表前3行）；q=3,4 一致。不要因此误以为“只有中间通道错”，边界也会错，只是本组恰好 q3/q4 相同。

## 5. 自检问题（口头回答）

- 修复前后 `local_size=4` 时内部 q 各包含哪些 p？各几个？ → `[q-2,q+2]` 5个 vs `[q-2,q+1]` 4个。
- 为什么 `local_size=5` 不需要改？ → `(5-1)/2 == 5/2 == 2`，原来就是 `[q-2,q+2]` 5个。
- 这个修复影响 `region_type=1` 吗？ → 该 PR 只改 ACROSS_CHANNELS 的窗口上界；不要把它说成“修所有 LRN 偶数窗口”。
- 该提新 PR 吗？ → 不用，上游 #7070 已修并有测试；学生练手只需能解释、能重算、能设计验证。

参考：`D:\tools\ncnn-src\src\layer\lrn.cpp`；`git -C D:\tools\ncnn-src show f4e86ad8 -- src/layer/lrn.cpp tests/test_lrn.cpp`。
