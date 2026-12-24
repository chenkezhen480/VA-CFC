# VA-CfC v4.2.0 连续内生「期待回应」权重

本版在 [v4.1.0](../v4_1/README.md) 的 5,444 参数主干上做 100% 热启动，仅在读出侧新增一个 **225 参数** 的 `expect_head`（总计 **5,669 参数**），把「期待回应」从外部工程开关（`waiting_reply` / `unansweredHookActive` / `partner_busy`）改为由 CfC 连续时间隐状态 `h(t)` 自己演化、升温与自然放下的内生标量 `reply_expectation ∈ (0, 1)`。

## 核心改动

1. **输入层**：保留 12 维输入用于热启动；`feat[2]` 由二值 `is_hook` 升级为瞬时连续 `expect_pulse ∈ [0, 1]`（仅在事件发生瞬间输入，支持 4 档 `0.00 / 0.30 / 0.65 / 1.00`）；`feat[6]` 恒为 `0.0`，彻底断掉外部持久等待开关。
2. **读出与意愿耦合**：`expect_head: Linear(24→8) → LayerNorm → GELU → Linear(8→1) → sigmoid` 从 `h_next` 读出原生 `reply_expectation`，直接送入 `urge_head` 原先的第 6 号槽位（`urge_head` 维度仍为 30，100% 热启动 v4.1 权重）。
3. **自由动作选择**：移除 `waitingReply` 硬闸门与 `partner_busy` 工程铁锁；对方说忙仅作为一轮 `expect_pulse = 0` 的普通对话事件，短期自然安静、久静后仍可自由独处思考与分享。仅保留 `sleep_window` 与 `alarm_in_progress` 两道客观/并发护栏。

## 文件与校验

| 仓库路径 | 本地文件名 | 字节 | SHA-256 |
| --- | --- | ---: | --- |
| [时序模型](weights/va_cfc_v4_2_weights.json) | `va_cfc_v4_2_weights.json` | 117069 | `c7c0e83a0d23b950c9a2d8382be19199d20c4aa5978a71f12821e21cd6602810` |
| [原版夜训回放](../v4/data/trajectories_v4.jsonl) | `dream-replay.jsonl` | 361528 | `71f772b25816a48c98feac409b0fef4fbb21a9b9f850549dc0d886eabaea7907` |

## 实证数据与验收结果（[metrics.json](metrics.json)）

时间骨架来自 14 组公开匿名 1 对 1 WhatsApp 私聊（Figshare `19785193`，CC BY 4.0，64,182 条真实消息、40,545 轮，按 dyad 严格划分 8 train / 3 val / 3 test，不含任何原文、哈希或绝对日期），4 档话头梯度参考 NUS Chinese SMS Corpus（31,465 条中文短信）。

| 验收项 | 结果 | 门禁 |
| --- | ---: | --- |
| 原 v4 测试集（201 probes）VA MAE / Expr F1 / Refl F1 | **0.0163 / 1.000 / 1.000** | VA MAE ≤ 0.030 |
| 长对话（25–48 轮）中性平静率 / 意外动作 | **197/197 (100%) / 0** | ≥ 98% / 0 |
| 长对话活跃 VA MAE（908 probes） | **0.0182** | ≤ 0.035 |
| 冷却期误触发率（45 probes） | **0.000 (0/45)** | 0.00 |
| 同 VA 异话头成对对照分离准确率 | **20/20 (100%)** | ≥ 95% |
| 4 档期待度严格单调排序（`L0 < L1 < L2 < L3`） | **40/40 (100%)** (`0.032 < 0.210 < 0.731 < 0.834`) | ≥ 95% |
| 对方说忙后自由演化（短期零误追 / 久静自主思考） | **0/24 误追 · 24/24 (100%) 反思** | 0 误追 · ≥ 90% |
| 48 小时无人回复闭环（每次追问仍填 `expect=0.65`） | **追问 2 次 · 幻觉分享 0 次 · 思考 41 次**（v4.1 为追问 23 + 分享 14） | 1–3 次内自然收手 |

## 本地个性化适配器（`cfc-adapter-v2`，149 参数）

在不改动冻结底座 `va_cfc_v4_2_weights.json`（5,669 参数）的前提下，[adapter.py](adapter.py) 定义了跨运行时共享的 149 维加性本地适配器（占底座 `2.63%`）：
- **三组读出头末层（77 参数）**：`affect_head.3`（34）、`expect_head.3`（9）、`urge_head.3`（34），偏置硬包络 `±0.65`、权重硬包络 `±0.35`；
- **CfC 连续时间动力学偏置（72 参数）**：`cell.time_a.bias`（24，包络 `±0.55`）、`cell.time_b.bias`（24，包络 `±0.55`）、`cell.ff2.bias`（24，包络 `±0.45`）。

`PurePythonVACfCEngineV42.set_adapter(delta)` 支持零副作用热切换与还原（`delta=None`）。[test_adapter.py](test_adapter.py) 验证纯 Python 解析反向传播与 PyTorch `autograd` 在全部 149 维上的误差 `< 1e-6`，并验证 Huber 残差截断抗噪及生理底线护栏（睡眠/闹钟/防死寂/48h 防刷屏）。

## 本地复现

```powershell
python -m v4_2.train
python -m v4_2.evaluate
python -m unittest discover -s v4_2 -t . -v
```
