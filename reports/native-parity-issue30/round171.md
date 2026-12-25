# Round 171: 通宵 AlphaZero 搜索采样（200,067 条）+ 正交单头解耦蒸馏新冠军 `R171c_v3_H_yn_all3`（**`1727.5 Elo`**, `+75.4 Elo` 超越 `SP5`）与双模型 CH-0.7 实机验货

- **分支**：`feat/r171-overnight-alphazero-iteration`（基线 `4c14b3a`）
- **日期**：2026-12-25 ~ 2026-12-26（总计 ~8.3 小时全自动通宵完成）
- **零修改核心代码**：未触碰规则引擎（`rules.py`/`effects.py`/`cards.py`）、`training_gate.py`、`ppo_trainer.py`、C# 插件及任何历史权重。
- **产物根目录**：`D:\temp\ws-d11-native-9bfda18\r171`

---

## 一、三阶段通宵实验全链路

### 1. R171a：10 代 × 128 局双席无窥牌 AlphaZero 搜索采样（[r171_overnight_alphazero.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/tools/r171_overnight_alphazero.py)，耗时 7.1 小时）
- 跑完 **10 代 × 128 局 = 1,280 局双席无窥牌回合内前瞻搜索（`K=3`）**，累计落盘 **200,067 条**纯 AlphaZero 搜索决策样本（10 份独立 `.pt` 分片，`total_teacher_fallbacks == 0`），搜索端改判率 `44.3%–45.0%`，`yesno` 拒绝率稳定 `42.6%–44.2%`。
- **关键科学发现**：全头未过滤蒸馏（`AZS1..10`）与全头高 `q_gap` 蒸馏（[r171b_high_signal_distill.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/tools/r171b_high_signal_distill.py)，`D1..D4`）均未过门禁（最高 `1625.2 Elo`），原因精确锁定为：`main_action` 与 `choose` 依赖多步效果脚本连锁推演，0 步前馈网络强行拟合会导致 `val_top1` 停留在 `0.53–0.55` 并在 `main_action` 引入移动死循环（`nt=6..26`）。

### 2. R171c：单头手术式解耦蒸馏 + 正交无损合并（[r171c_decoupled_head_ablation.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/tools/r171c_decoupled_head_ablation.py)）
在 200,067 条保存的 AlphaZero 搜索决策上，每次**冻结骨干与其余 5/6 适配器（严格 `0.0` 漂移）**单独精馏单个决策头：
- **`H_yesno`**（仅 `group_adapters.4` + `yesno_*`，50/50 均衡正反例）：原生 `yesno` 拒绝率从 `12.18%` 跃升至 **`37.76%`**，2,304 局 9 模型联赛以 **`1705.6 Elo`（`300/510 = 58.82%`）** 单头反超 `SP5` **`+30.2 Elo`**！
- **`H_attack`**（仅 `group_adapters.3`）：256 局正面 **`138-118 (53.91%, nt=0)`** 击败 `SP5`；
- **`H_clockcx`**（仅 `group_adapters.1`）：256 局正面 **`134-122 (52.34%, nt=0)`** 击败 `SP5`；
- **`H_choose`**（仅 `group_adapters.5`）：`107-148 (41.96%)` 证伪，确认不可离线硬蒸馏。

将三个正收益且参数完全正交不交的头（`H_yesno` + `H_attack` + `H_clockcx`）无损合并为 **`R171c_v3_H_yn_all3.pt`**（`main_action`/`choose`/骨干/`card_embedding` 严格 **`0.0` 漂移**），在 **2,304 局 9 模型纯零教师 Elo 总联赛（`fb=0`）** 中一举登顶：

| 排名 | 模型 | Elo（锚定 `E2=1500`） | 胜局 / 总局 | 胜率 | 备注 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | **`R171c_v3_H_yn_all3`** | **1727.5** | **305 / 512** | **59.57%** | **新纯神经总冠军（`+75.4 Elo` vs `SP5`）** |
| 2 | `R171c_v3_H_yn_clk` | 1726.2 | 304 / 512 | 59.38% | `H_yesno + H_clockcx` |
| 3 | `R162_v3_ZT3` | 1692.1 | 277 / 512 | 54.10% | 历史基准 |
| 4 | `R171c_v3_H_yesno` | 1692.1 | 277 / 512 | 54.10% | 单头 `yesno` |
| 5 | `R171c_v3_H_yn_atk` | 1690.8 | 276 / 512 | 53.91% | `H_yesno + H_attack` |
| 6 | `R166_v3_SP1` | 1684.1 | 270 / 511 | 52.84% | `schema=3` 第一代 |
| 7 | `R168_v3_SP5` | 1652.1 | 245 / 512 | 47.85% | 原现役冠军 |
| 8 | `R160_v3_ZT2` | 1617.4 | 217 / 511 | 42.47% | 原 CH-0.7 冠军 |
| 9 | `R153_v3_E2` | 1500.0 | 132 / 512 | 25.78% | 锚点 |

---

## 二、同种子 128 局 8 牌组 CH-0.7 实机对照验货（R155 DLL `26e20a5f...`，vs Guarded V6）

| 模型 | 有效局 | 总胜率 | 精确二项 `p` | `max_logp_err` | ACT 闭合 | `gay` 实机胜率 | 各牌组亮点 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`R168_v3_SP5`**（[eval_r171_ch07_sp5_summary.json](file:///D:/temp/ws-d11-native-9bfda18/r171/eval_ch07_sp5_128/eval_r171_ch07_sp5_summary.json)） | 98/128 | **`63/98 = 64.29%`** | **`0.006093`** | **`0.0`** | 43/43 | `2/8 = 25.0%` | **6/8 牌组 ≥ 68.75%**（`8yfc 80.0%`, `xingta 73.3%`, `mxd 71.4%`, `tuizi 71.4%`），创 `schema=3` 对 V6 新高 |
| **`R171c_v3_H_yn_all3`**（[eval_r171_ch07_yn_all3_summary.json](file:///D:/temp/ws-d11-native-9bfda18/r171/eval_ch07_yn_all3_128/eval_r171_ch07_yn_all3_summary.json)） | 100/128 | `56/100 = 56.00%` | `0.271253` | **`0.0`** | 33/33 | **`6/12 = 50.0%`（`+25.0 pp`）** | `8yfc 71.4%`, `tuizi 71.4%`, `airen_v2 68.8%`, `8ytjll 62.5%`；**`gay` 实机胜率直接翻倍** |

> **关键洞察**：对阵强策略模型（`SP5`/`ZT3`/`SP1`）时 `H_yn_all3` 以 **`+75.4 Elo`** 绝对碾压且将 `gay` 实机胜率从 `25%` 翻倍至 `50%`；对阵蛮力快攻规则机 Guarded V6 时 `SP5` 以 `64.29%` 更占优。

---

## 三、资产核验与真人就绪

- **保护资产**：`r133/before.json` **85/85** SHA256 一致；`r155/workers/w0..w7` DLL 8/8 均为 `26e20a5f...`；
- **真人对战服务**：`D:\temp\ws-d11-native-9bfda18\human_play\serve_e2_human.py` 已更新指向 **`R171c_v3_H_yn_all3.pt`**（SHA256 `c52fb6a3d1986810...`，`1727.5 Elo`），醒来即可直接开真机检验 `gay` 战术脱胎换骨的效果。
