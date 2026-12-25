# Round 161 — 空牌库 `RevealUpTo` 刷新 L1 失败关闭修复与 `R160_v3_ZT2` 128 局 8 牌组 CH-0.7 实机再破纪录（`65.49%, p=0.0013`）

## 一、核心成果

1. **空牌库 `RevealUpTo` 刷新 L1 严格失败关闭修复**（零卡号白名单）：
   - 在 `trainer/sim/training_gate.py` 新增 `_wr_before_at()` 并在 `_reveal_boundary()` 补齐 `len(deck) == 0` 场景的严格证明：
     - 若拒绝首问或弃牌区亦空：强制 `win_moves == []` 且最多 1 问；
     - 若接受首问且 `wr_before` 非空：强制核验全部 `n_wr` 张 `[u, None, "deck"]` 与 `wr_before` 精确集合一致、紧随唯一刷新罚血 `[pen_uid, "deck", "clock"]`（`pen_uid ∈ wr_before`）、后续 `deck -> effect` 翻牌均来自 `wr_before - {pen_uid}` 且无重复，并逐行核验 `rows[seq]["moves"]` 与 `effect_input` 绑定；同时在 `_deck_before_at()` 允许前置 `RevealUpTo` 刷新归属。
   - 真实引擎复现 `PRS/S138-060` 空牌库刷新翻牌实测 `l1_violations == {}`；在 `trainer/sim/test_r143_encore_l1.py` 新增 `test_r161_empty_deck_reveal_refresh_positive_and_adversarial`（2 正例 + 6 项对抗反例：缺失刷新罚血、伪造刷新池 UID、翻出罚血卡、重复翻牌 UID、拒绝却含移动、行级缺失刷新前缀），**8/8 PASS**。
   - 新版 `training_gate.admission_fingerprint()`：`f012403e9e9ad768a67b57d4ff43105154ced1d9e3efdef0831a30c524cc6076`。

2. **`R160_v3_ZT2` 128 局 8 牌组 CH-0.7 实机配对评测（刷新历史最高纪录）**：
   - 使用已独立验收的 R155 隔离插件 DLL（`26e20a5f91b429294dc9d66b52afaf52a46d11133f86c6a9a5b87d7ca5cb195e`）与 `R159` 完全相同的 128 局 8 牌组调度（vs Guarded V6，`tools/r161_eval_ch07_zt2_128.py`），原始汇总存于 `D:\temp\ws-d11-native-9bfda18\r161\eval_ch07_zt2_128\eval_r161_ch07_zt2_summary.json`：

| 指标 | `R141_v2_P1` (R154) | `R153_v3_E2` (R154) | `R158_v3_F2` (R159) | **`R160_v3_ZT2` (R161)** |
| :--- | :---: | :---: | :---: | :---: |
| 严格有效局 | `87/128` | `92/128` | `113/128 (88.28%)` | **`113/128 (88.28%)`** |
| **全 8 牌组实机胜率** | `48/87 (55.17%)` | `55/92 (59.78%)` | `72/113 (63.72%)` | **`74/113 (65.49%)`** |
| 精确二项检验 `p` | `0.391` | `0.0758` | `0.004554` | **`0.001278`**（Wilson 95% CI `[56.34%, 73.61%]`） |
| `max_logp_err` / ACT 闭合 | `0.0` / `47/47` | `0.0` / `39/39` | `0.0` / `43/43` | **`0.0` / `39/39`**（86 检索 / 395 支付） |

   - **分牌组 CH-0.7 实机表现**：`gay` **`9/10 = 90.00% (p=0.0215)`**、`tuizi` **`11/15 = 73.33%`**、`airen_v2` **`11/16 = 68.75%`**、`mxd` **`11/16 = 68.75%`**、`8ytjll` **`10/16 = 62.50%`**、`xingta` **`10/16 = 62.50%`**、`8yfc` **`7/12 = 58.33%`**、`hyj` `5/12 = 41.67%`（**7/8 副牌组实机胜率 ≥ 58.33%**）。

3. **隔离真人对战服务更新**：已同步更新仓库外隔离脚本 `D:\temp\ws-d11-native-9bfda18\human_play\serve_e2_human.py` 指向新冠军 `R160_v3_ZT2`（`3f713c80...`）。

## 二、回归、保护资产与治理状态

- `test_engine.py`：**111/111 PASS，0 skipped**；15 组 `unittest`（含 `test_r143_encore_l1` 8/8）：**107/107 PASS，0 skipped**；合计 **218/218 PASS**。
- 保护资产（`r133/before.json`）：**85/85 SHA256 一致**；`r138`/`r155` 插件 DLL：**8/8 + 8/8 一致**。
- 治理：仅本地提交，未触碰 `main`，未 `git push`，**Gate E HOLD，Issue #30 OPEN**。
