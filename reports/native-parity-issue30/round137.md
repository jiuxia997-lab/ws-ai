# WS-AI R137：零训练多牌组泛化摸底（4×4 Python 矩阵 + CH-0.7 第 3 副牌组实机探针）与回滚取证收口

- **分支**：`feat/issue30-r137-multideck-generalization-baseline`
- **基线提交**：`a8e4b49e698c000f2995dd44ba9ec43b1994823d`
- **训练安全状态**：**零训练、零生产参数更新**（仅 `test_r130_v2_critic_tactical` 含内存合成故障注入回滚单测）；85/85 历史受保护资产 SHA256 零变动；未推送远程；`Gate E = HOLD`；`Issue #30 = OPEN`。

---

## 一、Codex R136 审计遗留项收口（Stage 1）

针对 Codex R136+ArmC 独立复核指出的回滚取证失效与报告表述问题，本轮完成全部最小闭环修复：

1. **真实计数器字段修复**：`tools/r136_lr_ablation.py` 与 `tools/r135_strong_pool_ppo.py` 中原读取不存在属性 `upd.total_updates`（导致 `None == None` 假阳性），已统一改为 `upd.total_updates_executed`。
2. **失败步日志真实保留**：`trainer/sim/ppo_trainer.py` 在 `PPOUpdater.update()` 异常回滚前记录 `self.last_step_logs = list(step_logs)` 并挂载 `exc.step_logs = list(step_logs)`，异常现场 `failed_run_evidence.json` 可完整保存触发门禁前的真实更新步日志；同时在更新前重算磁盘 `actual_sha_now = sha(parent_path)`。
3. **故障注入回滚单测补强**：`trainer/sim/test_r130_v2_critic_tactical.py` 新增断言验证 NaN 故障注入触发回滚时 `len(cm.exception.step_logs) >= 1` 且 `cm.exception.step_logs == upd.last_step_logs`，并核验 `total_updates_executed` 不变。
4. **历史报告措辞修正**：`reports/native-parity-issue30/round135.md` 与 `round136.md` 同步清理旧归属表述与 `C1` 回滚取证说明。

---

## 二、第 3–4 副 CH-0.7 牌组词表与规则兼容性审计（Stage 2）

对仓库 `decks/ch07/` 中全部 4 副牌组相对于 `R136_v2_B3` 现有 79 卡词表进行只读核验：

| 牌组 | 状态 | 唯一卡牌数 | 在 B3 词表内 | OOV 数 | 8 局镜像冒烟 |
|---|---|---:|---:|---:|---|
| `tuizi` | 已训练 | 23 | 23 | 0 | — |
| `xingta` | 已训练 | 23 | 23 | 0 | — |
| `bd2` | **未见（第 3 副）** | 17 | **17** | **0** | 8/8 PASS（5/8 胜），0 L1 |
| `airen` | **未见（第 4 副）** | 16 | 14 | **2** | 8/8 PASS（3/8 胜），0 L1 |

---

## 三、Python 4×4 零训练泛化矩阵（Stage 3a，1,536 局）

- **脚本**：`tools/r137_multideck_4x4_baseline.py`
- **原始输出**：`D:\temp\ws-d11-native-9bfda18\r137\python_4x4_baseline\matrix_4x4_summary.json`（含逐局 `matrix_4x4.jsonl`）
- **配置**：3 个冻结模型（`A2_guarded`、`R132_v2_P3`、`R136_v2_B3`）× 16 种有序对阵（`{tuizi, xingta, bd2, airen} × {tuizi, xingta, bd2, airen}`）× 32 局（先手/后手、P1/P2 均衡，全新独立种子 `193750001..193750512`），对手为 `HeuristicDriver`，耗时 `189.21s`。

### 1. 总体与分牌组胜率

| 模型 | 有效局 | 总胜率（95% CI） | 已见牌组 (`tuizi/xingta`) | 未见牌组 (`bd2/airen`) | `bd2` 镜像 | `airen` 镜像 | 全部镜像 | ACT 发动 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A2_guarded` | 512/512 | `243/512 = 47.46%` `[43.17%, 51.79%]` | `170/256 = 66.41%` | `73/256 = 28.52%` | `12/32 = 37.50%` | `15/32 = 46.88%` | `66/128 = 51.56%` | 4 |
| `R132_v2_P3` | 509/512 | `237/509 = 46.56%` `[42.27%, 50.90%]` | `156/256 = 60.94%` | `81/253 = 32.02%` | `18/32 = 56.25%` | `10/32 = 31.25%` | `65/128 = 50.78%` | 335 |
| `R136_v2_B3` | 509/512 | **`256/509 = 50.29%`** `[45.97%, 54.62%]` | `168/256 = 65.62%` | **`88/253 = 34.78%`** | `17/32 = 53.12%` | `14/32 = 43.75%` | **`68/128 = 53.12%`** | 366 |

### 2. 配对 McNemar 显著性检验（双方均有效槽位）

| 比较 | 范围 | 配对数 | 胜/负分歧 (`b/a`) | 胜率差 | 精确 McNemar `p` |
|---|---|---:|---:|---:|---:|
| `B3 vs A2` | 全 4×4 | 509 | `105 / 92` | `+2.55 pp` | `0.3926` |
| `B3 vs A2` | 未见 (`bd2/airen`) | 253 | `52 / 37` | **`+5.93 pp`** | `0.1374` |
| `B3 vs A2` | `bd2` 全部 | 126 | `20 / 16` | `+3.17 pp` | `0.6177` |
| `B3 vs A2` | `airen` 全部 | 127 | `32 / 21` | `+8.66 pp` | `0.1690` |
| `B3 vs P3` | 全 4×4 | 508 | `53 / 34` | **`+3.74 pp`** | `0.0530` |
| `B3 vs P3` | 未见 (`bd2/airen`) | 252 | `25 / 18` | `+2.78 pp` | `0.3604` |

### 3. 4×4 Python 矩阵暴露的真实规则/截断问题（如实保留，未删改）

- `P3` 与 `B3` 各出现 `3/512` 局无效（`A2` `0/512`）：
  1. **L1 规则边界（`airen vs bd2`, slot 461, seed `193750461`）**：`P3` 与 `B3` 均触发 `L1 unknown rule violation: RevealUpTo: BRD/W139-002#29 decision draw move, RevealUpTo: unbound decision`（`bd2` 牌组中 `BRD/W139-002`（4 张）在 `airen vs bd2` 对局中的 `RevealUpTo` 跨席抽牌窗口与 L1 审计存在真实边界缺口）。
  2. **L0 截断（`bd2` 跨牌组）**：`P3` 2 局（slots 292, 294 `bd2 vs xingta`）、`B3` 2 局（slot 292 `bd2 vs xingta`, slot 379 `bd2 vs airen`）触发 `ValueError: L0 terminal/truncation`。
- **结构性观察**：`bd2` 与 `airen` 卡组本身强度明显弱于 `tuizi`/`xingta`（跨牌组胜率仅 `27%–39%`），因此评估未见牌组操控能力必须重点看**同牌组镜像**（`bd2` 镜像：`B3 53.12% / P3 56.25%` 明显高于 `A2 37.50%`）。

---

## 四、CH-0.7 实机第 3 副牌组（`bd2`）零训练探针（Stage 3b，64 局）

- **脚本**：`tools/r137_eval_ch07_bd2.py`
- **原始输出**：`D:\temp\ws-d11-native-9bfda18\r137\eval_ch07_bd2_64\eval_bd2_comparison.json`
- **配置**：冻结 `A2_guarded`（32 局）与冻结 `R136_v2_B3`（32 局），`bd2` 同牌组镜像（16 P1 + 16 P2，全新种子 `1837124001..1837124032`），对空守方保护版冻结 V6，使用严格 `native_verify.py`。

### 实机探针核心发现（**明确暴露 4 项原生桥接多牌组阻塞**）

| 模型 | 计划局数 | 严格有效局 | `sync: ACT ordinal` | `main_action teacher_unrepresented_native_action` | `unexpected_model_delegation` (`invalid bridge response`) | `SYNC_ABORT duplicate payment` |
|---|---:|---:|---:|---:|---:|---:|
| `A2_guarded` | 32 | `1/32` (`1/1` 胜) | 14 | 9 | 7 | 1 |
| `R136_v2_B3` | 32 | `3/32` (`3/3` 胜) | 19 | 7 | 2 | 1 |
| **合计** | **64** | **4/64 (6.25%)** | **33** | **16** | **9** | **2** |

上述 60/64 局全部严格触发 `SYNC_ABORT` 失败关闭并完整留档，**精确暴露出 CH-0.7 原生同步协议从 2 副牌组扩展到第 3 副牌组（`bd2`）时的 4 个真实缺口**：
1. **`native_sync.py:58` 单 ACT 块硬限制 (`sync: ACT ordinal`)（33/60，55.0%）**：`bd2` 含多 ACT 能力卡牌（`len(blocks) > 1` 或 `ordinal > 1`），被 R124 单块假设拒绝。
2. **原生主阶段未映射动作 (`main_action teacher_unrepresented_native_action`)（16/60，26.7%）**：`bd2` 主阶段存在尚未纳入同步菜单映射的原生动作（如事件卡或其他主阶段动作）。
3. **非预期桥接委托 (`unexpected_model_delegation`)（9/60，15.0%）**：未覆盖的同步交互或手牌动作框架拒绝。
4. **重复/复合支付 (`SYNC_ABORT duplicate payment`)（2/60，3.3%）**：`bd2` 存在连续/嵌套费用支付事件。

> 结论：虽然 `bd2` 在 Python 端 0 OOV 且 99.4% 局有效、在 CH-0.7 有效 4 局中 `max_logp_err = 0.0`，但**在未修复上述 4 项原生协议缺口前，不得宣称第 3 副牌组已完成 CH-0.7 实机验证，也暂不宜直接启动多牌组 CH-0.7 规模评估**。

---

## 五、回归与资产保护验证

| 检查项 | 结果 |
|---|---|
| `trainer/sim/test_engine.py` | **98/98 PASS**（0 skipped） |
| 6 组指定单测（含新增回滚 `step_logs` 故障注入断言） | **31/31 PASS**（0 skipped） |
| 85 份历史受保护资产 SHA256（`r133/before.json`） | **85/85 一致**（0 变动） |
| 生产参数更新 / 训练 / 远程推送 | **0** |

---

## 六、下一阶段建议（R138）

1. **先请 Codex 对本轮 R137 提交做只读独立复核**（重点核查 Stage 1 回滚取证修复是否彻底关闭 R136 审计缺陷，以及 4×4 Python 与 64 局 CH-0.7 `bd2` 探针数据）。
2. **R138 优先路线二选一**：
   - **路线 A（推荐，公共机制补齐）**：先关闭本轮实测暴露的 2 个高占比公共缺口——(i) `native_sync.py` 多 ACT 块 `ordinal` 映射与 `bd2` 主阶段动作对齐（消除 CH-0.7 `bd2` 81.7% 拒收），以及 (ii) `bd2` 的 `BRD/W139-002#29`（slot 461 `airen vs bd2`）`RevealUpTo` L1 审计边界，再做 `bd2` CH-0.7 实机有效率验收。
   - **路线 B（纯 Python 多牌组 PPO 实验）**：若暂不修改 C# 插件，可先在 Python 端以 `R136_v2_B3`（`actor_lr=1.6e-5`）对 `tuizi + xingta + bd2`（0 OOV）做受控多牌组 PPO，验证多牌组混合训练是否在不损失 `tuizi/xingta` 实机胜率的前提下显著提升 `bd2` 镜像及跨牌组胜率。
