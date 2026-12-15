# R42 · DSL 风险独立审查、Reorder/目标边界修复与 Layered-v2 准入验证

2026-12-15 · #30 开放 · 基线 `b5879d38466e93db2f5584b70d221fa634cc87b3`（分支 `feat/independent-engine-parity`，本地未提交/未推送，未合并 `codex/card-effect-study`）。未修改原生 C# 插件、未修改模型权重、未执行 `backward`/Adam、`arena.update()` 继续抛出 `PermissionError`。

## 1. 第一阶段：DSL 专项研究独立审查与风险分级

参照同伴研究提交 `36ddfa1bb476e13566d26236a0a051874364b238`（`reports/ai-card-effects-dsl-evaluation-2026-12-15.md`），经核对 `effects.py`、`rules.py`、`training_gate.py`、`CyberWS` 参考源码及四副目标牌组（79 张唯一卡），风险分类如下：

| 项目 | 类别 | 代码位置 | 实际影响与准入关系 | 本轮处理 |
|---|---|---|---|---|
| P0 未知条件默认 `ok = True` | **A**（`xingta:STS/W140-030` `FaceUp` 可达） | `effects.py:290` | 未知条件误当成立可污染分支与状态；影响准入 | 改为三值 `cond_eval`（`True`/`False`/`UNKNOWN`），`If/Else` 遇 `UNKNOWN` 双分支均不执行并记入 L1 硬拒；按 `DeckCard_EffectResolution.cs:5294` 补齐 `FaceUp` |
| P0 未知控制流子块继续执行 | **B**（四牌组 0 出现，全卡池 `AW/S18-E051`/`AT/WX02-016` 可达） | `effects.py:367,846-847` | `ScheduleEffect*` 后 `{ ... }` 会被提前执行；影响准入 | 未知命令后接 `{ ... }`（及 `Else`）时整块跳过，记 `unknown_control_flows` 与 `unknown control flow:` 供 L1 硬拒 |
| P1 `AddSelfToTargets` 覆盖目标 | **B**（四牌组 0 出现） | `effects.py:421` | 与原生 `DeckCard_EffectResolution.cs:3000` 追加语义不符 | 拆分为独立追加分支，避免覆盖既有目标 |
| P1 `Reveal` / `RevealTargets` | **A/C** | `effects.py:727,798-804` | 仅 `ctx.resonated` 下移入 `effect_zone`，其余为空操作；不破 100 张守恒但缺瞬态可见性 | 保留记录，暂不重构展示区 |
| P1 `GainSpecialEffect` 参数覆盖 | **C**（四牌组 18 处全覆盖） | `effects.py:766-777` | 四牌组均在 `STATIC_FLAGS` 或 `DoubleTrigger`；未知参数入 `unsupported` 由 L1 拒收 | 维持既有 L1 拒收 |
| P1 `Change` 特殊范围 | **C**（四牌组仅 `STS/W140-019`） | `effects.py:837-845` | 其他卡入 `unsupported` 由 L1 拒收 | 维持既有 L1 拒收 |
| P1 `Repeat` / `PerClimax` 20 次上限 | **B/C** | `effects.py:826-831` | 超 20 次原静默截断 | 超限时记 `safety limit: Repeat/PerClimax`，由 L1 拒收 |
| P1 复合费用与部分支付 | **C** | `effects.py:952-1075` | `partial payment:` 已记录 | 纳入 L1 零容忍黑名单 |
| P1 动态授予与持续效果 | **C/E** | `effects.py:744-765`, `continuous_gate.py` | 持续效果缓存受 `continuous_gate` 校验；未表示手牌授予入 `rule_audit` | `unrepresented hand grant:` 纳入 L1；本轮 R42-H1 实测捕获一处真实 `continuous: cache` 异常并隔离 |
| P1 `OSK/S107-035` `TriggerCheck` | **C** | `rules.py:175,753-754` | `rules.py` 已有专门处理并经回归覆盖 | 不重复添加通用分派 |
| P1 `OSK/S133-037` `Stand` + `SendClimax` | **A**（`tuizi`） | `effects.py` | 未实现时入 `unsupported` / 费用返回 `None`，由 L1 隔离 | 留待扩展至 `tuizi` 时定向修复 |
| P1 `SFN/S136-012` `Refresh` | **A**（`airen`） | `effects.py` / `CyberWS:3627` | 能力洗回无刷新罚血，当前入 `unsupported` 由 L1 隔离 | 留待扩展至 `airen` 时定向修复 |
| P1 `STS/W140-030` `MoveCards` + `FaceUp` | **A**（`xingta`） | `effects.py:633`, `Enums.cs:1063` | 原生 `MoveCards = MoveCard` 别名 | 已补 `MoveCards` 别名与 `FaceUp` 条件 |

## 2. 第二/三阶段实现摘要

- **任务 A（`Reorder` 修复）**：`StrictEngine` 支持 `deck_reorder=True`（Layered-v2 启用，历史严格入口保持默认兼容）；`players.HeuristicDriver` 补齐 `t == "deck_reorder"` 确定性合法返回 `[]`；单测覆盖 `STS/W140-008`（`TargetTop Deck 2; Reorder`）与 `STS/W140-035`（`Peek Deck 2; ChooseCardsFromTargets 0 2 Any; MoveCard Deck; Reorder; PutTheRestIntoTheWaitingRoom`）的 0/1/2 张选择、交换顺序、未选卡入休息室与 100 张守恒。
- **任务 B（R39 目标数量边界修复）**：修正 `training_gate.StrictEffects._choose` 中 `minimum <= len(picked) <= maximum` 的误报逻辑，按实际可选池 `min(minimum, len(selectable_pool))` 及 `refresh_options` 目标失效后的剩余可选池判定，合法 0 目标不再误判为 `unverified target count`，同时继续严拒少选、超选、重复及越界。
- **任务 C（Layered-v2 三层准入）**：在 `trainer/sim/training_gate.py` 新增 `layered_v2_job`、`collect_layered_v2`、`verify_layered_v2`、`l1_violations`、`validate_aux_teacher`：
  - **L0**：指纹、6 类合法候选与 Mask、采样概率与 `log_prob` 复算（误差 ≤ `1e-5`）、RNG 推进、回执与状态链、100 张守恒、终局奖励归属、无截断、无异常、完整确定性重放；
  - **L1**：未知规则零容忍黑名单（未知命令、`UNKNOWN` 条件、未知控制流、未验证目标数、未表示手牌授予、安全上限截断、部分支付）；保留历史 `rules` 审计记录，不删除旧拒因；
  - **L2**：允许冻结确定性 `HeuristicDriver` 处理非 6 类辅助请求，严格校验返回值合法性及调用前后快照不变，强制隔离出 `actor_rows`。
- **任务 D（独立验证入口）**：新增 `tools/verify_round42.py` 与 `trainer/sim/test_layered_v2.py`。

## 3. 测试与验收结果

- `tools/verify_round42.py`（Task D 12 项独立检查）：**12/12 通过**（含 L0 正/负例、L1 未知命令/UNKNOWN 条件/未知控制流/未验证目标数拒收、L2 合法/非法教师与 `actor_rows` 隔离、篡改拒收、历史严格门禁回归、`arena.update()` `PermissionError` 禁令）。
- 正式规则测试（`test_engine.py --game-root D:\temp\ws-d11-native-9bfda18\client`）：**95/95 通过，0 跳过**。
- 非参数更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`）：**232/232 通过**（原 224 项 + 新增 `test_layered_v2.py` 8 项）。

## 4. 任务 E：8 局冻结自然验证（`bd2 vs xingta`）

- 冻结检查点：`r19-test-v2.pt`（SHA256 `fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e`）
- 模型参数指纹前后完全一致：`weights_before == weights_after == 001cd99c274aa7e61a43ffd156e3e11728362429de58eb03ac7223f88df6b2bf`（参数更新 **0 次**）
- 完整证据输出目录：`D:\temp\ws-d11-native-9bfda18\r42\`（含 `summary.json` 及 8 份逐局 JSON）
- **总计准入：6/8（Heuristic 对手 3/4，Self-play 3/4）**，合计 **801 条**学习席模型动作全部通过独立重放与 `log_prob` 复算（最大误差 `4.77e-7` ≤ `1e-5`），**0 次 UNKNOWN 条件、0 次未知命令、0 次未知控制流、0 次未验证目标数**：

| 局号 | 模式 | 种子 | 席位/先手 | 终局/截断 | 学习席动作 | 主阶段移动/总数 | 辅助教师 | L0/L1/L2 | 结果与拒因 | 最大 `log_prob` 误差 |
|---|---|---:|---|---|---|---|---:|---|---|---:|
| R42-H1 | heuristic | 420001 | 1/1 | False/False | 36 | 16/26 | 1 | F/T/T | **rejected**：`ValueError: continuous: cache` | — |
| R42-H2 | heuristic | 420002 | 2/1 | True/False | 63 | 25/41 | 20 | T/T/T | **admitted**（`reward=-1`） | `2.38e-7` |
| R42-H3 | heuristic | 420003 | 1/2 | True/False | 155 | 100/132 | 36 | T/T/T | **admitted**（`reward=-1`） | `4.77e-7` |
| R42-H4 | heuristic | 420004 | 2/2 | True/False | 89 | 43/61 | 28 | T/T/T | **admitted**（`reward=-1`） | `2.38e-7` |
| R42-S1 | selfplay | 420101 | 1/1 | True/False | 125 | 68/96 | 72 | T/T/T | **admitted**（`reward=-1`） | `2.38e-7` |
| R42-S2 | selfplay | 420102 | 2/1 | True/False | 186 | 110/146 | 103 | T/T/T | **admitted**（`reward=-1`） | `2.38e-7` |
| R42-S3 | selfplay | 420103 | 1/2 | False/True | 199 | 153/180 | 30 | F/F/T | **rejected**：`truncated` + `L1:safety limit: main actions` | — |
| R42-S4 | selfplay | 420104 | 2/2 | True/False | 183 | 103/142 | 90 | T/T/T | **admitted**（`reward=+1`） | `2.38e-7` |

两局拒收均为真实机制暴露而非门禁放宽：
- `R42-H1`：在对手 `encore=False` 后触发 `continuous_gate` 真实静态缓存失同步检测（`continuous: cache`），被 L0 正确隔离；
- `R42-S3`：未训练随机策略主阶段移动占比达 85.0%（153/180），触发 60 步安全上限截断，被 L0/L1 正确隔离。
