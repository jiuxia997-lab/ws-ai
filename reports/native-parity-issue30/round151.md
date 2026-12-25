# WS-AI R151 技术报告：`mxd` 与 `8yfc` 通用 WS 规则原语补齐、正式单测与 128 局 Python Layered-v2 扫雷验收（零训练）

- **分支**：`feat/issue30-r151-mxd-8yfc-ws-primitives`（基线 `6313cb14734633fc5647d48f6c6a79f2ee415dad`）
- **模式**：零训练、零参数更新、未修改 `training_gate.py`、`ppo_trainer.py`、C# 插件、冻结 V6 或历史保护资产
- **状态**：Gate E 维持 **HOLD**，Issue #30 维持 **OPEN**；**`mxd` 达成 64/64 (100%) Python Layered-v2 + `replay=True` 完整闭环**，**`8yfc` 达成 55/64 (85.94%) 零 L0 / 零未支持引擎命令**

---

## 一、通用 WS 规则原语补齐（零单卡特判）

在 [trainer/sim/effects.py](../../trainer/sim/effects.py) 与 [trainer/sim/rules.py](../../trainer/sim/rules.py) 补齐 13 项通用 WS 规则原语，并在 [trainer/sim/test_engine.py](../../trainer/sim/test_engine.py) 新增 5 项正式单测（**108/108 PASS，0 skipped**）：

1. **`//` 行内注释剥离**：`_exec` 跳过以 `//` 开头的脚本注释行（如 `//PushTargets`、`//PopTargets`）；
2. **`StockSwap`**：对手库存全部入休息室 → 洗切对手牌库 → 从对手牌库顶盲置等量卡入库存（含空库刷新检查）；
3. **`GainSpecialEffect FreeSideAttack`**：`STATIC_FLAGS` 新增 `free_side_attack`，在 `rules.py` 侧攻魂伤结算时免除对方等级减魂；
4. **`TargetsContain <N> <selector>`** 与 **`InSavedTargets`**：通用目标集合计数条件与已保存目标成员条件；
5. **`PayCost SendSelf BottomOfStock`** 与 **`Peek BottomOfStock <N>`**：支持自置库存底费用与查看库存底；
6. **`OpponentChooseCardsFromTargets <min> <max> <cond>`**：由对手席位（`1 - owner`）执行目标选择；
7. **`Change`**：通过通用 `_place_on_stage("", ctx)` 站立换装登场；
8. **`MillUpTo`**、**`ForEachTarget`**、**`AddToXValue`** 与 **`HasTrigger DoubleSoul`**：支持至多堆墓、逐目标循环、`X` 累加及双魂触发判定；
9. **卡组底 `Reorder`**：`_deck_reorder` 同时支持卡组顶（`before[-n:]`）与卡组底（`before[:n]`）连续切片重排。

---

## 二、128 局 Python Layered-v2 + `replay=True` 扫雷验收

使用冻结 `R141_v2_P1`（零样本）对 `mxd` 与 `8yfc` 各跑 64 局（镜像 16 局 + 对 `tuizi`/`xingta`/`airen_v2` 各 16 局，席位与先后手严格平衡）：

| 卡组 | 补齐前（R150） | 补齐后 `replay=True` | L0 截断/异常 | 零样本 `P1` 胜率 | `max_logp_err` | 剩余说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`mxd`** | `0/32 (0.0%)` | **`64/64 (100.0%)`** | `0` | `32/64 (50.00%)` | `3.81e-6` | 100% 闭环，零拒收 |
| **`8yfc`** | `1/32 (3.1%)` | **`55/64 (85.94%)`** | `0` | `30/64 (46.88%)` | `4.77e-6` | 剩余 9 局均为 `PRS/S138-043` 的严格 `RevealUpTo` L1 边界（保留 `training_gate.py` 严格失败关闭，未放宽门禁） |

---

## 三、全量回归与资产保护

- **`test_engine.py`**：**108/108 PASS，0 skipped**
- **11 组 `unittest` 套件**：**66/66 PASS，0 skipped**（合计 **174/174 PASS，零跳过**）
- **历史保护资产**（`r133/before.json`）：**85/85 SHA256 一致**

---

## 四、R151-fix（独立复核 P1/P2 全量收口）

- **P1-01（`Change` 回归与重复死分支）**：删除 `effects.py` 中 3 处重复死分支（`Change` / `StockSwap` / `AddToXValue`），通用 `Change` 改为直接无询问站立放置至 `ctx.source.zone.name` / `ctx.source.previous_stage_slot`（`self._put_on_stage(..., rested=False)`），并在 `test_engine.py` 断言零 `slot_place` 询问且严格落入原槽 `left`。
- **P1-02（`StockSwap` 洗牌与重放钩子）**：对照 CH-0.7 `DeckCard_EffectResolution.cs` 第 2883–2891 行确认实机不预洗未空牌库，移除多余的 `self.gs.rng.shuffle`，仅在空库时通过 `eng.refresh(opp)` 洗牌。
- **P2-01 / P2-03**：更正 `round148-index.json` 的 `audit_sha256` 抄录笔误；在 `ArenaNetV3.from_v2_checkpoint` 入口增加 `extra_vocab` 非空字符串校验。
- **复验**：174/174 回归零跳过、`xingta` 16/16 + `mxd` 16/16 `replay=True` 全通、85/85 保护资产零变动。
