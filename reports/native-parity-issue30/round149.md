# WS-AI R149 技术报告：第 4 副牌组 `hyj`（`CPK/WE53`）正式接入、通用 WS 规则补齐、64/64 Python 闭环与 CH-0.7 实机探针

- **分支**：`feat/issue30-r149-hyj-deck-rules-and-native-probe`（基线 `e4cb550c998c9c7c1026b07d0e20025f697b54d1`）
- **模式**：零训练、零参数更新、未修改 C# 插件及冻结 V6
- **状态**：Gate E 维持 **HOLD**，Issue #30 维持 **OPEN**；`hyj` 在 Python 训练与审计链路已达成 **100% 闭环**，具备启动 R150 4 牌组 `ArenaNetV3` 训练条件

---

## 一、卡表与资产落盘

- 正式落盘 [decks/ch07/hyj.txt](../../decks/ch07/hyj.txt)（SHA256 `b30d824586f1d35577f93ad9c4b67f2514f3397e9eb31c649d8a03d949d607b2`）：**50 张、22 种唯一卡（`CPK/WE53-*`）**，CH-0.7 卡牌库 **22/22 全部存在（0 缺失）**，**0 张 `HandAction` 卡**（与 `action_encoding=2` 原生兼容）。

---

## 二、Python 通用 WS 规则原语补齐（零单卡特判）

在 [rules.py](../../trainer/sim/rules.py) 与 [effects.py](../../trainer/sim/effects.py) 补齐 8 项通用 WS 规则原语，并在 [test_engine.py](../../trainer/sim/test_engine.py) 新增 5 项正式规则单测（**103/103 PASS，0 skipped**）：
1. **经验（Experience）与等级区常驻修正**：`experience_total()` + `GiveSelfInLevel` + `Compare Experience <N> OrMore`（覆盖 `CPK/WE53-37` `+8000`、`CPK/WE53-64`、`CPK/WE53-19`）；
2. **自弹手费用**：`PayCost SendSelf Hand`（`CPK/WE53-02`）；
3. **指定标记条件**：`HasSpecificMarker <name>`（`CPK/WE53-22`）；
4. **伪洗牌命令**：`Refresh`（`CPK/WE53-63`，休息室回卡组洗切且无罚伤）；
5. **正面角色与回合末调度交换**：`TargetFacing`（`CPK/WE53-20`）、`LoadTargets`、`ScheduleEffectForTargets EndOfMyTurn`、`Sunder` 及 `end_phase` `EndOfMyTurn` 触发（`CPK/WE53-22`）。

---

## 三、64 局 Python Layered-v2 全量扫雷（100% 通过）

使用冻结 `R141_v2_P1`（22/22 全 OOV 零样本）在 `hyj` 镜像 16 局 + 对 `tuizi / xingta / airen_v2` 各 16 局（种子 `197100001..197100064`）上执行完整采集与 `verify_layered_v2(..., replay=True)`：
- **Layered-v2 准入**：**`64/64 (100.0%)`**（从补齐前 `1/12 (8.3%)` 提升至 `64/64`，零拒收）；
- **完整重放验证**：**`64/64 PASS`**，`max_logp_err = 3.81e-6`；
- **零样本胜率**：`27/64 = 42.19%`。

---

## 四、CH-0.7 实机 32 局 `hyj` 镜像探针

脚本：[tools/r149_probe_ch07_hyj.py](../../tools/r149_probe_ch07_hyj.py)，在 [native_sync.py](../../trainer/sim/native_sync.py) 与 [native_sync_cost.py](../../trainer/sim/native_sync_cost.py) 放行 `SendSelf BottomOfDeck/Hand` 与 `SendFromWaitingRoomToBottom 1 Clock ... &&& SendSelf ...` 通用 ACT 费用正则后，在隔离 R138 8-Worker（原冻结 DLL `235859d7...`）上实跑 32 局 `hyj` 镜像（`probe_ch07_hyj_32_v2`）：
- **有效局**：**`18/32`（由初跑 `6/32` 升至 `18/32`）**，`max_logp_err = 0.0`，ACT 闭合 `5/5`，支付审计 `30` 次；
- **零样本实机胜率**：`P1` 胜 **`11/18 = 61.11%`**（95% CI `[38.62%, 79.69%]`）；
- **剩余 14 局失效原因**：12 局为冻结 C# 插件侧 `SYNC_ABORT ACT cost or grant unsupported`（未修改 C# 插件），2 局为 `transaction: move`。如需将 `hyj` CH-0.7 实机有效率提升至 95%+，后续授权编译一个隔离版插件放行对应 ACT 费用即可。

---

## 五、回归与资产保护

- **164/164 回归 PASS（零跳过）**（`test_engine.py` 103/103 + 10 组 `unittest` 61/61）
- **85/85 历史保护资产 SHA256 一致**
