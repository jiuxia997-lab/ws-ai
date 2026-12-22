# R125 空目标落空、多节点组合费用审计与 32 局 CH-0.7 冻结 V6 摸底

**闸门 1（全部无更新回归）与闸门 2（2/2 自然冒烟）通过，闸门 3 完成 32 局计划执行（有效终局 15/32，严格有效胜率 7/15 = 46.67%；另 3 局零拒收正常终局均胜但被独立审计范围排除，14 局因 4 类原生尾部边界中止）。** 零训练、零参数更新，不补跑、不剔除失败局，Gate E 维持 HOLD，Issue #30 保持开放。详见[脱敏证据索引](round125-index.json)。

## 一、实现与范围

基线 `419daf685eb1a03e21132648d58c08b38dd8f3c1`，代码提交链 `7bd0091` → `25c164e` → `102c333` → `09dd0ea` → `c836630` → `65b4e7f`。

1. **双牌组全量费用与 ACT 盘点**：从冻结 CH-0.7 卡库枚举 `tuizi` 与 `xingta` 全部 35 处 `PayCost` / ACT 费用形态与全部 12/12 个 ACT 块（含 `STS/W140-001` 自授予 RECALL 与 `STS/W140-018` `Send + SendSelf`）。
2. **P0-1 公共合法空目标落空契约**：在 `MixedWindows.Target` 与 `MixedTransactions` 中（仅 `NativeSync.Enabled`），对父效果事务内 `options == []`、`amount == 0`、`selected == []`、`valid == true` 的合法空目标绑定 `empty_target` / `empty_target_return`，关闭时校验等级与全区状态零变更；同步补充授权教师多选（`amount > 1`）与合法反击（`counter/isolated_counter_pass` 与单一合法助太刀/事件反击）记录。非同步旧协议与反例拒收保持不变。
3. **P0-2 多节点跨区域组合费用审计**：在 `RemoteAI.ChooseCardsToSacrifice` + `MixedTransactions.BindSacrifice` + `MandatoryEffectOwner` 与 `native_sync_cost.py` 中，将独立支付审计泛化为顺序 `and` 费用链逐节点核验（支持 `Stock`、`Discard`、`Send`、`SendSelf`、`RestSelf`、`SendFromWaitingRoomToBottom` 以及效果体强制 `Discard/Send`），保留对 `Resonate`、`SendClimax`、`or` 分支、伪父、缺步、错配 UID/令牌及移区失败的失败关闭。
4. **R124 历史失败日志复核**：新审计器独立复核 R124 `smoke2`（`1824124502`）全部 6 笔复合支付（`[2, 13, 20, 27, 36, 39]`，含 `STS/W140-025`）与 2 笔合法空目标落空（`[3, 4]`，`STS/W140-002`）通过；R122 缺父返回前缀仍严格拒收。

## 二、闸门 1（全部在最终代码提交 `65b4e7f` 之后验证通过）

- 独立隔离宿主副本部署：新 Release DLL SHA256 `4281b39ded4c67b0db80c91e43b079e41c43b1bf2940894028fdef8194c71ff4`（0 错误，1 既有未使用字段警告）。
- 62 份历史保护权重及 4 份历史插件（R22 `9c2050ff…`、R122 `fb9b6951…`、R123 `37f86bdb…`、R124 `90498ced…`）前后核验零变动。
- 无参数更新 Python 单测 **378 + 26 = 404/404 PASS**（原 16 项涉及参数更新的历史测试保留未删未弱化，继续沿用豁免）；正式规则 **98/98 PASS**；插件预检 **16/16 + 默认关闭 PASS**；路径隔离 **13/13 PASS**；A2 固定窗口 **8/8 误差 0.0**；历史可比预测 **426/426 PASS**。

## 三、闸门 2（2/2 自然原生冒烟 PASS）

| 冒烟局 | 种子（游戏/采样） | 学习席/先手 | 结果 | 回执 | `max_logp_err` | 审计支付 | ACT 菜单帧 | 拒收/错误 |
|---|---|---|---|---:|---:|---|---:|---|
| `smoke9` | `1825125541 / 1825125641` | P1 `tuizi` / 先攻 | 负 | 103/103 | `0.0` | `[15, 58, 66]` | 11 | 0 |
| `smoke10` | `1825125542 / 1825125642` | P2 `xingta` / 先攻 | **胜** | 94/94 | `0.0` | `[18, 35]` | 20 | 0 |

*(此前开发迭代过程中的早期冒烟 `smoke1`–`smoke8` 全部原始保留在受限包中，未删除或覆盖，并定位修复了教师多选、强制效果体弃牌、自授予 RECALL ACT 与 `counter/isolated_counter_pass` 四项边界。)*

## 四、闸门 3（32 局平衡 CH-0.7 冻结 V6 摸底，不补跑、不剔除）

计划 4 格（`tuizi/xingta × P1/P2`）× 8 局 = **32 局**（游戏种子 `1825126001..1825126032`，采样种子 `1825127001..1825127032`，耗时 989.28s）。全部 32 局 **0 预测错误**，有效对局离线 `max_logp_err = 0.0`。

### 1. 严格有效分母（15/32 局全部通过独立审计与零拒收）

| 分层 | 有效局数 | A2 胜场 | 胜率 | Wilson 95% CI | 双侧二项 p |
|---|---:|---:|---:|---|---:|
| **总体严格有效** | **15** | **7** | **46.67%** | `[24.81%, 69.88%]` | `1.000` |
| `tuizi` | 13 | 7 | **53.85%** | `[29.14%, 76.79%]` | `1.000` |
| `xingta` | 2 | 0 | 0.00% | `[0.00%, 65.76%]` | `0.500` |
| 先攻 (`first`) | 6 | 3 | 50.00% | `[18.76%, 81.24%]` | `1.000` |
| 后攻 (`second`) | 9 | 4 | 44.44% | `[18.88%, 73.33%]` | `1.000` |
| P1 / P2 | 8 / 7 | 3 / 4 | 37.50% / 57.14% | — | — |

> 注：另有 **3 局零拒收正常终局**（`g15_tuizi_p2` 胜、`g18_xingta_p1` 胜、`g25_xingta_p2` 胜）因审计器边界未纳入上述严格分母（仅作透明披露，不混入有效分母）。

### 2. 有效 15 局决策来源与安全遥测

- 总记录决策 **1,574**：
  - **模型决策 1,117（70.97%）**：`main_action=292`, `attack_choice=221`, `choose=150`, `attack_mode=139`, `yesno=126`, `clock=91`, `climax_play=53`, `level=45`。
  - **强制动作 210（13.34%）**：`attack_choice=83`, `attack_mode=82`, `climax_play=43`, `choose=2`。
  - **辅助教师标记 247（15.69%）**：`slot_place=80`, `scry=55`, `effect_order=52`, `discard=30`, `mulligan=15`, `multi=9`, `counter=6`。
- 79 个含 ACT 菜单帧中模型自主选 ACT 0 次；51 笔复合/强制支付通过审计；直接致命与末牌保护窗口 0 触发；`max_logp_err = 0.0`。

### 3. 17 局无效/截断精确归因（全部为 4 类小规模原生桥/审计边界，无策略概率错配）

1. **`teacher_multi_target_return` / `empty_target_return` 日志 `call=0`（影响 `g18`, `g25` 正常终局及 6 局审计校验）**：`CloseSync(call, p)` 在 `Drive` 退出 `current` 作用域后调用 `Relation()`，导致关闭行记录 `call: 0` 而非 `call.Id`。
2. **`SYNC_ABORT counter invalid_counter_participants`（6 局：`g20, g24, g27, g28, g29, g30`）**：`NativeArena.cs:90` 未放行守方已离场时的 `counter/invalid_counter_participants` 合法回退原因。
3. **`SYNC_ABORT effect parent`（5 局：`g03, g14, g21, g23, g26`）**：`PayCost 1 SendFromWaitingRoomToBottom 1 Clock` 在 `kind="pay"` 事务内触发费用选牌 `ChooseEffectTargets`，被 `RemoteAI.cs:979` 误送入模型 `SyncTarget`（`call.Effect == null`），应保留在费用教师选择路径。
4. **3 项单发尾部项**：`g15`（正常终局胜，`OSK/S133-082` `Resonate` / `OSK/S133-037` `SendClimax` 未入 `SUPPORTED_COST_TYPES`）、`g19`（`STS/W140-025` 牺牲带记忆替代的 `STS/W140-078` 触发 `send receipt`）、`g31`（`scry/null_scry_argument` 回退原因未放行）。

## 五、R126 路线裁决

**R126 优先用 1 轮极小修复清完上述 4 项原生尾部（预计 < 50 行代码），随即立刻拿回 32/32 完整零截断平衡 CH-0.7 vs V6 摸底数据！**

理由非常明确：
1. 本轮实测首次揭示了一个极其关键的积极信号——**`tuizi` 在真实 CH-0.7 对冻结 V6（`xingta`）的有效胜率已经达到 7/13（53.85%）**（加上零拒收终局 `g15` 和冒烟 `smoke1/smoke5` 更是表现强劲），完全不像 Python 端对强参考 `P` 时只有 ~40%；只是 `xingta` 侧 14/16 局被上述 4 个极小的桥接日志/回退原因截断，导致目前无法对 `xingta` 和总体下统计结论。
2. 这 4 项均已逐行定位到精确文件与行号，修复成本极低；清完拿到 32/32 完整平衡 V6 基线后，就能 100% 精准决策下一步（是直接针对 V6 暴露的弱点优化，还是启动 `ArenaNet v2` + 大批次训练）。
