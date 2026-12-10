# Issue #29 阶段 2 报告 · 探针修订、协议 v2 与多 ACT 映射

测试日期 2026-12-10。基线 `main = 8a999ebeb9c62af357beb535d8be563b8c280263`，分支 `feat/native-act-mapping`，上一 WIP `32449d0`。本报告是阶段 1 报告的修订与阶段 2 交付，**不覆盖** `reports/native-act-evidence-2026-12-10/README.md` 的原始证据。

本轮完成：阶段 1 遗留的碰撞统计、探针隔离、唯一帧号、跨会话实例、授予前后观测；阶段 2 的协议解耦与 v2、`AbilityRef`、`act_map_v1`、Python 多 ACT 枚举/指定执行、模型编码歧义拒绝、测试与权重加载验证。原生端仍**不执行**模型选择的 ACT；`ActEnumerate` 默认关闭。

## 阶段 1 修订

1. **`granted_zero_collision` 修复**：按 `(session, episode, seat, frame, card_instance)` 分组，仅当同一帧内出现多个不同能力语义时判为碰撞；同一能力跨帧重复出现不再误报。探针新增唯一 `frame` 编号；汇总器按会话隔离实例。新增“同能力重复不误报”“跨会话同实例不合并”反例测试。
2. **费用匹配仅作诊断**：原 `python_mapping_risks` 改为 `python_diagnostics`，标记 `diagnostic_only: true`，明示“费用匹配不是 verified 映射”。正式解析只使用 `act_map_v1` 的完整语义指纹。
3. **探针异常隔离**：`NativeActProbe` 出错即置 faulted 并停止写探针，不再影响游戏；移动、置场、AppliedEffect 三类 Harmony 探针均在异常时隔离。所有事件带唯一 frame；实例统计均带 session/episode。
4. **同实例授予前后**：新增全部可见卡快照与移动/置场/ApplyEffect 事件。运行 6 捕获 STS/W140-001 实例 74 `Hand → StageLeft`：移动前 `actEffects=[]`，移动后带授予 Act（`number=0`、序号 1、origin 自身 Cont）。
5. **撤销观测**：已实现 `CannotUseOwnAct`/`LoseAllAbilities` 的 AppliedEffect 记录与 state 变化比较，并有合成反例测试。用 ALL/S127-029 撤销卡组运行 2 局，撤销卡均上场但未触发其联动，原生自然撤销证据**未取得**，列为限制。
6. **原始证据保留**：阶段 1 报告与 trace 未修改；本报告只做修订与新证据。

## 阶段 2 实现

- **协议与权重解耦**（`trainer/sim/arena.py`）：新增 `CHECKPOINT_PROTOCOL_VERSION = 1`、`WIRE_PROTOCOL_VERSION = 2`；`DECISION_PROTOCOL_VERSION` 保持为 checkpoint 元数据 1。`load_checkpoint` 检查未删除、未修改历史权重。
- **协议 v2**（`native_arena.py`）：v2 帧要求 `contract=act_v1`、`act_map=act_map_v1` 与结构化 `ability`；v1 仅接受非 ACT 帧，v1+ACT 明确拒绝。服务端 READY 输出协议/契约/地图哈希；预测日志记录 wire protocol 与地图哈希。旧服务器会把 v2 帧按版本拒绝，插件回退教师；旧插件 v1 帧由新服务以 legacy 模式处理。
- **AbilityRef**（`NativeAbility.cs`、`NativeArena.cs`）：包含实例、slot、ordinal、`effect.number`、类别、granted、origin、费用、效果/行/激活条件哈希、`activation_limit`。动作 JSON 在决策前缓存，避免移动后实例 ID 变化导致回执不一致。
- **`act_map_v1`**（`trainer/sim/act_map.py`）：8 条证据条目、7 张卡；键 = 类别 + 规范化费用 + 效果文本哈希 + 行哈希 + 激活条件哈希 + 次数限制 + granted + origin 来源。映射不按费用、卡名或位置匹配；`resolve()` 未命中/歧义/版本不符即拒绝。
- **Python 多 ACT**（`rules.py`、`arena.py`）：`supported_main_acts()` 返回全部受支持 `(block_index, block)`；候选携带 `ability`；执行时按所选 block_index 精确运行，不再重新调用单匹配。Python 合成/重排卡保留 legacy 成本回退，原生映射不使用该回退。
- **模型编码歧义**：`project()` 在编码前检查 `(kind, instance, source, slot, destination, ability_index, target, amount)` 唯一性；两条原生能力映射到同一 Python 块时整帧拒绝。`act_map.assert_injective()` 同时拒绝非单射表。

## 协议兼容矩阵

| 插件 | 服务 | 行为 |
|---|---|---|
| 旧 v1 | 旧 v1 | 现状，无 ACT |
| 新 | 旧 v1 | 非 ACT 帧 v1 可用；ACT 帧 v2 被旧服务拒绝，插件显式回退 |
| 旧 v1 | 新 | 服务以 legacy 处理非 ACT；v1+ACT 拒绝 |
| 新 | 新 | v2 ACT 候选/映射可用；模型选择 ACT 仍回退教师（阶段 2 不执行） |

`ActEnumerate` 默认 false；开启时仅用于协议/映射诊断，模型选择 ACT 记录 `teacher_act_execution_disabled` 并交教师，不写执行回执。该模式的 audit 会按设计隔离，不能作为训练轨迹。

## 测试与证据

| 检查 | 结果 |
|---|---|
| Python unittest | **67/67** |
| CH-0.7 引擎回归 | **67/67** |
| PowerShell 路径测试 | **13/13** |
| 插件构建 | 成功；最终 SHA256 `58395653ebe7f704125e2678817f689e1a8c797d8afde8a6e61d899410d1811d` |
| 交接权重加载 | `protocol-fixture.pt`（`5a21f5b9…`）与 `semantic-smoke.pt`（`8450b744…`）均成功；前后哈希不变 |
| 默认原生局 audit/shadow | `verified_mixed`，121 帧 / 100 transitions，0 failures；shadow 0 失败；六类决策齐全 |
| v2 实帧（ActEnumerate） | 35 个 v2 决策、72 条 ACT 候选、0 预测错误、9 次模型 ACT 选择按设计回退；地图哈希 `8fd763a0…` 一致 |

同实例授予证据在运行 6（插件构建 `5184c226…`）采集；最终构建 `58395653…` 仅增加动作身份缓存与 `activation_limit` 字段，运行 12 已验证默认探针 audit、运行 13 已验证 v2。

关键证据：

- 最终 v2 运行中服务端 0 错误，`predictions` 的 `wire_protocol` 同时包含 1/2；v2 帧的 `ability` 结构化对象被 `project()` 完整解析。
- 同实例授予前后：阶段 2 运行 6，STS/W140-001 实例 74 `Hand→StageLeft`，before `[]`、after 授予 Act；同一生命周期的后续 `StageLeft→WaitingRoom` 记录 before 有 Act、after `[]`。
- 同卡双 ACT：BRD/W139-001 原生 act#1 空费用、act#2 `1 RestSelf`；Python 块 0（`1 RestSelf`）对应原生 act#2，两端顺序不同，映射表按指纹而非位置。
- 模型不可区分：`test_v2_rejects_two_abilities_that_encode_identically` 与 `act_map` 单射测试均拒绝。
- 协议拒绝：v1+ACT、v2 缺契约、错地图版本、未知指纹、非 ACT 携带 ability 均有拒绝测试。
- 多 ACT 执行：同费用双 Act 测试选择第二个块，确认只执行第二个；候选重排保持 ability 身份。

## 失败与限制

- **原生撤销联动未触发**：ALL/S127-029 撤销卡在 2 局中上场但未满足其高潮/Lily 条件；观测与合成测试已完成，自然撤销证据待后续定向夹具。
- `ActEnumerate` 模式没有执行回执，audit 会隔离（最终运行 9 条 `unverified_execution`），因此仅用于诊断；默认关闭，正式筛选/审计仍走整帧教师。
- 同费用多 ACT 的自然样本仍缺，使用合成/现有 BRD 夹具覆盖。
- 阶段 2 未实现 ACT 实际执行与回执状态机（阶段 3）；未改动作编码 v2、权重 v3、ArenaNet 架构；未启动训练。
- 原始 trace、move/apply/audit 日志保留在本机隔离目录 `act-evidence-phase2-20261210-*`，未上传。

## 下一阶段接续入口

1. 阶段 3 在 `UseAct` 入口重核当前合法性（GetActionList 成员、实例/槽位、阶段/回合、CanUseAct、费用），按修订方案实施调用/费用/效果/结算状态机。
2. 为 ALL/S127-029 建立更稳定的撤销夹具，捕获 `CannotUseOwnAct` 前后状态；或确认该场景以合成夹具验收。
3. 如需启用模型 ACT 执行，先完成协议 v2 的审计模式扩展（`teacher_act_execution_disabled` 的显式审计语义）和成本证据谓词。
4. 任何 `ability_index` 语义变化都必须升编码版本并重新训练；本轮保持编码 v2、权重 v3。

本报告随 `feat/native-act-mapping` 的下一 WIP 提交发布；完整提交 SHA 与远程核实见 Issue #29。
