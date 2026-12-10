# fixed_engine 八项改动逐项审查（2026-12-10）

> 后续状态：必要修复已回灌主项目并记录基线。用户随后要求移除三份旧副本，当前只保留 `trainer/sim/` 开发引擎。本文保留原审查证据；原副本可从提交 `1038002` 读取，见 `LEGACY_REMOVAL.md`。

> 前提（按你的要求）：**B2 成立**——主项目 = `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay`，
> `fixed_engine/` 只读参考。本文只做对照与实跑，不移动、不删除、不改任何主项目文件。
> 所有实验都在 `D:\temp\review-*` 的副本上跑（`python -B -X utf8`），主项目目录零写入。

## 0. 结论总表

| # | 改动 | 主项目现状 | 建议处置 |
|---|---|---|---|
| 1 | 隐藏对手手牌 + 决策日志标识 | Arena 观测已安全；旧 `encode` 路径仍暴露双方手牌，但目前**无生产调用者**（死路径） | **只回灌 `encode.player_json(own)` 过滤 + 隐私测试**；`features` 末两维不动；`compare_decisions.py` 不回灌 |
| 4 | 多卡组回合次数审计 | 已有 `rule_audit`/`rule_gaps`；缺“逐牌组静态限次清单” | 运行时部分**弃**；静态清单**缩成 ~20 行**并入主项目 audit |
| 5 | 星塔追加效果限次 | 已由通用 `uses_per_turn` 覆盖 | **弃**（重复） |
| 6 | bd2 双事件效果限次 | 已由通用 `uses_per_turn` 按块计数 | **弃**（重复） |
| 7 | 通用回合次数上限 | 顶层/嵌套已有；**缺宏展开解析、缺 Act 上限**；`RefundTimesPerTurn N` 实现是回退 | **只回灌 7a（宏展开）+7b（Act 上限）**；7c 丢弃 |
| 8 | 卡组指纹纳入限次 | 指纹不含 `uses_per_turn`；且主项目自身指纹基线已漂移 | **回灌思路，但不得直接改冻结函数**：加版本化字段，先修基线 |
| 9 | 持续赋予效果互相干扰 | `id(b)` 共享计数器，同名双卡同场只放 1 次（真 bug） | **回灌，但整组移植**（effects+state+rules 三处），不能 cherry-pick |
| 10 | 多卡组胜负统计 | 只有 `p1_wins/p2_wins/timeouts/first_seat_wins`，无 learner 视角 | **回灌**（纯增量字段），并把 `learner_win_rate` 打进 eval 输出 |

---

## 1. #1（`8a11556`）隐藏对手手牌 + 决策日志标识

- **我的改动**：`fixed_engine/sim/encode.py:35-41,75-76`——`player_json(p, own)` 先去掉 `stkid/stkclimax/dkclimax`，
  `own=False` 时再去掉 `hand`；`fixed_engine/python/features.py:54,175-176`——删除 `_deck_density`，末两维置 0；
  新增 `sim/test_observation_privacy.py`（3 测试）、`tools/compare_decisions.py`（两份 JSONL 决策逐字段首差比较）。
- **主项目对应位置**：`EmiliaSelfPlay/trainer/sim/arena.py:79-112` 的 `public_snapshot()`/`observe()` 只喂 9 个公开键；
  但 `trainer/sim/encode.py:35-38,71-72` 仍是 `player_json(p)=p.snapshot()`，双方 `hand/stkid/stkclimax/dkclimax` 全暴露；
  `trainer/python/features.py:58-63,183-184` 仍把 `dkclimax/dk` 作为末两维。
- **最小复现场景**：`D:\temp\review-privacy\probe_encode.py`——构造 seat1 请求，断言 `op` 是否含 `hand`、
  只改对手手牌 id 后请求是否变化、`state_features` 末两维取值；`probe_arena.py`——改对手手牌后对 `observe()` 张量做 `torch.equal`。
- **实跑结果**：
  - 主项目：`op` 14 键且含 `hand/stkid/stkclimax/dkclimax`；改隐藏手牌或对手牌组顶 climax，**请求立刻变化**；
    features 末两维 `0.4/0.3`。
  - fixed_engine：`op` 10 键，无上述四个字段；改隐藏内容请求**不变**，末两维恒 0；隐私测试 3/3、`compare_decisions` 测试 5/5 通过。
  - 两条路径都安全：Arena `observe` 120 维，对手手牌 id 变→张量不变（手牌张数变→张量变），`public_snapshot` 恰 9 键。
- **调用者清单（决定“是不是活路径”）**：全项目 `encode.build` 唯一调用在 `trainer/sim/players.py:155`（`PolicyDriver.answer`）；
  `PolicyDriver` 只有定义（`players.py:144`），**没有任何实例化**；`arena.py` 只用 `players.uid_map` 与 `HeuristicDriver`；
  `python/bridge_server.py:256-258` 走 `policy.choose_action`，不经过 `encode.build`。
- **建议处置**：回灌 `player_json(own)` 过滤与隐私测试（小、纯防御，不改变现有行为——因为该路径当前无人调用）；
  `features` 末两维**暂不动**（BC/bridge 权重用非零值训练，清零会改变推理打分，应和插件日志去字段一起做）；
  `compare_decisions.py` 不回灌（主项目已有 `first_diff.py`/`main_diff.py`）。
  **风险仍在**：一旦有人把 `PolicyDriver` 接进驱动选择，暴露立刻恢复；插件 C# 侧是否仍记录这些字段，主项目内无法验证。

## 2. #4（`89deda2`）多卡组回合次数规则审计

- **我的改动**：`fixed_engine/tools/audit_decks.py`——递归扫 `times_per_turn` 与 body 的 `TimesPerTurn/RefundTimesPerTurn`，
  输出每副牌 `turn_limit_cards`；对每副牌跑 `2*pairs` 局 greedy rollout，用 `arena.rollout(..., rule_audit=Counter())` 汇总 gap。
- **主项目对应位置**：`arena.py:265-287,369-399` 已有同一机制（`audit_rules`→`Counter`→`report["rule_gaps"]`），
  `:484 --audit-rules`、`:568` 多牌组评估自动开启、`:575-581` 还输出 `unexpanded_card_macros`；计数点在 `effects.py:266-271,321-324`、`rules.py:83-84,118-119,832-833`。
  主项目**没有**“逐牌组回合次数静态清单”。
- **最小复现场景**：`probe_turnlimit.py --sim <sim> --game-root "D:\CyberWS CH-0.7" --decks bd2 xingta tuizi airen` 比对静态清单与 DB 属性；
  `probe_runtime.py` 用主项目 `arena.rollout(rule_audit=Counter())` 跑同 seed；fixed 侧直接 `audit_decks.py --pairs 16`。
- **实跑结果**：
  - 静态：bd2 仅 `BRD/W139-011`、xingta `STS/W140-004`+`STS/W140-008`、tuizi `OSK/S107-035`、airen 0；四张都正确绑定 `uses_per_turn`。
  - DB：43365 张中 1297 张有 `uses_per_turn`，另有 **34 张 body 残留 `TimesPerTurn`（31 张未绑定属性）**。
  - 运行时：4 副牌各 32 局，timeouts 0、`rule_gaps` 全空（两边一致）。
- **建议处置**：运行时部分**弃**（与主项目同源同键、还更弱：只跑 heuristic 自对弈、缺 `unexpanded_card_macros`、无模型参与）；
  静态部分**值得回灌**，但缩成 ~20 行并入主项目 audit，改为检查 `uses_per_turn` 属性，并对“33/31 张 body 有 `TimesPerTurn` 但属性未绑定”单独告警。

## 3. #5（`ee5f029`）星塔追加效果每回合次数

- **我的改动**：`fixed_engine/sim/effects.py:682-683` 为 `STS/W140-004` 加专用分支，`:691` 复制 granted 块；
  `rules.py:168-178` 用 `used_granted_effects` 每回合只放行 1 次。
- **主项目对应位置**：`cards.py:258-259` 已把 granted 块上的 `TimesPerTurn 1` 解析成 `uses_per_turn`；
  `rules.py:171-179` 按 `id(block)` 计数拦截；`effects.py:678-681` 失败时返还 1 次。**已通用化，不需要专用 ID 分支。**
- **最小复现场景**：`run_scenarios.py main sts_accept`——`STS/W140-004` 放 mid，把 granted `OnThisTriggerCheck` 塞进 `timed_grants`，
  连续 fire 两次；`sts_decline_then_fire` 验证“拒绝不消耗次数”。
- **实跑结果**：主项目 = 首 fire 2 个请求（yesno+multi），次 fire **0**，`granted_limit=1`；fixed_engine **完全相同**；
  拒绝分支两边都是首 1、次 1。
- **建议处置**：**弃**（主项目已覆盖）。

## 4. #6（`a09ed5c`）bd2 双事件效果每回合次数

- **我的改动**：`effects.py:682` 把 `RefundTimesPerTurn` 扩到 `BRD/W139-011`；`rules.py:173-180` 对两个 `OnUseEvent` 块分别计数。
- **主项目对应位置**：`cards.py:169-170` 已解析每块 `TimesPerTurn 1`；`rules.py:171-179` 用 `auto_uses[id(b)]` 按块独立计数——
  两个事件块天然不共享计数器。
- **最小复现场景**：`run_scenarios.py main brd_accept_both`——`BRD/W139-011` 放 mid，连续两次 `fire("OnUseEvent")`；`brd_decline_both` 两次都拒绝。
- **实跑结果**：主项目 = 首 fire 3 个请求（块0 yesno→弃牌 choose→块1 yesno），次 fire **0**，`markers=1`；
  fixed_engine **完全相同**；拒绝分支两边均 2、2，`markers=0`。
- **建议处置**：**弃**（主项目已覆盖）。

## 5. #7（`c4686d6`）通用回合次数上限

- **我的改动**：`cards.py:51/168/255/417` 增加 `times_per_turn` 并在顶层、嵌套、**宏展开**三处解析 `TimesPerTurn N`；
  `effects.py:105/678-681` 把 `RefundTimesPerTurn N` 累加；`rules.py:164-179` 统一 Auto 计数、`rules.py:428-430/528-539` 加 Act 计数与返还。
- **主项目对应位置**：`cards.py:169-170/258-259` 只覆盖顶层与嵌套；`_expand_body`（`cards.py:365` 起）**不搬运宏展开后的 `TimesPerTurn`**；
  `rules.py:171-179` 只有 Auto 通用计数；`rules.py:431-445` 的 `supported_main_act` 直接返回 Act，**无回合上限**；
  `effects.py:678-681` 的返还固定 `-1`，不读 `RefundTimesPerTurn N` 的参数。
- **最小复现场景**：三条——①`azl_macro`：`AZL/S119-044` 放 mid，连续两次 `fire("OnDamageCancel")`；
  ②`act_limit`：合成 `Act/1 RestSelf/DrawCard` 且 `times_per_turn=2`，用满 2 次后查 `supported_main_act`；
  ③`refund2`：`RG/W26-081` 按 `[匹配,不匹配,匹配,匹配]` fire，读战力与已用次数。
- **实跑结果**：
  - ① 主项目请求 `[1,1]`、上限字段 0（**第二次仍触发**）；fixed `[1,0]`、上限 1。
  - ② 主项目 `[true,true,true]`（**2 次后仍可选**）；fixed `[true,false,false]`。
  - ③ 主项目 `used=[1,1,2,2]`、战力 `[3500,3500,4500,4500]`；fixed `used=[1,0,1,2]`、战力 `[3500,3500,4500,5500]`（**多一次 +1000**）。
  - 扫描：主项目 1416 个带限制块，fixed 1449 个，**33 个是宏展开新增**（如 `AZL/S119-044`）。
- **建议处置**：**只回灌 7a + 7b**——把 `TimesPerTurn` 元数据带过宏展开/嵌套，并把 Act 计数检查并入 `rules.py:428-430/528-539`，
  补两条测试（AZL 第二次应拦、Act 第 3 次不可选）。**7c 丢弃**：`RefundTimesPerTurn N` 的按 N 次删除会把先前成功次数一起抹掉，
  正是 fixed_engine 多触发一次的原因，不要回灌这个循环。

## 6. #8（`7664d49`）卡组指纹纳入限次

- **我的改动**：`fixed_engine/sim/arena.py:449` 在 `deck_fingerprint` 中，`times_per_turn` 非 0 时把 `{"times_per_turn": …}` 并入 blocks；`test_arena.py:47` 覆盖 0/1/2 三值互异。
- **主项目对应位置**：`arena.py:429-436`——序列化只用 `label/arg/body`，`cards.py:51` 的 `uses_per_turn`
  （`cards.py:169-170`、`258-259` 解析）**完全不进指纹**；`:430` 注释明写“Keep the card data fingerprint used by existing checkpoints”。
- **最小复现场景**：`repro\fp_main.py`——同一张卡依次设 `uses_per_turn=0/1/2`，每次算 `deck_fingerprint` 比对哈希。
- **实跑结果**：主项目 0/1/2 三值**同为** `7545f254…`（限次完全不进指纹）；fixed 0=`7545f254…`、1=`2108874d…`、2=`3d3be0bf…`（三值互异）。
  真实卡库 43365 张中 1297 张有顶层限次；四套牌中 bd2/tuizi/xingta 三套签名改变，airen（0 张限次卡）保持 `99d2c6b9…`。
  **嵌套 `grants` 里的限次块仍不进指纹**（`repro\fp_nested_fork.py` 实测 1→2 哈希相同）。
- **兼容性风险（本文最重要的一条）**：`deck_fingerprint` 被当作“既有 checkpoint 的卡数据契约”；并入限次后，含限次卡的旧检查点
  `deck_signature` 全部失效，`--resume`（`arena.py:527`）和不带 `--deck` 的 `--evaluate`（`arena.py:531`）会直接 `ap.error`；
  又因 `arena.py`/`cards.py` 在 `ENGINE_FILES`（`arena.py:45-46`）里，`engine_signature` 也会同步变化，`--resume` 引擎校验同样被挡。
- **主项目自身基线已漂移**：`emilia_arena.pt` 存 `597d6de2…`、用当前代码复算 `9fabad4e…`；`ch07_four_decks_smoke.pt` 存 `9d762d47…`、复算 `d4880fb1…`。
  即：**回灌 #8 之前，得先决定重建基线还是引入指纹版本号**，否则新旧状态都无法自证。
- **建议处置**：思路值得迁移，但**不要直接改这个冻结函数**——加版本化字段（如 `effect_signature`）或新参数，旧 checkpoint 走旧逻辑；
  先修基线漂移；同时补嵌套 `grants` 的递归序列化与测试。

## 7. #9（`170a20f`）持续效果限次能力互相干扰

- **我的改动**：`effects.py:687-697` 静态授予改为按 `(ctx.source, source.grant_generation, 模板 Block)` 复用 `copy(block)`；
  `state.py:45-46/287/307` 新增 `static_grant_instances`、`grant_generation`（离场/离开 memory 时 +1）与 reset 清理；
  `rules.py:125-127` 在 recompute 末尾 prune 失效实例。
- **主项目对应位置**：`effects.py:686-687` 把卡数据里的**同一个 Block 对象**直接 `append` 给每个 recipient；
  `rules.py:170-179` 用 `usage_key = id(b)` 记在 `c.auto_uses`——同一目标从两个来源收到同一 `b` 时**共用一个计数器**。
- **最小复现场景**：`repro\limit_main.py`——两张同名卡分别站 leftback/rightback，都授予 mid 的 `OnAttack` 限次 1 的 Auto；`recompute_static()` 后连续 fire。
- **实跑结果**：主项目 `static_grants=2` 且 `same_obj=True`，`auto_uses` 只有 1 条 → **两个来源合计只放出 1 次**；
  fixed `static_grants=2`、`same_obj=False`、两次都放出。真实卡库有 6 张“Cont 授予限次 Auto”，
  其中 2 张是 `GiveAll`（`OS09/R09-020`、`GL/S52-E075`，授予 `OnDamageCancel` 1 次/回合），**两张同名卡同场即可触发**。
- **建议处置**：需回灌，但**不能 cherry-pick**：主项目限次身份就是 `id(b)`，只改 `effects.py` 每 grant 复制的话，
  `recompute_static()` 每次 `static_grants.clear()` 重挂会换 id → 计数清零、限次被绕过。必须 effects 实例缓存 + `grant_generation` + recompute 末尾 prune 三处一起移植，
  并补一张真实卡（`OS09/R09-020` ×2）的回归测试。

## 8. #10（`9901471`）多卡组评测胜负统计

- **我的改动**：`arena.py:388-408` 在 matchup 行与总表新增 `learner_losses/learner_wins/decisive_games/learner_win_rate`（timeout 不进分母，分母 0 时为 `None`）。
- **主项目对应位置**：`arena.py:382-394` 只有 `p1_wins/p2_wins/timeouts/first_seat_wins/second_seat_wins`；
  `p1_wins` 是“学习者在 1 号位时的胜场”（`RolloutJob.seat` `arena.py:229-234`），**不是物理 1 号位胜场**（物理座位在 `first_seat_wins`），也没有 learner 视角的败场/胜率。
- **最小复现场景**：`repro\eval_main.py`——patch `arena.rollout_job`，两套牌 `pairs=1` 共 8 局，seat1 返回 1、seat2 返回 -1。
- **实跑结果**：主项目 `games=8 timeouts=0 p1_wins=4 p2_wins=0 first_seat_wins=8`，**没有**任何 `learner_*` 键；
  fixed `learner_wins=3 losses=4 decisive_games=7 rate=0.428571…`（a/a 行 `wins=0 losses=1 rate=0.0`）。
- **建议处置**：回灌（纯增量、向后兼容），但要把 `learner_win_rate` 一并打进 `arena.py:583` 的 eval 输出；
  口径写清：`games` 含 timeout，胜率分母是 `decisive_games`，不要让下游按 `wins/games` 复算。

---

## 9. 回灌优先级（若 B2 转入执行）

1. **#7a + #7b**（宏展开 `TimesPerTurn`、Act 上限）——主项目真缺，影响规则正确性；
2. **#9**（整组移植 + 真实卡回归）——真 bug，同场同名卡即可触发；
3. **#10**（纯增量字段）——低风险；
4. **#1 的 `encode` 过滤**（防御性，当前无调用者）；
5. **#4 静态清单**（缩成 ~20 行并入 audit）；
6. **#8**（先解决基线漂移与版本化，最后做）；
7. **#5/#6 弃**，**#7c 弃**，**#1 的 features 末两维与 compare_decisions 暂不做**。

## 10. 遗留待定（需要你拍板）

- 主项目 checkpoint 指纹基线已漂移（`597d6de2→9fabad4e`、`9d762d47→d4880fb1`）：**重建基线**还是**引入指纹版本号**？
- `features` 末两维（`dkclimax` 密度）是否随插件日志去字段一并在主项目内去掉？这会改变 BC/bridge 权重的推理打分。
- #8 若引入 `effect_signature`，旧 checkpoint 是否保留兼容读取（默认关闭新字段）？
