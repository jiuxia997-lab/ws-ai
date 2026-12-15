# WS-AI R43 独立核查与数据准备报告：轨迹可信度、移动循环与 RL 数据契约

- **日期**：2026-12-15
- **分支**：`feat/independent-engine-parity`（基于 `b5879d38466e93db2f5584b70d221fa634cc87b3` + 本地未提交 R42/R43 改动）
- **冻结模型**：`D:\temp\ws-d11-native-9bfda18\r19\r19-test-v2.pt`（SHA256 `fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e`，权重指纹 `001cd99c274aa7e61a43ffd156e3e11728362429de58eb03ac7223f88df6b2bf`，全程 0 次参数更新）
- **R42 原始资料**：`D:\temp\ws-d11-native-9bfda18\r42\*.json`（未修改）
- **R43 复验与分析资料**：`D:\temp\ws-d11-native-9bfda18\r43\`

---

## 一、R42 八局原始 JSON 独立核验结果

直接读取 `D:\temp\ws-d11-native-9bfda18\r42\` 下 8 份原始 JSON（未仅引用 R42 报告或 `summary.json`）逐项重算：

| 对局 | 模式 | 学习席 | 胜者 | 学习席奖励 | 准入 | 学习席模型动作 | 辅助教师(学习席 / 对手席 / 合计) | 状态哈希链 | RNG 推进 | 教师隔离 | 单行 `log_prob` 复算最大误差 | 备注 |
|---|---|---:|---:|---:|:---:|---:|---:|:---:|:---:|:---:|---:|---|
| R42-H1 | heuristic | 1 | None | None | ❌ | 0 | 1 / 0 / 1 | ❌(seq 89后异常) | ✅ | ✅ | N/A | `ValueError: continuous: cache` |
| R42-H2 | heuristic | 2 | 1 | -1 | ✅ | 63 | 20 / 0 / 20 | ✅ | ✅ | ✅ | `0.00e+00` | 正常终局 |
| R42-H3 | heuristic | 1 | 2 | -1 | ✅ | 155 | 36 / 0 / 36 | ✅ | ✅ | ✅ | `0.00e+00` | 正常终局 |
| R42-H4 | heuristic | 2 | 1 | -1 | ✅ | 89 | 28 / 0 / 28 | ✅ | ✅ | ✅ | `0.00e+00` | 正常终局 |
| R42-S1 | selfplay | 1 | 2 | -1 | ✅ | 125 | 41 / 31 / 72 | ✅ | ✅ | ✅ | `0.00e+00` | 正常终局 |
| R42-S2 | selfplay | 2 | 1 | -1 | ✅ | 186 | 40 / 63 / 103 | ✅ | ✅ | ✅ | `0.00e+00` | 正常终局 |
| R42-S3 | selfplay | 1 | None | None | ❌ | 0 | 18 / 12 / 30 | ✅ | ✅ | ✅ | N/A | T12 触发 60 步主阶段上限截断 |
| R42-S4 | selfplay | 2 | 2 | +1 | ✅ | 183 | 47 / 43 / 90 | ✅ | ✅ | ✅ | `0.00e+00` | 正常终局（唯一胜局） |
| **合计(6准入)** | — | — | — | **1胜5负** | **6/8** | **801** | **212 / 137 / 349** | **6/6** | **8/8** | **8/8** | **≤ `4.77e-7`(batch)** | 全部 `training_eligible=False` |

**重要勘误确认**：R42 `summary.json` 中的 `aux_teacher_count` 在 Self-play 模式下合并统计了双方席位（如 `R42-S1` 72 = 学习席 41 + 对手席 31；`R42-S2` 103 = 学习席 40 + 对手席 63；`R42-S4` 90 = 学习席 47 + 对手席 43），上表已按 `seat` 精确拆分。

---

## 二、P0：`R42-H1` `continuous: cache` 完整异常堆栈、根因与修复

### 1. 完整复现异常堆栈（原始 `seed=420001`）

```text
  File "trainer/sim/training_gate.py", line 823, in collect_layered_v2
    req = game.send(r["answer"])
  File "trainer/sim/rules.py", line 338, in play_game
    return (yield from self.play_remaining(first_player))
  File "trainer/sim/rules.py", line 348, in play_remaining
    yield from self.play_turn(gs.players[turn_idx])
  File "trainer/sim/rules.py", line 359, in play_turn
    yield from self.play_turn_from(p, "Draw")
  File "trainer/sim/rules.py", line 381, in play_turn_from
    yield from self.end_phase(p)
  File "trainer/sim/rules.py", line 1059, in end_phase
    self.recompute_static()
  File "trainer/sim/training_gate.py", line 168, in recompute_static
    cg.check(self.cache_proof==(cg.dependencies(self.gs),cg.cached_result(self.gs)),"cache")
  File "trainer/sim/continuous_gate.py", line 11, in check
    raise ValueError("continuous: " + reason)
ValueError: continuous: cache
```

### 2. 现场状态与代码根因

- **崩溃时刻缓存键**：`_static_stamp = (1, 6, 50)`，当前 `(gs.turn, gs.turn_no, gs.stage_revision) = (1, 6, 50)`（完全一致，命中缓存快路径）。
- **精确依赖差异**（`continuous_gate.dependencies(gs)` 对比）：
  - 玩家 2 舞台 `left` 槽卡牌 `uid=69`（`STS/W140-085`）的 `timed_grants` 中存在一条到期回合为 `turn_no=6` 的 `Cont` 授权：
    `old = (((..., 'Cont', 'GiveSelf', ('GainSpecialEffect NoBackupOnAttack', 'GainSpecialEffect NoEventsOnAttack'), 0, '', ()), 6),)`
    `new = ()`
- **对称性缺失根因**：
  1. 添加限时 `Cont` 授权时，`effects.py:857-859` 正确执行了 `if block.label == "Cont": self.eng._static_stamp = None`。
  2. 回合结束清理过期授权时，`rules.py:1058` 原地过滤 `c.timed_grants[:] = [grant for grant in c.timed_grants if grant[1] > self.gs.turn_no]`，但**遗漏了 `self._static_stamp = None`**。
  3. 当 `encore_phase` 中 `seq 89`（`encore=False`）拒绝再演、且 `end_phase` 无需弃手牌/无高潮区卡牌移回休息室时，没有任何 `gs.move()` 递增 `stage_revision`（仍为 `50`）。紧接着 `rules.py:1059` 调用 `self.recompute_static()` 命中过期缓存，在普通 `Engine` 下会导致过期 `Cont` 效果（如 `NoBackupOnAttack`/`NoEventsOnAttack`）残留在 `static_bonus` 中，在 `StrictEngine` 下被 `continuous_gate` 正确拦截并抛出 `ValueError("continuous: cache")`。
- **结论**：`encore=False` 只是前置路径条件而非根因；任何回合末有到期限时 `Cont` 授权且未触发弃牌/高潮清场（即 `stage_revision` 未变）的回合都会触发该真实缓存失效缺陷。全库审计 `timed_grants` 和 `face_up` 的全部写入点确认仅 `rules.py:1058` 存在此缺口。

### 3. 最小修复与 `seed=420001` 定向复验

- **修复**（`trainer/sim/rules.py:1058-1059`）：在清理 `c.timed_grants` 前检查 `if any(block.label == "Cont" and expiry <= self.gs.turn_no for block, expiry in c.timed_grants): self._static_stamp = None`。
- **新增单元测试**：`trainer/sim/test_continuous_gate.py::test_end_phase_invalidates_expired_timed_cont_grant`。
- **原始 `seed=420001` 定向复验**（结果保存至 `D:\temp\ws-d11-native-9bfda18\r43\R43-H1-reverify.json`，未触碰历史 `r42/R42-H1.json`）：
  - `exception = None`（`continuous: cache` 彻底消除，顺利通过 T6 `end_phase` 并继续对局至第 154 行）。
  - 但随后在后续回合触发了 `truncated = True` 与 `l1_failures = {"safety limit: main actions": 1}`（97 条学习席动作），进一步印证主阶段移动循环是跨模式的系统性 P0 阻塞。

---

## 三、P0：主阶段移动循环专项审查（47 组逐项分析 + R42-S3 深度分析）

### 1. 宏观定量统计（6 局准入学习席 + R42-S3）

| 对局 | 模式 | 学习席 | 主阶段动作 | 移动次数 | 移动占比 | 相邻2步循环(学习席) | 相邻2步循环(全模型) | 3步+循环(学习席) | 同状态重复移动(学习席) | 平均移动候选占比 | 模型分配移动总概率 | 模型分配 `pass` 概率 | 平均归一化熵 $H/\log N$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R42-H2 | heuristic | 2 | 41 | 25 | 61.0% | 1 | 1 | 5 | 4 | 67.80% | 67.88% | 11.05% | 0.9992 |
| R42-H3 | heuristic | 1 | 132 | 100 | 75.8% | 7 | 7 | 3 | 8 | 72.43% | 71.84% | 5.67% | 0.9993 |
| R42-H4 | heuristic | 2 | 61 | 43 | 70.5% | 3 | 3 | 3 | 5 | 74.91% | 74.59% | 7.02% | 0.9996 |
| R42-S1 | selfplay | 1 | 96 | 68 | 70.8% | 5 | 7 | 5 | 8 | 74.72% | 74.43% | 5.00% | 0.9995 |
| R42-S2 | selfplay | 2 | 146 | 110 | 75.3% | 15 | 19 | 9 | 16 | 75.33% | 75.00% | 6.95% | 0.9996 |
| R42-S4 | selfplay | 2 | 142 | 103 | 72.5% | 16 | 25 | 20 | 18 | 80.04% | 79.79% | 6.57% | 0.9994 |
| **6局合计** | — | — | **618** | **449** | **72.7%** | **47** | **62** | **45** | **59** | **~74.2%** | **~73.9%** | **~7.0%** | **0.9994** |
| **R42-S3** | selfplay | 1 | **180** | **153** | **85.0%** | **6** | **13** | — | — | **84.90%** | **84.39%** | **4.58%** | **0.9994** |

### 2. 47 组相邻状态哈希移动循环逐项清单（学习席）

分类统计：**双卡互换还原 29 组（61.7%）**，**单卡往返 18 组（38.3%）**；**47/47 组战术收益均为零**（完整游戏状态哈希 `A -> B -> A` 严格还原，无抽牌/打牌/起动/状态净变化）。重点案例：`R42-H3` seq 22/23（#2，`uid=[2]` `leftback→mid` / `mid→leftback`，16/18 候选为移动，`p1=0.0528, p2=0.0541`）；`R42-S4` T9 seq 176–180（#37–#40，`uid=[70,73]` 在 `right` 与 `rightback` 间连续 4 次互换还原）。

| # | 局 | 回合 | 席位 | Seq对 | 类型 | 涉及UID | 动作1 -> 动作2 | 状态哈希 A -> B -> A | RNG指纹(前->后) | 移动候选/总候选 | p1 / p2 | 战术收益 |
|---:|---|---:|---:|---|---|---|---|---|---|---:|---|---|
| 1 | R42-H2 | T4 | 2 | 48/49 | 单卡往返 | `[56]` | `rightback→right` / `right→rightback` | `13ed39c36109e49c→2f262983a21f8ad7→13ed39c36109e49c` | `0a9fc14262718393→5d33d72fa90e80fc` | 8/9 | 0.1276 / 0.1190 | 无（纯零收益往返） |
| 2 | R42-H3 | T2 | 1 | 22/23 | 单卡往返 | `[2]` | `leftback→mid` / `mid→leftback` | `895e7aa379f1c240→9cfab91214053cd7→895e7aa379f1c240` | `72520878b280e52a→6ac7f6da9851648b` | 16/18 | 0.0528 / 0.0541 | 无（纯零收益往返） |
| 3 | R42-H3 | T8 | 1 | 144/145 | 双卡互换还原 | `[3, 26]` | `leftback→mid` / `leftback→mid` | `cbff5d11432912d5→7fd1db78ff1605af→cbff5d11432912d5` | `dee00c9ffb6984e6→6f827acbc9495167` | 20/22 | 0.0446 / 0.0426 | 无（纯零收益往返） |
| 4 | R42-H3 | T8 | 1 | 149/150 | 双卡互换还原 | `[3, 26]` | `right→mid` / `right→mid` | `ccb276d93e308fc1→68e83fc35186afd0→ccb276d93e308fc1` | `69979f3d84157048→a8f43506b76a017b` | 20/22 | 0.0476 / 0.0456 | 无（纯零收益往返） |
| 5 | R42-H3 | T10 | 1 | 199/200 | 双卡互换还原 | `[6, 25]` | `mid→right` / `mid→right` | `38489e71becebe96→32369b826efe5ce9→38489e71becebe96` | `cc5fc3b13ea80d47→e40eba2d13a32e76` | 8/13 | 0.0792 / 0.0789 | 无（纯零收益往返） |
| 6 | R42-H3 | T10 | 1 | 200/201 | 双卡互换还原 | `[6, 25]` | `mid→right` / `right→mid` | `32369b826efe5ce9→38489e71becebe96→32369b826efe5ce9` | `1f9d1fb2cfeeeb96→7e8dfe706d9b59bf` | 8/13 | 0.0789 / 0.0797 | 无（纯零收益往返） |
| 7 | R42-H3 | T12 | 1 | 257/258 | 双卡互换还原 | `[1, 6]` | `mid→rightback` / `rightback→mid` | `85a1ebcd90d8ffa6→d1cc425d444a55ce→85a1ebcd90d8ffa6` | `e7f4414269ee9f57→4e3ecb57685b7040` | 12/13 | 0.0799 / 0.0824 | 无（纯零收益往返） |
| 8 | R42-H3 | T12 | 1 | 263/264 | 单卡往返 | `[6]` | `right→left` / `left→right` | `a270a66ecd5ee6bf→0a455d2f54d6f700→a270a66ecd5ee6bf` | `3dc60694f553851f→19ae66c76a99375e` | 12/13 | 0.0817 / 0.0873 | 无（纯零收益往返） |
| 9 | R42-H4 | T3 | 2 | 53/54 | 双卡互换还原 | `[62, 63]` | `leftback→left` / `leftback→left` | `c5ee92ed52de7084→37d9e319a0f57b3d→c5ee92ed52de7084` | `b76a349a2b4558b0→229b05d27fead1b5` | 8/9 | 0.1066 / 0.1066 | 无（纯零收益往返） |
| 10 | R42-H4 | T3 | 2 | 58/59 | 单卡往返 | `[63]` | `mid→right` / `right→mid` | `b2559ed7018d03ec→1e511983dcd78d43→b2559ed7018d03ec` | `50bca1e95ee1edff→52721a50d9d5e8f4` | 8/9 | 0.1146 / 0.1108 | 无（纯零收益往返） |
| 11 | R42-H4 | T7 | 2 | 118/119 | 单卡往返 | `[62]` | `left→mid` / `mid→left` | `47ae1dc1ac7582f3→59efbf9d92ada815→47ae1dc1ac7582f3` | `6313cf7a85caca31→552de0fb8e57165c` | 16/17 | 0.0574 / 0.0541 | 无（纯零收益往返） |
| 12 | R42-S1 | T5 | 1 | 88/89 | 单卡往返 | `[3]` | `left→leftback` / `leftback→left` | `155f4f8ad6404a7c→bd7431d7520da3fa→155f4f8ad6404a7c` | `7df60e3e8fedc90a→62d01a20f0b1c816` | 12/18 | 0.0559 / 0.0516 | 无（纯零收益往返） |
| 13 | R42-S1 | T7 | 1 | 141/142 | 双卡互换还原 | `[2, 12]` | `rightback→leftback` / `rightback→leftback` | `438cbb030c5f205d→39f28e1504c58aa4→438cbb030c5f205d` | `0dee4c24ecb89d85→cca544a46a77e26f` | 16/18 | 0.0568 / 0.0578 | 无（纯零收益往返） |
| 14 | R42-S1 | T9 | 1 | 169/170 | 双卡互换还原 | `[3, 5]` | `right→rightback` / `rightback→right` | `e49879e4e0420270→2d63a01c8c82d307→e49879e4e0420270` | `a9b133ceff1e821a→12116636b404fd1e` | 16/19 | 0.0527 / 0.0550 | 无（纯零收益往返） |
| 15 | R42-S1 | T15 | 1 | 269/270 | 双卡互换还原 | `[7, 10]` | `left→rightback` / `rightback→left` | `f0c1c1dafee178c9→5be58264e4ae1c77→f0c1c1dafee178c9` | `4ecf79d997a68b12→3954cdbe1d378d2f` | 20/21 | 0.0506 / 0.0464 | 无（纯零收益往返） |
| 16 | R42-S1 | T15 | 1 | 272/273 | 双卡互换还原 | `[7, 10]` | `leftback→rightback` / `rightback→leftback` | `22387a72169a3f12→0453d632a818ec8a→22387a72169a3f12` | `373e1a785e28d647→8820e53292c4bb4d` | 20/21 | 0.0461 / 0.0490 | 无（纯零收益往返） |
| 17 | R42-S2 | T4 | 2 | 29/30 | 双卡互换还原 | `[51, 69]` | `mid→right` / `right→mid` | `c55ca0fe9d158771→1358313d3f933eb7→c55ca0fe9d158771` | `9e6f68277c0329af→2579bfb016459822` | 12/18 | 0.0559 / 0.0555 | 无（纯零收益往返） |
| 18 | R42-S2 | T6 | 2 | 65/66 | 双卡互换还原 | `[59, 60]` | `right→rightback` / `rightback→right` | `74a3f894924b5277→e19eb8421d43f4c8→74a3f894924b5277` | `07f41cdbab240a3d→6caf35f5c5f7baf8` | 12/13 | 0.0826 / 0.0844 | 无（纯零收益往返） |
| 19 | R42-S2 | T8 | 2 | 100/101 | 双卡互换还原 | `[53, 60]` | `leftback→left` / `left→leftback` | `bd4ab19d5830a0cc→b45fbea8c0810a80→bd4ab19d5830a0cc` | `7ff0942e5a757cec→dc3ad4f312298bc9` | 12/18 | 0.0512 / 0.0527 | 无（纯零收益往返） |
| 20 | R42-S2 | T8 | 2 | 108/109 | 单卡往返 | `[53]` | `leftback→left` / `left→leftback` | `f4dc271949fe31c3→a2757a7e4fb16da0→f4dc271949fe31c3` | `9ece7f93ff21de19→72bb78596f755d0e` | 12/13 | 0.0730 / 0.0740 | 无（纯零收益往返） |
| 21 | R42-S2 | T8 | 2 | 109/110 | 单卡往返 | `[53]` | `left→leftback` / `leftback→left` | `a2757a7e4fb16da0→f4dc271949fe31c3→a2757a7e4fb16da0` | `6b1bb3ef94b7c6b6→8fb7aaa6607c4af8` | 12/13 | 0.0740 / 0.0730 | 无（纯零收益往返） |
| 22 | R42-S2 | T8 | 2 | 112/113 | 单卡往返 | `[59]` | `rightback→leftback` / `leftback→rightback` | `299ad35154ea7111→f614ac20b94231e3→299ad35154ea7111` | `9b5a66f47f4c6281→066fd5bc9556a370` | 12/13 | 0.0801 / 0.0766 | 无（纯零收益往返） |
| 23 | R42-S2 | T12 | 2 | 168/169 | 单卡往返 | `[53]` | `rightback→right` / `right→rightback` | `9c812db6310b1c93→a76bbefd80979d83→9c812db6310b1c93` | `249d7d84c42bebf7→ab2e912ea58c8b95` | 4/5 | 0.2095 / 0.2014 | 无（纯零收益往返） |
| 24 | R42-S2 | T12 | 2 | 169/170 | 单卡往返 | `[53]` | `right→rightback` / `rightback→right` | `a76bbefd80979d83→9c812db6310b1c93→a76bbefd80979d83` | `4693471d99109b3c→3d28a78440cc39c7` | 4/5 | 0.2014 / 0.2095 | 无（纯零收益往返） |
| 25 | R42-S2 | T18 | 2 | 272/273 | 双卡互换还原 | `[72, 81]` | `right→rightback` / `right→rightback` | `e4eba91f91739ca3→2aa0bbeffd6ed280→e4eba91f91739ca3` | `0e67efa3e88a1e18→9e5f270b44220f9a` | 16/19 | 0.0548 / 0.0515 | 无（纯零收益往返） |
| 26 | R42-S2 | T18 | 2 | 282/283 | 双卡互换还原 | `[72, 77]` | `left→mid` / `left→mid` | `6fe01c6db32e7552→b5973828df88d81b→6fe01c6db32e7552` | `56310a69e88c36b8→12043f2862ca8766` | 16/19 | 0.0568 / 0.0527 | 无（纯零收益往返） |
| 27 | R42-S2 | T18 | 2 | 291/292 | 双卡互换还原 | `[76, 81]` | `rightback→mid` / `mid→rightback` | `eb87834b7ea5e26b→5c8c62b90d2d786a→eb87834b7ea5e26b` | `8c3c3604a135848e→86bfb1fb23ecfe33` | 12/14 | 0.0731 / 0.0681 | 无（纯零收益往返） |
| 28 | R42-S2 | T18 | 2 | 303/304 | 双卡互换还原 | `[72, 76]` | `left→mid` / `mid→left` | `e721e6f03ca80ec6→390797da0ef1ffc0→e721e6f03ca80ec6` | `5485882c9064ba12→83cb574047a748dc` | 8/9 | 0.1136 / 0.1044 | 无（纯零收益往返） |
| 29 | R42-S2 | T18 | 2 | 307/308 | 单卡往返 | `[76]` | `leftback→rightback` / `rightback→leftback` | `9e1ba22aef23c755→3c178d6255fe2dd0→9e1ba22aef23c755` | `ec864d2c95c634d5→767724183c78efab` | 8/9 | 0.1036 / 0.1083 | 无（纯零收益往返） |
| 30 | R42-S2 | T22 | 2 | 400/401 | 双卡互换还原 | `[51, 63]` | `leftback→rightback` / `rightback→leftback` | `da93362ad2cee4c6→9272b328b3fdebb0→da93362ad2cee4c6` | `ca0eee7f786442c7→71d9361d22d735dd` | 16/17 | 0.0555 / 0.0597 | 无（纯零收益往返） |
| 31 | R42-S2 | T22 | 2 | 407/408 | 双卡互换还原 | `[51, 60]` | `rightback→right` / `rightback→right` | `0db109b8d5254b12→0e8bb46cd46a982b→0db109b8d5254b12` | `08008be1663960d8→fe8e796826371c7f` | 16/17 | 0.0631 / 0.0636 | 无（纯零收益往返） |
| 32 | R42-S4 | T3 | 2 | 30/31 | 双卡互换还原 | `[53, 63]` | `rightback→leftback` / `rightback→leftback` | `38264d116ee71ab0→7ac0bfec39c50a03→38264d116ee71ab0` | `bf462815159ca290→a029d6e1c0eaa100` | 12/13 | 0.0766 / 0.0749 | 无（纯零收益往返） |
| 33 | R42-S4 | T3 | 2 | 33/34 | 单卡往返 | `[63]` | `rightback→left` / `left→rightback` | `602096f961f88c5a→45bc8e37a6837061→602096f961f88c5a` | `bc59ada144deded4→880048067a3aa47a` | 12/13 | 0.0766 / 0.0768 | 无（纯零收益往返） |
| 34 | R42-S4 | T3 | 2 | 35/36 | 单卡往返 | `[53]` | `right→mid` / `mid→right` | `602096f961f88c5a→b6905e3f9f9ceb1b→602096f961f88c5a` | `880048067a3aa47a→8bd863f0fc6a8695` | 12/13 | 0.0769 / 0.0776 | 无（纯零收益往返） |
| 35 | R42-S4 | T3 | 2 | 38/39 | 单卡往返 | `[63]` | `rightback→mid` / `mid→rightback` | `38264d116ee71ab0→728c16b766353715→38264d116ee71ab0` | `c49b6fa6948c4def→63ee8a3d14073977` | 12/13 | 0.0765 / 0.0755 | 无（纯零收益往返） |
| 36 | R42-S4 | T3 | 2 | 39/40 | 单卡往返 | `[63]` | `mid→rightback` / `rightback→mid` | `728c16b766353715→38264d116ee71ab0→728c16b766353715` | `70b1e705c7409f34→db45d6f9e7646491` | 12/13 | 0.0755 / 0.0765 | 无（纯零收益往返） |
| 37 | R42-S4 | T9 | 2 | 176/177 | 双卡互换还原 | `[70, 73]` | `right→rightback` / `right→rightback` | `021e49764393d20a→c5378622c32f2d9f→021e49764393d20a` | `1c3cc5409517be18→81896631220953aa` | 16/17 | 0.0601 / 0.0587 | 无（纯零收益往返） |
| 38 | R42-S4 | T9 | 2 | 177/178 | 双卡互换还原 | `[70, 73]` | `right→rightback` / `right→rightback` | `c5378622c32f2d9f→021e49764393d20a→c5378622c32f2d9f` | `3863cae784eb2771→3d1e7e4984349aed` | 16/17 | 0.0587 / 0.0601 | 无（纯零收益往返） |
| 39 | R42-S4 | T9 | 2 | 178/179 | 双卡互换还原 | `[70, 73]` | `right→rightback` / `rightback→right` | `021e49764393d20a→c5378622c32f2d9f→021e49764393d20a` | `81896631220953aa→7d55f9bf5f00994d` | 16/17 | 0.0601 / 0.0633 | 无（纯零收益往返） |
| 40 | R42-S4 | T9 | 2 | 179/180 | 双卡互换还原 | `[70, 73]` | `rightback→right` / `rightback→right` | `c5378622c32f2d9f→021e49764393d20a→c5378622c32f2d9f` | `3d1e7e4984349aed→a06dea1429756e44` | 16/17 | 0.0633 / 0.0617 | 无（纯零收益往返） |
| 41 | R42-S4 | T9 | 2 | 189/190 | 双卡互换还原 | `[70, 73]` | `leftback→right` / `leftback→right` | `3c57baddbf3b4d26→d13773aa77d2d71e→3c57baddbf3b4d26` | `296208614946fcaf→2cc720edd93a9c84` | 16/17 | 0.0601 / 0.0587 | 无（纯零收益往返） |
| 42 | R42-S4 | T11 | 2 | 219/220 | 双卡互换还原 | `[70, 73]` | `leftback→right` / `right→leftback` | `dd8a36e3ef960ef6→7af20dbc8bf07072→dd8a36e3ef960ef6` | `0de6d0207ce4ef9f→9013978f2440ce39` | 12/13 | 0.0793 / 0.0808 | 无（纯零收益往返） |
| 43 | R42-S4 | T11 | 2 | 220/221 | 双卡互换还原 | `[70, 73]` | `right→leftback` / `right→leftback` | `7af20dbc8bf07072→dd8a36e3ef960ef6→7af20dbc8bf07072` | `ff019960db185966→2f9c528763dc990b` | 12/13 | 0.0808 / 0.0785 | 无（纯零收益往返） |
| 44 | R42-S4 | T15 | 2 | 320/321 | 单卡往返 | `[62]` | `right→mid` / `mid→right` | `0904b20f33995ca1→34681cfb8b0f85cb→0904b20f33995ca1` | `471166a5718f94e3→771b4c32e3dd4d40` | 8/9 | 0.1133 / 0.1153 | 无（纯零收益往返） |
| 45 | R42-S4 | T15 | 2 | 322/323 | 双卡互换还原 | `[62, 76]` | `right→leftback` / `right→leftback` | `0904b20f33995ca1→65ec89a93cb63fdd→0904b20f33995ca1` | `771b4c32e3dd4d40→cad10b7aa6b26982` | 8/9 | 0.1129 / 0.1144 | 无（纯零收益往返） |
| 46 | R42-S4 | T21 | 2 | 432/433 | 双卡互换还原 | `[58, 67]` | `rightback→mid` / `rightback→mid` | `f7ba49d1762fc02a→5d3f4cbc013f94ba→f7ba49d1762fc02a` | `91e44b53a3eba62a→2c09c34e326252a1` | 12/13 | 0.0857 / 0.0757 | 无（纯零收益往返） |
| 47 | R42-S4 | T21 | 2 | 444/445 | 单卡往返 | `[67]` | `leftback→left` / `left→leftback` | `fd214da2b74a592f→e84a43e1b6aa8cd8→fd214da2b74a592f` | `b40256a578283c3e→d7dce300ff207270` | 12/13 | 0.0725 / 0.0765 | 无（纯零收益往返） |

### 3. `R42-S3` 截断深度分析

- 全对局学习席（seat 1）主阶段动作 **180 次**（移动 **153 次**，占比 **85.0%**）；全模型主阶段动作 238 次（移动 198 次）。
- 各回合主阶段动作分布：T1(seat2):2, T2(seat1):15, T3(seat2):35, T4(seat1):25, T5(seat2):7, T6(seat1):39, T7(seat2):12, T8(seat1):37, T9(seat2):1, T10(seat1):4, T11(seat2):1, **T12(seat1):60（触达上限截断）**。
- **T12 细节**：60 次动作中 `move=53`、`play_char=6`、`play_event=1`、`pass=0`。最后 5 步（seq 302–306）菜单均为 **21 个候选（20 个 `move` + 1 个 `pass`）**，模型给 `pass` 分配的概率仅 **4.58%**。T12 共访问 50 个不同状态哈希（含 2 次相邻 2 步往返及多步游走），并非“死卡单一状态”，而是**5 卡满场时 20 个移动候选淹没 1 个 `pass` 候选，导致近均匀策略在 5! = 120 种舞台排列上随机游走直至撞上 60 步上限**（单回合撞限概率 $(20/21)^{60} \approx 5.4\%$，整局累计撞限概率极高）。

### 4. 根因分类与最小修复方案（不提高上限、不删除合法移动、不改模型权重）

- **根因 1（主导，架构与策略熵）**：`r19-test-v2.pt` 处于近均匀随机状态（归一化熵 **0.9994**），而 `ArenaNet` 对全部候选做**单层扁平 Softmax**；`move` 枚举全部有向槽位对（满场高达 20 个，且双占槽互换 `(A→B)` 与 `(B→A)` 语义完全重复），导致未训练策略天然将 **72%–85%** 概率质量分配给 `move`，仅给 `pass` **4.6%–7%**。
- **根因 2（状态编码盲区）**：`arena.py:encode_decision()` 未编码本回合已执行主阶段动作数/移动次数或距 60 步上限的距离，策略对“已经移动过多少次”完全无感知。
- **根因 3（奖励稀疏）**：仅终局 `+1/-1` 奖励，零收益往返移动与有效出牌获得完全相同的回报归因。
- **最小修复方案（供 R44 评审，本轮不改权重/不删合法移动）**：
  1. **分层/按动作类别归一化策略头（Hierarchical / Type-Prior Policy Head）** 或 **动作类别先验偏置**：先在动作大类 `{play_char, play_event, use_act, move, pass}` 上分布，再在类内选择具体候选——**保留 100% 合法移动候选**，同时彻底消除 20 个 `move` 候选对 1 个 `pass` 候选的基数淹没。
  2. **状态编码增量特征**（`ACTION_ENCODING` / `STATE_DIM` 升版）：加入 `main_actions_this_turn / 60` 与 `stage_moves_this_turn / 10`（及“该动作是否撤销上一步移动”的特征标志位，不屏蔽合法动作）。
  3. **行为采集期/热身期**：用冻结 `HeuristicDriver` 轨迹做合法行为克隆（BC）冷启动，使 `ArenaNet` 先学到“合理出牌→必要换位→及时 `pass`”，再进入 RL 微调。

---

## 四、P0：801 条轨迹 RL 训练资格审查、算法契约与 `unverified` 计数解释

### 1. 801 条轨迹 13 项字段完整性报告

| # | 字段 | 现状 | 说明 |
|---:|---|:---:|---|
| 1 | `state` | ✅ 完整 | 每行均有 `float[STATE_DIM]` 向量 |
| 2 | `action` | ✅ 完整 | 每行均有 `index`、`selected`、`answer` |
| 3 | `action_mask` | ✅ 完整 | 每行均有 `mask`（布尔列表） |
| 4 | `behavior_log_prob` | ✅ 完整 | 每行均有 `log_prob` 与 `prob`（复算误差 ≤ `4.77e-7`） |
| 5 | `reward` | ⚠️ 仅局级 | 仅局级 `rec["reward"] ∈ {-1, +1}`，**无行级 `reward`** |
| 6 | `next_state` | ❌ 缺失 | 仅有状态哈希 `after`，**无下一决策点的编码向量 `next_state`** |
| 7 | `terminated` | ⚠️ 仅局级 | 仅局级 `rec["terminated"]`，无行级标志 |
| 8 | `truncated` | ⚠️ 仅局级 | 仅局级 `rec["truncated"]`，无行级标志 |
| 9 | `value` | ❌ 缺失 | 采样时未记录 Critic 输出 $V(s_t)$ |
| 10 | `return` | ❌ 缺失 | 未物化折扣/终局回报 $G_t$ |
| 11 | `advantage` | ❌ 缺失 | 未物化优势估计 $A_t$ |
| 12 | `policy_version` | ⚠️ 部分 | `job` 中有 `weights` 与 `policy`（文件 SHA256），但无显式单调版本号且不在行级绑定 |
| 13 | `seat attribution` | ✅ 完整 | 每行均有 `seat`、`seat_role="learner"`，与 `job["seat"]` 严格一致 |

### 2. 项目实际 RL 算法与十问回答

经核查 `trainer/sim/arena.py:445-489`（`prepare_update_batch` 与 `diagnostic_loss`），**项目当前并未采用 PPO 或 GAE**，而是采用**带 Critic 基线和截断优势的 On-Policy Actor-Critic（REINFORCE with Baseline）**：
$$
A_t = \operatorname{clamp}(R - V_\theta(s_t), -2, 2), \quad
L = -\mathbb{E}[A_t \log \pi_\theta(a_t|s_t)] - c_\text{ent} \mathbb{E}[H(\pi_\theta)] + 0.5\,\operatorname{SmoothL1}(V_\theta(s_t), R)
$$

1. **终局奖励分配**：当前 `prepare_update_batch` 将整局标量 `result ∈ {-1, +1}` 无折扣广播到该局全部学习席决策行。
2. **是否存在中间奖励**：当前不存在任何中间奖励（纯终局稀疏奖励）。
3. **仅终局奖励是否适合当前算法**：在当前“主阶段移动占 72.7%”的噪声轨迹下**极不适合**——801 行中有 618 行为 `main_action`（其中 449 次为近随机移动），终局胜负信号会被大量无意义移动严重稀释，产生极高梯度方差。
4. **对手动作与教师动作处理**：对手动作（`seat != job["seat"]`）和辅助教师动作（`source == "aux_teacher"`）**严格排除出 `actor_rows`**，仅作为环境转移的一部分，不进入策略梯度或价值回归。
5. **不同决策类型处理**：6 类决策（`main_action` 618、`attack_choice` 68、`clock` 49、`attack_mode` 28、`climax_play` 20、`level` 18）共用同一 `ArenaNet` 和同一损失权重；但当前 `main_action` 占 **77.2%**，会导致梯度被主阶段移动支配，需在解决移动循环后视情况按决策类型监控/加权。
6. **是否需要 Critic**：**需要**。当前 `ArenaNet.critic` 已存在，用于方差缩减基线 $V(s_t)$；但仅 6 局样本（1 胜 5 负）无法有效拟合 Critic。
7. **如何计算 GAE 或优势估计**：当前未实现 GAE（也无行级 `value`/`next_state`）；在纯终局零中间奖励 + 无折扣（$\gamma=1$）场景下，若坚持 On-Policy，使用 Monte-Carlo 优势 $R - V(s_t)$ 在数学上等价于 $\lambda=1$ 的 GAE，但要升级到 PPO/GAE（$\lambda < 1$）则必须补充每步 $V(s_t)$ 与按回合切片的顺序轨迹结构。
8. **如何避免不同席位间的奖励污染**：严格按 `row["seat"] == job["seat"]` 和 `row["seat_role"] == "learner"` 过滤，且在 Self-play 中若将来同时利用双席位轨迹，必须按席位独立计算 `seat_reward = +1 if winner == seat else -1` 并分别构建独立轨迹序列，禁止混入同一优势归一化或共用单一 `rec["reward"]`。
9. **如何处理被截断的对局**：被 60 步上限截断的对局（如 `R42-S3`、`R43-H1-reverify`）无胜负归因（`winner=None`），**必须继续由 L0/L1 隔离，严禁进入训练批次**（亦不得用未经校准的 Critic 自举掩盖策略循环缺陷）。
10. **如何保证旧策略 `log_prob` 与当前策略版本对应**：训练入口必须校验 `record["job"]["weights"] == gate.weights(model)`（On-Policy 严格相等），若将来采用 PPO 离线多 epoch 更新，则必须校验 `policy_version` / `weights` 哈希并计算重要性比率 $r_t = \exp(\log \pi_\theta - \log \pi_\text{old})$ 并做 clip。

**样本相关性与方差警告**：801 条动作绝不等价于 801 个独立样本——它们来自**仅 6 局强相关的对局，且胜负极度偏斜（1 胜 5 负：183 行 `+1` vs 618 行 `-1`）**，有效独立样本量 $N_\text{eff} \le 6$，绝不具备可靠梯度估计条件。

### 3. `rules` 字典中 `unverified` 计数逐项解释

6 局准入对局 `rules` 非零计数汇总：`unverified program`: **2,857**（195 项）、`unverified cost`: **2,014**（75 项，20 种费用表达式）、`unverified grants`: **73**（6 项，5 张卡牌）；另有 44 项已被 `effect_contracts.py` 核销归零。

1. **`unverified program`（2,857 次）**：`StrictEffects.run()`（`training_gate.py:76`）对**每次**效果执行先记 `+1`，仅当 `effect_contracts.py` 存在该程序哈希的手写后置契约时减回 `0`。这些程序内部**全部 DSL 指令和条件均已知**（否则会触发 `command:`/`condition:`/`unknown control flow:` 被 L1 隔离），但缺乏独立于解释器的逐程序形式化后置证明；L1 放行是因为 R42 已将准入策略从“逐程序白名单”转为“未知规则零容忍黑名单”，但该计数保留用于后续差分审计。
2. **`unverified cost`（2,014 次）**：`StrictEffects.cost_plan()`（`training_gate.py:143-149`）对**所有非纯费（非纯数字）费用**一律记 `+1`，**无论解析成功还是失败**。经逐一核查全部 20 种费用表达式（如 `1 RestSelf`、`SendSelf Memory`、`Discard 1 Any &&& SendSelf WaitingRoom`、`SendFromWaitingRoomToBottom 1 Clock HasTrait ...`、`HandClock Any` 等），**20/20 在 `effects.py:1061-1118` 均已完整解析支持**。
   - **必须指出的真实隐患**：`effects.py:1096-1108` 在遇到**未知费用关键字**时直接返回 `None`，与“资源不足无法支付”返回值完全相同，未写 `rule_audit`。虽然当前 `bd2/xingta` 的 20 种费用均已支持，但**未来新牌组若出现未知费用语法，会静默漏掉合法 ACT/Auto**，必须后续在 `cost_plan` 中区分 `parse_error` 与 `unaffordable` 并接入 L1 隔离！
3. **`unverified grants`（73 次，涉及 5 张卡）**：`StrictEngine.main_actions()`（`training_gate.py:215-216`）在舞台卡存在任意 `static_grants` 或 `timed_grants` 时记 `+1`。全量扫描 `bd2` 与 `xingta` 牌表确认：仅 `STS/W140-001` 存在授予 `Act` 块，且已在 `rules.py:472-475` 与 `python_acts.bound_blocks` 显式绑定；其余 5 张卡的授权均为 `Cont`/`Auto`，不影响主阶段菜单合法性。
   - **必须继续隔离的情况**：一旦新牌组出现**未在 `python_acts` 绑定的动态授予 `Act`**（`b.label == "Act"`），`main_actions()` 会漏枚举，后续应将“未绑定动态 `Act` 授权”纳入 L1 强制隔离。

---

## 五、更新管道只读与合成数据验证

在严格不触碰真实 R42 轨迹、不调用正式 `optimizer.step()`、不修改 `r19-test-v2.pt` 的前提下，使用独立合成 `ArenaNet` 与合成张量完成验证：
- `arena.update()` 正确抛出 `PermissionError("parameter updates disabled")`。
- 合成前向传播 + 反向传播通过：`loss = 0.0277`（有限），全部 11 个参数张量梯度非空且有限；清空梯度未调用 `step()`，合成模型权重指纹前后完全一致。
- 优化器配置校验通过：`Adam(lr=1e-3)`，管理 11 个参数张量。
- 临时目录 Checkpoint 保存与 `arena.load_checkpoint()` 加载往返一致（权重哈希精确匹配）。
- 冻结模型 `r19-test-v2.pt` SHA256 前后完全不变：`fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e`。

---

## 六、代码差异与完整回归测试结果

### R43 代码差异（仅 2 个文件，+17 行）
- `trainer/sim/rules.py`（+2 行）：`end_phase()` 清理过期 `timed_grants` 时，若含到期 `Cont` 授权则置 `self._static_stamp = None`。
- `trainer/sim/test_continuous_gate.py`（+15 行）：新增 `test_end_phase_invalidates_expired_timed_cont_grant`。
- 未修改原生 C# 插件、冻结 V6、历史 R42 数据、历史模型权重或 `main` 分支；未推送、未合并、未创建 PR。

### 完整回归结果
- 正式规则测试 `trainer/sim/test_engine.py`：**95/95 通过，0 跳过**。
- 全量非参数更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`）：**233/233 通过，0 失败，0 错误，0 跳过**（较 R42 的 232 新增 1 项）。
- 独立门禁验证 `tools/verify_round42.py`：**12/12 通过**。

---

## 七、尚未解决的风险与首次正式 RL 更新准入结论

### 尚未解决的关键风险
1. **主阶段移动循环仍未根治（P0）**：未训练策略在扁平 Softmax + 20 个有向移动候选下移动占比达 72.7%–85.0%，导致 `R42-S3` 与修复后的 `R43-H1-reverify` 均触达 60 步上限截断。
2. **RL 数据契约与样本量不足（P0）**：当前 801 行缺失行级 `value`/`return`/`advantage`/`next_state`，且仅来自 6 局强相关样本（1 胜 5 负），远不足以支撑稳定梯度更新。
3. **`cost_plan` 静默回退与动态 `Act` 授权检测缺口（P1）**：`bd2/xingta` 当前未触发，但扩展牌组前需将“未知费用语法”与“未绑定动态 `Act` 授权”升级为 L1 显式拦截。

### 最终准入裁决：**否（不满足首次正式 RL 更新的准入条件）**

在完成以下前置工作前，**不得解除 `arena.update()` 门禁或启动首次正式 RL 更新**：
1. 解决主阶段移动循环（分层/动作类型归一化策略头或合法 BC 冷启动 + 补齐回合内主阶段计数状态特征，禁止删合法动作或提高 60 步上限）；
2. 补齐完整 RL 数据契约（明确算法选型、行级 `value`/`return`/`advantage`/版本绑定，并扩充至统计显著的独立对局批次）；
3. 补齐 `cost_plan` 未知费用显式审计与未绑定动态 `Act` 授权 L1 拦截。
