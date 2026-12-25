# Round 156: 全 8 牌组 5 大实战恶习配对反事实前瞻诊断与 `ArenaNetV3` 解耦头定向强化（`R156_v3_CF1`：8×8 `61.91%`、3×3 `67.88%` 历史新高）

- **分支**：`feat/issue30-r156-multideck-counterfactual-blunder-fix`（基于 R155 `944582d030eb6162c700dd8df1fbd2169849c1c5`）
- **起点权重**：`R153_v3_E2`（176 词表 8 牌组 `ArenaNetV3`，SHA256 `15880409929442957b7f694b67210df4db9d05de65127211c1e68d09ead04f3b`）
- **产出权重**：**`R156_v3_CF1`**（`D:\temp\ws-d11-native-9bfda18\r156\distill\r156_v3_CF1.pt`，SHA256 `f16d344b6fe4aae569d23008bcaf551d367809eac4379841441632298f54fa51`）
- **顺手收口 R155 复核 P2**：
  - `P2-01`：`trainer/sim/native_sync_cost.py` 新增 `audit_opponent_single_targets()` 并接入 `trainer/sim/native_verify.py`，对对手发起单选窗口（`amount=1, id=0, at=-1`）增加离线 `valid is True` 与索引/选项严格核验。
  - `P2-02`：`trainer/sim/native_sync_cost.py` `audit_discard_payments()` 入口节点集补齐 `"SendToBottom"`。
  - `trainer/sim/test_native_sync_cost.py` 新增 `test_r156_p2_opponent_single_target_and_send_to_bottom_entry`（11/11 PASS）。

---

## 一、Stage 1：全 8 牌组 5 大实战恶习配对反事实前瞻推演（11,760 对真实推演局）

脚本：`tools/r156_multideck_blunder_cf.py` → `D:\temp\ws-d11-native-9bfda18\r156\stage1_blunder_cf\blunder_cf_summary.json`（256 源局 × `K=8` 同种子配对分支，50% `E2` 自对弈 + 50% 启发式，严格不交种子段 `195610001..195610256` / `195620000+`）：

| 恶习靶点 | 采样窗 / 配对数 | 纠正后胜率差 | 配对 (`纠正胜:原胜`, 精确 `p`) | 原模型概率 | 门禁裁决 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`level_color`**（升级选色防卡色） | 382 / 3,056 | **+4.38 pp** | `460 : 326`, **`p = 0.000002`** | `42.8%` | **通过**（7/8 牌组为正，`mxd +11.9 pp`） |
| **`clock_lv3`**（3 级跳时钟保命） | 291 / 2,328 | **+4.30 pp** | `303 : 203`, **`p = 0.000010`** | `0.0%` | **通过**（7/8 牌组为正，`tuizi +12.2 pp`, `gay +6.7 pp`） |
| **`t1_first_overplay`**（先手 T1 停拍留手牌） | 217 / 1,736 | **+4.03 pp** | `430 : 360`, **`p = 0.014041`** | `0.1%` | **通过**（6/8 牌组为正，`airen_v2 +13.3 pp`, `gay +7.4 pp`） |
| **`low_atk_climax`**（仅 `t1`+`atk1` 留高潮） | 148 / 1,184 | **+4.73 pp** | `273 : 217`, **`p = 0.0126`** | `0.0%` | **通过**（剔除空场 `atk0 -7.81 pp`） |
| **`attack_mode_underdog`**（攻低强制侧打） | 408 / 3,264 | **-2.82 pp** | `528 : 620`, `p = 0.007210` | `70.4%` | **拒收**（负收益，不纳入蒸馏） |

---

## 二、Stage 2：`ArenaNetV3` 4 组解耦适配器定向蒸馏（零干扰冻结骨干与 `attack`/`yesno`）

脚本：`tools/r156_decoupled_distill.py` → `D:\temp\ws-d11-native-9bfda18\r156\distill\r156_v3_CF1.pt`
- **可训练参数**：仅解冻 `group_adapters.{0, 1, 2, 5}`（`99,328 / 716,715` 参数，占比 13.86%）；共享骨干、Critic、`group_adapters.3`（`attack`）与 `group_adapters.4`（`yesno`）全部冻结。
- **零干扰验证**：冻结组（`attack` + `yesno`，300 帧实测）最大 logp 漂移严格为 **`0.0`**。
- **留出探针纠错跃升**（未参与训练的 test 窗）：
  - `t1_first_overplay` Top-1 纠正率：**`0.0% → 92.66%`**（`mean_p: 0.0006 → 0.7501`）
  - `clock_lv3` Top-1 纠正率：**`0.0% → 49.37%`**（`mean_p: 0.0002 → 0.4498`）
  - `low_atk_climax`（`t1`/`atk1`）Top-1 纠正率：**`0.0% → 45.28%`**（`mean_p: 0.0001 → 0.3886`）
  - `level_color` Top-1 纠正率：**`54.95% → 62.64%`**

---

## 三、Stage 3：双留出集实战验收（1,088 局配对对比）

产物：`D:\temp\ws-d11-native-9bfda18\r156\distill\r156_distill_and_holdout_summary.json`、`gate_decision.json`（`admitted = true`）：

| 留出集 | `R153_v3_E2` | **`R156_v3_CF1`** | 配对提升 (`CF1>E2 : E2>CF1`, `p`) | 先手 T1 过度铺场局数 | ACT 次数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **8×8 512 对全矩阵** | 293/512 (57.23%) | **317/512 (61.91%)** | **+4.69 pp** (`110 : 86`, `p=0.1002`) | `233 → 43` (**-81.5%**) | `141 → 149` |
| **旧 3×3 Dev 576 对** | 368/576 (63.89%) | **391/576 (67.88%)** | **+3.99 pp** (`120 : 97`, `p=0.1351`) | `273 → 49` (**-82.1%**) | `475 → 389` |
| **合并 1,088 对** | 661/1,088 (60.75%) | **708/1,088 (65.07%)** | **+4.32 pp** (`230 : 183`, **`p=0.0235`**) | `506 → 92` (**-81.8%**) | 稳定保留 |

- **8×8 分牌组亮点**：`mxd` **`45.31% → 70.31% (+25.00 pp)`**、`8ytjll` **`56.25% → 67.19% (+10.94 pp)`**、`tuizi` **`71.88% → 78.12% (+6.25 pp)`**、`xingta` **`62.50% → 67.19% (+4.69 pp)`**、`airen_v2` **`59.38% → 62.50% (+3.12 pp)`**（旧 3×3 `59.90% → 68.23%`, **`+8.33 pp`**）、`8yfc` **`60.94% → 62.50%`**；旧 3×3 Dev **`67.88%` 刷新项目历史最高纪录**（高于此前最高 `V3_clk 64.41%` **`+3.47 pp`**）。
- **需关注项**：`gay`（`54.69% → 46.88%`）与 `hyj`（`46.88% → 40.62%`）在纯通用蒸馏后略降，主因 `gay`/`hyj` 仍缺事件卡/换牌动作空间与卡组专属强化，留待 R157 针对性解决。

---

## 四、回归与资产保护核验

- `trainer/sim/test_engine.py --game-root "D:\CyberWS CH-0.7"`：**111/111 PASS，0 skipped**
- 13 组 `unittest`（含新增 P2 离线审计单测）：**81/81 PASS，0 skipped**（合计 **192/192 PASS**）
- 历史保护资产 `r133/before.json`：**85/85 SHA256 一致**；`r138\workers` DLL **8/8** 一致；`r155\workers` DLL **8/8** 一致
- 治理状态：**未推送（NO `git push`），Gate E 维持 HOLD，Issue #30 维持 OPEN**。
