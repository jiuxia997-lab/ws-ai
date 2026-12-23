# R134　三项 P0 审计闭环修复、224 局历史重验与 384 局 CH-0.7 同条件实机对照（A2 / P3 / P6）

**三项核心成果：(1) 完整修复 Codex 独立审查指出的全部三项 P0 审计与验收漏洞（原生验收器、UseAct 统一闭合审计、PPO 独立身份绑定），全部对抗反例均在单测与真实 R131 `g18` 篡改矩阵下失败关闭；(2) 用新版严格验收器全量重验 R131–R133 全部 224 局历史实机日志，确认 `213/224` 有效、`27/27` ACT 闭合、`max_logp_err = 0.0`，与独立审查逐局一致；(3) 完成冻结三模型（`A2_guarded` / `R132_v2_P3` / `R133_v2_P6`）同条件 128 局 × 3 = 384 局 CH-0.7 实机配对对照，以统计显著证据证实 `ArenaNet v2` 在真实 CH-0.7 中跨代大幅领先保护版 A2（`P3 +23.21 pp, p=0.0005`；`P6 +20.34 pp, p=0.0007`），且单模型均统计显著战胜保护版冻结 V6（`P3 73/117 = 62.39%, p=0.0093`；`P6 75/123 = 60.98%, p=0.0187`），同时证实继续刷单一 `HeuristicDriver` 的 `P4→P6` 未能相对 `P3` 带来额外真机收益（`p=0.5811`）。**

本轮零训练、零参数更新；未修改游戏规则、冻结 V6 或 C# 插件；85/85 历史保护资产零变动；未推送远程；保护版 A2 暂仍保留为正式参考模型（待独立审查确认后决定晋升）；Gate E 维持 HOLD，Issue #30 保持 OPEN。详见[实验指标与证据索引](round134-index.json)。

---

## 一、三项 P0 审计闭环修复（已全部收归 Git 仓库）

| 编号 | 修复位置 | 修复内容 | 对抗验证 |
|---|---|---|---|
| **P0-1** | `trainer/sim/native_verify.py`<br>`trainer/sim/test_native_verify.py` | 新增入库统一实机验收器：强制交叉核验 `GAME_END` 与 `terminal` 赢家；1-to-1 绑定每条 `decision`/`prediction`/`execution`/`sync_return`；接入 `runtime_faults()` 与 `max_logp_err <= 1e-5` 门禁。 | 实测 R131 `g18` 原日志 PASS；删 ACT `sync_return`、篡改赢家、伪造执行索引 `998`、替换为另一合法索引全部失败关闭。 |
| **P0-2** | `trainer/sim/native_sync_cost.py`<br>`trainer/sim/test_native_sync_cost.py` | 新增统一 `audit_use_act_closures()` 覆盖**全部** `UseAct`（含纯 `1 RestSelf` / `Stock`）；强制验证 `slot_ok is True`、`options[slot] == f"UseAct:{ab}"`、`type(ab) is int and ab > 0`；将 `act_eff`/`act_end` 纳入完整 `session/episode/seat/turn/phase` 上下文校验，并与 `trace` 回执 1-to-1 绑定。 | `slot_ok=False` + 空 `matches`、双删 `ability`、双伪造 `ability=99999`、bool 混充、`turn=999`、删 `1 RestSelf` 子 effect 全部失败关闭。 |
| **P0-3** | `trainer/sim/training_gate.py`<br>`trainer/sim/test_training_gate.py`<br>`tools/r134_independent_audit.py` | 加固 `validate_ppo_admission_binding()`：传入 `expected_checkpoint_sha256` / `expected_policy_version` 时**强制要求**双方清单存在且匹配（不再跳过缺失键），拒绝 `self_certified=True`；新增独立进程审计器与失败回滚现场落盘工具。 | 仅留 `parent_checkpoint_sha256`、缺失 `model_sha256`、缺失 `policy_version`、`self_certified=True` 全部失败关闭。 |

---

## 二、224 局历史 CH-0.7 原始日志全量重验（新版严格验收器）

不重采新局，直接对 R131–R133 全部 224 局原始日志执行新版 `native_verify.verify_native_game()`：

| 历史批次 | 严格有效 | 胜场 / 有效局 | 胜率 | 审计通过 ACT 闭合 | `max_logp_err` | 拒收对局 |
|---|---:|---:|---:|---:|---:|---|
| `R131_S1_cross` | 30/32 | 18/30 | 60.00% | 5 | `0.0` | `g16`, `g23` |
| `R132_P3_cross` | 61/64 | 31/61 | 50.82% | 8 | `0.0` | `g08`, `g49`, `g57` |
| `R133_P3_mirror` | 59/64 | 34/59 | 57.63% | 8 | `0.0` | `g01`, `g29`, `g49`, `g51`, `g57` |
| `R133_P6_mirror` | 63/64 | 34/63 | 53.97% | 6 | `0.0` | `g20` |
| **合计** | **213/224** | **117/213** | 54.93% | **27** | **`0.0`** | 全部 11 局无效局准确拒收 |

同时已修订 `round133.md` 中的统计措辞，明确区分探索性合并指标、外部验证集包含关系与单一模型正式成绩。

---

## 三、384 局冻结三模型 CH-0.7 同条件实机配对对照

使用入库脚本 `tools/r134_eval_ch07_384.py`（全新零重叠种子 `1834124001..1834124128`，样本种子 `1834125001..1834125128`，R128 插件 `6fd44e24…`，对手为保护版冻结 V6，8 Worker，全量经新版 `native_verify.py` 验收，不补跑、不剔除）：

### 3.1 单模型分格成绩（每模型 128 局 = 4 格 × 32 局，P1/P2 各半）

| 模型 | 耗时 (局/分) | 严格有效 | 总体胜率 (95% CI, 对50% p) | 镜像合计 (`tuizi` / `xingta`) | 交叉合计 (`t vs x` / `x vs t`) | 先手 / 后手 | 实机 ACT (闭合) |
|---|---:|---:|---|---|---|---|---:|
| **`A2_guarded`** (`v1`) | 607.6s (12.6) | 121/128 (94.5%) | **49/121 = 40.50%** (`[32.2%, 49.4%]`, `p=0.0451`) | 29/62 = 46.77% (32.3% / 61.3%) | 20/59 = 33.90% (51.7% / 16.7%) | 46.4% / 35.4% | 4/793 (4) |
| **`R132_v2_P3`** (`v2`) | 647.5s (11.9) | 117/128 (91.4%) | **73/117 = 62.39%** (`[53.4%, 70.6%]`, **`p=0.0093`**) | **38/58 = 65.52%** (58.6% / 72.4%) | 35/59 = 59.32% (90.0% / 27.6%) | 58.3% / **66.7%** | 12/845 (12) |
| **`R133_v2_P6`** (`v2`) | 635.3s (12.1) | **123/128 (96.1%)** | **75/123 = 60.98%** (`[52.2%, 69.1%]`, **`p=0.0187`**) | 38/62 = 61.29% (50.0% / 71.9%) | **37/61 = 60.66%** (90.0% / 32.3%) | **61.7%** / 60.3% | 12/812 (12) |

- 全部 361 局有效对局离线复算 `max_logp_err = 0.0`；全部 28 次实机 ACT（A2 4 次、P3 12 次、P6 12 次）100% 通过统一 `audit_use_act_closures()` 闭合校验。

### 3.2 同条件配对双侧精确 McNemar 检验（仅统计双方均有效槽位）

| 对比组（模型 B vs 基准 A） | 范围 | 共同有效对 | A 胜率 | B 胜率 | 净变化 | B胜A负 / A胜B负 | 双侧精确 McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|
| **`R132_v2_P3` vs `A2_guarded`** | **总体** | **112** | 39.29% | **62.50%** | **+23.21 pp** | 40 / 14 | **`0.000535`** |
| `R132_v2_P3` vs `A2_guarded` | 镜像 | 57 | 45.61% | 66.67% | +21.05 pp | 21 / 9 | **`0.042774`** |
| `R132_v2_P3` vs `A2_guarded` | 交叉 | 55 | 32.73% | 58.18% | +25.45 pp | 19 / 5 | **`0.006611`** |
| **`R133_v2_P6` vs `A2_guarded`** | **总体** | **118** | 40.68% | **61.02%** | **+20.34 pp** | 36 / 12 | **`0.000717`** |
| `R133_v2_P6` vs `A2_guarded` | 镜像 | 61 | 47.54% | 62.30% | +14.75 pp | 18 / 9 | `0.122078` |
| `R133_v2_P6` vs `A2_guarded` | 交叉 | 57 | 33.33% | 59.65% | +26.32 pp | 18 / 3 | **`0.001490`** |
| **`R133_v2_P6` vs `R132_v2_P3`** | **总体** | **117** | 62.39% | 59.83% | -2.56 pp | 5 / 8 | `0.581055` |
| `R133_v2_P6` vs `R132_v2_P3` | 镜像 | 58 | 65.52% | 58.62% | -6.90 pp | 2 / 6 | `0.289062` |
| `R133_v2_P6` vs `R132_v2_P3` | 交叉 | 59 | 59.32% | 61.02% | +1.69 pp | 3 / 2 | `1.000000` |

### 3.3 关键技术结论

1. **ArenaNet v2 跨代领先 A2 已获强统计证明**：同条件配对下，`P3` 领先 `A2` **`+23.21 pp (p=0.0005)`**，`P6` 领先 `A2` **`+20.34 pp (p=0.0007)`**。
2. **ArenaNet v2 单模型在严格有效样本下已统计显著战胜保护版冻结 V6**：`P3` 总体 `73/117 = 62.39% (p=0.0093)`、镜像 `65.52% (p=0.0247)`；`P6` 总体 `75/123 = 60.98% (p=0.0187)`、有效率 `96.09%`。（注：若保守将全部拒收局计为未胜，`P3` 为 `73/128 = 57.03%`，`P6` 为 `75/128 = 58.59%`，上述显著性结论限定于严格有效样本。）
3. **当前样本未检测到 `P6` 相对 `P3` 的真机显著差异**：`P6 vs P3` `-2.56 pp (p=0.5811)`，建议 R135 以 **`P3` 为主初始化候选**，将 `P6 / A2 / P3 / HeuristicDriver` 纳入冻结对手池开展强对手池 + 镜像自对弈 PPO。

---

## 四、R134-Fix 独立审查收口修复（零训练、零新对局）

针对 Codex 独立复审指出的 2 项 P0 与 4 项 P1，已在分支 `feat/issue30-r134-fix-audit-closure` 完成全部修复并通过端到端验证：

1. **P0-1 / P0-2（`tools/r134_independent_audit.py`）**：修正 `verify_layered_v2(rec, job, model, db, decks, replay=True, opponent_model=opp_model)` 真实签名、模型加载及返回值（`actor_count`、`max_prob_err`、`max_logp_err`、`training_eligible`）检查；逐局从已验证 `raw_record` 重建 `RLTrajectory` 并强校验 `episode_id`、`seed`、`seat`、`model_sha256`、`policy_version` 与 `trajectory_digest` 比特级一致。
2. **P1-1（`trainer/sim/native_verify.py`）**：强制要求 `reset` 位于 `trace` 首位（索引 0），并将调用方传入的 `game_seed`、`sample_seed`、`deck` 与 `fingerprints.json` / `predictions.jsonl` 强绑定。
3. **P1-2（`trainer/sim/native_sync_cost.py`）**：要求 `matches` 严格等于 `options` 中全部 `UseAct:{ab}` 索引集合、强制 `act_eff["ordinal"]` 为正整数且与菜单匹配，并将 `act_eff["lines"]` 规范化 SHA256 与 `trace` 动作签名 `lines_sha256` 强绑定。（注：Unity 内部运行时整数 `ability` 句柄本身不写入 `trace`，脚本语义身份通过 `template` + `uid` + `ordinal` + `lines_sha256` + `slot`/`matches` 联合绑定。）
4. **P1-3 / P1-4（`tools/r134_independent_audit.py`、`trainer/sim/training_gate.py`）**：改为在临时目录完成 `validate_ppo_admission_binding(..., require_identity_fields=True)` 自检后再以 `xb` 原子发布 `audit_manifest.json`；`save_failed_run_evidence()` 按 `rollback_verified` 严格区分 `rolled_back` 与 `rollback_unverified`；`validate_ppo_admission_binding()` 拒绝一切非 `False` 的 `self_certified` 值并在 `require_identity_fields=True` 时强制非空 `expected_checkpoint_sha256` 与 `expected_policy_version`。
5. **端到端与 608 局零漂移复验**：新增 [test_r134_independent_audit.py](../../trainer/sim/test_r134_independent_audit.py)（含真实子进程 CLI 审计正例、轨迹错位/内容篡改负例与原子落盘检查），全部 **30/30 单测 PASS**、**98/98 正式规则 PASS**、**85/85 历史保护资产零变动**；重验全部 **608 局** CH-0.7 原始日志（`reaudit_608_fix.json`）：`574/608` 有效（`213/224 + 361/384`）、`55/55` ACT 闭合、`max_logp_err = 0.0`，零统计漂移。
6. **R134-Fix2 历史对手池与全量收口**：
   - `tools/r134_independent_audit.py` 在 `history_train` 模式下透传 `history_sha=opp_sha`，CLI 新增可重复参数 `--opponent-checkpoint SHA=PATH`，并改用同目录临时文件 `fsync` + `os.link` 原子发布（永不覆盖且不遗留半写文件）；
   - `training_gate.py::trajectory_digest()` 与逐局核验直接绑定每条 `RLTransition` 自身的 `episode_id`、`seat`；
   - `native_verify.py` 强制要求 `fingerprints.json` 存在，并与 `ws_train.log` 中 `SYNC_SEED` 交叉核对；
   - `ppo_trainer.py::validate_update_inputs()` 对正式大批次（`>=64` 局或显式提供 `expected_checkpoint_sha`）默认强制启用 `require_identity_fields=True`；
   - 新增真实子进程 CLI 端到端测试覆盖 `P3 vs A2`、`P3 vs P6`（`history_train`）及 `P3` 镜像 `selfplay`：**31/31 单测 PASS**、**98/98 正式规则 PASS**、**85/85 保护资产零变动**、**608 局全量重验零漂移（574/608、55/55 ACT 闭合）**。
