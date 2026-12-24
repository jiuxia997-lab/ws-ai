# WS-AI R143：Encore 双路径公共 L1 证明修复与 R141/R142 工程卫生全量收口（零训练）

## 一、执行结论

- **分支与基线**：`feat/issue30-r143-encore-l1-and-hygiene-closure`，基于 R142 提交 `d1ca7a8026d789b653c91f36548acf9b51ee77fc`。
- **零训练约束**：零生产训练、零参数更新、未修改冻结 V6 / C# 插件 / `ppo_trainer.py` / `native_verify.py` / 游戏规则引擎，**`85/85` 历史保护资产 SHA256 零变动**。
- **核心成果**：
  1. **两条 Encore 公共 L1 证明路径闭环（`trainer/sim/training_gate.py`）**：
     - **路径 A（`_paid_encore_draw_suffix`）**：支持经严格证明的 Encore 支付请求 + 接受 `RevealUpTo` 触发 1 卡刷新与刷新惩罚 + 有/无 Climax 清理 + 下回合抽牌进入非空手牌 `Clock` 菜单。
     - **路径 B（`_paid_decline_encore_cleanup` + `_reveal_boundary` 收紧 `turn_draw` 分发）**：支持 Encore 支付后拒绝 `RevealUpTo`（零翻牌/零检索、保留支付手牌变化）+ 有/无 Climax 清理 + 下回合抽牌进入非空手牌 `Clock` 菜单，且对带 `turn_draw` 却缺失抽牌移动的篡改记录同样强制拒收。
     - 4 个历史真实阻断局（P2 `194310718`、Q1 `194800705`、C1/P1 确认集 `194400436`）全部 `replay=True PASS`（`max_prob_err = 0.0`、`max_logp_err <= 2.86e-6`），原无支付单请求路径零回归。
  2. **R141/R142 工程卫生全量收口**：
     - **P1-01**：`tools/r139_3deck_ppo.py:validate_resume_round()` 强制要求 `seed_range`/`ppo_seed`/`deck_pool`（缺项拒收）、学习率有限性（拒绝 `NaN`/`inf`/`"NaN"`）、种子严格 `int` 类型（拒绝 `139101.9`/`bool`）与 `deck_pool` 顺序。
     - **P1-02**：新增展开集合跨阶段种子冲突检查器 `verify_disjoint_seed_sets()`；修正 `round141.md` 关于 Stage 1/2 57 个训练阶段种子重合的表述（已确认零泄漏至留出集与 CH-0.7）。
     - **P2-01**：`tools/r141_tactical_anchor.py:strict_kl_loss()` 独立校验合法教师概率有限性/非负性/归一化，并对所有严格正概率 `p_ref > 0`（含 `1e-13`）合法动作检查学生 log-prob 有限性。
     - **P2-02 / P2-03**：修正 `round142.md` 与 `PROJECT_STATE.md` 合并 McNemar `p = 0.000606` 及双路径根因表述；为 `tools/r142_tactical_anchor.py` 增加机器可核验下游准入记录 `gate_decision.json`。
  3. **历史 P1 36 分片独立重放复验（零漂移）**：使用 R143 新版审计指纹（`4756c4a4...`）在独立目录 `D:\temp\ws-d11-native-9bfda18\r143\p1_reaudit\` 对历史 P1 全部 36 分片（1,152 局 / 103,779 转移）执行独立子进程 CLI 重放审计，**1,152/1,152 PASS**，除预期 `audit_fingerprint` 与 `manifest_sha256` 外其余字段与原 R141 审计清单**比特级一致**（`trajectories_digest = a8b2aa05...`，`max_prob_err = 0.0`，`max_logp_err = 7.63e-6`）；原 R141 审计清单完整保留未覆盖。

---

## 二、真实阻断局独立复验

| 阻断局 | 路径 | Climax 清理 | 复验结果 | `actor_count` | `max_prob_err` | `max_logp_err` |
|---|---|---|---|---:|---:|---:|
| R141 P2 `194310718` | 路径 A | 有 | **PASS (`replay=True`)** | 96 | 0.0 | `2.86e-6` |
| R142 Q1 `194800705` | 路径 A | 无 | **PASS (`replay=True`)** | 113 | 0.0 | `1.43e-6` |
| R141 C1 `194400436` | 路径 B | 有 | **PASS (`replay=True`)** | 70 | 0.0 | `1.94e-6` |
| R141 P1 `194400436` | 路径 B | 有 | **PASS (`replay=True`)** | 70 | 0.0 | `1.91e-6` |

---

## 三、新增对抗单测与全套回归

- **新增对抗单测与全套回归（含 R143-fix）**：
  - `trainer/sim/test_r143_encore_l1.py`（4 组测试，覆盖路径 A/B 有无 Climax 正例及全部联合对抗反例：删除抽牌、删除 Climax+抽牌、同时删除 `turn_draw`+抽牌及篡改 Clock mask、联合超额支付 `Discard 1 -> 2`、非 bool `paid=[1]`、伪造 `source`/`meta`、越界未知 UID `999` 等）：**4/4 PASS**。
  - `trainer/sim/test_r141_hygiene.py`（含 `verify_init_gate_decision` 自动拒绝 `admitted_for_downstream_ppo=False`）：**8/8 PASS**。
  - 生产入口接入：`tools/r139_3deck_ppo.py` 启动采样前自动执行 `verify_disjoint_seed_sets()` 与 `verify_init_gate_decision()`；`tools/r142_tactical_anchor.py` 采样前自动执行展开种子冲突检查。
  - L0/L1 分层边界说明：局部 L1 严格证明支付数量与命令语义、owner 50 卡 UID 合法空间、刷新牌池集合守恒、刷新惩罚与 Clock 菜单一致；刷新后的伪随机洗牌顺序由完整 L0 确定性回放（`replay=True`）严格验证。
  - R143-fix 新指纹（`ba964f02...`）下历史 P1 36 分片独立重审另存至 `D:\temp\ws-d11-native-9bfda18\r143\p1_reaudit_fix\audit_manifest_r143fix.json`（`audit_sha256: 999d0df6...`），与 R141 原清单除指纹外**比特级一致**（R141 与 R143 原清单均完整保留）。
  - 全套回归：`test_engine.py` **98/98** + 九组 unittest **54/54** = **152/152 PASS（零跳过）**；`r133/before.json` **85/85 SHA256 一致**。

---

## 四、后续建议

经 Codex 对 R143 验收通过后，即可基于已冻结的三牌组基准 **`R141_v2_P1`** 正式恢复多轮受控三牌组 PPO（重点攻克 `airen_v2 → tuizi` 20.00% 弱项）或开展第 4 副牌组零训练兼容性探针。Gate E 维持 HOLD，Issue #30 保持 OPEN。
