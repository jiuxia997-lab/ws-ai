# WS-AI R138：多牌组原生同步协议公共补齐、L1 边界修复与第 3 副牌组（`airen`）CH-0.7 实机闭环

- **分支**：`feat/issue30-r138-multideck-native-sync-and-l1`
- **基线提交**：`89e55a93926c55c14d9da77d2a3e68c59bc61aa3`（R137）
- **新隔离插件 DLL SHA256**：`235859d7ed7ce1d111782aa02772b552a3b83761e8117b86ef5653c01e215796`（`D:\temp\ws-d11-native-9bfda18\r138\release\WsTrainPlugin.dll`，仅部署至独立 `r138\workers\w0..w7`，历史 6 份 DLL 与 `r128\workers` 零变动）
- **训练安全状态**：**零训练、零生产参数更新**；85/85 历史受保护资产 SHA256 零变动；未推送远程；`Gate E = HOLD`；`Issue #30 = OPEN`。

---

## 一、公共机制修复清单（零逐卡特判）

1. **`SearchLocationForTargets Deck` 统一纳入 `tx_token_v1` 对象令牌契约（C# + Python）**
   - [MixedTransactions.cs](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/trainer/plugin/MixedTransactions.cs)：新增 `IsDeckSearch(lines, pc)`，将 `SearchLocationForTargets Deck` 与 `SearchDeck` 统一纳入 `tx_token_v1` 运行期对象令牌生成与核验。
   - [native_sync.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/trainer/sim/native_sync.py) & [native_probe_guard.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/trainer/sim/native_probe_guard.py)：同步识别 `SearchLocationForTargets Deck` 的 `zone="deck"`、末牌风险检查与离线 `audit_search_tokens` 核验。
2. **`PayCost HandClock` 在活跃 `paid=True` 结算窗内的教师回退兼容（Python）**
   - [native_active.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/trainer/sim/native_active.py)：仅当 `self.settlements` 中存在活跃 `paid=True` 费用结算且 `reason == "teacher_unsupported"` 时放行 `PayCost HandClock` 的 `fallback(kind="clock")`；结算窗外、未支付或其它原因继续严格拦截为 `unexpected_model_delegation`。
3. **多 ACT 卡牌 `ordinal` 精确签名匹配（Python）**
   - [native_sync.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/trainer/sim/native_sync.py)：解除 `len(blocks) == 1` 硬限制，改为在 `1 <= ordinal <= len(blocks)` 范围内按 `(cost, lines_sha256)` 唯一精确匹配，同时保留原有 `std_ok or send_ok` 支付审计边界。
4. **`Attack` 阶段跨席 `RevealUpTo` 抽牌 L1 公共审计修复（Python）**
   - [training_gate.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/trainer/sim/training_gate.py)：`draw_phase` 扩展监听 `Attack` 阶段（含启发式对手席）跨席下回合抽牌，新增严格 `_attack_cross_turn_draw()`（核验单抽牌、100 卡唯一身份、牌库/手牌/下回合 Clock 菜单与摘要绑定）。R137 暴露的 `airen vs bd2` slot 461（`BRD/W139-002#29`）现已完整通过 `verify_layered_v2(..., replay=True)`（`max_logp_err = 7.15e-07`）。

> **关于 `bd2` 的架构级边界说明（如实披露）**：`bd2` 含 `BRD/W139-088`（1 张），在手牌 ≥2 张时通过 `Cont InHand` 授予 `HandAction`。现有 `action_encoding_version = 2`（`A2`、`P3`、`B3`）不包含 `hand_action` 动作维度（`arena.py:364` 仅编码版本 3 支持）。因此本轮不伪造或隐藏 `HandAction`，而是以不含 `HandAction` 的 **`airen`** 作为第 3 副 CH-0.7 实机验证牌组。

---

## 二、CH-0.7 第 3 副牌组（`airen`）64 局实机闭环验证

- **脚本**：[tools/r138_eval_ch07_airen.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/tools/r138_eval_ch07_airen.py)
- **原始输出**：`D:\temp\ws-d11-native-9bfda18\r138\eval_ch07_airen_64\eval_airen_comparison.json`
- **配置**：冻结 `A2_guarded`（32 局）与冻结 `R136_v2_B3`（32 局），`airen` 同牌组镜像（16 P1 + 16 P2，独立种子 `1838124001..1838124032`），对空守方保护版冻结 V6，使用新隔离插件 DLL `235859d7...` 与严格 `native_verify.py`。

| 模型 | 严格有效局 | 胜率（95% CI） | P1 / P2 | 先手 / 后手 | 审计检索 (`tx_token_v1`) | ACT 闭合 | 支付审计 | `max_logp_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A2_guarded` | **32/32 (100.0%)** | `8/32 = 25.00%` `[13.25%, 42.11%]` (`p=0.0070`) | `4/16` / `4/16` | `2/16` / `6/16` | 54 | `1/1` (`1/405`) | 27 | `0.0` |
| `R136_v2_B3` | **29/32 (90.63%)** | `8/29 = 27.59%` `[14.70%, 45.72%]` (`p=0.0241`) | `4/15` / `4/14` | `2/14` / `6/15` | 53 | `7/7` (`7/328`) | 25 | `0.0` |
| **合计** | **61/64 (95.31%)** | — | — | — | **107** | **8/8** | **52** | **`0.0`** |

- **配对 McNemar（`B3 vs A2`）**：29 组双方有效，`B3 8/29` vs `A2 8/29`（`diff = 0.0 pp`，分歧 `5/5`，`p = 1.0`）。
- **3 局无效原因（全部透明留档）**：`R136_v2_B3` 的 `g014`、`g024`、`g027` 全部为已知的 float32 `abs(sum(probs)-1) > 1e-6`（`ValueError: sync: policy`），**零协议错误、零审计拒收、零运行异常**。
- **核心科学结论**：两副牌组训练的 `R136_v2_B3` 在已训练牌组（`tuizi`/`xingta`）实机同卡组镜像胜率为 **`65.29%` (`79/121, p=0.00098`)**，但在未见第 3 副牌组 `airen` 实机镜像中仅为 **`27.59%` (`8/29`)**（与 `A2` 的 `25.00%` 持平），直接定量证实了当前 2 牌组策略的跨牌组零样本泛化鸿沟（`-37.7 pp`），为 R139 多牌组混合 PPO 训练建立了严格可度量的实机基线。

---

## 三、全量回归与资产保护验证

| 检查项 | 结果 |
|---|---|
| `dotnet build trainer/plugin/WsTrainPlugin.csproj -c Release --no-restore` | **0 错误**（1 原有 `CS0169` 警告） |
| `tools/Test-NativeActPreflight.ps1 -Plugin r138\release\WsTrainPlugin.dll` | **17/17 PASS** |
| `tools/Test-NativeProbePaths.ps1` | **13/13 PASS** |
| `trainer/sim/test_engine.py` | **98/98 PASS**（0 skipped） |
| 6 组指定单测（含新增 3 项 R138 针对性正反例单测） | **34/34 PASS**（0 skipped） |
| 85 份历史受保护资产 SHA256（`r133/before.json`） | **85/85 一致**（0 变动） |

---

## 四、审查与下一步建议

- **建议现在触发 Codex 独立只读复核（打包一次审完 R137 + R138）**：本轮同时涉及回滚取证收口（R137）、C# 插件隔离构建、Python 原生同步协议与 L1 审计修改，以及第 3 副牌组 64 局 CH-0.7 实机闭环，是极佳的里程碑审查节点。
- **复核通过后的 R139 路线**：以 `R136_v2_B3`（`actor_lr=1.6e-5`）为起点，开展 `tuizi + xingta + airen` 三牌组混合受控 PPO 训练，检验能否在保持 `tuizi/xingta` 实机胜率不退化的前提下，将 `airen` CH-0.7 实机镜像胜率从 `27.59%` 显著拉升。
