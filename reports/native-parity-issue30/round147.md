# WS-AI R147 技术报告：`ArenaNetV3` 架构升级（6 组决策解耦残差头 + 语义门控卡牌表征）、零干扰实证与未见第 4 副牌组（`bd2`）零样本泛化基准

- **分支**：`feat/issue30-r147-arenanet-v3-generalization`（基线 `07e1372190bc202ecfd962e2323c0179343f4fd1`）
- **状态**：Gate E 维持 **HOLD**，Issue #30 维持 **OPEN**；`R141_v2_P1` 暂保留为现役基准，`r147_v3_clk.pt`（`fb433be2...`）通过双 576 留出门禁（`admitted_for_downstream_ppo: true`），待独立复核后进入 R148 受控 PPO 与 CH-0.7 实机验证

---

## 一、`ArenaNetV3`（`network_version=3`）架构与工程验证

在 [arena.py](../../trainer/sim/arena.py) 实现 `ArenaNetV3(ArenaNetV2)`（`width=192`，约 69.5 万参数，相对 v2 增加 33%），并同步接入 `network_class`、`load_checkpoint`、`ppo_trainer.py`、`training_gate.py`、`native_active.py` 与 `native_sync.py`：
1. **6 组决策解耦残差适配器（`group_adapters[0..5]`）**：将 21 个动作类别按语义映射为 `main_action / clock / climax / attack / yesno / choose_other` 6 组，每组配备独立零初始化残差适配器（`192→64→192`），支持从任意 `ArenaNetV2` 权重 **0 误差热启动**，并允许对单一决策组做**数学级零干扰微调**；
2. **语义门控卡牌表征（`card_id_gate` + 训练期 `card_id_dropout_p`）**：将 `card_embedding` 改造为 `action_encoder` 语义特征的门控残差，训练期支持随机屏蔽 `card_id` 迫使网络学习通用卡牌属性。

单测 [test_r147_arenanet_v3.py](../../trainer/sim/test_r147_arenanet_v3.py)（**6/6 PASS**）：
- 全部 6 个决策组的排列等变性与 Padding 隔离：最大误差 **`0.0`**；
- Actor / Critic 参数零重叠、零遗漏；
- `ArenaNetV2 → ArenaNetV3` 热启动等价（`<1e-6`）及严审存取往返误差 **`0.0`**；
- 仅更新 `group_adapters[1]`（`clock`）时对 `main_action` 输出变化严格 **`0.0`**；
- `card_id_dropout_p` 仅在 `train()` 生效、`eval()` 确定性误差 **`0.0`**；CPU 单帧推理 `< 5 ms`。

---

## 二、实验 A：解耦 `clock` 适配器零干扰实证（`P1 → V3_clk`）

脚本：[tools/r147_v3_clock_adapter_proof.py](../../tools/r147_v3_clock_adapter_proof.py)，输出：`D:\temp\ws-d11-native-9bfda18\r147\exp_a_v3_clock_adapter\gate_decision.json`。
从 `R141_v2_P1` 热启动 `ArenaNetV3`，仅解冻 `group_adapters.1`（24,832 参数），在 R146 `clock_lv3` 反事实 + 72 局不交 `clock_lv0/1/2` KL 锚定（`195950001..195950072`）上训练 200 步产出 `r147_v3_clk.pt`（SHA `fb433be2476e94db25f5b26d13fc4143653f4d426062d6ee25999b1518f15a66`）。

| 模型 | 架构 / 变更参数 | 非 `clock` 最大漂移 | Dev 576 | Confirm 576 | `airen_v2` (Dev / Conf) | `airen_v2_vs_tuizi` (Dev / Conf) | ACT 次数 (Dev / Conf) | 门禁 |
|---|---|---:|---:|---:|---|---|---|---|
| `P1`（基准） | v2 | — | 64.24% | 61.98% | 60.42% / 60.42% | 60.94% / 53.12% | 624 / 645 | 现役 |
| `R146 U1b` | v2 共享骨干 | 非零 | 62.15% | 61.98% | 53.65% / 55.21% (-5.99 pp) | 57.81% / 54.69% | **417 / 437 (-33%)** | ❌ 拦截 |
| **`R147 V3_clk`** | **v3 解耦头 (24.8K)** | **`0.0`** | **64.41%** | 61.28% | **60.94% / 59.90% (0.00 pp)** | **67.19% / 59.38% (+6.25/+6.25 pp)** | **614 / 669** | **✅ PASS** |

---

## 三、实验 B：未见第 4 副牌组 `bd2`（17/17 OOV）同预算零样本泛化对照

脚本：[tools/r147_v3_vs_v2_zeroshot_bd2.py](../../tools/r147_v3_vs_v2_zeroshot_bd2.py)，输出：`D:\temp\ws-d11-native-9bfda18\r147\exp_b_zeroshot_bd2\exp_b_zeroshot_summary.json`。
仅用三牌组（`tuizi / xingta / airen_v2`，词表 62 张，`bd2` 17/17 全 OOV）180 局示范（15,649 决策），相同随机种子与 980 步更新对比 `BC-v2` 与 `BC-v3`（`card_id_dropout_p=0.35`）：

| 指标 | `BC-v2` (`a918b3db...`) | `BC-v3` (`8cc32505...`) | 差值 (`v3 - v2`) |
|---|---:|---:|---:|
| 已见 3 牌组验证 Top-1 / `choose` (n=3,078) | 87.95% / 48.07% | **88.40% / 50.10%** | **+0.45 / +2.03 pp** |
| 未见 `bd2` 零样本验证 NLL / Top-1 (n=3,828) | **0.5571** / 80.54% | 0.6748 / 79.55% | +0.1177 / -0.99 pp |
| **未见 `bd2` 128 对零样本实战总胜率** | 32/128 (25.00%) | **37/128 (28.91%)** | **+3.91 pp** (`23 vs 18, p=0.5327`) |
| — `bd2_mirror` (64) | 39.06% | 39.06% | 0.00 pp |
| — `bd2_vs_tuizi` (32) | 9.38% | **18.75%** | **+9.38 pp** |
| — `bd2_vs_xingta` (32) | 12.50% | **18.75%** | **+6.25 pp** |

---

## 四、回归与资产保护

- `test_engine.py`：**98/98 PASS，0 skipped**
- 10 组 `unittest` 套件（含新增 `test_r147_arenanet_v3` 6/6）：**61/61 PASS，0 skipped**
- 合计：**159/159 PASS，零跳过**；历史保护资产（`r133/before.json`）：**85/85 SHA256 一致**
