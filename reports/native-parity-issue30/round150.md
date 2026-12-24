# WS-AI R150 工程里程碑报告：4 牌组 `ArenaNetV3`（`tuizi + xingta + airen_v2 + hyj`）全链路训练与评测管线建设（零训练）

- **分支**：`feat/issue30-r150-4deck-arenanet-v3-hyj-training`（基线 `cbcd749923e90dd82c4bf4eda101eb23e3f9728a`）
- **模式**：**纯工程开发、零训练、零参数更新**（遵照指令未启动任何训练或 CH-0.7 评测任务），未修改游戏规则引擎、C# 插件、冻结 V6 或任何历史保护权重
- **状态**：Gate E 维持 **HOLD**，Issue #30 维持 **OPEN**；4 牌组 `ArenaNetV3` 词表无损扩容与 4 阶段训练/审计/评测管线已开发并通过 169/169 全量回归，待用户授权后一键启动

---

## 一、核心工程交付

### 1. `ArenaNetV3` 无损词表扩容（`79 → 101`）
- 在 [trainer/sim/arena.py](../../trainer/sim/arena.py) 中为 `ArenaNetV3.from_v2_checkpoint(..., extra_vocab=())` 增加无损词表扩展能力：
  - 将新增卡牌（`hyj` 22 张唯一卡）追加至 `card_vocab` 末尾，新增 `card_embedding` 行严格零初始化，原有 79 张旧卡索引与权重完全不变。
  - 在 [trainer/sim/test_r147_arenanet_v3.py](../../trainer/sim/test_r147_arenanet_v3.py) 与 [trainer/sim/test_r150_4deck_pipeline.py](../../trainer/sim/test_r150_4deck_pipeline.py) 中以真实冻结 `R141_v2_P1` 实测验证：扩容后 `79 → 101` 张，新增 embedding 行全 `0.0`，旧 79 张卡的策略 log-prob 与 Critic 价值输出漂移 `< 1e-6`（数学等价热启动）。

### 2. 四阶段 4 牌组 `ArenaNetV3` 训练与评测管线（均未启动）
1. **Stage 1 — 零遗忘 `hyj` BC + 旧 3 牌组 KL 锚定**（[tools/r150_hyj_bc_kl_anchor.py](../../tools/r150_hyj_bc_kl_anchor.py)）：
   - 从 `R141_v2_P1` 无损扩容至 101 词表 `ArenaNetV3`（`P1 → V3_H0`）；
   - 采集 256 局平衡 `hyj` 教师示范（种子 `197210001..197210256`）+ 144 局旧 3 牌组冻结 `P1` KL 锚定（种子 `197220001..197220144`，`airen_v2` `use_act` 窗 2× 保护权重）；
   - 冻结 Critic、仅更新 Actor，训练期启用 `card_id_dropout_p=0.25` 并在保存 `r150_v3_H0.pt` 前复位为 `0.0`。
2. **Stage 2 — 4×4 平衡 1,024 局受控 PPO**（[tools/r150_4deck_ppo.py](../../tools/r150_4deck_ppo.py)）：
   - 每轮 1,024 局 = 16 组 4×4 有序对局 × 64 局（2 席位 × 2 先手严格平衡），强对手池（`selfplay 256 + P1 256 + B3 128 + A2 128 + heuristic 256`）；
   - 32 分片落盘 + 独立子进程 CLI 审计（`tools/r134_independent_audit.py`）+ `require_admission_binding=True` + 完整 5 项失败回滚取证（`save_failed_run_evidence`）+ 全段种子不交与续跑参数校验。
3. **Stage 3 — 双 Python 留出评估**（[tools/r150_eval_4deck_holdout.py](../../tools/r150_eval_4deck_holdout.py)）：
   - 全新 4×4 512 对留出（`197400001..197400512`，16 对局 × 32 局）+ 旧 3×3 Dev 576 对防遗忘回归（`193950001..193950576`）。
4. **Stage 4 — CH-0.7 192 局 4 牌组镜像配对实机评估**（[tools/r150_eval_ch07_4deck.py](../../tools/r150_eval_ch07_4deck.py)）：
   - 96 组全新配对（192 局：`hyj` 32 + `airen_v2` 32 + `tuizi` 16 + `xingta` 16，复用隔离 R138 8-Worker 架构与 `native_verify.py`）。

### 3. 新增管线单元测试
- 新增 [trainer/sim/test_r150_4deck_pipeline.py](../../trainer/sim/test_r150_4deck_pipeline.py)（5/5 PASS）：验证 1,024 局 4×4 精确平衡、512 局留出与 96 组 CH-0.7 调度表、R150 全部种子段与历史留出集严格不交、真实 `P1` 79→101 无损扩容等价性，以及 `PPOConfig` / `build_dual_optimizers` / `PPOUpdater` 与跨模块评估 API 接线。

---

## 二、全量回归与资产保护

- **正式规则单测**（`test_engine.py`）：**103/103 PASS，0 skipped**
- **11 组 `unittest` 套件**：**66/66 PASS，0 skipped**（含 `test_r147_arenanet_v3` 6/6 与 `test_r150_4deck_pipeline` 5/5）
- **总回归**：**169/169 PASS，零跳过**
- **历史保护资产**（`r133/before.json`）：**85/85 SHA256 一致**
