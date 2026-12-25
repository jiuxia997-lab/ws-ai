# Round 157: 模型自主起手换牌（`mulligan`）接入与全候选 `level` 反事实消融（`CF2` 门禁拒收，保留 `R156_v3_CF1` 为冠军）

- **分支**：`feat/issue30-r157-universal-level-mulligan-and-event-sync`（基于 R156 `b7bf9eec654d804488050688c2422b0b66cd6804`）
- **核心产出**：
  1. **去教师第 1 步——起手换牌（`mulligan`）接入 `ArenaDriver`**：在 `trainer/sim/arena.py` 新增 `_score_and_pick()` 与 `_answer_mulligan()`，以序列化逐卡自主选择（`choose` + `skip`）支持 `ArenaNetV3` 自主决策 0..5 张换牌，零改动 `rules.py` 与模型结构，对不含 `"mulligan"` 的旧 `SCOPE` 保持 100% 向后兼容；新增 `trainer/sim/test_r157_mulligan_and_level.py` PASS。
  2. **确认 CH-0.7 主阶段事件卡原生映射就绪**：核查 `trainer/plugin/NativeArena.cs` `EnumerateMain()` 已原生枚举 `CardActionType.PlayEvent`（`Kind="play_event"`）。
  3. **通用全候选 `level` 反事实搜索负结果门禁拦截（`CF2` 拒收）**：
     - Stage 1（`tools/r157_universal_level_cf.py`）：对全 8 牌组 256 源局的 741 个 `level` 窗口（380 个强信号窗）枚举全部不同候选卡跑 `K=8` 配对分支。
     - Stage 2+3（`tools/r157_distill_cf2.py`）：产出 `R157_v3_CF2`（SHA256 `26aad448...`），冻结组漂移严格 `0.0`，但受 `K=8` 多臂蒙特卡洛方差（σ≈17.7 pp）影响，未参与训练的 `universal_level` 探针 Top-1 反由 `28% → 19%`，8×8 512 对留出由 `57.23% → 54.30% (-2.93 pp, p=0.3136)`（旧 3×3 576 对 `63.89% → 65.28%, +1.39 pp`），被 `gate_decision.json` 自动拦截（`admitted=false`）。
     - **继续保留 `R156_v3_CF1`（8×8 `61.91%`, 3×3 `67.88%`）为现役 8 牌组冠军起点**，并明确低方差配对二元对比或 PPO 自博弈优于 `K=8` 多臂 argmax。
- **回归与资产保护**：`test_engine.py` **111/111 PASS** + 14 组 `unittest` **82/82 PASS**（合计 **193/193 PASS，零跳过**），`r133/before.json` **85/85 SHA256 一致**；未推送，Gate E HOLD，#30 OPEN。
