# PERF-02 CPU 放行与专项收尾

**PERF-01 COMPLETE，PERF-02A/B PASS、DEFAULT，PERF-02C CLOSED，PERF-03 GPU DEFERRED。** 基线 5ef4310，分支 perf/r174-cpu-02。稳定提交全 SHA 见外部 D:/temp/ws-d11-native-9bfda18/perf02-release/summary.json。

## 默认路径

`tools/r174_audit_livesearch_v4.py` 的 `play(spec)` 通过 `make_search` 为标准 v4（五窗口、K=6、max_cands=5）选择 WorldChecked。复用已验收的 SixWorldSearcher 和原 CheckedSearch 的候选、分支诊断与逆序隔离复核。冻结 CPU FP32 ArenaNetV3、schema 3、当前动作编码和分层策略使用同候选六世界 Actor + Critic。其他配置保留原串行工作量。显式参考入口为 `play(spec, backend="serial")` 或 `make_search(..., backend="serial")`。无运行中教师回退、跨候选合批或浮点容差变更。PERF-01 工具仍显式走串行。

## 依据和一次验证

复用[端到端验收](perf02-e2e.md)。每侧 16 局，3021 个真实请求、16734 个主分支和 146984 次分支回答逐一一致。四进程完整墙钟 141.706 → 118.310 秒（1.197743×），纯比赛 1.2153×。符合 1.15× 快速通道。只代表当前 CPU 环境和一批配对样本。

本轮新增完整对局 0。使用原 CPU 单线程环境及 python -B -X utf8，核心 unittest 沿用 round174-workpackage-a-index.json 的基础模块，加 test_r174_gate_r、test_live_search_perf_equivalence、test_world_batch。新增入口测试在原 100 根逐一比较候选、分支、Q、最终选择，检查 Actor、Critic 多行调用和串行参考，另测旧模型及配置。引擎执行 trainer/sim/test_engine.py --game-root 指向 CH-0.7，资产用 r174_gate_r.protected() 核对。默认路径 100/100 严格一致，串行及旧配置兼容通过。核心与专项 248/248，引擎 111/111、零跳过，保护资产 85/85。

## 隔离实验结题

只读核对 perf/r174-fast 的 ae4f9c2 及未提交跨候选代码，未合并、未改动工作树。D:/temp/ws-d11-native-9bfda18/fast-c 中固定根 100/100，四进程单轮 6.857 → 6.380 秒（1.075×）。复算已有 16 局的行与轨迹，剔除计时后全部一致。按已有四块耗时求和，A/B 105.680 → C 102.917 秒（1.027×），该口径不含进程池启动和退出。两项均未达到额外 1.15×。C 的 unit.log 没有完成结论，未见完整引擎回归结果，不记为通过，不再补跑。保留 fast-ab、fast-c 及 perf-fast 原状。

## 恢复主线

R174-A COMPLETE，192–64（75.00%）。R174-B SKIPPED，取消 v4 对 v3 的 256 局。LiveSearch v4 为后续主策略，SP5 保留为冻结历史基线。下一主线是工作包 B，完成后推进 R175。本次未启动 B、R175/R176 或训练。
