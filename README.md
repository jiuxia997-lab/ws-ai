# Weiss Schwarz 训练实验使用说明

## 当前目录与项目状态

从 [PROJECT_STATE.md](PROJECT_STATE.md) 恢复上下文，协作与提交遵循 [AGENTS.md](AGENTS.md)。仓库可在本机任意位置。

当前引擎入口为 trainer/sim/，模型在 trainer/models/，报告在 reports/。

主项目修复和基线报告位于 `reports/recovery-baseline-2026-12-10/README.md`。按用户要求，`emilia_selfplay/`、`fixed_engine/` 和根目录 `sim/` 已移除，只保留 `trainer/sim/` 开发引擎。历史内容仍在 Git 中，实验报告中的冻结源码继续保留用于核验。见 `LEGACY_REMOVAL.md`、`MIGRATION.md`、`RECOVERY.md` 和 `REVIEW-fixed_engine.md`。

2026-12-10 清理了四个旧协作辅助文件，分别为 `tools/codex-prompts.md`、`tools/next-session.md`、`tools/eval_ours_in_her_engine.py` 和 `tools/autosave.ps1`。它们包含过时目录、失效接续判断或重复脚本。`WS-AI autosave` 计划任务保持关闭。阶段性提交和交接见[仓库协作](#仓库协作)。

迁移复查见 `reports/migration-audit-2026-12-10/README.md`。当前 `trainer/python/bridge_server.py` 可采集或回传教师动作（`collect/echo`）；其余模式缺少配套模块，会在启动前明确报错。当前原生 Arena 进展和证据见 PROJECT_STATE.md。

深入风险检查见 `reports/deep-risk-audit-2026-12-10/README.md`：训练输出有已有文件保护和独占锁，续训保存并核对训练配置，执行上限作为截断记录，回放核对候选并防止覆盖或重复计算输入。新增测试为 `trainer/sim/test_deep_risks.py`。旧检查点可显式评估或 `--init` 新实验，不能跳过新的 `--resume` 校验；独占 `.pt.lock` 残留时先核验进程，不自动删除。

从本仓库根目录运行。将 `$gameRoot` 指向本机已核验的 CH-0.7 客户端。单元测试和插件构建均读取当前进程的 `WS_GAME_ROOT`。原生实验另按 [#28 隔离路径说明](reports/native-probe-portability-issue28.md) 传入路径。

```powershell
$env:WS_GAME_ROOT = $gameRoot
python -B -X utf8 -m unittest discover -s trainer/sim -p 'test_*.py'
python -B -X utf8 trainer\sim\test_engine.py
dotnet build trainer/plugin/WsTrainPlugin.csproj -c Release
pwsh -NoProfile -File tools/Test-NativeProbePaths.ps1
python -B -X utf8 trainer\sim\test_startup.py
python -B -X utf8 trainer\sim\selfplay.py --game-root $gameRoot --games 2
.\tools\selfcheck.ps1
```

## 历史 CH-0.6 桥接实验说明

以下命令与实验记录用于历史追溯，历史相对路径以游戏目录 `D:\Weiss Schwarz CH-0.6` 为工作目录。其中 `trainer/python/` 指现在仓库根下的旧 `python/`，不能当成当前主项目 `trainer/python/` 的功能清单。后续开发按上面的主项目路径执行，旧模型使用前需要确认接口并重新评测。

目标：在游戏内接管 AI 的决策，采集教师数据、训练策略模型并评估。

## 目录结构

- `trainer/plugin/` — BepInEx 插件（`WsTrainPlugin`），构建：
  ```powershell
  $env:DOTNET_CLI_HOME='D:\Weiss Schwarz CH-0.6\.tools\dotnet-home'
  $env:TMP='D:\Weiss Schwarz CH-0.6\.tools\tmp'; $env:TEMP=$env:TMP
  .\.tools\dotnet\dotnet.exe build .\trainer\plugin\WsTrainPlugin.csproj -c Release
  ```
  DLL 在 `trainer/plugin/bin/Release/`，复制到每个 `train_clientN/BepInEx/plugins/`。
- `trainer/python/` — `bridge_server.py`、`features.py`、`train_bc.py`、`policy.py`、`reward.py`、`heuristic.py`、`awbc.py`、`qvalue.py`、`offline_rl.py`、`rl_policy.py`、`eval_results.py`。
- `trainer/data/` — `decisions_*.jsonl`（采集）、`results_*.jsonl`（每局胜负）、`eval_*.jsonl`（模型评估 + teacher）、`reward_*.jsonl`（奖励分量）、`rl_*.jsonl`。
- `trainer/models/` — `bc1.pt`、`bcv5.pt`、`bcv6.pt`、`bcv7.pt`、`bcv9.pt`、`bcv10.pt`、`awbc1.pt`、`rwr.pt`、`rl_inst*.pt`。
- `trainer/config/reward.json` — 奖励函数配置（`trainer/REWARD_DESIGN.md` 有完整设计）。
- `trainer/RULES.md` — 规则书要点（OCR 自官方规则书）。
- `trainer/RESULTS.md`、`trainer/REPORT.md` — 实测结果与总结。

## 常用命令

采集教师标签：
```powershell
.\trainer\run_parallel.ps1 -Count 3 -Mode collect
```

单次评估（模型 p1，门控 0.6，15 分钟）：
```powershell
.\trainer\eval_once.ps1 -Model bcv10.pt -Gate 0.6 -Count 3 -Minutes 15 -Tag myrun
```

集成（多模型平均）：
```powershell
.\trainer\eval_once.ps1 -Model bcv10.pt -Ensemble "awbc1.pt,bcv9.pt" -Gate 0.6 -Minutes 15
```

训练 BC：
```powershell
python trainer\python\train_bc.py --data trainer\data\decisions_dual.jsonl --out trainer\models\bcv11.pt --epochs 15
```

奖励加权 BC（AWBC）：
```powershell
python trainer\python\awbc.py --data trainer\data\decisions_dual.jsonl --rewards "trainer\data\reward_inst*.jsonl" --out trainer\models\awbc2.pt
```

RL（在线 REINFORCE，3 实例）：
```powershell
.\trainer\rl_once.ps1 -Init bcv10.pt -Minutes 40 -Lr 3e-4
```

## 注意事项

- 同一时间只能有一组实例在跑；后台 sleep+stop 脚本会误杀下一组实例。
- 评估有 `gate`：top-1 概率低于阈值时交还教师（0.6 约 30–40% 决策由模型决定）。
- 每次评估后检查 `trainer/data/results_inst*.jsonl` 与 `eval_inst*.jsonl` 是否干净（`eval_once.ps1` 会先归档/删除旧文件）。
- 插件配置在 `train_clientN/BepInEx/config/com.ws.train.cfg`，`run_parallel.ps1` 每次都会重写。

## 仓库协作

先读 [PROJECT_STATE.md](PROJECT_STATE.md) 和[任务 Issue](https://github.com/jiuxia997-lab/ws-ai/issues)，按 [AGENTS.md](AGENTS.md#阶段性远程断点) 认领和交接。

1. 在 Issue 确认负责人、独立分支和本任务的推送、评论授权。取得阶段性推送授权后，每个有实质进展的阶段都可保存断点。未完成或未验证时标记 WIP。
2. 推送后核实远程完整 SHA，在原 Issue 按授权记录提交链接、测试及证据、未完成项、下一步和负责人。本地提交及 `data/local-handoff/` 仅在原机可用。
3. 换机或额度突然耗尽时，先核对远程分支与 Issue，确认交接和唯一写入人，再从最近已发布的断点继续。没有远程断点时先核对原机，勿直接重做。

WS-AI autosave 保持关闭。禁止直接推送 main、强推、自动合并或上传敏感数据。PR 由人类审查合并。
