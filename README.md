# Weiss Schwarz 训练实验使用说明

## 当前目录与项目状态

GitHub 私有仓库 `jiuxia997-lab/ws-ai` 的本地目录为 `D:\Weiss Schwarz CH-0.6\trainer`。

主项目已经直接纳入本仓库，当前引擎入口为 `trainer/sim/`，模型在 `trainer/models/`，报告在 `reports/`。原入口 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay` 是指向本仓库根目录的 Windows 目录联接，两条路径访问同一份开发文件。

主项目修复和基线报告位于 `reports/recovery-baseline-2026-12-10/README.md`。按用户要求，`emilia_selfplay/`、`fixed_engine/` 和根目录 `sim/` 已移除，只保留 `trainer/sim/` 开发引擎。历史内容仍在 Git 中，实验报告中的冻结源码继续保留用于核验。见 `LEGACY_REMOVAL.md`、`MIGRATION.md`、`RECOVERY.md` 和 `REVIEW-fixed_engine.md`。

2026-12-10 清理了四个旧协作辅助文件，分别为 `tools/codex-prompts.md`、`tools/next-session.md`、`tools/eval_ours_in_her_engine.py` 和 `tools/autosave.ps1`。它们包含过时目录、失效接续判断或重复脚本。用户已选择关闭 `WS-AI autosave` 计划任务；代码完成验证后由 AI 提交、推送，用户在网页创建和合并 PR。

迁移复查见 `reports/migration-audit-2026-12-10/README.md`。当前 `trainer/python/bridge_server.py` 可采集或回传教师动作（`collect/echo`）；其余模式缺少配套模块，会在启动前明确报错。Arena 权重接入真实游戏、完整回放及胜过 V6 的验收尚未完成。

深入风险检查见 `reports/deep-risk-audit-2026-12-10/README.md`：训练输出有已有文件保护和独占锁，续训保存并核对训练配置，执行上限作为截断记录，回放核对候选并防止覆盖或重复计算输入。新增测试为 `trainer/sim/test_deep_risks.py`。旧检查点可显式评估或 `--init` 新实验，不能跳过新的 `--resume` 校验；独占 `.pt.lock` 残留时先核验进程，不自动删除。

从本仓库根目录可运行：

```powershell
python -B -X utf8 trainer\sim\test_engine.py --game-root "D:\CyberWS CH-0.7"
python -B -X utf8 trainer\sim\test_startup.py
python -B -X utf8 trainer\sim\selfplay.py --game-root "D:\CyberWS CH-0.7" --games 2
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

## 仓库协作说明（GitHub）

本仓库只包含 `trainer/` 目录（代码、文档、模型、卡组、配置），**不含**游戏本体与 `data/` 数据集（约 556MB，且属可复现产物）。

- 克隆方式：直接 clone 到你游戏目录下的 `trainer/`，脚本里的 `.\trainer\...` 相对路径即可原样使用：

  ```powershell
  cd "<你的游戏目录>"
  git clone https://github.com/<owner>/ws-ai.git trainer
  ```

- 数据集需自行生成：`python trainer\sim\coverage.py`、`python trainer\sim\test_engine.py`、`.\trainer\collect_batch.ps1` 等，产物落在 `trainer/data/`（已被 `.gitignore` 忽略）。
- 模型在 `trainer/models/`（每个约 0.3MB），可直接复用基线。
- 环境：Python 3.11.9、torch 2.15.0+cpu、numpy；插件构建需 .NET SDK。
- 提交前确认 `git status` 中没有 `data/`、`plugin/bin/`、`__pycache__/`。

## 自动存档

Windows 计划任务 **WS-AI autosave** 每 5 分钟执行一次 `.tools\autosave.ps1`：检测到改动就
`git add -A` → 提交（`autosave: <时间戳>`）→ 推送到**当前分支**，避免会话中断/额度用尽时丢代码。
`data/` 等被 `.gitignore` 忽略的内容不会被提交。日志：`.tools\autosave.log`。

- 手动跑一次：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File "D:\Weiss Schwarz CH-0.6\.tools\autosave.ps1"
  ```
- 关闭自动存档：`schtasks /delete /tn "WS-AI autosave" /f`
- 查看运行记录：`schtasks /query /tn "WS-AI autosave" /v /fo LIST`（`Last Result` 为 0 表示成功）
