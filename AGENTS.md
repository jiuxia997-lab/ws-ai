# AGENTS.md — 给 Codex / AI 助手的项目约定

本文件放在仓库根（`trainer\`），Codex 打开本目录时会自动读取。人类不需要每次重复交代。

## 开发目录（2026-12-10 统一）

- **唯一开发目录是本 Git 仓库根目录 `D:\Weiss Schwarz CH-0.6\trainer`**，当前引擎位于根目录下的 `trainer/sim/`，模型位于 `trainer/models/`，实验记录位于 `reports/`。
- 原入口 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay` 已设为指向仓库根目录的 Windows 目录联接，两条路径访问同一份文件。从任一入口运行 Git 均应识别本仓库。
- 用户于 2026-12-10 要求只保留唯一引擎，已移除 `sim/`、`fixed_engine/` 和 `emilia_selfplay/` 三份旧副本；需要追溯时读取 Git 历史，不要恢复为开发入口。`reports/**/source/` 是不可变的实验取证快照，不作为运行入口。
- 根目录 `python/`、`models/`、`plugin/` 仍是历史桥接材料，当前开发和新训练使用 `trainer/` 下的主项目代码。删除说明见 `LEGACY_REMOVAL.md`。
- 本次用户授权完成主项目入库与路径统一。后续代码与实验按本仓库分支流程提交，数据集、游戏本体、缓存及单文件大小限制继续适用。
- 迁移验证和恢复位置见 `MIGRATION.md`；早期事故记录见 `RECOVERY.md`。

## 仓库

- 根目录：本文件所在目录（`D:\Weiss Schwarz CH-0.6\trainer`），**不是**上一级
- 分支 `main`，远程 `origin = https://github.com/jiuxia997-lab/ws-ai.git`（私有）
- 提交身份已配好：`jiuxia997-lab <jiuxia997@gmail.com>`
- git 可执行文件：`C:\Program Files\Git\cmd\git.exe`（PATH 里没有时用全路径）

## 硬性禁止

1. **不要**在上一级 `D:\Weiss Schwarz CH-0.6` 运行任何 git 命令——那里的 `.git` 是别人仓库
   （`gitcode.com/WS-CN/WS-CN-CARDDATA`）的 clone，误提交会污染它。
2. **不要** `git init`、不要改 `origin`、不要 `push --force`、不要直接 push 到 `main`。
3. **不要**提交 `data/`（556MB 数据集，可重新生成）、`plugin/bin|obj/`、`__pycache__/`、
   游戏本体、`train_client*/`、`.tools/`。这些已在 `.gitignore` 里。
4. 单个文件超过 50MB 先问人类。
5. **不要** `commit --amend`、`rebase`、`reset` 已有提交，尤其 `autosave:` 开头的。
   要撤掉某个文件就新开提交：`git rm <file>`（或 `git rm --cached <file>`）再 `commit`。
   原因：自动存档随时会 push，重写历史会让本地与 origin 分叉，push 直接被拒。

## 每次任务的标准流程

```powershell
git pull --rebase
git switch -c feat/<简短描述>
# ...改代码...
python -B -X utf8 trainer\sim\test_engine.py --game-root "D:\CyberWS CH-0.7"
git add -A
git commit -m "<一句话说明改了什么>"
git push -u origin HEAD
```

最后一步 push 完，提醒人类去 GitHub 开 PR（AI 不要自己合并 main）。

## PR 合并之后的收尾

人类说「PR 已合并」时，立刻执行，不要追问：

```powershell
git switch main
git pull --ff-only
git branch -d feat/<刚合并的分支>   # 删不掉就跳过，不报错
```

然后从最新 `main` 开新分支做下一个任务。**不要**重新提交已经合并进 main 的内容，
也**不要**给已合并的分支再开一个 PR（squash 合并后必然冲突）。

## 自动存档

用户于 2026-12-10 明确选择关闭 **WS-AI autosave**，计划任务已经禁用并停止。不要擅自重新启用或手动运行旧自动提交脚本。

- AI 完成修改与验证后执行正式 `commit + push`，用户在网页创建、合并 PR。
- 额度用尽不删除已保存的文件；提交前的修改仍在工作区，继续工作时先检查状态。
- 历史 `autosave:` 提交继续保留，不重写。本机 `archive/local-main-autosave-20261210` 保留了错误发生在 main 的一次性能文件存档，未推送远程。
- 临时日志和草稿仍放 `D:\temp`，避免误提交。
- 若本地 main 与 origin/main 分叉，先保留本地分支并查明原因，不能盲目 rebase、reset 或强推。
- 想删文件但删除操作被审批策略拦下，把文件名交给人类删，不要绕过。

## 项目结构

| 目录 | 内容 |
|---|---|
| `trainer/sim/` | 当前唯一开发的无头规则引擎、训练器与回放工具 |
| `trainer/python/` | 当前主项目特征代码与桥接接口 |
| `trainer/models/` | 主项目权重，需按匹配规则和版本评测 |
| `reports/`、`decks/` | 主项目实验报告、冻结源码和牌组 |
| `reports/**/source/` | 冻结实验源码，供复现与哈希核验，禁止在其上开发 |
| `python/` | bridge（`bridge_server.py`）、BC 训练（`train_bc.py`）、策略（`policy.py`）、奖励（`reward.py`） |
| `plugin/` | BepInEx C# 插件源码（`Plugin.cs` `RemoteAI.cs` `Bridge.cs`），构建产物不入库 |
| `models/` | 旧桥接实验的权重，历史参考；使用前需确认接口并重新评测 |
| `data/` | 数据集和对局日志，**不入库**，由采集及评测脚本生成 |

## 环境

- Python 3.11.9、torch 2.15.0+cpu、numpy；`python -X utf8` 运行避免中文编码问题
- 插件构建需 .NET SDK，命令见 `README.md`

## 网络

- 本机访问 GitHub 必须走 VPN 客户端 **SuyunCore** 的本地代理 `http://127.0.0.1:7890`。
  仓库已配 `http.proxy`，`fetch/push` 自动经它，无需额外设置。
- 直连 `github.com` 会被解析到 `20.205.243.166`（该 IP 连不通），**不要**删掉这条代理配置，
  也不要改成直连。
- VPN 没开时 push 会失败（`Could not connect to server` / `Recv failure`）：本地 commit 不会丢，
  日志里留一行 `push failed`，重连后下一次自动存档会补推。
- 凭据由 Git Credential Manager 保管（`C:/Program Files/Git/etc/gitconfig` 的
  `credential.helper=manager`），不需要每次输入密码。

## 背景

项目归属与恢复审查见 `RECOVERY.md`、`REVIEW-fixed_engine.md` 和 `LEGACY_REMOVAL.md`。旧 `emilia_selfplay/SNAPSHOT.md`、`sim/ENGINE_REPORT.md` 可从清理前提交 `1038002` 读取。
`DEV_DOC.md` 和根目录的长期计划保留历史信息，其中的旧引擎路径不能作为当前开发入口。
实际执行以 `trainer/` 中的代码、`reports/` 中的报告和用户确认的同局面对照验收为准。

当前主项目 `trainer/python/bridge_server.py` 的 `collect/echo` 可用；模型、启发式、RL 模式缺少配套模块，启动时会明确拒绝。不能通过导入根目录历史 `python/` 来冒充 Arena 模型原生适配。完整原生回放与对 V6 验收仍未完成。启动检查见 `trainer/sim/test_startup.py` 和 `reports/migration-audit-2026-12-10/README.md`。

用户要求：发现任何类型的错误时，优先查明公共机制并修复同类问题，用多个场景验证；只有确有单卡特殊规则证据时才采用单卡处理，不能只针对首个卡号绕开分歧。

续训与风险检查见 `reports/deep-risk-audit-2026-12-10/README.md` 和 `trainer/sim/test_deep_risks.py`。新训练不能覆盖已有输出；`--resume` 核对源码、效果元数据、训练配置及保存边界，缺失时使用 `--init` 新实验。输出锁需先确认所属进程，不自动清除。执行保护导致的截断不能报成正常胜负。多个界面共用本工作区时，在修改、提交和切换分支前重新核验当前分支与工作区状态。
