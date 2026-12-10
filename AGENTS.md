# AGENTS.md — 给 Codex / AI 助手的项目约定

本文件放在仓库根（`trainer\`），Codex 打开本目录时会自动读取。人类不需要每次重复交代。

## 权威声明（2026-12-09 修订，最高优先级）

- **唯一主项目是 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay`（她的目录）**。仓库里的
  `emilia_selfplay/` 只是某一天的**快照**，`fixed_engine/` 和 `sim/` 是**历史副产物**。
- **禁止在 `fixed_engine/`、`sim/` 上开发新规则**；要改引擎，改主项目目录，再由人类决定同步进仓库。
- 两份代码不一致时**以主项目为准**，AI 不得自行“合并/对齐”。
- 上传任何由主项目产出的内容（尤其模型权重、报告）前，先问人类。
- 事故记录与复原步骤见 `RECOVERY.md`；自检脚本 `tools/selfcheck.ps1`。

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
python -B -X utf8 "D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay\trainer\sim\test_engine.py" --game-root "D:\CyberWS CH-0.7"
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

Windows 计划任务 **WS-AI autosave** 每 5 分钟自动 `commit + push` 当前分支，包括未完成的改动。
所以：

- 人类不会因为会话中断丢代码，AI 不需要额外做备份动作；
- 但**别在 `main` 上留半成品**（会被自动提交并推送）；
- 看到历史里有 `autosave: <时间>` 的提交属正常，不要 `reset` 它；
- **临时/测试/草稿文件别放仓库目录**：写到 `D:\temp`，确需放仓库就加进 `trainer\.git\info\exclude`。
  否则 5 分钟内会被当成正式代码提交并推送；
- 想删文件但删除操作被审批策略拦下，把文件名交给人类删，不要绕过。

## 项目结构

| 目录 | 内容 |
|---|---|
| `emilia_selfplay/` | 主项目的**快照**（只读参考）；活的主项目在 `D:\wsgcwj\...\EmiliaSelfPlay` |
| `fixed_engine/sim/` | 历史副本（曾被我当主引擎改过 8 个 PR），**只读，禁止在其上开发** |
| `sim/` | 更早的归档引擎，仅用于追溯旧实验；见 `sim/FROZEN.md` |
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

项目归属与恢复审查见 `RECOVERY.md`、`REVIEW-fixed_engine.md` 和 `emilia_selfplay/SNAPSHOT.md`。
`DEV_DOC.md`、`sim/ENGINE_REPORT.md` 和根目录的长期计划保留历史信息，其中的旧引擎路径不能作为当前开发入口。
实际执行以主项目中的代码、报告和用户确认的同局面对照验收为准。
