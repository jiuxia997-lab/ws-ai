# 事故说明与复原方案（2026-12-09）

## 0. 一句话

仓库里存在 **三份引擎副本**，我把其中一份（`fixed_engine/`，我自己 fork 出来的）当成“当前唯一维护的引擎”
写进了 `AGENTS.md`，导致你和 Codex 都可能在错误的副本上工作。**主项目以你的 `EmiliaSelfPlay` 为准**，
这份文档说明我做错了什么、怎么复原、以及你明天怎么用 10 分钟自检。

---

## 1. 事实清单（可逐项核对）

| 目录 | 是什么 | 状态 |
|---|---|---|
| `sim/` | 最早的归档引擎 | 已冻结，见 `sim/FROZEN.md`，**不是主项目** |
| `fixed_engine/sim/` | 我从旧副本 fork 并改过 8 个 PR 的分支 | 我改的规则（#5–#10）只在这里，**没回灌你的主项目** |
| `emilia_selfplay/trainer/sim/` | 你目录的**快照**（2026-12-09 22:20 复制，SHA256 与源逐字节相同） | 只读参考，不会自动跟着你更新 |
| `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay` | **你的活目录，真正的主项目** | 仓库之外，仓库不追它 |

关键证据：

- `fixed_engine` 的 `engine_signature` = `349f3073…`；你训练出的模型记录 `80a70068…`；今晚复跑得到 `0b3581c8…`。
- 三份代码两两不同（`encode.py`、`state.py`、`cards.py`、`rules.py` 均有差异；`encode.py` 只有 `fixed_engine`
  做了“隐藏对手手牌”的修复）。

---

## 2. 我做错的（不辩解）

1. **定位错误**：把 `fixed_engine` 写成“当前唯一维护的引擎”，这会直接误导 Codex 和之后每一个 AI。
2. **双线开发**：我在自己的副本上改规则（PR #5–#10），而你昨天在修老引擎的 bug，两条线没有对账，
   可能重复、可能互相冲突，且我的改动没有进入你的主项目。
3. **擅自上传你的产物**：把你的整个工作目录（含 32 个 `.pt`、21.7 MB）复制进私有仓库，没有先问你是否该上传、
   是否该由你决定；而且它是快照，会随时间与你真实的目录偏离。
4. **规则与行为不一致**：我在 `AGENTS.md` 写“AI 不要直接 push main”，但仓库初始化本身是我在 main 上直接提交的。
5. **错误结论**：曾判断“代理没开、网络不通”，实际是 DNS 解析到被墙 IP，已修正并写进 `AGENTS.md`。

---

## 3. 复原方案（分三阶段，责任明确）

### 阶段 A：今晚（我已做，只动文档，不删任何代码）

- 新增本文件 `RECOVERY.md`；
- 新增 `tools/selfcheck.ps1`（你明天自检用）；
- 修改 `AGENTS.md`：加“权威声明”，把 `fixed_engine/`、`sim/` 标成历史参考，禁止在上面开发；
- **没有删除、没有改写任何引擎代码**。

### 阶段 B：明天你先跑自检，再决定（你主导）

跑完后按第 4 节的三选一：

- **B1（推荐）**：以你的目录为唯一主项目。仓库里的 `fixed_engine/` 整体移到 `archive/legacy-lead/`，
  `emilia_selfplay/trainer/` 用你的活目录覆盖（而不是保留我这份快照）。
- **B2**：保留 `fixed_engine/` 但标为只读历史，任何人不得修改。
- **B3**：`emilia_selfplay/` 不想放私有仓库 → 我删除该目录并加进 `.gitignore`（权重不公开）。

### 阶段 C：把仓库变成“你的项目的镜像 + 协作工具”

仓库只保留：你的引擎/牌表/报告 + `tools/`（git 协作脚本）+ 文档；不再有第二个“可开发引擎”。

---

## 4. 你的自检流程（10 分钟，照做即可）

### 4.1 跑脚本

```powershell
cd "D:\Weiss Schwarz CH-0.6\trainer"
powershell -ExecutionPolicy Bypass -File tools\selfcheck.ps1
```

脚本会输出并打上 `PASS` / `WARN`：

1. git 状态（HEAD、是否与 origin 同步、工作区是否干净、有哪几条分支）；
2. 三份引擎的代码指纹（文件数 + 全部 `.py` 的 SHA256 汇总）；
3. `decks/ch07/*.txt` 的 SHA256，与 `reports/ch07-final-rules-campaign-2026-12-09/manifest.json` 里的记录比对；
4. 仓库快照 `emilia_selfplay/` 与你的活目录 `D:\wsgcwj\...\EmiliaSelfPlay` 的**漂移清单**（差异文件、缺文件）；
5. 我在 `fixed_engine/` 上的提交清单（逐条可 revert）。

### 4.2 三项重点核对（其他都是附带）

| # | 核对什么 | 期望 |
|---|---|---|
| a | 四个牌表哈希 vs manifest | 4/4 一致（当前都是 `AB0B09…`/`98140F…`/`3784F3…`/`C5BC56…`） |
| b | `emilia_selfplay/trainer/sim` 与你的活目录 `trainer/sim` | 逐字节相同（若不同，以你的为准，我要重新同步） |
| c | `fixed_engine/sim/encode.py` 的“隐藏对手手牌” | 你那边若已有等价修复 → 我这份属于重复，应废弃 |

### 4.3 每个 WARN 二选一

- **接受**：在 `RECOVERY.md` 末尾补一行“WARN-编号 接受，理由：…”；
- **退回**：把条目编号发我，我按你的结论改，不辩解、不顺手改别的。

---

## 5. 回滚手册（任一条都可单独撤销）

```powershell
cd "D:\Weiss Schwarz CH-0.6\trainer"

# 撤销我某一个改动（squash 合并，一个提交即可 revert）
git revert --no-edit 8a11556   # #1  决策日志标识
git revert --no-edit 89deda2   # #4  多卡组回合次数审计
git revert --no-edit ee5f029   # #5  星塔追加效果每回合次数
git revert --no-edit a09ed5c   # #6  bd2 双事件效果每回合次数
git revert --no-edit c4686d6   # #7  通用回合次数上限
git revert --no-edit 7664d49   # #8  限次感知的卡组指纹
git revert --no-edit 170a20f   # #9  持续效果限次能力互相干扰
git revert --no-edit 9901471   # #10 多卡组评测胜负统计
git push

# 移除我上传的你的快照（若决定不公开）
git rm -r emilia_selfplay
git commit -m "移除 emilia_selfplay 快照（改由主项目目录维护）"
git push
```

> 注意：revert 会新增提交，不改写历史，自动存档不会打架。

---

## 6. 以后的规则（已写进 `AGENTS.md`）

1. **唯一主项目 = 你的 `EmiliaSelfPlay` 目录**；仓库内 `fixed_engine/`、`sim/` 仅历史参考，禁止开发。
2. 上传任何**你产出的内容**之前，先问你（包不包含权重、放不放进私有仓库）。
3. AI 不直接 push `main`；改动走 `feat/*` 分支 + PR，由你合并。
4. 两份代码不一致时，**以你的为准**，我不自行“合并”或“对齐”。

---

## 7. 本次我留下的东西（便于你审查）

- `RECOVERY.md`（本文件）
- `tools/selfcheck.ps1`（自检脚本）
- `AGENTS.md` 的“权威声明”与目录表修订
- 我此前的 8 个 PR 与全部提交记录（可用第 5 节逐条撤销）
