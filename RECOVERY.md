# 事故说明与复原方案（2026-12-09）

> 后续清理：用户于 2026-12-10 明确要求只保留唯一引擎，取代本文旧 B2 决定；`sim/`、`fixed_engine/`、`emilia_selfplay/` 已移除，具体恢复位置见 `LEGACY_REMOVAL.md`。以下三副本审查属于历史记录。

> 2026-12-10 后续处理：本文保留事故发生时的事实与审查历史。主项目现在直接位于本仓库根目录下的 `trainer/`、`reports/` 和 `decks/`，原主项目路径已成为仓库根目录的目录联接。以下“仓库之外”“等待同步”等描述对应迁移前状态，当前路径与恢复方法见 `MIGRATION.md`。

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

### 1.1 代码指纹（`tools/selfcheck.ps1` 第 2 段输出）

| 目录 | 文件数 | 指纹（`.py` 汇总 SHA256 前 16 位） |
|---|---|---|
| `sim/` | 16 | `2c2cc70159458b07`（2026-12-10 08:36 本机复算） |
| `fixed_engine/sim/` | 12 | `987d89a6c92cbe8a` |
| `emilia_selfplay/trainer/sim/` | 21 | `550f97def26371f0` |
| 主项目 `EmiliaSelfPlay/trainer/sim` | 21 | `550f97def26371f0`（与快照一致） |

**已知差异（未解决，记录在案）**：2026-12-10 你运行自检得到旧 `sim` 指纹 `8c16b819…`，我在本机同一脚本
反复运行为 `2c2cc701…`，两者不一致。`sim/` 下 16 个 `.py` 的 mtime 均为 2026-12-08，之后未变。
可能原因是那段时间脚本正被反复修改（22:44–22:46），或运行环境/版本不同。**以当前脚本在本机同一次运行的结果为准**，
复现方法：`powershell -ExecutionPolicy Bypass -File tools\selfcheck.ps1`，第 2 段会打印目录、文件数、指纹。

---

## 2. 我做错的（不辩解）

1. **定位错误**：把 `fixed_engine` 写成“当前唯一维护的引擎”，这会直接误导 Codex 和之后每一个 AI。
2. **双线开发**：我在自己的副本上改规则（PR #5–#10），而你昨天在修老引擎的 bug，两条线没有对账，
   可能重复、可能互相冲突，且我的改动没有进入你的主项目。
3. **擅自上传你的产物**：把你的整个工作目录（含 32 个 `.pt`、21.7 MB）复制进私有仓库，没有先问你是否该上传、
   是否该由你决定；而且它是快照，会随时间与你真实的目录偏离。
4. **规则与行为不一致**：我在 `AGENTS.md` 写“AI 不要直接 push main”，但仓库初始化本身是我在 main 上直接提交的。
5. **错误结论**：曾判断“代理没开、网络不通”，实际是 DNS 解析到被墙 IP，已修正并写进 `AGENTS.md`。
6. **没先对账就重复搭工具**（2026-12-10 你指出）：主项目早在 12-09 就有 `trainer/sim/first_diff.py`（316 行）
   和 `trainer/sim/native_replay.py`（297 行），并有 `reports/ch07-native-replay-smoke.json`（5 局、885 次原生决策、
   匹配前缀 123 次决策、完整回放 0 局）。我没查这些就另起炉灶，白做一轮。
7. **结论超出适用范围**（2026-12-10 你指出）：我曾用“9.8% 覆盖率”描述主项目，那是**旧 BC 桥接路径那一次实验**的数字，
   不能代表主项目整体；`public_snapshot()` / `observe()`（`trainer/sim/arena.py:79` 起）只能证明 Arena 走的是另一条观测路径，
   **不能单独证明当前模型接管比例**。当前覆盖率需按实际决策日志重新统计，统计口径与结果待补。

---

## 3. 复原方案（分三阶段，责任明确）

### 阶段 A：今晚（我已做，只动文档，不删任何代码）

- 新增本文件 `RECOVERY.md`；
- 新增 `tools/selfcheck.ps1`（你明天自检用）；
- 修改 `AGENTS.md`：加“权威声明”，把 `fixed_engine/`、`sim/` 标成历史参考，禁止在上面开发；
- **没有删除、没有改写任何引擎代码**。

### 阶段 B：明天你先跑自检，再决定（你主导）

跑完后按第 4 节的三选一：

- **B1**：以你的目录为唯一主项目。仓库里的 `fixed_engine/` 整体移到 `archive/legacy-lead/`，
  `emilia_selfplay/trainer/` 用你的活目录覆盖（而不是保留我这份快照）。
- **B2**：保留 `fixed_engine/` 但标为只读历史，任何人不得修改。
- **B3**：`emilia_selfplay/` 不想放私有仓库 → 我删除该目录并加进 `.gitignore`（权重不公开）。

**你的决定（2026-12-10 08:35，已采纳）**：

- 问题 1：**确认**主项目为 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay`。
- 问题 2：**选 B2**——暂时保留 `fixed_engine/` 并标为只读历史；先逐项做差异审查，保留追溯我昨天改动的路径。
- 问题 3：**保留**仓库里的 `emilia_selfplay/` 快照，但必须标明快照日期、来源、校验范围；后续同步走明确提交。

因此阶段 C 的执行顺序调整为：**先逐项审查 `fixed_engine` 的 8 个改动 → 决定每个改动是否回灌主项目 →
再决定是否归档**。审查完成前，`fixed_engine/` 一律只读。

### 阶段 C：把仓库变成“你的项目的镜像 + 协作工具”

仓库只保留：你的引擎/牌表/报告 + `tools/`（git 协作脚本）+ 文档；不再有第二个“可开发引擎”。

---

## 4. 你的自检流程（10 分钟，照做即可）

### 4.1 跑脚本

```powershell
cd "D:\Weiss Schwarz CH-0.6\trainer"
powershell -ExecutionPolicy Bypass -File tools\selfcheck.ps1
```

脚本会输出并打上 `PASS` / `WARN`，共 6 段：

1. git 状态（HEAD、是否与 origin 同步、工作区是否干净、有哪几条分支）；
2. 三份引擎的代码指纹（文件数 + 全部 `.py` 的 SHA256 汇总）；
3. `decks/ch07/*.txt` 的 SHA256，与 `reports/ch07-final-rules-campaign-2026-12-09/manifest.json` 里的记录比对；
4. 仓库快照 `emilia_selfplay/` 与你的活目录 `D:\wsgcwj\...\EmiliaSelfPlay` 的**漂移清单**（差异文件、缺文件）；
5. 我在 `fixed_engine/` 上的提交清单（逐条可 revert）；
6. `AGENTS.md` 是否已包含权威声明、是否写明禁止在 `fixed_engine` 上开发。

### 4.2 三项重点核对（其他都是附带）

| # | 核对什么 | 期望 |
|---|---|---|
| a | 四个牌表哈希 vs manifest | 4/4 一致（当前都是 `AB0B09…`/`98140F…`/`3784F3…`/`C5BC56…`） |
| b | `emilia_selfplay/trainer/sim` 与你的活目录 `trainer/sim` | **在该范围内**逐字节相同：已排除 `__pycache__/`、`*.pyc`、`*.pstats`、`*.log`、`README.md`；当前 379 vs 379，差异 0（若不一致，以你的为准，我重新同步） |
| c | `fixed_engine/sim/encode.py` 的“隐藏对手手牌” | 你那边若已有等价修复 → 我这份属于重复，应废弃 |

### 4.3 每个 WARN 二选一

- **接受**：在 `RECOVERY.md` 末尾补一行“WARN-编号 接受，理由：…”；
- **退回**：把条目编号发我，我按你的结论改，不辩解、不顺手改别的。

---

### 4.4 主项目已经有的东西（2026-12-10 核对，避免重复搭）

| 已有 | 位置 | 状态 |
|---|---|---|
| 首差分析 | `trainer/sim/first_diff.py`（316 行，12-09 13:35） | 可用 |
| 原生回放 | `trainer/sim/native_replay.py`（297 行，12-09 19:14） | 可用 |
| 原生回放报告 | `reports/ch07-native-replay-smoke.json` | 5 局 / 885 次原生决策 / 匹配前缀 123 次 / 完整回放成功 **0** 局 |
| 公开观测接口 | `trainer/sim/arena.py:79` 的 `public_snapshot()`、`observe()` | 主项目自带，不依赖旧 BC bridge |

后续工作**从已有首差继续修复**，不新建同类工具；验收标准按人类要求：**至少 10 局完整回放**（当前 0 局）。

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
5. **先查主项目再动手**：`trainer/sim/` 下已有 `first_diff.py`、`native_replay.py` 等工具，动手前先 grep/读，
   不重复搭同类工具。
6. **结论要标适用范围**：旧 BC bridge 路径的数字（如 9.8% 覆盖率）不得当作主项目结论；主项目看 Arena 的
   `observe()` 与原生回放结果。

---

## 7. 本次我留下的东西（便于你审查）

- `RECOVERY.md`（本文件，2026-12-10 08:40 按你的 5 条修正更新）
- `tools/selfcheck.ps1`（自检脚本，6 段）
- `AGENTS.md` 的“权威声明”与目录表修订
- `emilia_selfplay/SNAPSHOT.md`（快照日期/来源/校验范围，按你的要求补）
- 我此前的 8 个 PR 与全部提交记录（可用第 5 节逐条撤销）

### 7.1 你的 5 条修正，处理结果

| 你的修正 | 处理 |
|---|---|
| 旧 `sim` 指纹 `8c16b819…` 与我给的 `2c2cc701…` 不同 | 已记录在 1.1，注明未复现原因与复现方法 |
| “379 vs 379、零差异”有检查范围 | 已改为“在排除 `__pycache__/*.pyc/*.pstats/*.log/README.md` 的范围内一致”（4.2-b） |
| 主项目已有 `first_diff.py` / `native_replay.py` 与首差报告 | 已写入 4.4，后续从首差继续，不重复搭工具 |
| 9.8% 覆盖率只代表旧 BC 路径 | 已撤回，写入第 2 节第 7 条；并限定口径：只代表那次旧 BC 实验，当前覆盖率需按实际决策日志统计 |
| `fixed_engine` 需逐项审查 | 已写入阶段 B 的“你的决定”：先审查再决定回灌或归档 |

### 7.2 本轮我没有做的事

2026-12-10 上午的核查全部是**只读**：没有移动、删除、合并任何文件，没有改 `main`，
`fixed_engine/` 与 `emilia_selfplay/` 一个字节未动。

---

## 8. 下一步分工

| 谁 | 做什么 | 依据 |
|---|---|---|
| 我 | 逐项审查 `fixed_engine` 的 8 个改动，输出“每条改动在主项目是否已存在/是否需要回灌”的清单 | B2 |
| 她 | 决定清单里每条的去留；主项目继续修首差 | B2 + 4.4 |
| 我 | 按她结论执行回灌或归档，并在 `emilia_selfplay/SNAPSHOT.md` 维护快照日期 | 阶段 C |
| 你 | 复核 PR #16 后合并 | 本轮回复 |
