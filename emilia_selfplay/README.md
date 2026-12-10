# emilia_selfplay — 另一位 AI 的 CH-0.7 自对弈工作区快照

> 2026-12-10 迁移说明：本目录继续保留历史快照。当前开发入口是仓库根目录下的 `trainer/sim/`，原 `EmiliaSelfPlay` 路径已联接到仓库根目录。以下路径和数字记录快照时的状态，迁移验证见 `../MIGRATION.md`。

## 这是什么

本目录是 **2026-12-09 从 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay` 原样复制的快照**。
原目录由另一位 AI（Codex）维护，是 CH-0.7 四牌组自对弈的主力工作区。

复制目的：让她在那边跑出来的引擎、权重和实验报告进入 GitHub 仓库，合作者能看到完整成果，
而不是只看到 `trainer/` 里那部分被搬过来的副本。

## 内容

| 路径 | 说明 |
|---|---|
| `trainer/sim/` | **她维护的引擎主目录**：`arena.py`（训练/评估）、`learn_decks.py`（多牌组训练）、`first_diff.py` / `native_replay.py`（同局面对照与回放）、`study_positions.py`、`rules.py` / `effects.py` / `cards.py` / `test_engine.py` |
| `trainer/models/` | 该工作区的检查点（含 `emilia_arena.pt`、`ch07_four_decks_smoke.pt`） |
| `decks/` | 四套 CH-0.7 牌表：`bd2` `xingta` `tuizi` `airen` |
| `reports/` | 全部实验记录：110 个 JSON、30 个 `.pt` 检查点（含 65,536 局主线权重）、JSONL 训练日志、评估输出 |
| `Run-CH07Campaign.ps1` | 主线长训脚本（多 workers、多 seed、里程碑 4096 / 16384 / 65536） |
| `Emilia自对弈说明.md` | 她自己的说明文档（牌组构成、留出评估数字、规则缺口） |

`reports/ch07-campaign-2026-12-09/` 是四牌组主线：65,536 局后留出集 241/512；
`reports/ch07-leave-one-out-2026-12-09/` 是逐牌组留一评估（含 `airen-card-ids.pt`）。

## 与 `trainer/fixed_engine/` 的关系

- `trainer/fixed_engine/` 是**本仓库维护的版本**（从她的引擎复制，测试全过，`AGENTS.md` 指定为唯一维护入口）。
- 本目录是**她的原始工作区快照**，更新更快、文件更全（例如 `arena.py`、`learn_decks.py` 只在那边有）。
- 两边同源但会分叉：做本仓库的正式改动请改 `fixed_engine/`；需要她最新规则/训练代码时从这里对照或整份同步过来。

## 怎么跑

```powershell
cd "D:\Weiss Schwarz CH-0.6\trainer\emilia_selfplay"
$game = 'D:\CyberWS CH-0.7'
python -B -X utf8 trainer\sim\test_engine.py --game-root $game
python -B -X utf8 trainer\sim\arena.py --game-root $game --evaluate reports\ch07-campaign-2026-12-09\models\seed-5921-games-65536.pt --deck airen --deck bd2 --seed 2312 --eval-pairs 8 --workers 8
```

权重以 arena 格式保存，**不能直接给实机插件用**（插件读 BC 格式，见 `trainer\export_rl.py`）；
进实机需要先写 arena → BC 的导出。
