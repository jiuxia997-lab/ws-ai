# 主项目必要修复与重建评测基线

日期为 2026-12-10，工作目录为 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay`。

## 完成的修复

- `cards.py` 统一解析效果体后的次数元数据，支持宏展开，以及嵌套效果中 `Quick`、`Text` 与次数声明的组合。
- `rules.py` 对已支持的起动效果检查次数，并在实际支付成功后记录使用。返还沿用主项目的一次返还语义。
- `effects.py`、`state.py` 和 `rules.py` 为不同来源的持续赋予能力建立独立、可重复计算的实例。计数使用卡牌实例内编号，局面深复制后保留次数。来源离场再登场时创建新的授予实例。
- `arena.py` 增加学习者胜局、败局、有效局数与胜率，保留原有席位统计。胜率分母排除未决对局。
- 原有 `deck_fingerprint` 函数保留。新增 `effect_signature_version=1` 与递归效果指纹，包含次数、警报及嵌套 `grants`。旧检查点可加载评测，缺失或不认识的新版本元数据输出 `training_effect_matches=null`。原样续训要求新元数据匹配，旧权重通过 `--init` 开始新实验。

## 验证

| 检查 | 实际结果 |
|---|---|
| 原引擎回归 | 67 项通过，0 跳过 |
| `test_arena.py` | 4 项通过 |
| `test_level_selection.py` | 5 项通过 |
| `test_recovery.py` | 新增 7 项全部通过 |
| 版本化检查点初始化与续训 | 临时输出中完成 2 局初始化，再续训至 4 局 |

专项测试包含 `AZL/S119-044` 宏限次、起动效果实际执行后的上限、`RG/W26-081` 返还回归、`OS09/R09-020` 双来源真实卡牌、场面重算、来源离场重返、局面深复制、嵌套指纹变化与缺失指纹状态，以及未决对局的统计分母。

复现测试从项目根目录运行。

```powershell
python -B -X utf8 trainer\sim\test_engine.py --game-root "D:\CyberWS CH-0.7"
python -B -X utf8 trainer\sim\test_arena.py
python -B -X utf8 trainer\sim\test_level_selection.py
python -B -X utf8 trainer\sim\test_recovery.py --game-root "D:\CyberWS CH-0.7"
```

## 新的离线基线

评测对手为引擎启发式。使用种子 20261210，每个有序卡组组合 64 组换座种子，2 个 worker。模型直接加载原有权重，使用当前引擎执行完整对局。结果只记录此配置下的表现。

| 权重 | 卡组池 | 对局 | 胜 | 负 | 超时 | 胜率 |
|---|---|---|---|---|---|---|
| `trainer/models/emilia_arena.pt` | Emilia | 128 | 34 | 94 | 0 | 26.5625% |
| `trainer/models/ch07_four_decks_smoke.pt` | 四套 CH-0.7 牌组 | 2048 | 274 | 1774 | 0 | 13.3789% |
| `reports/ch07-final-rules-campaign-2026-12-09/models/seed-2917-games-32768.pt` | 四套 CH-0.7 牌组 | 2048 | 1058 | 990 | 0 | 51.6602% |

合计 4224 局。每局均执行卡牌守恒检查，运行时 `rule_gaps` 为空。未触发的路径仍需要专项验证。当前结果尚未通过真实游戏 V6 验收，也没有与旧引擎版本进行同种子前后对照，因此不能把这些数值解释为本次修复带来的胜率提升。

三个旧检查点缺少新效果指纹，均标为未知。前两份没有训练引擎指纹，第三份的训练引擎指纹与当前代码不一致。旧 `deck_signature` 与当前复算值也存在差异，完整值保存在 `manifest.json`，没有通过覆盖旧元数据消除差异。

当前引擎指纹为 `16eb2283e6b0538fc48f8a9b5e35ee0c77ebe30b74a56103152cce6c8900e7fc`。

## 可追溯材料

- `manifest.json` 保存完整逐卡组矩阵、输入权重 SHA256、旧新指纹、原生程序集 SHA256、种子、依赖版本、源文件 SHA256 与运行时间。
- `source/` 保存本轮实际使用的引擎、特征代码与基线脚本，`decks/` 保存每份检查点评测时使用的有序牌表。
- `changes.patch` 保存从修改前备份到本次代码的差异。
- 修改前源码备份位于 `D:\temp\emilia-main-before-fixes-20261210-085020\sim`。
- 初始化和续训的临时检查点在 `D:\temp\emilia-versioned-checkpoint-*` 下，仅供接口冒烟验证。

基线结束后重新校验了全部冻结源码哈希和三个输入权重哈希，均与记录一致。GitHub 仓库中的 `emilia_selfplay` 快照尚未同步本轮本地变更。

后续可使用 `trainer/sim/rebaseline.py` 重跑到新的输出目录。该工具要求输出目录不存在，保存完整配置和结果。权重续训通过 `arena.py --init <旧权重> --out <新权重>` 发起，旧文件由独立输出路径保护。
