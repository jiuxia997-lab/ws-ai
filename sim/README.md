# trainer/sim —— 无头规则引擎（B 路线）

纯 Python、无 Unity 依赖的 Weiss Schwarz 规则引擎，参考 `D:\wsgcwj\CyberWS-main\Assets\Scripts`
的官方源码逐条移植。用于：回放校验、快速自对弈、将来接 RL。

## 组成

| 文件 | 作用 |
| --- | --- |
| `cards.py` | 解析 `CardData.txt`（43146 张卡），加载 `CommonEffects.txt` 的 238 个宏并展开 |
| `state.py` | `CardInst`/`Zone`/`PlayerState`/`GameState`，`PlayerState.snapshot()` 与插件 JSON 同构 |
| `rules.py` | `Engine`：回合流程、抽牌/时计/升级/攻击/伤害/刷新/再演；`EffectRuntime` 接入 |
| `effects.py` | DSL 解释器（条件、目标、增益、检索、伤害/取消、宏等） |
| `selfplay.py` | 随机策略 driver + 卡牌守恒检查 |
| `coverage.py` | 统计卡组用到的效果命令覆盖率 |
| `test_engine.py` | 机械规则单测（5 项） |
| `encode.py` / `players.py` | 把引擎状态编码成插件 JSON；启发式/模型 driver |
| `eval_policy.py` | 引擎内快速评估 BC 模型 vs 启发式 |
| `ENGINE_REPORT.md` | 规则依据、覆盖率、验证、缺口与下一阶段 |

## 使用

```powershell
cd "D:\Weiss Schwarz CH-0.6"
python -X utf8 trainer\sim\selfplay.py        # 200 局随机自对弈
python -X utf8 trainer\sim\coverage.py        # 效果命令覆盖
python -X utf8 trainer\sim\test_engine.py     # 机械规则单测
python -X utf8 trainer\sim\eval_policy.py --games 300 --model bcv10.pt  # 模型 vs 启发式
```

## 当前边界

- 机械规则完整；效果解释器覆盖三套训练卡组 778 条效果行（100% 命令名）。
- 效果语义为“合理近似”（检索按分数取 top、Brainstorm 简化、ChooseCard 取最高攻等），
  尚未做逐事件回放校准。
- 未实现：`markers`（卡下垫卡）/合体、多段攻击（5 段以上）、部分稀有命令的精确分支。
- 自对弈速度约 10 局/秒（单核随机策略，含效果）。

## 与游戏侧的关系

游戏侧仍是当前数据源与教师来源：

- 插件 `trainer/plugin/WsTrainPlugin.dll`（RemoteAI 接管 + Harmony 钩子）
- `trainer/python/bridge_server.py`（collect / echo / model / heuristic / rl / hybrid）
- `trainer/run_parallel.ps1` 起多实例
