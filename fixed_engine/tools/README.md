# 决策日志比较

`compare_decisions.py` 接受两份已对齐的 JSONL 决策序列。每行可直接是请求对象，也可以是包含 `req` 的对象。它比较决策类型、座位、数量、公开区域数量、站位及候选卡牌的编号和位置，并报告首个差异或缺失字段。候选卡牌按多重集合比较，重复卡牌会分别计数。

```powershell
python -X utf8 fixed_engine\tools\compare_decisions.py data\game.jsonl data\engine.jsonl --game-id 10 --engine-game-id 10
```

工具按顺序逐条比较，不会自动重建游戏状态、同步随机事件或重放玩家的动作。两份日志必须来自已确认处于相同状态的决策序列。`match` 只代表已比较字段一致，不能证明全部规则一致。`incomplete` 表示有必要字段缺失，`length_mismatch` 表示两条序列长度不同。

带对局编号的筛选要求文件中的每条请求都有 `g`。旧日志中部分决策缺少该字段，筛选会报错并指出行号，需重新采集完整日志。`g` 只在单个游戏客户端进程中标识对局，不同客户端生成的日志应分别处理。

可以生成一场固定种子的引擎随机对局日志，用于调试工具。`--out` 必须指定不存在的文件，避免覆盖已有日志。

```powershell
python -X utf8 fixed_engine\tools\trace_game.py --game-root "D:\CyberWS CH-0.7" --deck-a bd2 --deck-b airen --seed 194 --out data\engine_trace.jsonl
```

随机生成的对局通常与游戏日志的初始牌序和行为不同，直接比较时的首个差异不能作为规则错误证据。实现可控初始状态、随机事件和游戏动作回放后，才能进行对齐后的游戏对照。

## 四套牌组的规则审计

以下命令分别运行各牌组的启发式镜像对局，记录对局中触发的规则缺口，并静态列出使用回合次数限制相关命令的卡牌。

```powershell
python -X utf8 fixed_engine\tools\audit_decks.py --game-root "D:\CyberWS CH-0.7" --deck bd2 --deck xingta --deck tuizi --deck airen --pairs 8 --seed 314159
```

静态清单表示卡牌包含这些命令，具体实现情况需要逐卡核对。运行时计数只覆盖实际执行到的效果，未出现缺口不能证明卡牌已完整实现。每个种子交换两个席位，输出局数和超时数可用于复现。
