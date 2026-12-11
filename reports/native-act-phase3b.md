# Issue #29 阶段 3B · 原生 ACT 费用、效果与回执

基线 `cb574da9899c51bc12cb5e4b6a219146a08c090c`。实现断点 [`24e7d0d`](https://github.com/jiuxia997-lab/ws-ai/commit/24e7d0d294e32fd7d4b867cc0c9e5652ad9f9d15)。本阶段仍待独立验收。

## 实现

- 复用 3A 的能力快照、预检与真实 `Player.UseAct` 入口。执行时从传入原生入口的卡实例、效果对象、当前槽位和运行时序号重新构造身份，再与请求对照。费用和效果使用调用级上下文，濒临完成的旧迭代器不会接管新决策。
- 对冻结 CH-0.7 的原生迭代器核对 IL SHA256 与关键指令。支付证据包含实际库存差、横置和送区计数及原生费用提交点。效果证据包含实际选择的对局内不透明令牌、已观察动作以及解释器正常退出。还需观察触发队列结束、子迭代器清理，才可写独立回执。
- 执行前拒绝、合法拒付、正常结算、部分支付后失败、证据缺失分别记录。仅结算或明确拒付后，且仍为同一对局的当前主阶段，才重新枚举候选。异常只保留诊断并停止这次主阶段执行。已发生的费用不会补扣，原调用不会重新发送。
- 实验默认关闭。原生协议、动作编码及既有权重版本沿用原版。实验标志和定向选择在日志中独立记录，Audit 对整局排除训练。结算回执只是实验执行证据。

## 原生实测

最终构建 DLL SHA256 为 `e765e86b12346d169bdece9cff086b8ac2ce3566d2d71c48bbc473e20b846f15`。使用冻结 CH-0.7、bd2 对 tuizi、席位 1 和既有协议夹具权重。定向场景使用真实牌和原生移动入口准备盘面。定向选择来自实帧合法候选，支付、效果和回执均由游戏路径产生。ordinal 1 的可选回答在定向场景明确脚本化，其余合法性和支付仍由游戏处理。

| 场景 | 费用、效果与下一决策 | 整局结果 |
| --- | --- | --- |
| 默认基线 | 35 个决策全部通过 Shadow，26 条样本在带原权重的审计中通过资格检查 | 1/1 正常终局 |
| BRD ordinal 1，接受 | 内嵌费用支付 1 库存、自送休息室 1。记录 1 个选中牌令牌，未观察到该目标的入场移动或槽位选择。费用、解释器、队列均有结束证据。独立回执后原席位在同回合再次枚举主阶段 | 11 个决策，65 秒上限截断，0 条训练样本 |
| BRD ordinal 1，拒付 | 原生可选费用回答为否，0 库存、0 自送，未执行内嵌支付。独立拒付回执后继续同一主阶段 | 8 个决策，65 秒上限截断，0 条训练样本 |
| BRD ordinal 2 | 支付 1 库存并横置自身，观测到 7 次效果区间的移动。没有记录目标选择请求。独立回执后继续同一主阶段 | 11 个决策，65 秒上限截断，0 条训练样本 |

三条回执均逐条核对了实际候选下标、完整能力身份、费用数据与同回合下一主阶段请求。上一轮中断前另留下 ordinal 1 的相同支付和继续证据，未将该中断局算作终局。早期尝试在取得这些证据前有超时。

另作两组未定向对照。只开 `ActEnumerate` 的一局在约 24 秒正常终局，共 48 决策。开启结算观测、未布置定向盘面的对照在约 65 秒截断，共 7 决策，**没有进入实验 UseAct**。因此已观察到的整局风险并不只出现在 ACT 已发动之后。无证据确定超时根因，需继续用固定起手和最小观测补丁做对照。3B 的独立验收应保留整局回归缺口。

实际授予撤销、已枚举候选的原生次数耗尽、实盘强制部分扣费后失败，以及 ordinal 1 目标的最终入场仍未验证。支付状态故障和证据缺失由编译 DLL 的反射夹具验证。用于替代支付、复杂费用或任意扩展能力的支付路径可能无法生成完整证据，按缺证据停止，不增加成功回执。

## 回归和复现

- Python 完整单测 98/98，正式引擎 67/67，路径测试 13/13，最终编译 DLL 的预检和结算反射断言 16/16。Release 构建 0 错误，1 条既有未使用字段告警。
- 两份旧 checkpoint 以 Arena v3 和动作编码 v2 加载，文件哈希不变。#28 的旧 v1 日志按显式兼容方式重验，44/44 帧通过 Shadow，使用原 checkpoint 时有 36 条符合审计资格。
- 实验定向选择不能算作模型推理重算。三个截断轨迹均由完整 Shadow 拒绝并报告缺终局。三条执行回执通过单独的结构、身份和主阶段继续核验，不能据此认定整局通过。

```powershell
$env:WS_GAME_ROOT = $Client
python -B -X utf8 -m unittest discover -s trainer/sim -p 'test_*.py'
python -B -X utf8 trainer/sim/test_engine.py
dotnet build trainer/plugin/WsTrainPlugin.csproj -c Release --output $Build
pwsh -NoProfile -File tools/Test-NativeProbePaths.ps1
pwsh -NoProfile -File tools/Test-NativeActPreflight.ps1 -Plugin $Plugin
```

原生启动参数沿用 [#28 隔离文档](native-probe-portability-issue28.md)。定向场景加 `-Seat 1 -Deck1 bd2 -Deck2 tuizi -Games 1 -ActProbe -ActEnumerate -ActExecuteExperiment -TimeoutSeconds 65`，分别设置 `-FixtureBrdAct 1 -FixtureBrdAnswer accept`、`-FixtureBrdAct 1 -FixtureBrdAnswer decline`、`-FixtureBrdAct 2`。原始轨迹、游戏文件及权重留在本机。
