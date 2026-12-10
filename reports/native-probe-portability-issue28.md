# Issue #28 · 本机原生探针与基线复现

测试日期 2026-12-10。主线基线 `9d6ace9afdc81b81d0d7eb42b9c3659b9068ffba`。在 `feat/native-probe-portability` 上执行。任务和验收见 [Issue #28](https://github.com/jiuxia997-lab/ws-ai/issues/28)，历史对照见 [第二阶段报告](../第二阶段_原生强化学习环境与训练闭环验证报告.md)。

## 范围及复现环境

- Windows 11、Unity 2020.3.48f1c1 Mono，两个批次均记录到 NullGfxDevice。沿用 Python 3.12.16、PyTorch 2.15.0+cpu 和 NumPy 2.4.6 的隔离依赖。使用现有协议 v1、动作编码 v2、权重格式 v3。
- 独立复制已核验本机 CH-0.7 的 Unity 可执行文件、数据、Mono 运行时及 BepInEx 核心和引导文件。安装交接包定版训练插件。原客户端关键程序集、主程序、引导配置与加载器前后复核一致。
- 探针用显式 `IsolationRoot` 和 `SourceClient`，规范化本地绝对路径，要求隔离根与原机路径树分离，客户端与每次新输出分别为隔离根的直接子目录。拒绝目录联接及重解析点、非法路径、重复输出、无效牌表或端口冲突参数，保留程序集校验、排它锁、日志归档和超时。插件和模型权重使用传入的可信 SHA256 核验，权重沿用 `weights_only=True`。隔离副本未带入其他插件。
- BepInEx/Harmony 来自用户提供的现有运行环境，记录了本机哈希，交接资料未给出可比较哈希。训练插件来自交接包，匹配最终实验哈希，本轮复用该二进制。
- bd2 对 tuizi，双 V6 一局、P1 协议夹具对 P2 V6 一局，沿用探针游戏配置与 24 倍速。本机单局预算 95 秒。配置原始哈希因局数和端口不同而变化。牌表字节哈希差异由 Git 检出后的 CRLF 引起，转为 LF 后与交接牌表哈希完全一致。

| 文件 | 使用的 SHA256 |
|---|---|
| 客户端 Assembly-CSharp.dll | `ad39bf8ea8c4c05fae8708b22f35247b1c741e77076945f9fa0db7a1276f6bd7` |
| WsTrainPlugin.dll | `b1b4dd1b1a439e8fd2e0230d0dfe0b77d07bac453f5fe2c884c9509da0ad8aaf` |
| protocol-fixture.pt | `5a21f5b91dd51a87a9e983ef2be179e5666b54b4350cb7bb859878867d1cdb74` |
| BepInEx.dll | `c65b42034bc8ffb9f0b336e416dc3884e3f99fc5a5a89eb1f2ff7868412322cd` |
| 0Harmony.dll | `1a21cc03424fc82c3dd1346905d16494536b9595ae4162228d99fb7c285c1031` |
| bd2.txt，CRLF | `7933de3eb4be647688b3ace8d352a002e1e63848b42562f6a22ec18006f9d18c` |
| tuizi.txt，CRLF | `d5553e7a733a7d43b0cb29169403af8fae5dda188e1b58030f28975bee92afe2` |
| 双 V6 配置 | `a80d8956e148a1c5102632d0690fb8819d109b8782ac6812dd7e7914c99e2727` |
| 模型席配置 | `2f9ddee77e6df833a9be8507ebef6fda22e3263fca4a6392bb9d8096c91399b2` |

## 实测结果

| 本机检查 | 通过 | 失败 | 跳过 |
|---|---:|---:|---:|
| Python unittest | 49 | 0 | 0 |
| CH-0.7 引擎回归 | 67 | 0 | 0 |
| PowerShell 路径验证 | 13 | 0 | 0 |

| 原生批次 | 正常终局 / 请求 | 截断 | 胜方 | 墙钟 |
|---|---:|---:|---|---:|
| 双 V6 | 1/1 | 0 | P2 | 31.05 秒 |
| P1 模型对 P2 V6 | 1/1 | 0 | P2 | 22.73 秒 |

模型席 44 条决策请求、44 条已验证执行回执。审计状态为 `verified_mixed`，其中模型 36、强制 8；离线 shadow 通过 44/44。该席位另有 37 次显式教师回退，因此可见的模型席事件分母为 81。回退占 37/81，主要为目标选择 9 次、发动效果 6 次、放置格 4 次、是非选择 4 次。3 次主阶段回退标记为 `teacher_unrepresented_native_action`，日志没有充分证据确定三次都属于 ACT。审计保留 36 条模型动作记录，未出现预测错误、审计失败或截断。原生 `GAME_END` 的旧 `decisions` 字段为 0，以上计数来自协议轨迹与回执。

NullGfx 日志出现 Shader 不支持提示，两局均终局。模型服 stderr 留下一段不完整的 socket 请求异常栈，缺少最终异常类型，原因待核查。本次预测没有错误记录，44 条回执全部可核对；如后续复现，保留完整关闭日志定位。两局仅验证单机链路。双引擎独立候选一致性和策略强度仍待验证。

## 复现命令与本地证据

在仓库根目录执行。先赋值 `$Python`（已配依赖）、`$SourceClient`（本机原件）、`$IsolationRoot`（已建隔离根）、`$Client`（根目录下已复制的子目录）、`$Plugin` 与 `$Checkpoint`（已核实的交接文件）。输出目录必须是隔离根下的新目录。原始对局、stderr、审计样本等保存在本机隔离根的 `dual-v6/` 与 `model-seat1/`，不入库。单元测试使用进程内路径覆盖，日志留本地。

```powershell
.\tools\Test-NativeProbePaths.ps1
& $Python -B -X utf8 -c "import sys,unittest,test_recovery,test_deep_risks;from pathlib import Path;test_recovery.GAME_ROOT=test_deep_risks.GAME_ROOT=Path(sys.argv[2]);suite=unittest.defaultTestLoader.discover(sys.argv[1],pattern='test_*.py');sys.exit(not unittest.TextTestRunner().run(suite).wasSuccessful())" trainer/sim $SourceClient
& $Python -B -X utf8 trainer/sim/test_engine.py --game-root $SourceClient

$pluginHash = 'b1b4dd1b1a439e8fd2e0230d0dfe0b77d07bac453f5fe2c884c9509da0ad8aaf'
$weightHash = '5a21f5b91dd51a87a9e983ef2be179e5666b54b4350cb7bb859878867d1cdb74'
$common = @{
    IsolationRoot = $IsolationRoot; SourceClient = $SourceClient; Client = $Client
    Plugin = $Plugin; PluginSha256 = $pluginHash; Python = $Python; Games = 1; TimeoutSeconds = 95
}
.\tools\Run-NativeArenaProbe.ps1 @common -Output "$IsolationRoot\dual-v6" -Seat 0 -Port 18350 -NetworkPort 18351
.\tools\Run-NativeArenaProbe.ps1 @common -Output "$IsolationRoot\model-seat1" -Seat 1 -Port 18352 -NetworkPort 18353 -Checkpoint $Checkpoint -CheckpointSha256 $weightHash
$d = "$IsolationRoot\model-seat1"
& $Python -B -X utf8 trainer/sim/native_arena.py audit --trace "$d\native_policy.jsonl" --predictions "$d\predictions.jsonl" --output "$d\audit.json"
& $Python -B -X utf8 trainer/sim/native_arena.py shadow --trace "$d\native_policy.jsonl" --predictions "$d\predictions.jsonl" --checkpoint $Checkpoint --output "$d\shadow.json"
```

运行单元测试的一行需先在当前进程把 `trainer/sim` 和隔离依赖加入 `PYTHONPATH`。后续可在新的授权任务中使用该隔离客户端开展 ACT 身份采样。Issue #28 到本机基线与探针验证为止。
