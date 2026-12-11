# Issue #29 阶段 2.5C · 综合回归与跨电脑接续

2026-12-11。接续 [817953f](https://github.com/jiuxia997-lab/ws-ai/commit/817953ff436147bd0a05bbe4da1937ac4376f979)， 2.5C 实现断点 [fc79531](https://github.com/jiuxia997-lab/ws-ai/commit/fc795317f6580bfce80513049769b1a118164104)。执行设计和进入阶段三后的验收清单见 [阶段三设计](native-act-phase3-design.md)。

## 路径、程序和指纹

- 仓库自检通过 PATH 查找 Git，历史目录联接检查可通过参数启用。单元测试、正式规则回归和插件构建从 `WS_GAME_ROOT` 取客户路径。原有可指定 CLI 路径的入口仍可覆盖；MSBuild 仍接受 `-p:GameClient`。原生启动器继续要求隔离根、原件和副本路径，并保留路径及程序集核验。
- 规则指纹元数据使用 schema 2。它覆盖牌组顺序、解析后的卡牌数据、原生 ACT 映射和 Python 绑定、Python ACT 清单、激活条件、嵌套授予和次数。源指纹包含映射源码，并将换行统一后哈希。历史 deck 签名算法保留。v1 规则指纹与新版规则不可直接比较，推理仍可读取旧权重。训练恢复仍要求同一引擎与同版本规则数据，已有文件未重写。
- 原件与隔离客户端分别加载 42,877 张卡，四牌组规则指纹一致。本轮只使用一台电脑。异路径验证与共享入口供第二台电脑独立复验。

| 项目 | SHA256 |
| --- | --- |
| 规则指纹（bd2、xingta、tuizi、airen） | `f058f18b5e57b4724f441565c9df9e0cc6adecd2cc32806f727a62f54663b4e2` |
| Python 引擎源指纹 | `6794e88f5a33c18d1e50e7fd8e769fd1bffa1be0e7d987316ddd0af0a541f4b8` |
| 原生 v2 地图 | `a231a0ceed0e3d220c9df42bbc2ce11cd16854321508cf5f9e988ed98ba13bde` |
| CH-0.7 程序集 | `ad39bf8ea8c4c05fae8708b22f35247b1c741e77076945f9fa0db7a1276f6bd7` |
| 最终插件 | `e93751a6db79cf061f963109011591601fd8350b0b959953d398cad32d52ea95` |
| 原生运行权重 protocol-fixture.pt | `5a21f5b91dd51a87a9e983ef2be179e5666b54b4350cb7bb859878867d1cdb74` |
| 旧权重 semantic-smoke.pt | `8450b744b27dbd35c7a946279500607e4bc25a972fb7b310d9a11f0f973bfce0` |

## 规则、张量和探针

- 真实张量回归调用当前 Python 主阶段和 v2 的原生投影。比对同卡多 ACT、同费用异效果的索引分量、同名不同实例的槽位分量、完整候选重排，以及旧编码逐元素等于历史宽度对应部分。v1 日志兼容显式开启，#28 历史 44/44 帧通过，有 checkpoint 时准入 36 个样本。两份旧 checkpoint 均以 Arena v3、编码 v2 加载。
- Harmony ApplyEffect 的 `__state` 隔离每次调用的快照，避免同实例重入时覆盖。移动和入场包装器隔离采样异常，在探针停用后跳过写入。创建探针帧失败会禁用本次探针并返回空结果，游戏候选流程可继续。异常日志只记类型。对最终 DLL 的隔离反射夹具以空 Player 触发建帧故障，断言异常未外传、探针禁用和 ApplyEffect 快照为调用级参数。本轮未在真实客户端刻意制造同卡重入或运行中异常。
- 合成嵌套轨迹允许内层先回执，将私有字段和诊断事件插入真实推理入口后，模型输出、正式准入结果与干净输入一致。实际原生验证同样逐局比较删除 `act_probe`、`act_apply`、`act_move` 前后的 Audit 和 Shadow 结果。原始诊断仍可能包含本局私有卡牌身份，只留本机。探针在记录未表示候选时可能多查询已可见卡的原生候选，当前自然局未观察到终局异常，未作受控随机序列下的行为等价证明。

## 自然原生回归

最终 Release DLL 跑了四局自然对局。每局双模型席位，两组对阵交换牌组顺序，使每副牌在 P1、P2 各运行一次。两席均产生模型执行回执。

| P1 | P2 | Seat | 正常终局 | 回执核验 | 准入样本 | 强制回执 | 教师回退 | 探针 ACT 候选出现次数 | 秒 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bd2 | xingta | 3（双席） | 1 | 105 | 86 | 19 | 44 | 26 | 24.02 |
| xingta | bd2 | 3（双席） | 1 | 122 | 98 | 24 | 52 | 22 | 26.01 |
| tuizi | airen | 3（双席） | 1 | 167 | 119 | 48 | 105 | 21 | 48.96 |
| airen | tuizi | 3（双席） | 1 | 165 | 117 | 48 | 90 | 6 | 45.83 |

合计 4/4 正常终局，0 截断，559/559 决策与回执通过 Audit/Shadow，420 条带原 checkpoint 的模型准入样本。每局均覆盖六类原生决策。75 次 ACT 候选是跨帧观测次数，不是执行回执。2,148 条诊断事件移除前后结果完全一致，插件无探针异常。四局桥接 stderr 均记录 Windows socket reset 10054，对局与回执仍完整。异常原因未在本轮确定。

早期 DLL 的配套单席基线另外正常终局 8/8，452 个决策通过 Shadow，344 条准入样本。此前 v2 ACT 枚举诊断记录复跑 Shadow 158/158，Audit 隔离，0 准入样本。实卡规则定向夹具和合成张量、故障测试单独计入单测或反射夹具，不计入自然对局。

## 测试与复现

Windows、Python 3.12.16、torch 2.15.0+cpu、.NET SDK 8.0.401。完整单元测试 94/94，正式规则 67/67，PowerShell 路径 13/13。仓库自检退出 1，输出四项历史牌表原始哈希与当前牌表不同、历史基线源码变化、旧指令匹配和在途工作区状态告警，冻结源码和跟踪文件安全检查通过。最终 Release 构建 0 错误，沿用一条 `RemoteAI._reflectWarned` 未使用字段警告 CS0169。

```powershell
$env:WS_GAME_ROOT = $Client
python -B -X utf8 -m unittest discover -s trainer/sim -p 'test_*.py'
python -B -X utf8 trainer/sim/test_engine.py
dotnet build trainer/plugin/WsTrainPlugin.csproj -c Release --output $Build
pwsh -NoProfile -File tools/Test-NativeProbePaths.ps1
```

从仓库根运行。客户端、副本和新输出按 [原生启动器路径说明](native-probe-portability-issue28.md) 配置。自然局用 `-Games 1 -TimeoutSeconds 75 -ActProbe`，按表设置 `-Seat`、`-Deck1`、`-Deck2`。双方并行实验使用各自独立客户端和无冲突端口。模型使用表中原 checkpoint，保持 `ActEnumerate` 默认关闭。使用 [2.5A 的 Audit/Shadow 命令](native-act-phase25a-audit.md#复现入口) 重算，按局记录请求、模型回执、强制回执、教师回退、异常和终局。运行 15 的原始证据仍未共享。

本阶段待独立验收。原生 ACT 的实际支付、效果执行与结算回执仍属 [阶段三](native-act-phase3-design.md)。本轮使用冻结权重做限量对局。
