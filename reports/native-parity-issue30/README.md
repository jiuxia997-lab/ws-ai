# #30 双引擎独立对照基线 · 2026-12-12

**WIP，完整验收未通过。** 从 [main e6381af23ce8e9695166ab16c26605c39e78baaa](https://github.com/jiuxia997-lab/ws-ai/commit/e6381af23ce8e9695166ab16c26605c39e78baaa) 接续。[采集版 f8561d4](https://github.com/jiuxia997-lab/ws-ai/commit/f8561d44cb9170fbdba5b24ebd4f52cd3666d137) 跑 12 局，[对照版 1e16eb362843036463545434960b8d41d6959af0](https://github.com/jiuxia997-lab/ws-ai/commit/1e16eb362843036463545434960b8d41d6959af0) 增补 ScryQuestion 观测再跑 2 局。全部日志用对照版 Python 解析。[逐局摘要和指纹](summary.json) 仅含汇总，不上传原始日志或隐私状态。旧回放分支 [6edf954](https://github.com/jiuxia997-lab/ws-ai/commit/6edf954df8ee7001d8f5db4a676982fdea15a206) 提交者 jiuxia997-lab，主线已包含库存、时计推断及后续复合出牌处理。未改旧分支。

## 证据边界

仅声明 **main_action 前缀对照**。V6 对 V6 自然局，四副牌两席位，单客户端串行，未接模型、未使用夹具、未训练。模型回退率无分母。14 局均有 winner、正常终局统计，0 截断。原始日志按文件哈希和去除会话元信息的事件内容去重。原生状态用于校验和记录初始牌序及洗牌，Python 从两副牌的初始实例逐步运行，不复制后续原生候选或局面。完整库存比较属于私有审计，编码仅使用席位可见数据。

- [ReplayTrace](../../trainer/plugin/ReplayTrace.cs) 记录 V6 选择前的原生 GetActionList 菜单、独立卡牌特征、公开信息和实例键。用 Unity 对象 UID 贯穿对局，每帧绑定可能变化的 cardInstanceID。旧日志的单卡 ACT 摘要不承担多能力身份验证。
- [独立对照](../../trainer/sim/native_parity.py) 复用 [Tape](../../trainer/sim/native_replay.py) 和正式 Engine，显式启用舞台移动。两侧各自生成输入，分别由 native_arena.project 和 arena.observe 调用共享 v2 编码器。检查实例、来源、槽位、目标位、能力、原始卡号、顺序映射、状态和候选张量。Mask 比较覆盖稠密合法前缀和一列填充，未实测模型批处理。重排按语义索引还原。重名实例按 UID 区分。两端共用编码器的共同错误仍需外部规则证据发现。
- 执行证据要求选择唯一、下一实际可比较边界完整状态相同，另查角色入场、换位两端卡堆或离开主阶段。仅证明到该边界。嵌套费用、ACT 和事件结算不从快照推断成功。每条轨迹遇首差停止。遇不可映射能力不删除候选凑齐，不调用教师重试。
- 独立对照与旧回放分别从初始局面开始。旧回放可处理部分无法构建新菜单的阶段，前缀不可计入独立帧。原有 1094 条同源 Shadow 不计入。

## 实测结果

| 批次 | 原生局 | 主阶段菜单记录 / 全部 | 实际检查的菜单 | 严格对齐帧 | 对齐候选（含移动） | 执行有证据 | 旧回放匹配决策 / 总数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 初批 | 12 | 558/586 | 54 | 46 | 838（172） | 45 | 240/2225 |
| 看牌采集复测 | 2 | 78/78 | 12 | 12 | 238（56） | 12 | 30/299 |
| 合计 | 14 | 636/664 | 66 | 58 | 1076（228） | 57 | 270/2524 |

664 帧中 598 帧在本局首差后，未对照。到达的 66 帧有 8 帧未通过，58 帧通过，其中 1 次出牌缺后继证据。未出现依赖推断的合格独立帧或自然重排。57 次严格执行含 38 次角色出牌、19 次结束主阶段。自然日志记录了 115 次移动意图，**严格换位执行 0 次**。未观察到 V6 自主 ACT 和事件出牌，不能据此推断二者一致。原始卡号检查前曾在第 2 号局观察到一次换位，最终因更早的卡号差异排除。候选覆盖仅指前缀，未知后缀不作通过率外推。

| 牌组 | 第一席执行 | 第二席执行 |
|---|---:|---:|
| bd2 | 4 | 8 |
| xingta | 6 | 6 |
| tuizi | 10 | 8 |
| airen | 7 | 8 |

两条命令均返回 1。独立对照 14 局均有首差。旧回放严格完整 0/14，含推断完整 0/14，其中第 3 号局有一次未记录返场拒绝推断。两种结果均未达到完整回放要求。

## 可复核差异和修复

1. 第 0 号局事件 8，STS/W140-071 看三取一后原生休息室末两张为 085、004，Python 为 004、085。核对 CyberWS 源码 a65d117 的 DeckCard_EffectResolution.cs，PutTheRestIntoTheWaitingRoom 从暂存区顶逐张移出。修复剩余牌顺序，保留原有库存顺序检查，首差推进至 13。
2. 第 2 号局事件 36，OSK/S107-070 从右列横置回手，原生候选直立，Python 保留旧姿态，张量列 14、16 不同。回手时复位，舞台内移动保留姿态。此反例来自加入严格卡号检查之前的诊断，仅用作回归。第 5、8 号局的可选空搜索由 Python 自主计算空池，再按来源、席位、状态、可选性和空答案核验，作为边界单列。
3. 原生 Scry 路径直接调用 AIVersion6.ScryQuestion，绕过普通 yes/no 观测。补充只读钩子和牌顶实例核对。scry-10 的事件 14、95 均记录 False，独立前缀仅到 20，第二次不计通过。未向旧日志补写答案。
4. ACT 规则文本进入递归语义指纹和效果元数据，按冻结卡库重新核对 15 个登记能力及 8 项双端绑定。效果签名版本 2 → 3，旧签名不能直接续训。协议、动作编码 v2、权重格式 v3、模型和历史权重未改。仅改卡文即可使旧绑定失效。
5. 最终首差分布为 2 局缺菜单或不支持，3 局 ACT 无映射，3 局原始卡号差异，1 局疑似看牌采集缺口，5 局其他事件或规则未定。SFN/S108-T13r 经 CardDB.get 回退为 SFN/S108-T13，数值相等仍可能影响词表。先核对印刷变体、原生效果及模型词表，再决定映射策略。不可全局截尾。其他优先项为记录缺菜单原因、核对触发与费用询问序列、获取严格换位实证。未证实的随机或规则原因保持未定。

## 复现和门槛

在已配置的 CH-0.7 隔离环境使用以下入口。每次原生运行指定独立输出、冻结程序集和插件哈希、不同空闲端口。两次分析各用新的私有输出文件。按 summary.json 牌组顺序复跑只能产生新自然样本，精确复验依赖原机私有日志。

```powershell
dotnet build trainer/plugin -c Release --no-restore -o $build
& ./tools/Run-NativeArenaProbe.ps1 @probe -Seat 0 -Games 1 -RecordReplay -ActEnumerate -Deck1 $a -Deck2 $b
# $tapes 为重复的 --tape 和对应的私有 native_replay.jsonl 路径
& $py -B -X utf8 trainer/sim/native_parity.py --game-root $g @tapes --output $parity
& $py -B -X utf8 trainer/sim/native_replay.py --game-root $g @tapes --output $legacy
& $py -B -X utf8 -m unittest discover -s trainer/sim -p 'test_*.py'
& $py -B -X utf8 trainer/sim/test_engine.py --game-root $g
pwsh -NoProfile -File tools/Test-NativeProbePaths.ps1
pwsh -NoProfile -File tools/Test-NativeActPreflight.ps1 -Plugin $plugin
```

Release 0 错误，保留原 CS0169 警告。单元 115/115，正式规则 67/67 无跳过，路径 13/13，反射 16/16。合成及既有定向测试覆盖隐藏信息、同名实例、候选重排、换位、升级高潮、多 ACT、授予来源变化、文本失效、空选择和看牌身份。均未作为自然局计数。#30 仍开放，其他决策类型尚未声明独立编码覆盖。正式训练保持关闭。
