# Issue #30 第七轮 · 跨机复验与执行证据（未验收）

接续 0f2eea5f82b62eaf35991720c95ee69a68c854e6。中间断点 [be83540](https://github.com/jiuxia997-lab/ws-ai/commit/be83540f0fe3d4e9e7336857c4b5863c08165d51)、[950bfcb](https://github.com/jiuxia997-lab/ws-ai/commit/950bfcbb306697d5f3e69accd80a84d40bff1efe)。[逐局 SHA256、首差及牌组席位分层](round7.json)。旧批仅重放，不新增历史样本。

## 异常来源和隔离

CH-0.7 程序集 AD39BF8EA8C4C05FAE8708B22F35247B1C741E77076945F9FA0DB7A1276F6BD7。按配对顺序分别运行 xingta/tuizi、tuizi/airen、xingta/tuizi、tuizi/xingta、xingta/tuizi、tuizi/tuizi 两局作为关闭 RecordReplay 和 ActEnumerate 的对照。7 局中第 5 号镜像局复现 AICounterStep +0x72。旧 phase3c-baseline-tuizi-s1 同程序集、RecordReplay=false 也有相同栈。观测组 7 局中第 4 号镜像局在同一位置记录 attacker 非空、defender 为空。两组均使用无头启动插件，未固定同一初态，未跑完全卸载插件的客户端，不能用比例判断探针对发生率的影响。

原生 a65d117 Player_Attacks 在触发后即使防守角色移除也进入 CounterStep，Player_Phases 转交 AI，V6 无条件取双方力量。实装 IL 0x72 开始读取 defender，0x7a 调用 GetPower。回放包装并非必要诱因。没有在插件伪造角色或吞掉异常。两个回放 CLI 强制检查同目录 summary.json、unity-player.log、ws_train.log、LogOutput.log、胜者与终局计数，进程级隔离，保留已知启动 DebugConsole.Close/Start 双帧例外。缺文件或检测到异常均返回非零。日志哈希便于复查，无法防御整套日志替换。

## 规则与证据

- V6 可能先换位再付款。仅在 PlayCharacterFromHand 同步迭代步内关注首次 PayStock 或零费 PlaceCardOnStage，重新采集支付前菜单。R7 独立前缀内连续换位并在原槽出牌 8 次，两步各有菜单和执行证据。不推断旧 R6-5、6 缺失菜单。
- 原生 OnAttack 在横置后、触发处理前记录 attack_rest，逐实例、席位、阶段和状态核对。新批 111 次攻击有执行后继，3 次紧接着在待机室观察到该实例。旧批无新边界，保留原有较弱快照口径，缺失 6 次。新边界不能单独证明伤害及整个战斗结算。
- R6-11 事件 141 的 STS/W140-001 检索取走最后一张。142 原生洗 31 张待机室卡，罚点后 143 再洗 30 张，旧 Python 直接洗空库。共同解释器修复后 176 次匹配，首差 218 原生主阶段、Python 时计。R6-12 刷新升四后原生完成本次两张伤害，旧 Python 漏掉 BRD/W139-075。保留牌库耗尽分支并验证取消，现匹配 226 次至胜者。
- ReplayEffects 原有 Discard 1 Any 接 RestSelf 或 SendSelf WaitingRoom 移到正式 cost_plan。触发灵魂加成改由角色持有至回合结束，避免再次加到伤害。R7-1 原 58 的同名 StageSend 实例灵魂编码差异消失，168 次到胜者。回放特有的舞台离场返场询问、空选与强制选择留痕、重排、离线手牌能力及额外 ACT 映射仍与正式引擎有差异。接受费用离场返场尚未支持，不能据回放通过批准训练。
- Choice 触发核对独立目标、来源、临时公开、手牌或库存选择及后继。空池只算边界。已核 10 次，不等于所有效果类型。严格前缀反击仅 12 次，未取得正向支付证明。手牌能力菜单 21 次，自然发动 0 次，本轮无新定向样本。生产与训练均关闭。

## 验收统计

|批次|原始|隔离|有效|规则无推断至胜者|已检查后继全过|直接匹配决策|
|---|---:|---:|---:|---:|---:|---:|
|R6 重放|13|4、8、9 号|10|6|3|1488/1868|
|R7 自然|7|4 号|6|3|3|657/1058|

不计无模型对照局。无模型回退率分母。可选空检索另计边界。R7-0、2、5 在 57、25、79 停止。StageSend 新批 7 帧仅 5 次后继通过。仍缺每类 20 帧、正向反击、自然手牌执行、非空重排、复杂授予等。三套批量命令均退出 1，旧 native_replay 单独严格 4/16。不能合并不同层次的成功数。

沿用 [R6 命令](round6.md)，新版 Release 插件 5B088B4F6EF165619F299A2CDA4CB910F1DC3F07435DAC73F146D17894ABA2D2。按 JSON 的 decks 串行 Seat 0、Games 1、RecordReplay、ActEnumerate。三套 CLI 均传全部 20 份 --tape 和新输出路径，私有轨迹仅保留在采集机。Python 142/142、正式规则 80/80、路径 13/13、反射 16/16。Release 构建成功，保留 CS0169 警告。
