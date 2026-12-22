# R124 原生 ACT 与冻结 V6 冒烟

**闸门 1 的 ACT 窗口通过，闸门 2 仅 1/2 终局，闸门 3 未启动。** 零训练、无参数更新，Gate E HOLD，#30 开放。[证据索引](round124-index.json)

## 契约和范围

基线 dbbc4fb。c046917 新增显式同步 ACT，bf6d624 补 ChooseCard，95aab3c 补后继状态及 SearchWaitingRoom 数量检查。旧协议与 FixtureAct 保留。使用冻结卡库按原始卡号、唯一未授予 ACT、规范化指令摘要和费用匹配块，原生重验实时实例、槽位、回合、序号、来源、能力身份及双重合法性。保留完整菜单。回执关联 dispatch、支付、效果、队列、同步返回和下个主阶段六项资源数。只证明实际覆盖的路径，不代表所有分支的效果语义已核实。

按本机 CH-0.7 两副牌组解析 12 个 ACT 块，未发现独立 HandAction。以下为 Python 块号及费用。动态授予、目标牺牲、未支持的组合或身份不明保持拒收。备份反击不计作主阶段 ACT。

|牌组|能力|费用|
|---|---|---|
|tuizi|OSK/S107-070#1 |1 SendSelf Memory|
|tuizi|OSK/S133-046#1 |2 Discard 1 Any RestSelf|
|tuizi|OSK/S133-079#1 |2 RestSelf|
|tuizi|OSK/S133-P01#0 |1 RestSelf|
|xingta|STS/W140-001#2 授予|Send 1 Memory Other && With RECALL|
|xingta|STS/W140-008#2 |1 RestSelf|
|xingta|STS/W140-013#1 |SendSelf WaitingRoom|
|xingta|STS/W140-018#1 |Send 1 WaitingRoom Other && NameEquals 黎明の刻 レイス &&& SendSelf WaitingRoom|
|xingta|STS/W140-019#1 |SendSelf WaitingRoom|
|xingta|STS/W140-024#0 |SendSelf Memory|
|xingta|STS/W140-072#1 |Discard 1 Any SendSelf WaitingRoom|
|xingta|STS/W140-077#0 |Discard 1 Any &&& SendSelf WaitingRoom|

## 闸门 1

Release DLL 90498ced726613164ac0e1ab7bb6d9375be076f02cdf8fc4cebc4ae6cd5fdfc8，独立宿主。旧三份插件、R122 两包、R123 包、62 份权重在前后核验中一致。无更新测试最终 374 + 26，16 项更新测试保留豁免。正式规则 98/98，插件 16/16 及默认关闭，路径 13/13，固定窗口 8/8 误差 0，历史可比预测 426/426。正式规则、插件、路径、历史、额外 26 项在后两次 Python 补丁前执行。R122 缺父返回仍拒收。R123 第 13 帧 10 项完整，ACT 概率 0.02142047；槽位、实例、序号、手牌动作、支付与父返回反例拒绝。过期身份反例为桥接单测，未注入 Unity。

定向复现 R123 原种子，仅干预第 13 帧，不计自然对局。首次在 ChooseCard 拒收，第二次启动时 Unity 图形初始化崩溃，未进入游戏。同期 CLI 测试报告缺失，串行重测通过，未证实崩溃根因。第三次真实 ACT 通过，整局随后在第 38 帧 SearchWaitingRoom 被拒。补丁后离线复核第 38 帧，未重跑该定向局。

- directed3 决策 13，OSK/S133-P01 UID 64，索引 4。TX4 调用、TX5 支付、TX6 库存令牌 49 到休息室，库存 1→0，自身横置。TX7 集中 4 命中 1。决策 14 选第 3 个实例，TX12 令牌 39 从查看区到手牌，TX13/14 其余两张到休息室，均 located。队列返回，子与父 sync_return 匹配，决策 15 资源一致。另有 R123 复合弃牌 TX25 通过。最终代码复算定向前 12 帧误差 0，13–37 帧分布与顺序一致。

## 闸门 2

冻结前对 726 份可访问历史配置、计划和报告查种子字面值，不覆盖未登记历史。两局均后攻，未补跑。下表按 execution 计，教师仅列委托标记，不作已验证执行占比。

|种子、学习席|结果|模型|强制|教师标记|
|---|---|---|---|---|
|1824124501 tuizi P1|15 回合负，97/97 回执|77，主阶段20、攻击选择17、choose 10、yesno 9、时计7、攻击方式7、高潮4、升级3|20|24，重排9、选位6、效果顺序5、弃牌3、换牌1|
|1824124502 xingta P2|截断，43/43 前缀回执|34，主阶段12、yesno 8、攻击选择5、choose 4、时计3、攻击方式1、升级1|9|11，弃牌6、牺牲2、目标2、换牌1|

两局最大 logp 误差均为 0，直接致命和末牌保护均无触发。首局 4 帧含 ACT，决策 24 自主发动 OSK/S107-070，库存 3→2，自送记忆，TX26/27/30 闭合；其余选择两次结束、一次登场。三笔复合弃牌 6、82、101 通过。

第二局第 6 回合 STS/W140-002 付费后目标池为空，数量 0。RemoteAI.cs:979 仅在 amount=1 同步，教师窗口 3、4 均返回合法空选，MixedWindows.Target 仍记录 target_effect_unverified（ws_train.log 360、379）。TX35/38 的父返回不能证明效果正确落空。轮询停止前保留两次拒收，server 断流为停止后的现象。另有更早 TX2、20 的 STS/W140-025 多节点 Stock/Discard/Send 链超出独立支付契约，整局隔离。

## R125

先补公共空目标强制转移与跨区域组合费用的独立审计，复用失败记录，验证空选无错误登场或增益、支付链每步资源和父返回。不要全局放行空池。仅有一局有效败局，无法估计平衡胜率或分辨教师与模型的胜率贡献。优先解决原生验证阻塞，暂不依据本轮启动 v2 或扩大训练。未推送。
