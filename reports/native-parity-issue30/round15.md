# Issue #30 第十五轮 · 部分通过，正式训练关闭

基线 8ecb58e，安全接管 55127af，冻结 726eadf32e56c8d2f20effe2fef3f2aa85407999。见[预登记](round15-freeze.md)、[分层摘要与增量清单](round15.json)。CH-0.7，CyberWS 参考 a65d117。无权重更新、无正式训练样本。

## 空守方

R14 的 ReplayTrace 原本只在 RecordReplay 时安装，主动客户端没有进入保护的入口。Plugin.cs 现在为隔离主动端单独安装反击、换位检查，定向开关才安装场面准备。未改冻结 V6。Player_Attacks:376、Player_Phases.CounterStep 仍给窗口，AIVersion6:3931 会读取空守方。直接 MoveCard 并不保证 LeaveStage，Player_Actions:708–741 和 DeckCard:1357 才清除战斗引用。

- 0、1 未命中且缺钩子，2 未命中。3 号模型达到动作上限，主动端截断，原生进程随后终局，未当成功。4 号原生菜单空，完成放弃。
- 5 号为受控夹具，准备舞台和手牌，调用原生送休息室，再以实际 battleOpponent 重入 CounterStep。日志 COUNTER_CONDITIONS level=1 color=True allies=4 eventsBlocked=False，departed=True defenderNull=True。GetActionList 枚举实例 36 BRD/W139-020 PlayEvent。teacher_counter enter → isolated_counter_pass → 同席同回合相同选项 return，原生 CounterStep 返回时仍在手，随后终局。24 请求与 24 回执属于其他决策。此处证明备用教师合法放弃；无事件支付、无模型反击或自然正选。4、5 均由审计隔离。无序、断链、变更候选等合成反例拒绝。
- R11-5 原件 123，回合 8 的 OSK/S133-001 选中 -6914。回合 9 的 148，SFN/S108-017 重放时 cannot_move=True，合法目的地为空。R12-2:85 同类，只有后者有 PositionCardAsAttacker 调用栈。两局均保持失败。未给 R11-1:147 补猜转移后继。

## 连续主动控制

select 等待期间若前局终局与新局首帧同时抵达，旧实现先 recv 再检查终局，前局可吞掉后局请求。现在先读取已写入的原生边界，保留新帧。套接字回归修复前失败、后通过，验证奖励 −1→+1、状态重置与回执。

6 号单客户端 airen/bd2 席二，固定 R14 夹具。101 请求，77 模型和 23 强制执行，首局拒绝 1。三局终局均 p1 胜，奖励均 −1，无截断。首局 prediction_rejected:2 隔离，第二、三局 verified_mixed，末序号 39、68、101，拒绝标志 true/false/false，主阶段教师配对 1/1/2。实际三局未覆盖奖励翻转。未证明并行 Worker 或训练收益。

## 独立留出与原门槛

- 7 tuizi/airen 120/211，首差 172（非强制决策 121）。OSK/S133-061 之后查看区有 -2982，牌库空。DeckCard_EffectResolution.cs:1015 将 owner.deck.topCard 交给 ScryQuestion，原生实参 null。保留 scry_identity_difference，禁止以查看区猜身份。两种回放均停止于该处。
- 8 xingta/bd2 150/151，严格及已编码后继通过，普通路径 ambiguous_legacy_action。确定性边界单列。两局均终局，严格 1/2，普通 0/2，无推断通过。平均已定义首差序号 121，仅一局。离线回退需求 10、5。8 有两次手牌菜单。无新增自然高潮、反击、手牌或重排正选证明。
- 历史自然覆盖沿用 [R14](round14.md)，不跨批补算。当前增量仅覆盖四副牌各一席，不能单独满足 10 局、双席和各类型 20 帧门槛。排序、隐藏信息、同名实例沿用既有回归。R12 正向专项单列。复杂授予、正式手牌、非空重排 Mask 与自然正向执行仍部分通过或未通过。是否接受分项验收留给负责人。
- 生产矩阵：六类完整菜单只允许隔离筛选。未映射动作整帧交教师，付费后失败不得重试。禁止移动冲突、空参与者异常、缺失查看身份和回执不全均拒绝相关轨迹。冻结对手仍可能空引用，受控接管仅有定向证据。优先解决真实异常和不可观测选择，保持全卡池扩展延期。

## 复核与资料

Release 成功，既有 CS0169。163 单测、95 正式规则、29 路径及反射检查通过。复现入口 tools/Run-NativeArenaProbe.ps1，各包 commands.txt 记录关键运行参数，沿用已核验 R14 夹具。0–4 属开发迭代，保留日志、配置及各版指纹，未保存每个临时构建的可执行文件。原件仅经负责人受限渠道获取，未进入 Git。历史补件含 R12 十局与原 R13 ZIP。四包均已本机回读校验，尚未上传或由伙伴签收。**代码已同步、资料交接不完整。**
