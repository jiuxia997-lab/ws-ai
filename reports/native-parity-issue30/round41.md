# R41 · 原生混合轨迹，触发非法换位停止条件

2026-12-14，#30 未通过。基线 cceeeef9b448bde0c4d66020b8b4bc6496a2ca2c，冻结计划 SHA256 3cd74c32742edcf6d7bf2a240d32d0008cc9a5d180e4521d131593c939ebae4c。未改游戏、训练器、审计准入或模型。无 backward、优化器或参数更新。

## 历史对照与范围

- [R21](round21.md) 第二局为同批事后限定契约，复算 143 次模型动作、7 强制、5 委托，总损失 −2.3445878657。独立公式 −2.3445878542，误差小于 1e−6。R22 两局仍拒收。按 R23–26 已有支付见证，首局首拒从 unverified relation 推进到 incomplete auto，第二局仍为 move result。付款局部通过无法证明父效果。
- 复用 R22 插件 9c2050ff…、冻结 CH-0.7 与 V6、R19 v2 79 词条夹具 fc643dce…，完整哈希见受限计划。native_transactions.PASSIVE 和 S133 域核验限定 OSK，故优先沿用已有正例 tuizi 对 airen，计划交换学习席。六类模型接口不变。缩到仅攻击方式会引入更多未证委托，无法避免对手非法调用。仅限 native_mixed.inspect 既有手牌、反击窗口、TX/REL 契约，不新增教师权限。模型采样种子可控，洗牌及先攻不可控。

## 新独立局与停止

只启动第一批第 1 局，种子 41001，学习席 P1 tuizi，第 2 回合首次行动。原生终局 1，P1 胜。主动端终局 0、截断 1，server.log 报 transport_or_trace_error，last=7，零值不可作奖励。三份日志异常扫描 0。未追加或进入第二批。

- native_policy.jsonl 零基偏移 20，**P2** main_action 报 v6_illegal_attacker_swap。对应冻结插件源码 d6bfd75 的 ReplayTrace.cs:925–933，在 PositionCardAsAttacker 调用换位前检测源为空、源或目标不可移动。该标记不足以确定具体实例、失败分支或换位已经完成。保持整局隔离。未证明网络故障。
- 此前 7/7 预测通过独立重投影、Mask、候选顺序、采样概率、log_prob、RNG 与回执核对，模型 6、强制 1、委托 5，前缀模型占 6/12。主阶段 4 次含移动 1，公开观察摘要重复 0，未观察到动作上限。全局 fallback 44 条含 teacher_unsupported 13、对手非法标记 1、bridge_or_reply 30，不能折算为已证教师执行。37 个决策仅 7 个执行回执。
- 独立 inspect 拒因 transaction: successor identity，另有 REL 34/116/212 支付关系未证。未消除整局阻塞。新候选 0/1，合格学习动作 0，单 Worker 宿主 summary.seconds 35.508 秒（不含离线复核），0 动作/秒、0 合格局/小时，仅该样本。无候选损失、无合格组可比较选择偏差，不能申请更新。
- 触发安全停止，未继续开发。下一步先独立审查对手换位前双槽身份、CanMove 结果与实际返回。冻结 V6 不改，非法局始终隔离，再依据证据决定是否限缩对手范围。不能把接管后的客户端胜负归给模型。

受限包内 verify.py、prefix.py 及复验说明。test_native_sampling、test_native_transactions、test_native_mixed、test_native_windows 共 23 项通过。资料待受限补传。
