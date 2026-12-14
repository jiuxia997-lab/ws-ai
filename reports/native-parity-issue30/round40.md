# R40 · 可选内付与休息室登场后继

2026-12-14，#30 开放。基线 1269bd79a8fd6a095f2ba5a3b59b70c639454f9e。仅 Python 历史诊断，无训练或新局。

- return_contract.receipts 接入 training_gate.collect 的 capture 分支。依赖正式 bound_blocks 与冻结卡库，按命令结构限定竖置、内付一库存及自送、支付后按基础属性检查休息室候选、空槽登场。对照 yesno、choose、槽位、实际逐步移区、父返回、下一主阶段区域与菜单存在性。参考 [原生独立验收](../native-act-d12-review/README.md#L20)。动态修正、完整触发队列、菜单独立合法性和教师授权不由此证明。旁证不写回 receipt，不抵消规则拒因。
- R39 四局原件按 SHA 固定。12 次该结构中 6 次付费登场后继一致，3 次零库存无询问，不算拒付。其余 3 次多出 encore，拒收。初次核查即遇额外询问，保留失败记录。60 次篡改拒绝。使用既有 BRD 绑定，未扩展 STS 运行时授予。没有发现足以修改规则的反例。
- Windows Python 3.11 从根目录执行 `python -B -X utf8 tools/verify_round40.py <受限根目录>`。从 trainer/sim 设置 WS_GAME_ROOT 指向 client，运行 `python -B -X utf8 -m unittest test_effect_contracts test_training_gate`，16 项通过。首次环境缺 numpy，已换回项目环境。未运行更新类测试。
- R39 仍为 0/4。学习席 788 次采样，移动 482，8 次缺回执，315 次未授权委托，1 局截断。历史首差见 [R39](round39.md#L336)。未重采或重算 RNG。静态义务、其他 ACT 及教师仍未闭合，自然计划固定拒收。新局 0，合格 0，吞吐及组间差异不可估计。
- 原生已有 R21-2 限定对账，独立冻结仍 0/2，优先评估该端完整轨迹。下一步先对齐冻结教师权限与真实父调用后继，保留未证拒绝。不可申请参数更新。资料待受限补传。
