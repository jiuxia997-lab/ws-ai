# Issue #30 第十轮验收矩阵

2026-12-13。**整体未通过，训练关闭，未合并。** 从 [第九轮](round9.md) c5ab65a4671cbd3d75894e544edfe7ab8d204e4a 接续。[冻结代码](https://github.com/jiuxia997-lab/ws-ai/commit/ac651322d03ff51f3708ea3521aeb121bddaf60d) 与 [按批次、牌组、席位、类型和原始 SHA256 的证据](round10.json)。原始输入仅在采集机。

## 输入与结果

native_parity --card-parity 首差即停。strict 表示无推断或归一化边界且核到胜者。checked 还要求全部登记帧有无推断后继，未覆盖的决策无此保证。空检索和终局尾部仅记边界。各批次哈希去重，表中最后一列是另行运行 native_replay 的严格完整数。

|输入|总局|隔离|有效|strict|checked|旧入口|
|---|---:|---:|---:|---:|---:|---:|
|R6–8 无 directed 标记|31|5|26|23|19|13，另有 2 推断|
|R9 自然|2|0|2|2|2|与诊断组合计 3/5|
|R10-0 至 3 诊断|4|1|3|2|2|见上|
|R10-4 至 7 冻结|4|2|2|2|2|1/2|
|R10-8 至 9 冻结补采|2|0|2|2|2|2/2|
|D0–4 定向|5|0|5|5|5|未计|

10 局新 V6 对局均原生终局。3、6、7 因反击异常及探针错误隔离。冻结组 4 和 5 为 bd2/airen、airen/xingta，401/401。仅对异常对阵另采 xingta/tuizi、tuizi/bd2，334/334。冻结有效四局 735/735。V6 无模型回退分母，0 正式样本。两种入口遇失败或隔离均退出 1，定向和补采独立对照退出 0。旧入口存在 ambiguous_legacy_action，未用新入口覆盖其失败。

## 按原要求判定

|验收项|判定|边界与证据|
|---|---|---|
|四牌组双席位|通过|冻结及补采的 layers 合计八层，各层类型数见 JSON|
|至少十局不同真实回放|历史通过，新标记单列不足|无标记历史旧入口严格 13 局。明确自然标记的 12 局中隔离 3，独立对照 8/9 完整，匹配前缀 1694/1727。旧输入不填新分母|
|独立候选、映射与执行|部分通过|冻结主菜单 187、攻击声明 126、攻击方式 81、时计 52、升级 21、高潮 40，逐帧编码和后继通过。换位后同槽出牌 11 次。R6-0:108、5:132、6:39 保留 compound_menu_missing|
|每类至少 20 个自然帧|未通过|全部明确自然标记前缀中 ChoiceTarget 12、StageSend 11、HandClock 8、反击 10、手牌菜单 5。不能补入定向或未标记。93 次高潮、10 次反击均跳过|
|ACT、实例、授予|部分通过|冻结有效局有 ACT 菜单 48，多 ACT 菜单 20，同卡号多实例菜单 113。多候选不证明同卡多能力实际发动。复杂授予沿用 R7-2 受授者执行与正式回归，未取得新批次自主发动闭环|
|隐藏信息、重排与 Mask|部分通过|既有重排和隐藏扰动回归通过。正式 Engine(deck_reorder=True) 仅向决策端给可重排区间实例和候选交换对，按实例顺序原子执行，空列表保持原序，拒绝越界与陈旧序列。D4:57 非空交换仅定向通过。旧模型未接入重排动作头或专用 Mask，默认仍报告 unsupported。没有全类型独立 Mask 证明|
|真实高潮、手牌、正向反击|仅定向通过|D0 199、D1 187、D2 166、D3 184、D4 169 加 1 空检索。D1 助太刀与 D3 事件均核到 counter_return。未补采逐目标临时等级数值|
|样本隔离|通过所测范围|两个 CLI 默认只接受初始 directed=false，true 需 --sample-class directed，缺失需 legacy。混合、错误类型、后续重复标记隔离。三个真实批次交叉投递六次全部拒绝。原生审计拒绝带定向标志的轨迹和预测。回放证据一律 training_eligible=false。标志不提供防伪签名|

## 首差修复与反例

- R8-5:288。STS/W140-001 支付使玩家升 4 级，正式 main_phase 停止。只有已发生对应支付且已判负才在离线胜者检查前验证尾部。核对来源、角色等级与牌库实例候选、回答、洗牌集合、最终区域及胜者。没有向策略询问。篡改来源、非法回答、洗牌实例和胜者分别停在 288、288、289、290。
- D1:107。按 CyberWS a65d117 Player.GetStageSlots 的 CanMove 检查排除不能移动的目标占位者。154 的 OSK/S133-035 为一组至多两张。DeckCard_EffectResolution 的 V6 调用把 min==max 传给 optional，正式选择仍可空选。245 对送休息室的 scry 提示也校验原生询问的牌顶。篡改菜单、目标来源和牌顶均原帧拒绝。
- D2:101。Flicker 返回后刷新持续效果，STS/W140-071 力量 500→3500，修复对面力量特征 99。篡改回 500 停在 candidate_encoding。
- R10-2:163。支付 STS/W140-025 时标记卡先于宿主离场，但其自动效果需等支付主体结束。修复后匹配 179 个决策，241 仍报 missing_encore_evidence，原生反击和 Python 返场的先后需继续取证。禁止推断拒绝。

## 复验

- python -m unittest discover -s trainer/sim -p 'test_*.py' 146/146。python trainer/sim/test_engine.py --game-root GAME 90/90，0 跳过。
- dotnet build trainer/plugin -c Release --no-restore 成功，DLL 哈希与冻结插件一致。tools/Test-NativeProbePaths.ps1 13/13，tools/Test-NativeActPreflight.ps1 -Plugin DLL 16/16。
- tools/Run-NativeArenaProbe.ps1 使用隔离副本，-Seat 0 -Games 1 -RecordReplay -ActEnumerate，不开定向。python trainer/sim/native_parity.py --game-root GAME --card-parity --sample-class natural --tape LOG --output NEW。按批次重复 --tape，历史用 legacy，定向用 directed。旧入口替换为 native_replay.py 并移除 --card-parity。版本指纹见 JSON。
- 下一步先取证 R10-2:241，再评估自然正向行为来源及独立 Mask。保留模型、编码与训练门禁。
