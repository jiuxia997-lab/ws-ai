# Issue #30 R17 · 2026-12-13 · 受控混合策略预检

基线 8335b171，原生观察 d01d263，转换 f34c32b。沿用 [R16 原验收矩阵](round16.md)，#30 未通过。两局为 CH-0.7 独立隔离实验，tuizi 对 airen，P1 固定 R14 夹具贪心。自然证据增量 0，训练准入 0，参数更新 0。未修改冻结 V6。

## 纯模型可达性

Player_Phases.FirstTurnDiscardStep 在标准开局调用 ChooseCardsToDiscardAtStart，返回空集也经过策略。六类 arena.LIVE_DECISIONS 不含此选择，故标准完整局无法证明纯模型。RemoteAI 的 Teach 关闭且类型不在模型集合时原先直接调用基类，现 16 个分支经 TeacherOnly 对受控原生席位记回退。Teach 开启时构造标签和 Ask 返回 null 后取实际选择可能各调用一次基类。Plugin.Ask → NativeSession.LegacyFallback 只匹配请求前缀。标记数量无法还原真实调用数。ReplayTrace 的 AICounterStep、ReorderTopCardsOfDeck 钩子不保证在线路径覆盖。缺标记不得判纯。保留 native_arena.audit 原逻辑及纯模式，额外准入保持关闭。

仅 -ActiveEpisode -MixedProbe 单局下，换牌、弃牌取一次 V6 实际返回，记录候选、手牌和实例。CardZone.MoveCard 原协程返回后检查同一对象、来源手牌、去向休息室、移出和落位。此路径与默认标签路径不同，不用于 V6 基准。Player_Actions 也可能以弃牌接口选择时计费用，不能泛化去向。

## 实际证据

* R17-0 27 帧，20 模型、7 强制，P1 负。换牌选 1/5/7，移后记录 13/14/15，缺转移前引用编号，保留失败，不按序猜测配对。
* R17-1 会话 211eac2a8faa4e56ae6f5c49dd0eb41c。ws_train.log 的 MIXED 请求 1 同引用 2→11、4→12、6→13、8→14、10→15。请求 2–6 为 20→60、59→77、25→94、45→109、19→127。检查候选子集、数量、手牌差集和实际落区。换牌补抽结果和弃牌具体调用方未独立闭合。server.log 的 teachers=0 不能代替 native_policy 的 6 条委托。
* 70 条按序原始事件含 reset、31 决策及对应回执、6 委托、terminal。clock/main_action/climax_play/attack_choice 各 7，level 3，attack_mode 0。保留原始状态、动作、执行记录和完整时间线索引。委托之间的隐藏状态未逐步采集。P2 胜，P1 回报 -1，terminated 真、truncated 假。两局 unity-player.log 第 857 行均有 DebugConsole.Start→Close 空引用，启动异常保留隔离。
* native_mixed.inspect 参照冻结程序集、插件、双牌组和权重，核验配置指纹、终局及严格预测复算。仅返回诊断摘要。19 模型行经共用 prepare_update_batch 得状态 19×120、候选 19×26×113、Mask 19×26。12 强制及教师均排除。逐行有效 logits 与批量前向一致。夹具无词表，card_ids=None，有词表仅合成验证。批内同席位共享最终回报，不能把逐帧零奖励直接当作回报。未调用 update、反向或优化器。
* 168 项单测通过（164 既有、4 新增），最终增加请求内插入委托反例后单跑混合模块 5/5，合计 169 个不同测试通过。保留但排除真实优化器续训测试 test_split_resume_matches_uninterrupted_training。正式规则 95/95，路径 13/13，预检 16/16。插件构建成功，既有 CS0169。归档解压后 verify.py 重现预览。

## 首次更新建议，须另批

1. 冻结 V6 程序集、插件、模型与词表、动作映射、牌组、席位、权限表、采样器及环境版本。首批仅完整可执行菜单的六类模型请求。任何混入不可执行 ACT、HA 或未知候选的整帧须在采样前交给有完整合法执行契约的教师，否则隔离整局。不得删候选。强制动作只留环境转移。
2. 教师可优先承接开局换牌及明确的手牌上限弃牌，先补齐调用方、选择上下限、补抽及后继证据。反击、重排、复杂授予、费用与效果选择可延期模型化，但教师接管也必须有独立合法域、真实调用、支付/效果和后继。覆盖继承入口，按局、席位、单调请求号关联前后状态与回执。未知委托、已启动后故障、非法、异常或截断整局拒收，不重试已付费动作。
3. 独立版本化随机采样协议，在冻结模型下对合法 Mask 后 logits 按固定温度 1 做 categorical 采样。记录权重 SHA、权限版本、候选顺序、Mask、种子与 RNG 位置、所选索引及真实 log_mu。复算 log_softmax 对应项、版本及回执，拒绝陈旧或混版。旧 argmax 行为选中概率 1，不得用 softmax 追认为采样。现有严格路径校验 argmax，不能直接接纳随机行。
4. 先以新独立样本完成无梯度对账和异常隔离验证。获批后只对同策略同席模型行做一次小批更新，教师、对手和强制行动只影响环境与终局回报；记录样本分母、回退率、损失、梯度、参数差异和可恢复检查点，再独立评估。此轮不具备更新条件。

## 资料索引

两包均待负责人通过指定受限渠道转交。解压至同一目录，仓库根目录运行 python -B <解压目录>/verify.py <既有受限包>/packages-and-fixtures/0001/r14-fixture.pt。内部清单逐文件校验。活动模式不产 native_replay，保留 native_policy、predictions、生命周期、诊断、配置、冻结指纹及命令。首局旧插件仅有冻结指纹和源码差异说明，无旧 DLL。既有权重不重复上传。

| 包 | 项 | SHA256 |
|---|---:|---|
| R17-native.zip | 27 | 95908f1b1f16458473586a60ddf965a295faac9e5d7c6f0c13e07334d9dd6b3e |
| R17-conversion.zip | 10 | ebe02c5bc394b9230ae8e6ad6232828b2c1c8fdc210b08cbf4f012bf588efa16 |
