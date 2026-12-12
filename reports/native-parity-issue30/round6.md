# Issue #30 第六轮 · 跨机自然回放（2026-12-12，未验收）

接续 [4fc33df](https://github.com/jiuxia997-lab/ws-ai/issues/30#issuecomment-7645309525)。代码见 [62edf8b](https://github.com/jiuxia997-lab/ws-ai/commit/62edf8bf3b7341aaf0eda8790a9a8c8d6d263792)、[950e034](https://github.com/jiuxia997-lab/ws-ai/commit/950e03463feb91f8faeab5a9ddfed86cd083823c)、[e542571](https://github.com/jiuxia997-lab/ws-ai/commit/e542571ff8fd7ddfad5cc9a1efdc9e0ba584a388)。[逐局脱敏数据与分层结果](round6.json)。本机早期 14 份原始文件的 SHA256 在 round4c、4d、5 中均无命中。保留前任 29 号 154/154 的历史记录，本机未复验。26–28 继续隔离。所有 R6 编号为新轨迹，不能填补 30、31、33、34。

## 反击和手牌能力

参考 CyberWS a65d117 的 AI/AIVersion6.AICounterStep、DeckCard_Effects.CanUseAct 和 Player_Actions。V6 依据手牌 GetActionList(false,player) 过滤 UseBackup 和 PlayEvent，可以不发交互直接返回。可发动性受条件、次数和 CanPayCost 等影响。真正助太刀还需经过费用、效果、移区与队列。回放探针仅在同步枚举步内关联实际调用，finally 恢复嵌套上下文并释放迭代器，无全局 IL 改写。拒绝只接受无调用、无挂起、状态不变并有返回边界的记录。Python 独立枚举再核双方实例、姿态、库存、路径、选择及返回状态。

R6-1 的 107、113、207、274 均是 BRD/W139-020 反击事件（黄、等级 1、费用 0、舞台两名 RPG）可选后主动放弃。单独在内存删除反击与返回行，87 次匹配后复现 decision_difference。篡改攻击者、库存、调用路径或候选在 87 次后被拒，删除返回或篡改返回库存在 88 次后被拒。该反例支持老采集缺口假设，无法据此判定 33/34 的唯一根因。未验证正向反击支付、助太刀及复杂事件效果，Python 简化处理未扩展。

手牌自然菜单按实例和自授予来源独立核对，支付、效果弃牌、可选回收和返回仍仅有上轮定向 32 号证据。V6 及基类参考代码未找到直接选择 HandAction 的分支。没有用脚本强制选择来增加自然计数。生产仍关闭。迁移前需要独立版本的动作词表、维度与 checkpoint 门禁，唯一来源与支付实例、费用和效果两段选择、Mask、真实调用和后继状态的自然证据，以及线上独立审核。旧权重不转换。反击也只有离线类型标识与共享卡向量，无线上决策头。

## 规则修正与边界

- 角色离场恢复姿态，每次攻击前刷新常驻效果。双方同时倒置时先确立状态，普通效果按回合玩家优先。回合末多弃按原始手牌索引取实例，再按选择顺序移动。
- 空待机室检索只核对同源、同席位、同阶段回合、相同状态、可选一张且候选与答案均空的原始记录，计入 empty_optional_search 边界。没有补出模型请求。
- R6-7 事件 216 胜者相同但库存 14 对 13。原生 Player_Actions 刷新立即罚点并升四，Player_Attacks 普通触发仍入库。Python 原先提前返回，漏记 BRD/W139-T07。只处理无特殊图标的升四分支，待机室也空的牌库耗尽走原逻辑。特殊触发、额外授予图标和复杂连锁尚待实证。
- 主阶段与非主阶段分别从原始菜单和 Python 状态生成语义键、实例对齐、共享编码张量与 Mask，检查选择对应和后继。攻击看同槽实例由站立变横置或倒置，下一状态已离场时不作成功推断。通用效果、攻击方式、多选等尚无完整独立编码。费用只覆盖有明确标签的单卡 HandClock 和 StageSend。未把普通 choose 推定为费用或效果。
- [2798a24](https://github.com/jiuxia997-lab/ws-ai/commit/2798a244e6e89afd007596f760f69327782e2bae) 修正 R6-10 事件 155 的升级身份首差。依照 CardLibrary.ReadExtraRarities，多字母异画文件 sfn_s108_022ofr.png 去掉尾字母串定位基础卡，再只附加最后一个字母，保留 SFN/S108-022r。错误编号、非图片、不同末字母均不能代替。旧基础卡及 ACT 映射不重绑。

## 分母与首差

R6-0 至 7 为首批，8 至 10 补采，11 至 12 为 bd2、xingta 双向配对。原生 V6 对 V6 串行 13/13 有胜者，0 截断，0 新定向，0 正式训练样本。未挂模型，模型回退率无分母。每局启动都有 DebugConsole.Close/Start 空引用，旧批亦见。另有 4、8、9 三局 AIVersion6.AICounterStep.MoveNext +0x72 空引用，整局剔除。旧 i30-2、i30-4 也有相同位置，无法排除探针对实际触发频率的影响。不能用胜者记录证明执行无异常。未发现 REPLAY_*_FAIL 或检索参数报错。

有效 10 局中独立规则、主阶段及胜者无推断匹配 5 局，其中 3 局决策数完全相等，另 2 局各有一次经单独核验的空检索边界。已覆盖类型的后继证明全部通过 2 局（1、10），其余 3 局有攻击实例后继缺口。旧 native_replay 单独严格 2 局（1、7），另 1 局依赖推断（5），与新版菜单证据分开。互换或同名实例在旧协议有歧义时不强配。三种批量命令均退出 1，#30 继续开放。

|R6|席位 1 / 2|匹配决策 / 分母|空检索边界|首差或到达胜者|已检查后继全过|
|---|---|---:|---:|---|---|
|0|airen / bd2|37 / 205|0|missing_encore_evidence @ 45|否|
|1|bd2 / xingta|218 / 218|0|胜者|是|
|2|bd2 / bd2|158 / 158|0|胜者|否|
|3|bd2 / bd2|160 / 160|0|胜者|否|
|4 隔离|xingta / tuizi|80 / 174|0|decision_difference @ 94|否|
|5|tuizi / airen|107 / 154|2|compound_menu_missing @ 132|否|
|6|bd2 / tuizi|32 / 184|0|compound_menu_missing @ 39|否|
|7|xingta / bd2|179 / 180|1|胜者|否|
|8 隔离|xingta / tuizi|41 / 227|1|decision_difference @ 49|否|
|9 隔离|tuizi / airen|2 / 148|0|candidate_encoding @ 5|否|
|10|airen / bd2|195 / 196|1|胜者|是|
|11|bd2 / xingta|116 / 187|0|shuffle_inventory_difference @ 142|否|
|12|xingta / bd2|226 / 226|0|state_difference @ 282|否|

有效局合计 1428/1868 个非强制决策在首差前直接匹配。空池核对另计，强制选择只作边界。0 号缺返场证据，5、6 号出牌前换位后缺独立菜单。11 号洗牌前实例集合不符，不能用随机排序解释。12 号胜者时 P2 牌库原生 19、Python 20，仍差 BRD/W139-075。后续优先采集换位后菜单及攻击离场前边界，排查反击异常、洗牌前移区及终局结算。隔离局 4、8 有可选翻牌提示差异，9 的时计编码差异需干净复现。

|独立类型|已编码|后继已证|排序不同|
|---|---:|---:|---:|
|main|347|347|75|
|clock|105|105|0|
|attack_choice|244|238|0|
|level|41|41|0|
|counter|9|9|0|
|Pay: HandClock|17|17|0|
|Pay: StageSend|2|2|0|

有效局 468 个原始主菜单中 347 个完成严格前缀核对，186 次出角色、103 次结束、58 次移动。19 个 BRD/W139-088 菜单，0 次自然执行。23 次原始反击均放弃，9 次位于严格前缀。41 次升级中 3 次含高潮候选，0 次选中高潮。6 个重排请求均为空答案。仍缺每类 20 帧、非空重排、自然 ACT 和复杂授予等证据。隐藏信息扰动与候选重排合成用例不计自然分母。

JSON 中 layers 按牌组@席位细分。raw 包含首差后采集量，totals 只计有效局首差前已编码帧，executed 要求后继证据。games 中 first 为类型、序号，main_only 为匹配数、类型、序号，legacy 另在第二位记录是否依赖推断或归一化。missing 为未获后继的类型和序号。隔离局保留诊断，不进汇总。engine 为 Python 指纹，原生程序集与插件 SHA256 单列。原始日志只在采集机。

## 复验

- 隔离客户端 Release 插件构建通过（CS0169 警告）。使用 tools/Run-NativeArenaProbe.ps1，逐局指定独立 Output、表中牌组、已核对的 PluginSha256 和隔离路径，参数 `-Seat 0 -Games 1 -RecordReplay -ActEnumerate`，未启用 ReplayHandProbe。
- `python -m unittest discover -s trainer/sim -p "test_*.py"` 140/140，`python trainer/sim/test_engine.py --game-root <client>` 77/77，0 跳过。设置 WS_GAME_ROOT 和 PYTHONPATH 指向隔离客户端及已有依赖。PowerShell 运行 tools/Test-NativeProbePaths.ps1 13/13、tools/Test-NativeActPreflight.ps1 -Plugin <dll> 16/16。
- 对同一组 13 份日志分别运行 `python trainer/sim/native_parity.py --game-root <client> --tape <file> ... --output <new.json>`、另加 `--card-parity`、以及替换脚本为 native_replay.py。每份日志重复一个 --tape，每次写新文件。必须结合 Unity 异常检查，CLI 不会依据外部日志自动隔离。
