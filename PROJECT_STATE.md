# WS-AI 项目状态

## 单人维护模式（当前有效）

仓库所有者独立维护 WS-AI，Codex 和 Gemini 按所有者授权执行任务。无需检查他人 Issue 认领、等待写入权移交、制作跨人交接模板或等待接手确认。历史记录中的多人协作要求已失效。

- 从本机仓库最新提交和工作区恢复。GitHub 或代理不可用时继续本地工作，不把远程状态标为已核实。
- 本机保留完整原始输出目录、关键 JSON 摘要和复现所需的命令、配置、种子及版本指纹。仅在任务明确要求时制作私有包，无需例行跨电脑移交校验。
- 使用独立分支，保留所有失败局及原始证据，禁止静默删改。历史保护权重及历史插件 DLL 只读。游戏本体、私有日志及原始轨迹不进 Git。未经明确授权不得修改 main 或执行 git push。

详见 [AGENTS.md](AGENTS.md)。

## R190-C1/C2 五档 G1 无正净收益，保留父模型

[报告](reports/native-parity-issue30/round190.md) · feat/r190-generalist-training，执行 cc6a999，证据 D:/temp/ws-d11-native-9bfda18/r190/summary.json。R189-C2-v1 372 局 43460 条认证通过，隔离 12 局。五档各用 8192 条 Train、4096 条 Dev，A0/A1/A2/B/C 净一致增量 -80/-71/-70/-184/-183，25 个窗口组合无正值。依计划停止，未进入完整训练、独立 G2、棋力赛或泛化。探针不晋级，H_yn_all3 + LiveSearch v4 保持，85/85 资产一致。R191 尚未启动。

## R189-A3/C2 数据准入通过，R190 仅使用新清单

在 feat/r189-ac-engine-data 完成共享终局修复。384 局全部取得终态，隔离 6 对后发布 372 局、186 对、43,460 条。训练 35,110 条，开发 4,096 条，诊断 4,254 条。旧 14,650 条为 RESEARCH_ONLY。引擎 111 项、核心及扩展 426 项和 85 项资产核验通过。本轮未训练，G1/G2 和永久门禁未变。

唯一准入清单为 `D:\temp\ws-d11-native-9bfda18\r189-ac3/manifest.json`，SHA256 为 `cf092a25c2f2cde38b61cfd007f178befd2dc3cab0e7a926c27bcff9de6f436f`。使用本轮 training_cert.py，保留未知卡号和未搜索掩码。非终局分支效果区残留仍按配对隔离。详见 [R189-A3/C2 报告](reports/native-parity-issue30/round189-ac3.md)。

## R189-A2 工程重验通过，C1 在 128 局停止，R190 HOLD

[报告](reports/native-parity-issue30/round189-ac2.md) · feat/r189-ac-engine-data，冻结 8f7f7bf，发布 6188b89。D:/temp/ws-d11-native-9bfda18/r189-ac2/summary.json。引擎 111、扩展 413 全通过，48/48、24 对完整，10 套获 A2 准入。C0 32 局，C1 新增 96 局。发现效果在终局后继续重排或再次伤害，隔离两个完整配对。manifest.json 包含 124 局 14650 条，全部 CPU 读回，无更新前向通过。未达 3 万条，暂缓训练，后续须先解决共享终局边界。保护资产 85/85。未使用留出，未改 R189-B。

## R189-A / C 工程验收未通过，训练 HOLD

[报告](reports/native-parity-issue30/round189-ac.md) · feat/r189-ac-engine-data，冻结 15793c3，导出修复 001114a。证据 D:/temp/ws-d11-native-9bfda18/r189-ac/summary.json。历史 89 次失败已重建并修复临时区遗留。新验收 48 项各启动一次，39 局留存，9 局缺失，无补赛。导出器修复后完整回归 111 + 400 通过，未获得新整局验收。12 套均未晋级，C0/C1 未启动，R190 暂缓。保护资产 85/85。后续须独立授权新批次。

## R188 通用启动能力及 12 套开发牌组，训练暂缓

[报告](reports/native-parity-issue30/round188.md) · feat/r188-general-ability-coverage，证据 D:/temp/ws-d11-native-9bfda18/r188/summary.json。四套原件只读，wuyue 转换 13 种 44 张。受控执行 48 项、99 卡位。工程冒烟 48 局完赛，46 局有效，22 对双局有效，tdc 两局搜索失败，未补赛。decks/ch07/development.json 为 11 套 CONDITIONAL、tdc HOLD。保护 85/85。保留现役 v4 与 SP5，未启动后续轮次。

## R187 保留 v4 候选的学习增量搜索未通过 G1

[报告](reports/native-parity-issue30/round187.md) · feat/r187-incremental-search，证据 D:/temp/ws-d11-native-9bfda18/r187/summary.json。复用冻结 probe-D 和 256 开发根。C/E 的 Main 原一致保持均为 47/48，但净一致 C/F +12/+12、E/G +6/+8，等预算价值差区间均跨零。16 局工程冒烟有效，保护 85/85。独立验收及两档比赛未启动。保留现役 v4、真人默认与 SP5。

## R186 学习型候选提议网络未通过 G1

[报告](reports/native-parity-issue30/round186.md) · feat/r186-learned-proposal，证据 D:/temp/ws-d11-native-9bfda18/r186/summary.json。新采 80+16 局，训练 512 根、开发 256 根。D 同预算 Main 最终损失 .05320 → .03572，但召回改善集中在移动，原一致保持 26/48。未扩训，G2 未启动，正式 0 局。引擎 111、核心及专项 315、冒烟 16 局通过，保护 85/85。保留 H_yn_all3 + LiveSearch v4、真人默认与 SP5。

## R185 LiveSearch v5 通过 G1，未通过独立准入

[报告](reports/native-parity-issue30/round185.md) · feat/r185-livesearch-v5，证据 D:/temp/ws-d11-native-9bfda18/r185/summary.json。选 C（R183 粗排），独立 256 根的 Main 可靠遗漏 50 → 43，相对下降 14%，净一致 +3，正收益 3/8，去前二 −1。16 局冒烟、引擎 111 项和核心及专项 307 项通过。正式 0 局。保留 H_yn_all3 + LiveSearch v4、真人对战默认入口和 SP5，未开启下一轮。

## R184 候选遗漏与训练补充，G1 未通过

[报告](reports/native-parity-issue30/round184.md) · feat/r184-candidate-coverage，本机 D:/temp/ws-d11-native-9bfda18/r184/summary.json。自然抽样 128 根中 41 根在独立复搜中确认遗漏优势。等额多样化与父概率扩展确认 26 对 25。固定 R183 的原数据、仅重搜、多样、定向增补净一致 +8、+7、+6、−2，均未达到保持门槛。保留 H_yn_all3 + LiveSearch v4。未启动新 G2 或正式赛程。

今后按 [holdout.json](decks/ch07/holdout.json) 和 tools/holdout_tiers.py 分层。核心泛化仅 bd2、anima、doro、wangxuan。同系列 8shutuizi 和高度相似 airen 分别作为辅助迁移，跨层混合单列。六套均禁止用于训练、调参和模型选择。

## R183 通用候选价值未通过 G1

[快筛报告](reports/native-parity-issue30/round183.md) · feat/r183-general-candidate-advantage，证据 D:/temp/ws-d11-native-9bfda18/r183/summary.json。Main 非平局优势方向准确率 76.45%，平均搜索价值损失 0.026357 → 0.023800，但保持 919/975，净一致 +8，低于历史候选。保留 H_yn_all3 + LiveSearch v4 和 R180 Clock 研发模块。六套留出继续隔离。未启动新 G2、比赛或下一轮。下一方向优先候选覆盖、机制多样性和监督质量。

## R182 同角色条件位置排序未通过 G1

[快筛报告](reports/native-parity-issue30/round182.md) · feat/r182-conditional-position-ranking，证据 D:/temp/ws-d11-native-9bfda18/r182/summary.json。稳定位置对准确率 74.16% → 79.78%，实际净一致门控前 −29、门控后 −2。历史错位修复 14/77 → 1/77。停止位置专项，后续转向更广泛的候选价值学习和数据多样性。保留 H_yn_all3 + LiveSearch v4 与 R180 Clock 研发模块，六套留出继续隔离。未启动新 G2 或比赛。

## R181 后新增所有者提供的留出牌组

[留出清单与指纹](decks/ch07/holdout.json) 共六套，开发集仍为原八套。既有 bd2、airen。新增 8shutuizi 与 tuizi 共享 8 种卡号（14 张），单列同系列迁移。anima、doro、wangxuan 与开发集卡号无交集。新增牌组隔离于训练、调参与选模，未运行对局。四套均通过 CH-0.7 静态加载。wangxuan 的 1 张 RZ/S46-024 在仓库副本使用 RZ/S46-E024（女王の風格 プリシラ，[官方牌表](https://ws-tcg.com/deckrecipe/5626/)），原件未改。历史赛程与准入记录不变。

## R181 五格空间与 Card-ID Dropout 未通过 G1

[快筛报告](reports/native-parity-issue30/round181.md) · feat/r181-stage-id-dropout，证据 D:/temp/ws-d11-native-9bfda18/r181/summary.json。同预算静态、空间、ID 0%、30% 的 Main 净一致分别 +15、+11、+12、+13。历史 77 次同角色错位四探针均未修复。未触发完整训练、新 G2 或正式评测，保留 H_yn_all3 + LiveSearch v4。新增牌组仅使用所有者提供的牌表，不使用客户端自带牌组。

## Step 0 纯模型实测结束，保留 H_yn_all3

[正式报告](reports/native-parity-issue30/round180-strength.md) · eval/r179-r180-raw-strength，证据 D:/temp/ws-d11-native-9bfda18/r180-strength/summary.json。按 4db8711 两候选均通过新版 G2。正式各 141/256 胜，Holm p 均为 0.170866，未晋级，未启动泛化。保留 H_yn_all3 + LiveSearch v4。R181 拟保留 Clock 分层，验证五格空间交互和可训练 Card-ID Dropout 0%/30%。未启动训练或评测，等待另行授权。

## R180 分层决策结束，G2 未通过

[实施报告](reports/native-parity-issue30/round180.md) · feat/r180-calibrated-policy-fusion，证据 D:/temp/ws-d11-native-9bfda18/r180/summary.json。已修复 R179 投影归一化数值异常，原失败保留。Main 和 Clock 通过 G1。独立 G2 全部 32 局有效，保持 2831/2865，净一致 +56，八组均正，同批 R179 为 +67。高置信吸收 61/546（11.17%），未达 20%。正式比赛 0 局，保留 H_yn_all3 + LiveSearch v4，未启动 R181。

## R179 动作后状态结束，G2 未通过

[实施报告](reports/native-parity-issue30/round179.md) · feat/r179-general-afterstate-learning，证据 D:/temp/ws-d11-native-9bfda18/r179/summary.json。G1 采用历史 Main、Clock 与新 Climax 特征，冻结攻击组。G2 的 31 个有效对局吸收 71/516，保持 2807/2885，净一致 +16。另有 1791010030 父策略投影校验异常，整局隔离，未补采。正式比赛 0 局。保留 H_yn_all3 + LiveSearch v4，未启动 R180。

## R178 通用动作关系与相对价值

自 R177 起长期执行 AGENTS.md 的 G1 分组可学习性快筛与 G2 独立离线净收益门禁。冻结组计入全局分母，未通过不启动正式比赛。

[R178 实施报告](reports/native-parity-issue30/round178.md) · feat/r178-action-value-generalization。证据 D:/temp/ws-d11-native-9bfda18/r178/summary.json。420 根、3360 次六世界等价搜索，自然加权高置信复现 84.54%，攻击顺序 51.25%。只有攻击方式通过 G1，覆盖上限 89/918，未进入完整训练、G2 或正式比赛。保留 H_yn_all3 + LiveSearch v4。保护资产 85/85。R178 已结束，未启动 R179。

## R177 门控诊断结束，四组冻结

[实施报告](reports/native-parity-issue30/round177.md) · feat/r177-selective-residual。证据 D:/temp/ws-d11-native-9bfda18/r177/summary.json。64 局 7074 个菜单，四组冻结点精确率 35.56%–48.94%，均未达 B 级。通过分级后的高置信覆盖上限 0/918，按规定提前停止。未训练残差，未生成最终验收数据，正式比赛 0 局。保留 H_yn_all3 + LiveSearch v4。保护资产 85/85，未启动 R178。

## R176 排序蒸馏结束，离线未准入

[实施报告](reports/native-parity-issue30/round176.md) · feat/r176-ranking-distillation，证据 D:/temp/ws-d11-native-9bfda18/r176/summary.json。两次异常定向回放已正常结束，R176 策略限制连续移动回环。R175 合格标签 29944 条全部通过重建检查。A 与有限解冻 B 开发筛选均回到父参数，独立吸收 0/473、0/445。B 末轮仅作诊断，开发吸收 76/185、保持 693/1083。正式比赛 0 局，保留 H_yn_all3 + LiveSearch v4。未启动 R177。

## R175 通用蒸馏已结束，保留 H_yn_all3 与 LiveSearch v4

[实施报告](reports/native-parity-issue30/round175.md) · feat/r175-generalist-distillation。证据 D:/temp/ws-d11-native-9bfda18/r175/summary.json。255 局有效训练、29944 条标签。合并主阶段、Climax、攻击，Clock 沿用父模型。已见 raw 135–121，p=0.3604。泛化 1 局主阶段安全截断，63 个完整配对 65–61，仅作描述。无显著棋力或泛化提升证据，研究候选不晋级。保护资产 85/85。未启动 R176。

## R174 工作包 B COMPLETE

[实施报告及真人入口](reports/native-parity-issue30/round174-workpackage-b.md) · feat/r174-b-native-v4，实施提交 1e37cd4。双击 Play-R174-V4.cmd 启动真人 P1 对洁净 v4 P2。独立 build5 两局自然冒烟完成，234 次决策复算一致，标准六世界搜索 114/114，已监测 P2 教师及未表示动作均为零。B57、B59、A106 真实命中，E89 历史回归通过。核心 248、引擎 111、专项 7 全通，保护资产 85/85。证据在 D:/temp/ws-d11-native-9bfda18/human_play/r174_b_v4/summary.json。保留 A95 随机偏差及未覆盖程序限制。真人交互未实测。未启动 R175。以下为历史状态。

## CPU 性能专项已结束，恢复工作包 B 主线

[放行报告](reports/native-parity-issue30/round-perf02-close.md) · 本地 perf/r174-cpu-02，最终 SHA 及结果见 D:/temp/ws-d11-native-9bfda18/perf02-release/summary.json。PERF-01 COMPLETE。PERF-02A/B PASS、DEFAULT。LiveSearch v4 是后续研发主策略，标准冻结 CPU v3 模型默认使用同候选六世界 Actor + Critic，K=6、max_cands=5。通过 tools/r174_audit_livesearch_v4.py 的 make_search 创建，backend="serial" 显式选择串行。完整墙钟 1.197743×，纯比赛 1.2153×。本轮固定根 100/100、回归 359/359、保护资产 85/85，无新增对局。PERF-02C CLOSED，额外收益未达标，隔离回归未确认完成。PERF-03 GPU DEFERRED。

R174-A COMPLETE，192–64，75.00%。R174-B SKIPPED，不再运行 v4 对 v3 的 256 局。SP5 仅保留为历史冻结基线。下一主线为工作包 B，完成后推进 R175。本轮未启动后续开发或训练。

长期坚持统一权重、通用卡牌语义、效果与规则、合法动作编码、隐藏信息处理和搜索调度。保留未见卡组泛化验证能力，禁止八套牌组专属策略、卡号奖励、固定答案或人工战术补丁。以下旧记录仅作历史参考。

## PERF-02A/B 完整开发赛程验收完成，等待所有者复核

[端到端报告](reports/native-parity-issue30/perf02-e2e.md)。独立工具 ddebc08，串行 426a1d7 对六世界 a053b67。16 对开发比赛全部有效且严格一致，32 局额度用完。16 局均更快，完整墙钟 141.706 → 118.310 秒，1.197743×，达到基础改善，略低于 1.20×。纯比赛 1.2153×，主搜索累计 1.2426×。357 项测试及 85 项保护资产通过。原正式默认路径不变，切换需另批。未启动跨候选、GPU、训练或新赛程。

## PERF-02A/B CPU 六世界合批固定根验证完成，等待复核

[报告](reports/native-parity-issue30/perf02-ab.md) · [索引](reports/native-parity-issue30/perf02-ab-index.json)。PERF-01 已独立复核通过并收尾，426a1d7 为串行参考。perf/r174-cpu-02 在 a053b67 增加显式六世界入口。A 和 A+B 各 100 根严格一致。A+B 三轮吞吐单进程 1.217×、四进程 1.302×，357 项回归通过。仅固定根，未新开整局，未切换默认运行器。未启动跨候选、GPU、正式比赛或训练。以下为历史断点。

## PERF-01 CPU 串行搜索等价优化完成，性能未达预期，等待复核

[报告](reports/native-parity-issue30/perf01.md) · [证据索引](reports/native-parity-issue30/perf01-index.json)。perf/r174-cpu-01 从 b1f60e7 开发。100 个开发固定根严格一致，三轮单进程 1.0985×、四进程 1.0909×，均低于 1.10× 及 1.20×。两批各 16 局开发赛程墙钟 136.94 → 135.78 秒，动作、分支和胜负一致。212 基础、111 引擎零跳过、19 Gate R、8 性能专项全部通过，85 保护资产及 291 份 R174 文件未变。新增完整开发对局额度已用完。仅本地提交，不改变 R174 状态，未启动 PERF-02 或其他实验。

## R174-A 正式研究评测完成，达到预设正向证据标准

[正式报告](reports/native-parity-issue30/round174-a-raw.md) · [证据索引](reports/native-parity-issue30/round174-a-raw-index.json)。经所有者批准，b9c1e0d 单次运行冻结 raw 组。256 局有效、128 对完整，v4 对 raw 192 胜 64 负（75%），双胜/平分/双负 73/46/9，双侧精确配对符号检验 p≈1.38×10⁻¹³。严格复算差异 0，零教师、零回退、零截断，保护资产 85/85。该批授权已使用，目录锁保留。R174-B 未授权，Gate C HOLD，SP5 冻结，未晋级、未启动 R175/R176。下节起为历史状态。

## R174 A8 最终定向重验通过，Gate R 等待所有者批准

[重验报告](reports/native-parity-issue30/round174-a8-retest.md) · [证据索引](reports/native-parity-issue30/round174-a8-retest-index.json)。8779d86 按原开发计划从头重跑一批，16 局有效、8 对完整，严格复算差异 0，80 组隔离检查无失败，专项 18/18，保护资产 85/85。原失败批次保持拒收。A8 PASS，Workpackage A COMPLETE，Gate R READY FOR APPROVAL。正式执行锁保留。Gate C HOLD，SP5 FROZEN，R174-A 正式 256 局未启动，R174-B 未授权，R175/R176 未启动。下节为历史状态。

## R174 工作包 A 已执行，A8 未通过，Gate R / Gate C 维持 HOLD

[冻结制度](reports/native-parity-issue30/round174-gate-r-v1.md) · [报告](reports/native-parity-issue30/round174-workpackage-a.md) · [索引](reports/native-parity-issue30/round174-workpackage-a-index.json)。f4dc803 唯一 16 局冒烟中 14 局有效、6 对完整。第 9 局同分顺序与第 15 局概率校验导致中止，旧汇总统计无效。4678c3d 只做修复、两个失败前缀复测、回归与预检，不补局。212 项历史、18 项专项、111 项引擎通过，85 项保护资产一致。仅待一次冻结 Gate R 复核。SP5 冻结，正式 R174-A 未启动，R174-B 未授权，R175/R176 未启动。工作包 B、C 延期。

## R174 第十五轮整改，维持 HOLD

[报告](reports/native-parity-issue30/round174-review15.md) · [证据索引](reports/native-parity-issue30/round174-review15-index.json)。1a1ddd9 验证反击子移动、后续身份和静态程序归属。新 A、B 共 234 个决策，30 个挂起窗口均搜索至效果结束，旧 B89 由定向 E 局复测。31 个窗口通过卡表顺序及实例编号置换。A95 严格失配保留。PlayEvent、完整回合恢复、全局信息隔离及全入口零教师仍未认证。等待独立复审，正式评测、晋级、重训和 R175/R176 继续暂停。

## R174 第十四轮整改，维持 HOLD

[报告](reports/native-parity-issue30/round174-review14.md) · [证据索引](reports/native-parity-issue30/round174-review14-index.json)。c3e4ddb 绑定反击调用与结算，逐项验证排序来源和程序，去除辅助策略对实例编号大小的依赖。新 A、B 共 233 次决策及定向 D 的 131 次决策均复现。A95 追加独立样本中 81/512 次放回，原始严格失配保留。PlayEvent 正向路径只有合成测试。待独立复审，所有正式实验及 R175/R176 继续冻结。

## R174 第十三轮整改，维持 HOLD

[报告](reports/native-parity-issue30/round174-review13.md) · [证据索引](reports/native-parity-issue30/round174-review13-index.json)。撤回第十二轮原生零教师判断，旧 B 局遗漏 V6 重排。490c542 通过定向原生局验证模型换序，两局新策略 233 个决策均重算一致，24/28 个挂起窗口搜索。A 局决策 95 原始预测计数仍不一致，已公开牌事后回放匹配。等待独立复审，所有正式实验和 R175/R176 继续冻结。

## R174 第十二轮原生隔离探针，维持 HOLD

[探针报告](reports/native-parity-issue30/round174-review12.md) · [证据索引](reports/native-parity-issue30/round174-review12-index.json)。210600e 的两局 P2 原生探针共 244 个决策，全部重算一致，已监测入口未发现教师调用。34 个挂起窗口中 27 个搜索到效果结束，7 个保留先验。程序与费用仍有未认证标记，完整回合恢复与全入口零教师尚未通过独立复审。正式评测、重训、晋级和 R175/R176 继续冻结。

## R174 第十一轮限定验收与核心阻断项，维持 HOLD

[第十一轮报告](reports/native-parity-issue30/round174-review11.md) · [证据索引](reports/native-parity-issue30/round174-review11-index.json)。支付专项限定范围通过。6380b6e 在八组成对整局的 1,288 个搜索根和 3,614 次候选对照中未发现差异。两个原生历史探针各 12 个挂起菜单及已执行路径可离线回放，仍不能恢复未选动作搜索。每份探针至少 12 次教师介入，正向调度校验仅有合成样本。正式评测、重训、晋级和 R175/R176 继续冻结。

## R174 第十轮整改，正式验收仍为 HOLD

[第十轮报告与支付核验范围](reports/native-parity-issue30/round174-review10.md) · [证据索引](reports/native-parity-issue30/round174-review10-index.json)。提交 677e9a6 逐步重放舞台支付后父效果的三次移动，核对 AUTO 队列的引用和候选池。22 种变异均被两个入口拒绝。209 项回归、111 项引擎测试通过。两份原生探针仍各确认至少 12 次教师介入。正式评测、重训、晋级及 R175/R176 继续冻结。

## R174 第九轮整改，正式验收仍为 HOLD

[第九轮报告](reports/native-parity-issue30/round174-review9.md) · [证据索引](reports/native-parity-issue30/round174-review9-index.json)。提交 bf32c74 将舞台支付移动、休息室自动效果、独立费用检查与后续公开帧交叉核对。两个入口均拒绝 17 种变异，208 项回归和 111 项引擎测试通过。两份原生探针仍各确认至少 12 次教师介入。正式评测、重训、晋级及 R175/R176 继续冻结。

## R174 第八轮整改，正式验收仍为 HOLD

[第八轮报告](reports/native-parity-issue30/round174-review8.md) · [证据索引](reports/native-parity-issue30/round174-review8-index.json)。提交 92bb565 核对实际支付对象、原生卡号和费用条件。三个原始反例及两个扩展反例均被两个入口拒绝。207 项回归、111 项引擎测试通过。两份原生探针仍各确认至少 12 次教师介入，正式评测、重训、晋级和 R175/R176 继续冻结。

## R174 第七轮整改，正式验收仍为 HOLD

[第七轮报告](reports/native-parity-issue30/round174-review7.md) · [证据索引](reports/native-parity-issue30/round174-review7-index.json)。实现 7ba2509 将支付证据与原生决策帧交叉核对，严格校验对象编号。六种报告变异均由两个审计入口拒绝。205 项回归、111 项引擎测试通过，85 项保护资产一致。两份原生历史探针仍各确认至少 12 次教师介入，正式评测、重训、晋级及 R175/R176 继续冻结。

## R174 第六轮整改，正式验收仍为 HOLD

[第六轮整改报告](reports/native-parity-issue30/round174-review6.md) · [证据索引](reports/native-parity-issue30/round174-review6-index.json)。修复提交 8aa553b 校验支付因果顺序、阶段、实例与底层候选字段类型。204 项回归和 111 项引擎测试通过，85 项保护资产一致。两份原生历史探针仍分别确认至少 12 次教师介入。正式评测、标签生产和冠军晋级继续冻结，不启动 R175/R176。

## R174 第五轮整改，正式验收仍为 HOLD

[第五轮报告](reports/native-parity-issue30/round174-review5.md) · [证据索引](reports/native-parity-issue30/round174-review5-index.json)。实现 8936bcf，测试修正 8c6f2fc。决策 14 旧版对照复现攻击翻转，修复后两种隐藏牌序均选正面，搜索分数一致。202 项回归、111 项引擎测试通过。两份历史原生探针仍各确认至少 12 次教师介入。正式评测、标签生产及晋级继续冻结，未启动 R175/R176。

## R174 补充修复，正式验收仍为 HOLD

[第四轮报告及补充验证](reports/native-parity-issue30/round174-review4.md) · [第四轮补充索引](reports/native-parity-issue30/round174-continuation-index.json)。模拟器搜索分支现保留观察者已知牌位、舞台临时效果及使用次数。新增零选、单选与跨回合测试，199 项回归通过，两局隔离模拟正常结束。原生客户端仍缺完整效果状态和全窗口零教师认证，正式评测、标签生产及晋级继续暂停。

## R174 第四轮复审整改，HOLD

[第四轮整改记录](reports/native-parity-issue30/round174-review4.md) · [证据索引](reports/native-parity-issue30/round174-review4-index.json)。已修正展示牌顶、二选一结算、多特征筛选、攻击身份、支付结果、二元动作及续跑配置。历史 9 个窗口 47 个候选全部通过对应条件。197 项回归、111 项引擎测试通过。旧 v3 缺配置的分片不允许续跑。原生探针仍确认 12 次教师参与，完整挂起状态恢复未验收。SP5 保持冻结。正式生产、评测及晋级继续暂停，不启动 R175、R176。

## R174 第三轮复审整改，HOLD

[本轮报告](reports/native-parity-issue30/round174-review3.md) · [证据索引](reports/native-parity-issue30/round174-review3-index.json)。自由搜牌在菜单形成前规范排序，保留模拟器已知重排位置。新增攻击整窗、支付事务及分片内容检查。193 项回归和 111 项引擎测试通过。v1、v2 标签继续隔离，v3 仅做验证。原生探针仍确认至少 12 次教师参与，完整效果恢复及零教师正向认证未关闭。未开正式赛、重制历史标签或晋级，不启动 R175 和 R176。

## R174 第二轮复审整改，HOLD

[复审整改记录](reports/native-parity-issue30/round174-review2.md) · [证据索引](reports/native-parity-issue30/round174-review2-index.json)。本节更正下方历史口径。旧隔离探针 10 次显式回退外另有两次教师支付，已确认至少 12 次。新版隔离探针登记 12 次，严格零教师验收仍失败。原生旧帧缺少防守方实例，不能证明完整覆盖。观察者采样改用 v2，旧标签不作合规输入。SP5 保留冻结基线，H_yn_all3 和 R172c 仍为候选。正式赛、晋级及部署继续暂停，未启动 R175、R176。

## R174 审计修复收尾，正式评测暂停

[总报告](reports/native-parity-issue30/round174-fixes.md) · [证据索引](reports/native-parity-issue30/round174-fixes-index.json)。以下旧断点以本节为准。187 项回归、111 项引擎测试通过，保护资产 85/85 一致。历史混合实机共同有效 89 局，SP5 57 胜，H_yn_all3 49 胜。新帧单局 12 列对照无差异，但另有 10 次教师回退，严格验收失败。SP5 保留为冻结基线，H_yn_all3 与 R172c 均未晋级。旧标签隔离，未重训，未重开正式赛，R175、R176 未启动。

## R174 仍暂停，独立审计裁决 FAIL

[隔离复核](reports/native-parity-issue30/round174-p0.md) · [索引](reports/native-parity-issue30/round174-p0-index.json)。SP5 为冻结 PPO 基线，H_yn_all3 为带标签风险的研究候选，R172c 为实验候选。历史 94–34 有先后手混杂及种子重叠，约 1904 Elo 未经正式验收。旧 R170/R171 标签不再视为通过信息隔离。当前 R174 已做隐藏区置换和赛程、种子检查，未开赛。下方历史段落中的相关结论以本次更正为准。

## R174 原暂停断点（WIP）

[报告](reports/native-parity-issue30/round174.md) · [索引](reports/native-parity-issue30/round174-index.json)。正式批次第 197 局出现库存重建错误，196 局记录全部隔离。置底修复后原种子单局通过，最终代码尚未全量复验。85/85 保护资产一致。未晋级，R175、R176 未启动。

## R172–R173 历史实验，搜索冠军资格待重新验收

[报告](reports/native-parity-issue30/round172.md) · [索引](reports/native-parity-issue30/round172-index.json)。新增通用在线搜索模块 `trainer/sim/live_search.py` 与单测 `test_r172_live_search.py`（零改核心规则引擎/历史 DLL）。严格按 WS 官方综合规则接入 100% 合法公开区（双方休息室/计时/等级/高潮/表侧回忆 + `arena.facing` 实时战力）+ 合法 LIFO 记库（仅公开触发入库，盲埋未知）+ 0 级计时区颜色修复 + CRN 共同随机数防换位循环：在 128 局 8 牌组双盲 A/B 验收中（0% 弱教师、`fb=0`、`nt=0`），**`R172c`（`H_yn_all3 + LiveSearch_v3`）以 `94-34 (73.44%, p < 1e-7, +176.7 Elo, 329ms/步)` 碾压现役纯神经总冠军 `H_yn_all3`（`1727.5 Elo`），估算突破 `~1,904 Elo`**（较无休息室/记库的 R172b `81-47` 额外暴涨 `+82.1 Elo`）。同期 R173 12,288 局强正则价值头（`val_acc 60.17%→63.74%`）因搜索偏保守（`80-48 = 62.50%`）被门禁拒收，保留原 GAE Critic。85/85 保护资产零变动。

## R171 历史模拟联赛，训练标签有信息隔离风险

[报告](reports/native-parity-issue30/round171.md) · [索引](reports/native-parity-issue30/round171-index.json)。零修改引擎/门禁/插件代码。通宵跑完 10 代 × 128 局 = **1,280 局双席无窥牌前瞻搜索**（落盘 **200,067 条**纯 AlphaZero 搜索样本，`fb=0`）。消融证实全头蒸馏受 `main_action`/`choose` 多步脚本噪声拖累，而单头手术式解耦蒸馏（其余 5/6 适配器与骨干严格 `0.0` 漂移）实现大爆发：`H_yesno`（拒绝率 `12.18%→37.76%`）单头达 `1705.6 Elo`，与 `H_attack`（`138-118`）、`H_clockcx`（`134-122`）正交无损合并产出 **`R171c_v3_H_yn_all3`（`c52fb6a3...`）**，在 2,304 局 9 模型纯零教师联赛中以 **`1727.5 Elo`（`305/512 = 59.57%`, `fb=0`）** 登顶全系列历史第 1（领先 `SP5` `+75.4 Elo`、`ZT3` `+35.4 Elo`、`SP1` `+43.4 Elo`）。同种子 128 局 CH-0.7 实机验货（R155 DLL `26e20a5f...`, `max_logp_err=0.0`）：`R168_v3_SP5` 达 **`63/98 = 64.29%`（`p=0.0061`）** 创 `schema=3` 对 V6 新高（但 `gay 25.0%`）；`R171c_v3_H_yn_all3` 总计 `56/100 = 56.00%` 但将 **`gay` 实机胜率直接翻倍至 `6/12 = 50.0%`（`+25.0 pp`）**。隔离真人服务已更新指向 `R171c_v3_H_yn_all3`，85/85 保护资产零变动。

## R170 历史搜索实验，撤回严格零窥牌声明

[报告](reports/native-parity-issue30/round170.md) · [索引](reports/native-parity-issue30/round170-index.json)。零修改引擎/门禁/插件代码。实现 0% 弱教师、0 条人工规则、0% 窥牌（每次分支独立随机洗切双方隐藏牌库、`K=3` 信息集平均）的回合内 AlphaZero 前瞻搜索（推演至本回合结束由独立价值网络 `r170_v3_V1.pt` 打分，`yesno` 强制双测是/否）：在 128 局全 8 牌组配对正面赛中 **`SP5_V1 + WithinTurnSearch` 以 `81-47 (63.28%, p=0.0034, fb=0)` 压倒性击败现役总冠军 `R168_v3_SP5`（净增 `+94.6 Elo`，单步跨越至 ~`1773.5 Elo`）**，将 `yesno` 拒绝率从 `12.18%` 彻底解放至 **`44.05%`**（改判率 `43.85%`，单步耗时 `665 ms`），打破纯无模型 PPO 的 1680 Elo 天花板。85/85 保护资产零变动。

## R169　全骨干解冻 + 反饱和探索纯零教师自博弈消融（`FB1`/`FB2` 门禁拒收，定位无模型单步 PPO 天花板）

[报告](reports/native-parity-issue30/round169.md) · [索引](reports/native-parity-issue30/round169-index.json)。零修改引擎/门禁/插件代码（仅修复 `r163_selfplay_league.py` 罕见 `StrictEngine` `ValueError` 中断）。从 `R168_v3_SP5` 出发 100% 解冻全骨干并注入 `yesno` 20% / `choose`/`level` 15% 反饱和探索，跑完 **2 轮 × 4,096 局 = 8,192 局**纯零教师自博弈（`kl=0.0072–0.0077, fb=0`）：`FB1`（`e730ad18...`, `yesno` 拒绝率 `12.18%→13.65%`, H2H `124-131`）与 `FB2`（`7ce80074...`, `13.41%`, H2H `119-137`）均被 256 局 Elo 门禁拒收；1,792 局 8 模型联赛（`fb=0`）`R168_v3_SP5` 仍以 `1678.9 Elo`（`270/448 = 60.27%`）蝉联第 1（`FB2 1668.8 > ZT3 1660.2 > FB1 1655.9`）。实验证实仅靠纯无模型单步 PPO + 随机探索已触及 1-bit 终局信噪比天花板，需转向 **回合内前瞻搜索（Within-Turn Search）+ 价值网络** 路线。85/85 保护资产零变动。

## R168　12,288 局 Elo 门禁全 6 头纯零教师自博弈 PPO（`SP3→SP4→SP5` 三连晋级，`SP5` 登顶 9 模型天梯第 1）

[报告](reports/native-parity-issue30/round168.md) · [索引](reports/native-parity-issue30/round168-index.json)。零修改引擎/门禁/插件代码。从 `R166_v3_SP1` 出发连续跑完 **3 轮 × 4,096 局 = 12,288 局**全 6 头纯零教师自博弈 PPO（294,910 条 GAE 转移，`fb=0`），三轮连续通过 256 局配对正面交锋门禁（`SP3 131-125 SP1`、`SP4 132-124 SP3`、`SP5 129-127 SP4`）。2,304 局 9 模型纯零教师 Elo 联赛（`fb=0`）：**`R168_v3_SP5`（`681deb51...`）以 `311/512 (60.74%)` 登顶第 1（Elo `1690.6`，领先 `ZT2` `+98.0 Elo`、领先 `E2` `+190.6 Elo`）**，`SP4` 第 2（`1688.0`），`SP1` 第 3（`1684.1`）。隔离真人对战服务已指向 `R168_v3_SP5`，85/85 保护资产零变动。

## R167　`R166_v3_SP1`（`FEATURE_SCHEMA_V3`, Elo `1728.9`）首次 128 局 8 牌组 CH-0.7 实机验货（`64.00%, p=0.0066, max_logp_err=0.0`）

[报告](reports/native-parity-issue30/round167.md) · [索引](reports/native-parity-issue30/round167-index.json)。完成首份 `FEATURE_SCHEMA_V3` 权重 `R166_v3_SP1`（`8cd1cee5...`）的 128 局 8 牌组 CH-0.7 实机验证（R155 DLL `26e20a5f...`，vs Guarded V6），同步修复 `native_arena.py` 缺 `import os`、`quest_features.py` CH-0.7 原生帧整型/字符串解析及 `native_sync_cost.py` 跨席同窗号匹配（21/21 单测 PASS）。实机结果：**`100/128` 严格有效、`64/100 = 64.00%`（`p = 0.006637`, `max_logp_err = 0.0`）**，**7/8 副牌组实机 ≥ 60.0%**（`8ytjll 75.0% (+12.5 pp)`、`gay 70.0%`、`airen_v2 68.75%`、`8yfc 63.64%`、`tuizi 62.5%`、`mxd 61.54%`、`xingta 60.0%`、`hyj 45.45% (+3.8 pp)`）。隔离真人服务已指向 `R166_v3_SP1`，85/85 保护资产零变动。

## R166　全 6 头 4,096 局纯零教师自博弈 PPO（`R166_v3_SP1` 首破 `1728.9` Elo，正面 `39-25` 完胜 `ZT3`）

[报告](reports/native-parity-issue30/round166.md) · [索引](reports/native-parity-issue30/round166-index.json)。零修改引擎/门禁/插件代码。基于 `r163_v3_ZT3_schema3_init.pt` 完成 2 轮 × 2,048 局 = **4,096 局全 6 头纯零教师自博弈 PPO**（0% 弱教师、`fb=0`，同步更新全 6 适配器 + Critic + 梯度掩码仅放开新增 6 列 `schema=3` 输入列，`SP1 kl=0.00050/vloss=0.0717`）。1,344 局 7 模型纯零教师 Elo 联赛（`non_term=0, fb=0`）：**`R166_v3_SP1`（`8cd1cee5...`）以 `252/384 (65.62%)` 首破 1700 大关达 `1728.9 Elo`**（领先原冠军 `ZT3 1684.7` **`+44.2 Elo`**，正面交锋 **`39-25 = 60.94%`**，领先 `ZT2` `+85.3 Elo`、领先 `E2` `+228.9 Elo`），晋升为现役纯零教师自博弈总冠军。85/85 保护资产零变动。

## R165　CH-0.7 `FEATURE_SCHEMA_V3` 实机桥接闭环与 2 回合价值自举前瞻消融（`AZ2`/`AZ3` 门禁拒收）

[报告](reports/native-parity-issue30/round165.md) · [索引](reports/native-parity-issue30/round165-index.json)。在 `quest_features.py`、`native_arena.py`、`native_sync.py` 零改 C# 插件打通 CH-0.7 原生帧 `FEATURE_SCHEMA_V3` 语义提取与加载（49/49 单测 PASS），`schema=3` 权重可直接上实机。同步开展 2 回合 Critic 价值自举前瞻消融（`AZ1 → AZ2 → AZ3`，1,344 局 7 模型纯零教师 Elo 联赛 `total_teacher_fallbacks=0`）：虽证实 `schema=3` 特征可将 `gay` 等级区特定卡任务推至 **`87.5% (28/32)`**、`hyj` 8000 经验推至 **`68.8% (22/32)`**，但因当前 Critic MSE 仍高（`0.64–0.84`）且未冻结旧输入列导致 `AZ2`（`1486.0`）/ `AZ3`（`1440.1`）Elo 退化，门禁拒收，保留真实终局续局的 **`R164_v3_AZ1`（Elo `1640.9`，超越 `ZT2 1618.8`）** 为 `schema=3` 基准。85/85 保护资产零变动。

## R164　首轮 100% 无教师 AlphaZero 前瞻自博弈（`R164_v3_AZ1` 击败父代 `ZT3` `36-28` 并自发习得 `gay` 等级区任务）

[报告](reports/native-parity-issue30/round164.md) · [索引](reports/native-parity-issue30/round164-index.json)。零修改引擎/门禁/插件代码。基于 `r163_v3_ZT3_schema3_init.pt` 完成首轮 **0% 弱教师 AlphaZero 前瞻搜索 + 纯零教师自博弈训练**（160 局前瞻搜索采得 424 高信号节点 + 384 局纯自博弈联赛轨迹，放开 `schema=3` 输入层与全 6 适配器 + Critic 联合训练，Value MSE `0.873→0.515`）产出 **`R164_v3_AZ1`（`504b2343...`）**。960 局 6 模型纯零教师 Elo 联赛（`total_teacher_fallbacks=0`）：**`AZ1` 达 `1659.6`（`200/320 = 62.50%`）超越父代 `ZT3`（`1649.8`），正面交锋 `AZ1` `36-28`（`56.25%`）胜出**；在零教师标签下自发学会 `gay` 等级区特定卡任务（`0/32 → 5/32 = 15.6%`）并降低 `RestAndMoveToBackstage` 站立打手浪费率（`75% → 60%`）。85/85 保护资产零变动。

## R163　AlphaZero 路线第 1 步：通用语义特征升级（`FEATURE_SCHEMA_V3`）与纯零教师自博弈 Elo 联赛基线

[报告](reports/native-parity-issue30/round163.md) · [索引](reports/native-parity-issue30/round163-index.json)。新增零卡号白名单通用脚本解析模块 `trainer/sim/quest_features.py`（自动识别任意卡组的 `LocationContains Level` 特定卡名/特征任务、`Experience`/`GainLevel` 经验任务、`Memory` 任务及 `RestAndMoveToBackstage` 站立/横置前排打手状态），在 `arena.py` 实现 `FEATURE_SCHEMA_V3 = 3` 与无损热启动接口 `ArenaNetV3.upgrade_to_schema_v3()`（实测初始漂移严格 **`0.0`**，`test_r163_quest_features.py` 3/3 PASS）。建成首张 **640 局 100% 纯零教师自博弈 Elo 天梯榜**（0% 弱教师参与，`total_teacher_fallbacks == 0`）：**`ZT3` `1693.1`（`70.31%`）> `ZT2` `1611.9`（`57.03%`）> `CF1` `1539.2` > `F2` `1514.0` > `E2` `1500.0`**。238/238 回归零跳过、85/85 保护资产零变动，为 R164 前瞻搜索自博弈（AlphaZero Lookahead Self-Play）就绪。

## Gate E 正式放行 · Issue #30 结项（2026-12-25）

[结项报告](reports/native-parity-issue30/gate-e-closure.md)。经 R141–R161-fix 全链路独立对抗式复核 PASS（0 P0/P1/P2，235/235 回归零跳过，85/85 保护资产零变动）及所有者本机真人实机检验，正式放行 **Gate E**、将 R141–R162 成果合入 `main` 并关闭 **Issue #30**。现役 CH-0.7/标准冠军：**`R160_v3_ZT2`**（`3f713c80...`，CH-0.7 128 局 8 牌组 **`74/113 = 65.49%, p=0.0013`**，标准 8×8 **`65.04%`**）；100% 零教师全自主冠军：**`R162_v3_ZT3`**（`962b9d0e...`，8×8 **`62.30%`** / 3×3 **`66.15%`**，`teacher_fallbacks=0`）；发布插件 DLL：R155 `26e20a5f...`。下一阶段（R163+）将独立推进 Experience 等级区任务与击倒拖后 `yesno` 战术优化。

## R162　100% 零教师突破 `62.30%`（8×8）/ `66.15%`（3×3）与 `choose` 帕累托边界定位

[报告](reports/native-parity-issue30/round162.md) · [索引](reports/native-parity-issue30/round162-index.json)。零修改引擎/门禁/插件代码。诊断确认 `choose` 为 100% 零教师唯一主要短板后，从 `R160_v3_ZT2` 出发冻结适配器 `0,1,2,3`（实测漂移严格 **`0.0`**），仅微调适配器 `4,5` 产出 **`R162_v3_ZT3`（`962b9d0e...`）**：**100% 零教师（全量 `teacher_fallbacks=0`）8×8 512 对跃升至 `319/512 = 62.30%`（`+6.84 pp, p=0.0142`）、旧 3×3 576 对跃升至 `381/576 = 66.15%`（`+9.55 pp, p=0.0004`）**，历史首次反超自身标准口径（`60.74%`）；同步实验 `ZT3b`（`3f3f47ed...`, `2.5 KL(F2) + 0.35 NLL`）得零教师 `59.57%` / 标准 `63.48%`，清晰刻画纯监督解耦微调的帕累托边界，门禁保留 `R160_v3_ZT2` 为标准/CH-0.7 现役冠军、`R162_v3_ZT3` 为 100% 零教师冠军。`G1` PPO 试跑前 5 分片全通后于 `seed=199610182` 留档 1 例 `PRS/S138-043#6 settled reveal zones` L1 边界（失败目录原样保留）。85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R161　空牌库 `RevealUpTo` 刷新 L1 闭环与 `R160_v3_ZT2` 128 局 8 牌组 CH-0.7 实机再破新高（`65.49%, p=0.0013`）

[报告](reports/native-parity-issue30/round161.md) · [索引](reports/native-parity-issue30/round161-index.json)。在 `training_gate.py` 新增 `_wr_before_at()` 并严格失败关闭地补齐空牌库 `RevealUpTo` 刷新 L1 证明（零卡号白名单，新审计指纹 `f012403e...`），真实复现 `PRS/S138-060` 零违例，新增 2 正例 + 6 项对抗反例单测（`test_r143_encore_l1` **8/8 PASS**）。使用已验收 R155 隔离 DLL（`26e20a5f...`）与同槽位 128 局 8 牌组调度完成 **`R160_v3_ZT2`（`3f713c80...`）CH-0.7 实机评测**（vs Guarded V6）：**`113/128 (88.28%)` 严格有效、`74/113 = 65.49%`（`p = 0.001278`，Wilson 95% CI `[56.34%, 73.61%]`，`max_logp_err = 0.0`，39/39 ACT 闭合）**，再度刷新项目全 8 牌组 CH-0.7 实机胜率纪录（超越 `F2 63.72%` / `E2 59.78%` / `P1 55.17%`），其中 `gay` **`9/10 = 90.00% (p=0.0215)`**、`tuizi 73.33%`、`airen_v2 68.75%`、`mxd 68.75%`、`8ytjll 62.50%`、`xingta 62.50%`、`8yfc 58.33%`（7/8 副牌组实机 ≥ 58.33%）。218/218 回归零跳过、85/85 保护资产与 `r138`/`r155` DLL 零变动，未推送，Gate E HOLD，#30 OPEN。`R161-fix` 零训练收口独立复核全部 P1/P2（`training_gate.py` `bool` 冒充与空询问封堵、新指纹 `6a467e7d...`；`audit_opponent_single_targets` 绑定 `audited_payments` 严防 `id!=0` 跳过；`ArenaDriver(model_decisions=None)` 恢复严格向后兼容；`round160-index.json` 计数更正），235/235 回归与 6/6 CH-0.7 实机抽检全通。

## R160　100.000% 零教师闭环（17/17 决策零回退）与 `R160_v3_ZT2` 解耦定向强化（零教师 `39.84%→55.47%`, 标准 8×8 新高 `65.04%`）

[报告](reports/native-parity-issue30/round160.md) · [索引](reports/native-parity-issue30/round160-index.json)。在 `arena.py` 补齐最后 2 项残余回退（`deck_reorder` 加入 `ZERO_TEACHER_SCOPE` 并实现 `_answer_deck_reorder()`、修复无 `uid` 的 `slot_place` 枚举），实测 1,600+ 局 8 牌组全量 **`teacher_fallbacks == 0`**。逐头消融定位零教师 `-24.4 pp` 落差 100% 源于 `mulligan`（平均弃 `4.84/5`）与 `encore`（`100%` 盲目 3 费再演）两个语义反转头；通过 `tools/r160_zt2_mulligan_encore_cf.py` 冻结适配器 `0,1,2,3`（实测漂移严格 **`0.0`**）仅强化适配器 `4,5` 产出 **`R160_v3_ZT2`（`3f713c80...`）**。双留出集 2,176 局实测：**100% 零教师 8×8 512 对由 `39.84%` 飙升至 `55.47% (+15.62 pp, 159:79, p < 1e-6)`、3×3 576 对由 `46.53%` 升至 `56.60% (+10.07 pp, p = 0.0004)`（全量 `teacher_fallbacks=0`）**；标准口径 8×8 达 **`333/512 = 65.04%`** 刷新历史新高。复检确认 `mulligan`/`encore`/`slot_place`/`deck_reorder` 均已超越教师，并将极罕见 `PRS/S138-060` 空牌库 `RevealUpTo` L1 边界留档至 R161 收口。回归全通、85/85 保护资产与 `r138`/`r155` DLL 零变动，未推送，Gate E HOLD，#30 OPEN。

## R159　100% 零教师自主决策闭环（`ZERO_TEACHER_SCOPE`）与 `R158_v3_F2` 128 局 8 牌组 CH-0.7 实机大捷（`63.72%, p=0.0046`）

[报告](reports/native-parity-issue30/round159.md) · [索引](reports/native-parity-issue30/round159-index.json)。在 `arena.py` 补齐最后 5 类残余教师决策（`counter`/`encore`/`end_discard`/`multi`/`number`）并定义 `ZERO_TEACHER_SCOPE`（全部 16 类引擎决策均由 `ArenaNetV3` 自主完成），新增 `test_r159_zero_teacher.py` 实测跨全部 8 副牌组 `fallback == 0` 且 `heuristic == 0` PASS。使用已验收 R155 隔离 DLL（`26e20a5f...`）完成 **`R158_v3_F2`（`da169689...`）128 局 8 牌组 CH-0.7 实机评测**（vs Guarded V6）：**`113/128 (88.28%)` 严格有效、`72/113 = 63.72%`（`p = 0.004554`，`max_logp_err = 0.0`，43/43 ACT 闭合）**，较 `E2` 提升 `+3.94 pp`、较 `P1` 提升 `+8.55 pp`；其中旧 3 牌组达 **`36/47 = 76.60%`** 历史新高（`tuizi 80.0%`、`xingta 75.0%`、`airen_v2 75.0% (+25.0 pp)`），`mxd 68.75% (+12.5 pp)`、`hyj 50.0% (+21.4 pp)`。195/195 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R158　去教师第 2 步（`slot_place` + `choose_multi`）与从 `CF1` 出发两轮 8×8 PPO（`R158_v3_F2`：8×8 `64.26%`、`3×3` 首破 `70.49%`）

[报告](reports/native-parity-issue30/round158.md) · [索引](reports/native-parity-issue30/round158-index.json)。在 `arena.py` 补齐序列化多目标选择 `_answer_choose_multi()` 并完成 `slot_place` 自主接管单测（`test_r158_slot_and_multichoose.py` PASS）。从 `R156_v3_CF1` 出发完成 2 轮 × 1,024 局 8×8 受控 PPO（`CF1 → F1 → F2`，2,048 局 / 64 分片独立 CLI 审计全通、零回滚，`F2 kl=0.00048/EV=0.1372`，SHA256 `da169689...`）。双留出集 4,864 局对比全面刷新历史新高：**8×8 512 对单调跃升至 `329/512 = 64.26%`**（领先 `E2` **`+7.03 pp, p=0.0141`**，`tuizi 85.94%`、`mxd 76.56% (+31.25 pp)`、`xingta 70.31%`、`airen_v2 68.75%`、`8ytjll 67.19%`），**旧 3×3 Dev 576 对首破 70% 达 `406/576 = 70.49%`**；零训练直接开启 `mulligan + slot_place + choose_multi` 的 `F2_expanded`（99.97% 模型自主决策）亦达 `58.79%` 超越 `E2`。194/194 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R157　去教师第 1 步：`mulligan` 起手换牌接入 `ArenaDriver` 与全候选 `level` 反事实消融（`CF2` 门禁拒收）

[报告](reports/native-parity-issue30/round157.md) · [索引](reports/native-parity-issue30/round157-index.json)。在 `arena.py` 新增序列化逐卡起手换牌自主控制（`_answer_mulligan`，零改 `rules.py` 与网络结构，对旧 `SCOPE` 100% 向后兼容，新增 `test_r157_mulligan_and_level.py` PASS），并确认 CH-0.7 `NativeArena.cs` 已原生映射 `PlayEvent`。开展 741 窗全候选 `level` 反事实搜索消融，验证 `K=8` 多臂 argmax 方差过大导致 `CF2`（`26aad448...`）8×8 留出跌至 `54.30% (-2.93 pp)` 被 `gate_decision.json` 自动拦截（`admitted=false`），继续保留 `R156_v3_CF1`（8×8 `61.91%`, 3×3 `67.88%`）为现役冠军起点。193/193 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R156　全 8 牌组 5 大实战恶习反事实前瞻诊断与 `ArenaNetV3` 解耦头定向强化（`R156_v3_CF1`：8×8 `61.91%`、3×3 `67.88%` 历史新高）

[报告](reports/native-parity-issue30/round156.md) · [索引](reports/native-parity-issue30/round156-index.json)。顺手清零 R155 独立复核两项 P2（`native_sync_cost.py` 新增 `audit_opponent_single_targets()` 并接入 `native_verify.py`、入口补 `"SendToBottom"`，新增单测）。Stage 1 在全部 8 副牌组上完成 256 源局 × `K=8` 共 11,760 对配对反事实前瞻推演，精确证实 4 项恶习纠正均具统计显著正收益：`level_color` 升级防卡色（**`+4.38 pp, p=0.000002`**）、`clock_lv3` 3 级跳时钟（**`+4.30 pp, p=0.000010`**）、`t1_first_overplay` 先手 T1 停拍留手牌（**`+4.03 pp, p=0.0140`**）、`low_atk_climax` `t1`/`atk1` 留高潮（**`+4.73 pp, p=0.0126`**），同时自动拦截负收益假说 `attack_mode_underdog`（`-2.82 pp, p=0.0072`）。Stage 2 冻结共享骨干、`attack` 与 `yesno` 头（实测最大漂移严格 **`0.0`**），仅微调 `ArenaNetV3` 4 个解耦适配器（`0,1,2,5`）产出 **`R156_v3_CF1`（`f16d344b...`）**，留出探针 `t1_first_overplay` 纠正率由 `0%→92.66%`、`clock_lv3` `0%→49.37%`、`level_color` `54.95%→62.64%`。Stage 3 双留出集 1,088 局配对验收：**8×8 512 对由 `57.23%` 跃升至 `61.91% (+4.69 pp)`**（`mxd 45.31%→70.31% +25.0 pp`、`8ytjll 56.25%→67.19% +10.9 pp`、`tuizi 78.12%`），**旧 3×3 Dev 576 对由 `63.89%` 跃升至 `67.88% (+3.99 pp)` 刷新项目历史最高纪录**，合并 1,088 对 **`+4.32 pp (230:183, p=0.0235)`**，先手 T1 过度铺场下降 **81.8%**（`506→92`）。192/192 回归零跳过、85/85 保护资产与 `r138`/`r155` DLL 零变动，未推送，Gate E HOLD，#30 OPEN。

## R155　8 牌组 CH-0.7 实机协议全量闭环（`mxd`/`8ytjll` 100%, 4 牌组有效率 `48.4% → 92.2%`）

[报告](reports/native-parity-issue30/round155.md) · [索引](reports/native-parity-issue30/round155-index.json)。零训练、零参数更新、未修改游戏规则引擎/`training_gate.py`/`ppo_trainer.py`/冻结 V6/历史保护资产。精确定位并失败关闭修复 R154 暴露的 6 项 C#/Python 原生协议缺口：`native_sync.py` 放行 `ChooseCharactersFromTargets 1 1` CH-0.7 可选边界与 `SearchLocationForMultipleTargets 0 X`、`_act_blocks()` 仅在原生验签层展开 `*Act1RestSelfSalvageBrainstorm` 宏（精确匹配 `PRS/S138-001` `00cd01da...`，零改 `cards.py`）、`SyncAct.cs`/`native_sync.py`/`native_sync_cost.py` 补齐 `SendSelf Clock` 与 `SendSelf &&& Send` ACT 费用校验、`MixedWindows.cs` 补齐 `0..N` 空池归口、短池强制多选（同步 `native_sync_cost.py`）及对手发起单选窗口（`source.owner != p && !InEffectBody`）放行。零错误编译 R155 隔离 DLL（`26e20a5f...`，17/17 预检 + 13/13 路径隔离 PASS，部署 `r155/workers/w0..w7` 8/8 校验）。同槽位 64 局 CH-0.7 实机复验（`R153_v3_E2` vs Guarded V6）：严格有效率由 **`31/64 (48.44%)` 跃升至 `59/64 (92.19%)`**（`mxd 16/16=100%` 胜 `9/16=56.25%`、`8ytjll 16/16=100%` 胜 `8/16=50.0%`、`8yfc 13/16=81.25%` 胜 `8/13=61.54%`、`gay 14/16=87.50%` 胜 `11/14=78.57%`），总胜率 **`36/59 = 61.02%`**、`max_logp_err = 0.0`、**8/8 ACT 闭合**；合并 R154 旧 4 牌组后，全部 8 副牌组 CH-0.7 实机有效率均达 `81.25%–100%`（合计 `120/128 = 93.75%`）。221/221 回归零跳过、85/85 保护资产与 `r138` DLL 8/8 零变动，未推送，Gate E HOLD，#30 OPEN。

## R154　CH-0.7 多牌组离线审计加固与 256 局 8 牌组实机配对评测（`R153_v3_E2` 59.78%, `gay` 76.92%）

[报告](reports/native-parity-issue30/round154.md) · [索引](reports/native-parity-issue30/round154-index.json)。零训练、零参数更新、未修改规则引擎/C# 插件源码/冻结 V6/历史保护资产。在 `trainer/sim/native_sync_cost.py` 严格失败关闭地加固 3 项 CH-0.7 离线审计边界（`amt>=2` 批量 Stock 支付终态核验、`_teacher_choice` 严格整型游标推进、`audit_empty_targets`/`audit_teacher_multi_targets` 可选多选空池归口，新增 `test_native_sync_cost.py` 2 组正反例单测 10/10 PASS），使 R153 32 局 `8ytjll`/`gay` 探针严格有效率由 `13/32 (40.6%)` 提升至 `20/32 (62.5%)`（`8ytjll 12/16`, `gay 8/16`, `max_logp_err=0.0`）。在轻量化隔离目录 `r154/workers/w0..w7`（R153 DLL `fdf769cf...` 8/8 校验）完成 **256 局 8 牌组 CH-0.7 实机配对评测**（`R153_v3_E2` 128 局 vs `R141_v2_P1` 128 局，对保护版冻结 V6）：**`R153_v3_E2` 达 92/128 有效（`max_logp_err=0.0`, 39/39 ACT 闭合）、55/92 = 59.78%（`p=0.0758`）**，对比 `P1` 87/128 有效、48/87 = 55.17%；共同有效 78 对配对 `E2` 领先 **`+3.85 pp`**（`45/78` vs `42/78`, `p=0.7201`），其中旧 3 牌组配对 **`+4.44 pp`**（`tuizi 73.33%`, `xingta 68.75%`, 零遗忘）、**`gay` 实机 `10/13 = 76.92%`（配对 `7/8` vs `2/8`, `+62.50 pp, 5:0, p=0.0625`）**；同时精准隔离 3 项工程待修点（`mxd`/`8yfc` CH-0.7 挂起、`8ytjll` 缺 `REL`）与 2 项策略短板（`hyj 28.57%`、`8ytjll 63.64%`）。190/190 回归零跳过、85/85 保护资产与 `r138` DLL 8/8 零变动，未推送，Gate E HOLD，#30 OPEN。

## R153　第 7–8 副卡组（`8ytjll` / `gay`）双端打通（Python 100% + CH-0.7 实机）、自审修复与 8×8 全矩阵 `ArenaNetV3` 训练（`141→176` 词表）

[报告](reports/native-parity-issue30/round153.md) · [索引](reports/native-parity-issue30/round153-index.json)。落盘 `decks/ch07/8ytjll.txt`（`2f1ddb57...`，50 张/21 种/0 缺失）与 `decks/ch07/gay.txt`（`5c141220...`，50 张/20 种含 8 张同卡 `CPK/WE53-69`/0 缺失）。在 `effects.py` 与 `rules.py` 补齐 7 项通用 WS 原语（`CannotSideAttack`、`GreatPerformance` 含边路 `direct`/`frontal` 重定向、`CannotUseOwnAct`、`Bounce`、`OpponentWaitingRoom` 检索、`PayCost Rest <N>`、`PayCost SendToBottom <N>`），`test_engine.py` 达 **111/111 PASS**，两套牌组均达 **64/64 (100%)** Python Layered-v2 + `replay=True` 闭环。补齐 C#/Python 原生同步协议（`SendToBottom` 收据、`PayCost` 后置强制 `Discard`、`slot_place` 席位控制门卫），零错误编译隔离 R153 DLL（`fdf769cf...`，17/17 预检 + 13/13 路径隔离 PASS），CH-0.7 32 局实机探针中 `8ytjll` 16/16 完整完局、`gay` 11/16 完局且有效局零样本 `6/7 = 85.71%`（`max_logp_err=0.0`，严格有效由 `4/32` 升至 `13/32`）。将 `R152_v3_S2` 无损扩容至 **176 词表** 完成 8 牌组全矩阵训练：Stage 1 产出 `V3_E0`（`984a391b...`，`gay` 尾部验证集 Top-1 `88.83%→93.59%`，旧 6 牌组 `KL=0.01224`）；Stage 2 完成 2 轮 × 1,024 局 8×8 平衡矩阵受控 PPO（2,048/2,048 局、64/64 分片独立子进程 CLI 审计全通、零回滚，`E1 kl=0.00032/EV=0.1410`、`E2 kl=0.00034/EV=0.1392`）产出 **`R153_v3_E2`（`15880409...`）**。Stage 3 5,440 局双留出：全新 8×8 512 对矩阵留出 **`V3_E2` 达 `279/512 = 54.49%`**（领先 `P1 51.37%` **`+3.12 pp, p=0.3052`**，`tuizi 65.62%`、`xingta 64.06%`、`airen_v2 59.38%`、`gay 54.69%`、`hyj 51.56%`），原 3×3 Dev 576 对 `V3_E0` 追平 `P1`（`64.24%`）、`V3_E2` 达 `62.85%`（高于 6 牌组 `S2 61.98%`）。R153-fix 零训练收口独立复核全部 P1/P2（`training_gate.py` `_is_opponent_row` 严防 `source="opponent"` 伪造绕过、`_paid_encore_draw_suffix` 三行一致与无条件 `q_pay` 身份绑定、`_cross_seat_draw` 无效高潮拒收与对手舞台清理源验证、分层切分与指纹文档补录，新增对抗单测）。188/188 回归零跳过、85/85 保护资产与 `r138` DLL 零变动，未推送，Gate E HOLD，#30 OPEN。

## R152　6 牌组 `ArenaNetV3` 全链路训练（`101→141` 词表，`V3_H2 → S0 → S1 → S2`）与 `8yfc` 100% Python 闭环

[报告](reports/native-parity-issue30/round152.md) · [索引](reports/native-parity-issue30/round152-index.json)。在 `effects.py` 补齐 `CanBeChosen` 条件判断（`test_engine.py` **109/109 PASS**）并在 `training_gate.py` 严格失败关闭地收口 `8yfc` 跨回合 `RevealUpTo` L1 边界（新指纹 `66979839...`，零卡号白名单，新增多请求/前排清理对抗单测 `test_r143_encore_l1` **6/6 PASS**），实现 **`8yfc` 64/64 (100%)** 及全部 6 副牌组（`tuizi + xingta + airen_v2 + hyj + mxd + 8yfc`）100% Python Layered-v2 + `replay=True` 闭环。在 `arena.py` 新增 `ArenaNetV3.expand_vocab(...)` 支持 `v2/v3` 通用无损词表扩容（`101 → 141` 词表、`0.0` 旧卡漂移）。完成 6 牌组全链路训练：Stage 1 锚定产出 `V3_S0`（`9c2e7340...`，`mxd+8yfc` Top-1 `84.45% → 88.54%`，旧 4 牌组 `KL=0.01076`）及 141 词表无损对手镜像 `H2_141`/`P1_141`；Stage 2 完成 2 轮 × 1,152 局 6×6 受控 PPO（2,304/2,304 局、72/72 分片独立子进程 CLI 审计全通、零回滚，`S1 kl=0.00035/EV=0.1394`、`S2 kl=0.00030/EV=0.1364`）产出 **`R152_v3_S2`（`0b3c13ac...`）**。Stage 3 双留出（5,760 局）：全新 6×6 576 对留出 **`V3_S2` 达 `337/576 = 58.51%`**（领先 `P1 54.69%` **`+3.82 pp, p=0.1875`**，`airen_v2 70.83%`、`xingta 66.67%`、`tuizi 63.54%`、`hyj 55.21%`、`mxd 46.88%`、`8yfc 47.92%`），原 3×3 Dev 576 对 `61.98%`（ACT 保留 500 次）无灾难性遗忘。181/181 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R151　`mxd` 与 `8yfc` 通用 WS 规则原语补齐与 128 局 Python Layered-v2 扫雷验收（零训练）

[报告](reports/native-parity-issue30/round151.md) · [索引](reports/native-parity-issue30/round151-index.json)。零训练、零参数更新、未修改 `training_gate.py` / C# 插件 / 历史保护资产。在 `effects.py` 与 `rules.py` 补齐 13 项通用 WS 规则原语（`//` 注释剥离、`StockSwap`、`FreeSideAttack`、`TargetsContain`、`InSavedTargets`、`SendSelf BottomOfStock`、`Peek BottomOfStock`、`OpponentChooseCardsFromTargets`、`Change`、`MillUpTo`、`ForEachTarget`、`AddToXValue`、`DoubleSoul`、卡组底 `Reorder`），新增 5 项正式规则单测（`test_engine.py` **108/108 PASS**）。64 局 Python Layered-v2 + `replay=True` 扫雷：**`mxd` 由 `0/32` 跃升至 `64/64 (100%)` 零拒收（`max_logp_err=3.81e-6`，`P1` 零样本 `32/64=50.00%`）**；**`8yfc` 由 `1/32` 跃升至 `55/64 (85.94%)` 零 L0 异常/零未支持命令（`max_logp_err=4.77e-6`，`P1` 零样本 `30/64=46.88%`）**，其余 9 局为 `PRS/S138-043` 严格 `RevealUpTo` L1 边界。174/174 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。R151-fix 已收口独立复核全部 P1/P2（`Change` 原槽无询问放置并清理 3 处死分支、`StockSwap` 对齐 CH-0.7 移除多余预洗、`round148-index.json` 哈希笔误与 `extra_vocab` 非空校验），`xingta` 16/16 + `mxd` 16/16 `replay=True` 全通。

## R150　4 牌组 `ArenaNetV3` 全链路训练（`V3_H0 → H1 → H2`）、192 局 CH-0.7 实机验证与 `mxd`/`8yfc` 卡组落盘

[报告](reports/native-parity-issue30/round150.md) · [索引](reports/native-parity-issue30/round150-index.json)。在 `arena.py` 为 `ArenaNetV3.from_v2_checkpoint` 新增 `extra_vocab` 无损扩容（`79 → 101`）并在 `native_sync.py` 放行 `network_version>=3` 的 `vocab>=79` 校验。完成 4 牌组（`tuizi + xingta + airen_v2 + hyj`）全链路训练：Stage 1 零遗忘锚定产出 `V3_H0`（`9947d653...`，`hyj` Top-1 `83.49%→90.71%`、旧 3 牌组 `KL=0.02245`）；Stage 2 完成 2 轮 × 1,024 局 4×4 受控 PPO（2,048/2,048 局独立 64 分片 CLI 审计全通、零回滚，`H1 kl=0.0003/EV=0.1415`、`H2 kl=0.00035/EV=0.1382`）产出 **`R150_v3_H2`（`3588ed0f...`）**。Stage 3 双留出（4,352 局）：4×4 512 对单调攀升 `P1 56.45% → H1 57.81% → H2 58.98% (+2.54 pp, p=0.353)`，旧 3×3 Dev 576 对 `63.19%` 零灾难性遗忘。Stage 4 CH-0.7 192 局实机配对（冻结 R138 DLL `235859d7...`）：`V3_H2` 75/96 有效（`max_logp_err=0.0`、`62/62` ACT 闭合）、`xingta` 镜像达 **`13/16 = 81.25% (p=0.0213)`**，共同有效 64 对领先 `P1` **`+4.69 pp`（`40/64` vs `37/64`, `p=0.6291`）**。同步新增官方 MCP 席位桥接器 `tools/ws_arena_mcp_bridge.py`，并落盘桌面两套新卡组 `decks/ch07/mxd.txt`（`1addf34b...`）与 `decks/ch07/8yfc.txt`（`a5ec0ebf...`）（各 50 张、20 种、0 缺失、0 `HandAction`）且完成 32 局 Layered-v2 缺口定位（留待 R151 补齐）。169/169 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R149　第 4 副牌组 `hyj`（`CPK/WE53`）接入、通用 WS 规则补齐、64/64 Python 闭环与 CH-0.7 实机探针（零训练）

[报告](reports/native-parity-issue30/round149.md) · [索引](reports/native-parity-issue30/round149-index.json)。零训练、零参数更新、未修改 C# 插件。正式落盘 `decks/ch07/hyj.txt`（50 张、22 种 `CPK/WE53-*`，0 缺失、0 `HandAction`）。在 `rules.py` 与 `effects.py` 补齐 8 项通用 WS 规则原语（`Experience`/`GiveSelfInLevel`、`PayCost SendSelf Hand`、`HasSpecificMarker`、`Refresh`、`TargetFacing`、`LoadTargets`、`ScheduleEffectForTargets EndOfMyTurn`、`Sunder`），新增 5 项正式单测（`test_engine.py` **103/103 PASS**）。64 局 `hyj` Python Layered-v2 扫雷由 `1/12` 跃升至 **`64/64 (100%)` 准入且 `64/64` 完整 `replay=True` PASS（零拒收、`max_logp_err=3.81e-6`，零样本 `P1` 胜 `27/64=42.19%`）**。在 `native_sync.py`/`native_sync_cost.py` 补齐对应通用 ACT 费用正则后，CH-0.7 实机 32 局 `hyj` 镜像探针（原冻结 R138 DLL `235859d7...`）由 `6/32` 升至 **`18/32` 有效（`max_logp_err=0.0`，`5/5` ACT 闭合，零样本 `P1` 胜 `11/18=61.11%`）**，其余 12 局为冻结 C# 插件自身 ACT 费用白名单。164/164 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R148　R147 复核 P1/P2 收口、`ArenaNetV3` 首轮生产 PPO 与首次 CH-0.7 192 局实机验证（`max_logp_err=0.0`, `airen_v2` 76.67%）

[报告](reports/native-parity-issue30/round148.md) · [索引](reports/native-parity-issue30/round148-index.json)。收口独立复核全部 P1-01（`r134_independent_audit.py` `network_version>=2`）、P2-01（`training_gate.py` 早离场 `len==3` 与严格整型 `seq`）与 P2-02（`PPOUpdater` 禁止非零 `card_id_dropout_p`）。完成 `ArenaNetV3` 首轮 1,152 局受控三牌组 PPO（`V3_clk → V3_1`, `0b98541f...`，36 分片独立 CLI 审计 PASS，410 步更新、`kl=0.00063`、`R113_EV=0.1429`、零回滚）。双 576 对 Python 留出：`V3_clk` 合并 62.85%（Dev 64.41%）、`V3_1` 合并 61.89%（Confirm 62.15%）。择优以 `V3_clk` 完成 **`ArenaNetV3` 首次 CH-0.7 实机 192 局三牌组镜像配对验证**（隔离 DLL `235859d7...`，对保护版冻结 V6）：`V3_clk` **91/96 有效（`max_logp_err=0.0`, `64/64` ACT 闭合）**，总体 **`57/91 = 62.64% (p=0.0206)`**，**`airen_v2` 镜像创历史新高 `23/30 = 76.67% (p=0.0052)`（较 `P1` `+6.67 pp`）**；共同有效 89 对上 `V3_clk vs P1 = -2.25 pp (3 vs 5, p=0.7266)`（`V3_clk` 实机 Lv3 跳 Clock 达 `21.1%` vs `P1 0.0%`，但 Lv1/Lv2 残留 `12.4%/20.0%` 跳过拖累 `xingta 0 vs 3`）。继续保留 `R141_v2_P1` 为现役基准，`ArenaNetV3` 全链路生产验证正式通关。159/159 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R147　`ArenaNetV3` 架构升级（6 组决策解耦残差头 + 语义门控卡牌表征）、零干扰实证与未见 `bd2` 零样本泛化基准

[报告](reports/native-parity-issue30/round147.md) · [索引](reports/native-parity-issue30/round147-index.json)。在 `arena.py` 实现 `ArenaNetV3`（`network_version=3`, `width=192`, 69.5 万参数）并全链路接入工厂、PPO、审计与原生桥接：6 组决策解耦零初始化残差适配器（支持 v2 零误差热启动）+ 语义门控 `card_id_gate` 与训练期 `card_id_dropout_p`；新增 `test_r147_arenanet_v3.py` 6/6 PASS（6 决策组等变性/Padding 隔离误差 `0.0`、Actor/Critic 零重叠、单组更新对其他组漂移 `0.0`）。实验 A（`P1 → V3_clk`, `fb433be2...`, 仅训 `group_adapters.1` 24.8K 参数）：非 `clock` 漂移严格 **`0.0`**，`airen_v2` `use_act` 完整保留（Dev `614` / Confirm `669`，彻底消除 R146 `-33%` 干扰），`airen_v2` 合并 **`0.00 pp`**，Dev 达 **`64.41%`（`371/576`）**，`airen_v2_vs_tuizi` 双留出均提升 **`+6.25 pp`**，正式通过 `gate_decision.json` 下游准入。实验 B（100% OOV 未见第 4 副牌组 `bd2` 17/17 OOV 同预算 BC 对照）：`BC-v3` 在已见 3 牌组 Top-1（88.40% vs 87.95%）与 `choose`（50.10% vs 48.07%）领先，128 对 `bd2` 零样本实战 **`28.91%` vs `25.00%`（`+3.91 pp`）**。159/159 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN；建议对 R144–R147 开展独立复核后再启动 v3 生产 PPO 与 CH-0.7 实机验证。

## R146　全三牌组通用 WS 盲区配对反事实诊断（`clock_lv3 +5.97 pp`）与共享骨干干扰门禁拦截（`U1`/`U1b`）

[报告](reports/native-parity-issue30/round146.md) · [索引](reports/native-parity-issue30/round146-index.json)。Stage 1 对 `R141_v2_P1` 开展全三牌组 144 局 × K=8 配对反事实诊断（923 窗 / 14,768 分支，50% 自对弈 + 50% 启发式，严格不交种子段）：证实 **`clock_lv3` 跳 Clock 在三牌组全面为正（`+5.97 pp`, `41 vs 20, p=0.0099`；`tuizi +9.77 / airen_v2 +6.34 / xingta +1.62 pp`，`3-3..3-5` 达 `+9.1..+11.9 pp`）**，而 `play_event`（`-2.50 pp`）与 `yesno_decline`（`-1.89 pp`）为负向被门禁拒绝。Stage 2 开展两版 `clock_lv3` KL 锚定微调并在双 576 对留出集检验：`U1`（`000d8d3f...`）将 `tuizi` 双留出同步推高 `+5.21 pp` 但 `clk01` 泄漏至 `14.9%`；`U1b`（`e673d8c6...`）以 50% `clk012` 过采样将 `clk01` 压至 `0.175%` 并在 Confirm 推高 `xingta +5.21 pp`，但共享 `state_enc`/`cat_head` 更新导致 `airen_v2` `use_act` 骤降 33%（`624→417`），两版均被 `gate_decision.json` 自动拦截，未进入下游 PPO。继续保留 **`R141_v2_P1`** 为现役三牌组实验基准。153/153 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R145　CH-0.7 `airen_v2` 跨牌组失分根因拆解（64 局 V6-vs-V6 结构基线 + 187 局 `P1` 实机决策诊断，零训练）

[报告](reports/native-parity-issue30/round145.md) · [索引](reports/native-parity-issue30/round145-index.json)。零训练、零参数更新。在与 R144 `P1_96` 完全相同的 64 组种子上完成 CH-0.7 保护版 V6 vs V6 结构基线（56/64 有效，8 局 `airen_v2` 侧 V6 NRE 严格剔除）：V6 自己执 `airen_v2` 对 V6 `tuizi` 仅 **`4/24 = 16.67%`**、对 V6 `xingta` 仅 **`3/32 = 9.38%`**，合计 **`7/56 = 12.50%`**；同 56 组种子上 `R141_v2_P1` 达 **`17/56 = 30.36%`**（领先 V6 **`+17.86 pp`**，胜率为 V6 的 **2.43 倍**，McNemar `p=0.0639`），证实 `airen_v2` 跨牌组低胜率主因系卡组天然克制，`P1` 已在全部 3 副牌组全部维度超越保护版 V6。同步定量分析 187 局 `P1` 实机 `airen_v2` 日志，精准定位 3 项跨牌组通用策略盲区（继承自教师示范）：Level 3 跳 Clock **`0/247 (0.0%)`** + `SFN/S108-T13` 自伤接受 **`276/276 (100%)`**、`play_event` **`8/269 (3.0%)`**、`move` **`7/4121 (0.17%)`**。153/153 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R144　从 `R141_v2_P1` 出发两轮三牌组受控 PPO（`P1 → S1 → S2`）、Encore 高潮提前离场 L1 补齐与 192 局 CH-0.7 实机配对验证

[报告](reports/native-parity-issue30/round144.md) · [索引](reports/native-parity-issue30/round144-index.json)。S1 采样暴露 1 例合法规则边界（`seed=194900220` 第 12 回合 `Pay SendClimax WaitingRoom` 使高潮提前离场，Encore 高潮区已空），在 `training_gate.py` `_verify_encore_climax_cleanup` 补齐严格失败关闭的 2 步离场校验并新增正反例单测（`test_r143_encore_l1` 5/5 PASS，新指纹 `73bf63ed...`）。以 `R141_v2_P1` 为起点完成 2 轮 × 1,152 局三牌组受控 PPO（`P1 → S1(580b51d5...) → S2(dcd9733f...)`，`actor_lr=1.0e-5`，2,304/2,304 局独立子进程 36 分片重放审计全通，零回滚，`kl=0.0005`，`R113_EV=0.1420 → 0.1441`）。双 576 对 Python 留出（5,760 局）：`P1 63.11%` vs `S1 62.59%` vs `S2 62.93%`（`S2` 仅在 `airen_v2_vs_tuizi` 合并 `+6.25 pp`）。CH-0.7 实机 96 组配对验证（192 局，隔离 DLL `235859d7...`，对保护版冻结 V6，共同有效 **87 对**，`max_logp_err=0.0`，**259/259** ACT 闭合）：`P1 32/87 (36.78%)` vs `S2 30/87 (34.48%)`（配对 `-2.30 pp`, 仅 `3 vs 5` 翻转, `p=0.7266`；`airen_v2` 跨牌组 `-3.39 pp, p=0.6875`；已见镜像 `0.00 pp, p=1.0`）。定量证实纯小步长 Python 池 PPO 已达平台期，**不晋升 `S2`，继续保持 `R141_v2_P1` 为现役三牌组实验基准**。153/153 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R143　Encore 双路径公共 L1 证明修复与 R141/R142 工程卫生全量收口（零训练）

[报告](reports/native-parity-issue30/round143.md) · [索引](reports/native-parity-issue30/round143-index.json)。零训练、零参数更新。按 Codex R141+R142 复核要求，在 `training_gate.py` 实现两条 Encore 公共 L1 证明路径（`_paid_encore_draw_suffix` 路径 A 与 `_paid_decline_encore_cleanup` 路径 B，并收紧 `_reveal_boundary` 带 `turn_draw` 拒收分发）；4 个真实阻断局（`P2 194310718`、`Q1 194800705`、`C1/P1 194400436`）全部 `replay=True PASS`（`max_prob_err=0.0`，`max_logp_err<=2.86e-6`），新增 `test_r143_encore_l1.py`（4/4 PASS，含 38 项对抗反例）。同步收口 P1-01（`validate_resume_round` 强制种子/有限 LR/严格整数/`deck_pool`）、P1-02（`verify_disjoint_seed_sets` 展开冲突检查 + `round141.md` 勘误）、P2-01（`strict_kl_loss` 独立教师概率校验 + 全 `p_ref>0` 有限性）、P2-02（`round142.md` 合并 McNemar `p=0.000606` + 双路径根因勘误）与 P2-03（`gate_decision.json`）。用新版核心审计器在独立 `r143/p1_reaudit_fix/` 目录重放历史 P1 全部 36 分片（1,152 局 / 103,779 转移，`audit_sha256: 999d0df6...`，新指纹 `ba964f02...`）全部 PASS 且轨迹摘要比特级一致（R141 与 R143 原清单均保留不变）。R143-fix 同步补齐无证据绕过防护（`Encore → Clock` 强制验证）、`PayCost Discard <N>` 数量/身份/严格 bool `paid` 绑定、owner 50 卡 UID 合法区间，并将 `verify_disjoint_seed_sets()` 与 `gate_decision.json` 下游门禁接入生产入口。152/152 回归零跳过、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R142　三牌组 ACT 消融（`D1` 门禁拒收）、`SFN/S136-002` L1 根因定位与首份全 3×3 CH-0.7 实机矩阵（`P1` 跨牌组 59.34%, 全矩阵 61.44%）

[报告](reports/native-parity-issue30/round142.md) · [索引](reports/native-parity-issue30/round142-index.json)。零修改核心引擎/审计/插件/冻结 V6。对 `R141_v2_P1` 开展全三牌组 288 局 × K=8 ACT 反事实诊断（1,179 窗），证实 `tuizi` ACT 平均负收益（`-6.01 pp`）、`xingta` 呈卡级分化；共享 `use_act` 类别微调产物 `D1`（`c05a2375...`）在 576 组开发留出集触发门禁拦截（`xingta -19.27 pp vs B3, p=0.00016`）并严格拒收。精确锁定 `P2`/`Q1` 触发的 `SFN/S136-002` Encore 阶段 `RevealUpTo` L1 边角（`PayCost` 后 1 卡刷新惩罚接跨回合抽牌超出 `_encore_draw_suffix` 窄前提），留待 R143 专项审查收口。完成 **CH-0.7 实机 256 局 3×3 跨牌组验证**（隔离 DLL `235859d7...`，总有效 `244/256 = 95.31%`，`max_logp_err=0.0`）：**`R141_v2_P1` 全部 6 组跨牌组达 `108/182 = 59.34%`（`p = 0.0142`，`156/156` ACT 闭合）**（`tuizi_vs_xingta 82.14%`、`xingta_vs_airen_v2 80.65%`、`tuizi_vs_airen_v2 75.00%`）；同条件配对 `airen_v2` 跨牌组领先 `A2` **`+13.56 pp`**（`13 vs 5`, `p=0.0963`；合并 R141+R142 共 122 对达 **`+18.85 pp, 33 vs 10, p=0.000606`**）。合并 R141 镜像后，`R141_v2_P1` 建成首份完整 3×3（9/9 对局）CH-0.7 实机矩阵：**`188/306 = 61.44%`**（`tuizi 75.56%`、`xingta 70.33%`、`airen_v2 44.80%`，`302/302` ACT 闭合）。146/146 回归、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R141　`airen_v2` ACT 反事实战术锚定与三牌组受控 PPO（`A2 → C1 → P1`）：CH-0.7 实机 `airen_v2` 57.81%（+23.81 pp, p=0.0041）+ 已见镜像 71.67%

[报告](reports/native-parity-issue30/round141.md) · [索引](reports/native-parity-issue30/round141-index.json)。收口 Codex R140 全部三项卫生建议（`r139_3deck_ppo.py` 续跑配置核验 + 严禁清理 `failed_run_evidence.json`、KL 正概率有限性断言、全流程不交种子段，新增 `test_r141_hygiene.py` 6/6 PASS）。阶段 1 对 `R140_v2_A2` 做 192 局 × K=8 配对 ACT 反事实诊断（1,058 窗），定量发现 `SFN/S108-017`（`+12.81 pp`）、`SFN/S136-001`（`+2.60 pp`）与 `SFN/S136-005`（`-8.02 pp`）的真实收益分化。阶段 2 以正/负反事实信号 + `airen_v2` 非 ACT 锚定 + `xingta` 1.5× 加权 `B3` 锚定产出 `R141_v2_C1`（`550834ce...`，留出探针 `pos_p=0.4185`、`R113_EV=0.1446`）。阶段 3 完成 1 轮 1,152 局独立 CLI 审计受控 PPO 产出 **`R141_v2_P1`（`255081da...`，`kl=0.00042`、`R113_EV=0.1452`）**（`P2` 第 718 局因罕见 `SFN/S136-002` `RevealUpTo` L1 失败关闭并登记）。双 576 组 Python 留出验证：`P1` 在原开发集达 **`64.24%`（`+7.47 pp vs A2, p=0.0023`）**、全新确认集达 **`62.09%`（`+9.57 pp vs B3, p=0.00017`；`airen_v2 60.73%, +12.57 pp vs A2, p=0.0160`）**。**CH-0.7 192 局实机对照**（隔离 DLL `235859d7...`，总有效 `187/192 = 97.40%`，`max_logp_err=0.0`）：**`airen_v2` 镜像 `P1` 64/64 有效、胜 `37/64 = 57.81%`（`142/142` 实机 ACT 闭合）vs `A2` `22/63 = 34.92%`（`0/737` ACT），同条件配对 McNemar `+23.81 pp (20 vs 5, p=0.004077)`**；已见牌组镜像 **`43/60 = 71.67% (p=0.0011)`**（`tuizi 21/30 = 70.00%`、`xingta 22/30 = 73.33%`），三副牌组首次在真实 CH-0.7 全部领先保护版冻结 V6。146/146 回归、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R140　`airen_v2` 零遗忘 BC+KL 锚定与三牌组受控 PPO（`B3 → A0 → A1 → A2`）双端突破

[报告](reports/native-parity-issue30/round140.md) · [索引](reports/native-parity-issue30/round140-index.json)。诊断发现 `B3` 在 `airen_v2` 上 `choose` 仅 `45.9%` 一致率。阶段 1 以 512 局 `airen_v2` 教师示范（`66,729` 帧）+ 256 局 `tuizi/xingta` 冻结 `B3` 软分布 KL 蒸馏锚定（`45,182` 帧）微调产出 `R140_v2_A0`（`airen_v2` Top-1 准确率 `91.93%`，`seen_kl=0.00519`）。阶段 2 接两轮三牌组受控 PPO（`A0 → A1 → A2`，每轮 1,152 局、2/2 独立 CLI 审计 PASS、零回滚，`kl=0.00030–0.00035`）。Python 3×3 576 组留出（2,304 局完整重放）：**`R140_v2_A2`（`ac775a99...`）将 `airen_v2` 全部胜率由 `33.85%` 提升至 `45.31%`（`+11.46 pp, p=0.0230`），`airen_v2` 镜像由 `29.69%` 跃升至 `56.25%`（`+26.56 pp, p=0.0015`）**，总胜率 `56.77%`。CH-0.7 128 局实机验证（隔离 DLL `235859d7...`，总有效率 **125/128 = 97.66%**、`12/12` ACT 闭合、`180` 检索、`396` 支付、`max_logp_err=0.0`）：`airen_v2` 镜像 `A2` **`11/31 = 35.48%`** vs `B3` `8/32 = 25.00%`（配对 **`+9.68 pp`**，达 R139 纯 PPO 增益的 ~3 倍）；`A2` 已见牌组镜像 **`37/62 = 59.68%`**（`xingta 22/32 = 68.75%`、`tuizi 15/30 = 50.00%`）无灾难性遗忘。同时发现 `A2` 在 `airen_v2` 实机 ACT 发动降至 `0/342`，R141 建议补充 `airen_v2` ACT 反事实信号冲击 `50%+`。140/140 回归、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R139　`tuizi + xingta + airen_v2` 三牌组混合受控 PPO（`B3 → T1 → T2 → T3`）与 128 局 CH-0.7 实机验收

[报告](reports/native-parity-issue30/round139.md) · [索引](reports/native-parity-issue30/round139-index.json)。完成 18 局 3×3 冻结预检（18/18 PASS）。首试 `actor_lr=1.6e-5` 在 `T1` 第 184 步因新牌组分布偏移触发 `ratio_min=0.0545<0.10` 并完整回滚（`rollback_verified=true`、183 步完整日志留档）。以 `actor_lr=1.0e-5` 完成三轮 × 1,152 局（共 3,456 局、294,930 转移、108 分片，3/3 独立子进程 CLI 审计 PASS、零回滚，`kl=0.00043–0.00056`）。Python 3×3 576 组留出（2,304 局 100% 完整重放）：峰值 **`R139_v2_T2`（`cddf0751...`）达 `330/576 = 57.29%`**（`+2.60 pp vs B3 54.69%, p=0.1633`），三牌组同步正增长零遗忘（`tuizi +5.73 pp`、`xingta +1.04 pp`、`airen_v2 +1.04 pp`，镜像 `+6.77 pp`）。CH-0.7 128 局实机验证（隔离 DLL `235859d7...`，对保护版冻结 V6，总有效率 **123/128 = 96.09%**、`33/33` ACT 闭合、`175` 检索、`max_logp_err=0.0`）：`airen_v2` 镜像 `T2` **`32/32` 有效**胜 `9/32 (28.12%)` vs `B3` `30/32` 胜 `8/30 (26.67%)`（配对 `+3.33 pp, p=1.0`，27/30 局结果一致）；`T2` 已见牌组镜像 `36/61 = 59.02%`（`tuizi 61.29%`、`xingta 56.67%`）无灾难性遗忘。实证表明纯低步长 on-policy PPO 在无新牌组示范时难以快速突破 `airen_v2` 专属战术，R140 建议先为 `airen_v2` 做轻量 BC/反事实锚定再接三牌组 PPO。140/140 回归、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R138　多牌组原生同步协议公共补齐、L1 修复与第 3 副牌组（`airen`）CH-0.7 64 局实机闭环（95.31% 有效）

[报告](reports/native-parity-issue30/round138.md) · [索引](reports/native-parity-issue30/round138-index.json)。零训练、零生产参数更新。完成四项公共机制补齐（零逐卡特判）：(1) 隔离版插件 DLL（`235859d7...`，部署至独立 `r138\workers`，17/17 预检 + 13/13 路径隔离 PASS）与 Python 同步将 `SearchLocationForTargets Deck` 统一纳入 `tx_token_v1` 对象令牌及末牌风险审计；(2) `native_active.py` 仅在活跃 `paid=True` 结算窗内放行 `PayCost HandClock` 教师回退；(3) `native_sync.py` 支持多 ACT 块按 `(cost, lines_sha256)` 唯一匹配；(4) `training_gate.py` 新增严格 `_attack_cross_turn_draw()` 修复 `Attack` 阶段跨席 `RevealUpTo` 抽牌误拒（R137 `airen vs bd2` slot 461 复验通过，`max_logp_err=7.15e-7`）。CH-0.7 第 3 副牌组 `airen` 镜像 64 局实机验证（对保护版冻结 V6，严格 `native_verify.py`）：总有效率 **`61/64 = 95.31%`**（`A2_guarded` **32/32 = 100%**，胜 `8/32 = 25.00%`；`R136_v2_B3` **29/32 = 90.63%**，胜 `8/29 = 27.59%`，其余 3 局均为已知 float32 `sync: policy` 舍入检查，零协议/审计异常），107 次检索、8/8 ACT 闭合、52 次支付审计全通且 `max_logp_err = 0.0`；配对 McNemar `B3 vs A2 = 0.0 pp (p=1.0)`，定量证实 2 牌组模型在未见牌组上的零样本鸿沟（`27.59%` vs 已见牌组镜像 `65.29%`）。98/98 正式规则、34/34 单测、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R137　零训练多牌组泛化摸底（4×4 Python 矩阵 + CH-0.7 `bd2` 实机探针）与回滚取证收口

[报告](reports/native-parity-issue30/round137.md) · [索引](reports/native-parity-issue30/round137-index.json)。零训练、零生产参数更新。收口 Codex R136 遗留回滚取证缺陷（修复 `upd.total_updates_executed` 字段、`PPOUpdater.update()` 异常保留 `exc.step_logs`/`last_step_logs`、NaN 故障注入单测验证及 R135/R136 报告措辞修正）。词表与规则审计确认 `bd2` 为 0 OOV（17/17）、`airen` 为 2 OOV（14/16）。Python 4×4 零训练泛化矩阵（1,536 局，对 `HeuristicDriver`）：`R136_v2_B3` 总胜率 **`256/509 = 50.29%`**，未见牌组（`bd2/airen`）**`88/253 = 34.78%`**（配对领先 `A2_guarded` `+5.93 pp, p=0.1374`；全矩阵领先 `P3` `+3.74 pp, p=0.0530`；`bd2` 镜像 `17/32 = 53.12%` vs `A2 37.50%`），同时暴露 `airen vs bd2` 中 `bd2` 卡牌 `BRD/W139-002#29` 的 1 处 `RevealUpTo` L1 边界与 `bd2` 跨牌组 2 局 L0 截断。CH-0.7 实机 `bd2` 镜像 64 局探针（`A2` 32 + `B3` 32）严格失败关闭，仅 `4/64` 有效（60/64 `SYNC_ABORT`），精确暴露第 3 副牌组原生同步协议的 4 个真实阻塞：`sync: ACT ordinal`（33 局）、`main_action teacher_unrepresented_native_action`（16 局）、`unexpected_model_delegation`（9 局）与 `duplicate payment`（2 局）。98/98 正式规则、31/31 单测、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R136 / R137-ArmC　Actor 步长三档消融闭合（8e-6 / 1.6e-5 甜点 / 2.4e-5 上界）、4 分格 64.65% 与 CH-0.7 镜像 65.29%

[报告](reports/native-parity-issue30/round136.md) · [索引](reports/native-parity-issue30/round136-index.json)。修复 Codex R135 全部三项工程 P1（禁止续跑自算审计哈希、更新前重算磁盘 SHA + 完整回滚检查、修复 Python 留出 ACT 计数）；经所有者授权仅对 `ArenaNet v2` 批量 GEMM 容差设为 `2e-5`（单步重放 `<=1e-5` 与 v1 不变）。以 `P3` 为起点跑 3 轮 × 1,024 局 `actor_lr=1.6e-5` 强对手池 PPO（`B1→B2→B3`，零回滚，3/3 独立子进程 CLI 分片审计 PASS，`kl≈0.00070`，`R113_EV≈0.146`）。4 分格 Python 512 组全新留出：**`R136-v2-B3` 达 `331/512 = 64.65%`**（统计显著击败 `P3` **`+5.47 pp, p=0.0084`**，高于 `M3 60.94%` 与 `P6 63.09%`，ACT 98 次）。256 局 CH-0.7 实机双验证（`max_logp_err=0.0`，18/18 ACT 闭合）：128 槽位回归 **`73/120 = 60.83% (p=0.0221)`**（镜像 `39/60=65.00%`，配对领先 `A2 +20.87 pp, p=0.0009`）；128 局全新盲测 `65/118 = 55.08%`（镜像 `40/61=65.57%`）；256 局合计 `138/238 = 57.98% (p=0.0163)`，同卡组镜像累计 **`79/121 = 65.29% (p=0.000983)`**。Arm C（`actor_lr=2.4e-5`）在 `C1`（独立审计 PASS）触发硬门禁 `ratio_min=0.022853<0.10` 并完整回滚（`failed_run_evidence.json` 5/5 回滚项核验通过），精确锁定 `1.6e-5` 为当前稳定最优步长。98/98 正式规则、31/31 单测、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R135　强对手池 + 镜像自对弈受控 PPO（P3 → M1 → M2 → M3）与 CH-0.7 128 局同槽位对照

[报告](reports/native-parity-issue30/round135.md) · [索引](reports/native-parity-issue30/round135-index.json)。落实 Codex R134-Fix2 全部条件，补齐 `feature_schema_version`/`policy_arch_version` 摘要绑定、`expected_checkpoint_sha` 触发 `must_bind` 及分片目录并发独立审计。以 `R132-v2-P3` 为起点完成 3 轮 × 1,024 局（共 3,072 局、32 分片/轮全量落盘，独立子进程 CLI 审计 3/3 PASS，强制 `require_admission_binding=True`）强对手池 + 镜像自对弈受控 PPO，零回滚产出 `M1 → M2 → M3`（`kl=0.00025–0.00040`，`R113` Critic EV `0.1573 → 0.1505 → 0.1485`，采集对 `P6` 胜率由 `45.7%` 升至 `50.8%`）。Python 512 组留出（2,560 局全量重放通过）：`P3 50.20% → M1 52.34% → M2 53.12% → M3 53.52%`（`+3.32 pp, p=0.1250`；`P6 56.25%`）。CH-0.7 128 局同槽位实机对照（对保护版冻结 V6，新版严格验收器）：`R135_v2_M3` **`72/119 = 60.50% (p=0.0274)`**、`13/13` ACT 闭合、`max_logp_err=0.0`；配对 McNemar：`M3 vs A2 +20.18 pp (p=0.0014)`、`M3 vs P3 -1.75 pp (p=0.7905)`、`M3 vs P6 +0.84 pp (p=1.0`，仅 3/119 局分歧）。98/98 正式规则、31/31 单测、85/85 保护资产零变动，未推送，Gate E HOLD，#30 OPEN。

## R134 / R134-Fix　审计闭环收口、608 局零漂移重验与 384 局 CH-0.7 同条件实机对照（A2 / P3 / P6）

[报告](reports/native-parity-issue30/round134.md) · [索引](reports/native-parity-issue30/round134-index.json)。零训练、零参数更新。完成审计闭环及 Codex 独立复审提出的全部 6 项收口修复（`tools/r134_independent_audit.py` 真实 `verify_layered_v2` 签名 + 逐局重建 `RLTrajectory` 比特级绑定 + 临时目录自检后原子落盘；`native_verify.py` 强制 `reset` 首位及种子/牌组绑定；`native_sync_cost.py` 精确 `matches` / 强制 `ordinal` / `lines_sha256` 绑定；`training_gate.py` `require_identity_fields` 与严格 `self_certified` 校验）。全部 30/30 单测（含真实子进程 CLI 端到端测试）与 98/98 正式规则 PASS；全量重验 608 局 CH-0.7 原始日志（`574/608` 有效、`55/55` ACT 闭合、`max_logp_err=0.0`）零统计漂移。384 局同条件对照中：`A2_guarded` `49/121=40.50%`、`R132_v2_P3` **`73/117=62.39% (p=0.0093)`**、`R133_v2_P6` **`75/123=60.98% (p=0.0187)`**；同条件配对 McNemar 证实 `P3 vs A2 +23.21 pp (p=0.0005)`、`P6 vs A2 +20.34 pp (p=0.0007)`、`P6 vs P3 -2.56 pp (p=0.5811)`。85/85 保护资产不变，未推送，Gate E HOLD，#30 OPEN。

## R133　CH-0.7 镜像实机摸底、P4→P6 攀升至 58.20% 与 98.44% 实机有效率

[报告](reports/native-parity-issue30/round133.md) · [索引](reports/native-parity-issue30/round133-index.json)。连续三轮 1-Epoch 1,024 局受控 PPO（`P3→P4→P5→P6`，零回滚），Python 512 组留出（2,048 局重放通过）`R133-v2-P6` 达历史新高 **58.20%（298/512）**（`tuizi` 122/256，`xingta` 176/256）。CH-0.7 64 局镜像实机摸底：`R132-v2-P3` 镜像 `34/59 = 57.63%`（`xingta` 65.52%），`R133-v2-P6` 镜像 `34/63 = 53.97%`（`tuizi` 58.06%，**有效率 63/64 = 98.44% 历史新高**，`max_logp_err=0.0`）；单批次及探索性合并 95% CI 仍跨越 50%，正式跨代与对 V6 显著性结论以 R134 同条件 384 局为准。85/85 保护资产不变，未推送，Gate E HOLD，#30 OPEN。

## R132　在线 ACT 审计闭合、连续 PPO 攀升与 CH-0.7 64 局确认

[报告](reports/native-parity-issue30/round132.md) · [索引](reports/native-parity-issue30/round132-index.json)。修复 `native_sync_cost.py` 在线 `UseAct` 分发父闭合审计（7/7 单测、R131 4 局 ACT 全通）。1-Epoch 纯 On-policy 连续两轮 1,024 局受控 PPO（`R131-v2-S1 → P2 → P3`，零回滚），Python 512 组留出（1,536 局重放通过）连续攀升：`50.39% → 52.54% → 55.86%`（`P3 vs S1 +5.47 pp, p=0.0061`）。真实 CH-0.7 64 局 8-Worker 确认（325.62s，11.79 局/分钟，对保护版冻结 V6）：严格有效 **61/64（95.31%）**，8/8 实机 ACT 审计全通、`max_logp_err=0.0`，总胜率 **`31/61 = 50.82%`**（`tuizi` **24/31 = 77.42%, p=0.0033**；`xingta` **7/30 = 23.33%**；合并 R131+R132 87 局为 **55.17%**），正式追平冻结 V6。85/85 保护资产不变，未推送，Gate E HOLD，#30 OPEN。

## R131　ArenaNet v2 受控大批次 PPO 与 CH-0.7 实机跨代突破

[报告](reports/native-parity-issue30/round131.md) · [索引](reports/native-parity-issue30/round131-index.json)。以 `R130-v2-cand` 为起点采集 1,024 局（92,752 转移，100% 重放审计）完成 726 步受控 PPO 更新产出 `R131-v2-S1`（`approx_kl=0.00051`，更新后 R113 Critic `EV=+0.1593`；`S2` 因单条 `ratio_min=0.0884<0.10` 触发自动回滚未放宽门禁）。Python 512 组留出（1,536 局全量重放通过）：`R131-v2-S1` **53.71%（275/512）**，统计显著击败保护版 A2（47.07%，**+6.64 pp，McNemar p=0.0344**）。真实 CH-0.7 32 局 8-Worker 实机（181.33s，对空守方保护版冻结 V6，有效局 `max_logp_err=0.0`）：**`17/26 = 65.38%`**（`tuizi` **12/15 = 80.00%, p=0.0352**；`xingta` **5/11 = 45.45%**；后手 **9/15 = 60.00%**），全面大幅领先 R128 保护版 A2（`10/29 = 34.48%`）；另 4 局 `xingta` 因模型首次实机发动 5 次 ACT 触发离线 `parent closure` 审计边界排除。85/85 保护资产不变，未推送，Gate E HOLD，#30 OPEN。

## R130　ArenaNet v2 Critic 泛化修复与反事实战术信号

[报告](reports/native-parity-issue30/round130.md) · [索引](reports/native-parity-issue30/round130-index.json)。2,048 局独立历史数据正则化训练 MC Critic，512 局盲测 `R113` 达到 `MSE=0.8339 / EV=+0.1668 / AUROC=0.7373`（`tuizi=+0.1260, xingta=+0.1587`），全面优于 A2；新增 `ArenaNetV2` 真实更新 + 故障比特级回滚单测 2/2 PASS。96 局平衡源局面配对反事实 Rollout 生成高置信正反例（171 训练 / 58 独立测试），`R130-v2-cand` 在 58 盲测窗呈现 3.8× 正反区分度（ACT 47×），128 组 Python 配对留出（384 局全量重放通过）胜率 **60.94%（78/128）**，优于 `R129 BC-v2`（53.12%，+7.81 pp）与保护版 A2（52.34%，+8.59 pp），ACT 发动由 0/1,047 升至 27/1,023，原生桥接 8 固定窗口误差 `0.0`。R131 准入裁决 **GO**。85/85 保护资产不变，未推送，Gate E HOLD，#30 OPEN。

## R129　ArenaNet v2 受控 BC

[报告](reports/native-parity-issue30/round129.md) · [索引](reports/native-parity-issue30/round129-index.json)。g18/g20 历史窗口复验通过，g11 继续拒收。128 组 Python 配对条件中 v2 胜 65，v1 胜 44，A2 胜 60。v2 无 ACT 正选，Critic EV 为负，保留保护版 A2，暂停大批次 RL。仅本地 r129 保存原始资料，未推送。Gate E HOLD，#30 OPEN。R130 未启动。

## R128　单人维护下的本地评估基线

[报告](reports/native-parity-issue30/round128.md) · [逐局索引](reports/native-parity-issue30/round128-index.json)。代码 2dedf3e，保护版 A2 对空守方防崩保护版冻结 V6。冒烟 2/2，正式 178.40 秒，严格有效 29/32，胜 10/29。g11 非法换位，g18/g20 窗口编号冲突。速度达标，有效率未达标。Gate E HOLD，#30 OPEN。原始目录与 JSON 留本机 r128，未打包或推送。R129 未启动。

## R121　冻结插件闸门 0 拒绝

[报告](reports/native-parity-issue30/round121.md) · [索引](reports/native-parity-issue30/round121-index.json)。9c2050ff 冻结插件未在教师回答前提供 A2 所需的同步费用与目标选择通道。62 份权重哈希匹配。未改桥、未替换 DLL、未开局或训练。等待独立协议构建授权，R112 保护版 A2 保留，Gate E HOLD，#30 开放。

## R120　原生同权重预检暂停

[报告](reports/native-parity-issue30/round120.md) · [索引](reports/native-parity-issue30/round120-index.json)。R112 保护版 A2 在 Python 严格加载成功，原生桥接默认构造器出现 7 个未识别键和两处维度冲突。62 份受保护权重前后匹配。未启动对局或训练。先对齐加载、投影、模型决策及保护，再测冻结 V6。Gate E HOLD，#30 开放。

## R119　冻结 choose 隔离验证

[报告](reports/native-parity-issue30/round119.md) · [受限资料索引](reports/native-parity-issue30/round119-index.json)。2304 组 6912 局均通过。B 仅将 A 的 choose 恢复为保护版 A2，主项 tuizi 对 P 320/768，A 324/768，差 −0.52 点，p=.699。xingta 对启发式 −4.69 点预警。不采用 B，不限制 choose 更新。保留 R112 保护版 A2、R70、末牌保护与原始 Critic。无训练，无晋升，Gate E HOLD。

## R118　公共审计修复和战术收益复核

[报告及受限资料哈希](reports/native-parity-issue30/round118.md)。11760454 的相邻 Auto 查看前缀已核实，回归 3/3，R117 原判保留。R113 与 R117 同模型历史复核 4605 组，对 P 交叉普通 A 相对 A2 +0.85 点，tuizi +0.65 点，均未证实稳定收益。建议隔离 choose 策略漂移验证。保留 R112 保护版 A2、R70、末牌保护与原始 Critic，未训练，Gate E HOLD。

## R117　Actor λ 单变量实战对照

[报告](reports/native-parity-issue30/round117.md) · [受限资料索引](reports/native-parity-issue30/round117-index.json)。复用 R113 512 局与 A，当前审计重放 42795 条转移一致。仅 B 使用 Actor λ=.97。2303/2304 组完整，冻结 P 交叉 B−A +0.46 个百分点，区间 [−0.78,+1.69]，p=.543。保留 R112 保护版 A2、默认 .95 和原始 Critic，未晋升。11760454 的 B 跨事务移区归属待核。Gate E HOLD。

## R116　跨回合审计与学习信号核验

[报告及受限资料哈希](reports/native-parity-issue30/round116.md)。11580104 四份原件 L1 通过，回归 4/4，R115 原判保留。2048 局 171130 条离线转移显示 γ=1 对 tuizi 早期胜局正信号无改善。建议仅测试 Actor λ=.97，尚无胜率证据。保留 R112 保护版 A2、R70、末牌保护和原始 Critic，未更新参数，Gate E HOLD。

## R115　跨训练种子策略融合验证

[报告](reports/native-parity-issue30/round115.md) · [本地增量索引](reports/native-parity-issue30/round115-index.json)。2304 组中 2303 组有效，镜像 11580104 保留拒收。对冻结 P 交叉，融合 805/1536，相对 X1 与 Y1 平均 +0.16 个百分点，95% 区间 [−1.27, +1.63]。tuizi 先手未改善，后手持平。保留 R112 保护版 A2，无训练、无晋升，Gate E HOLD。

## R114　公共审计回归与学习效率复核

[报告](reports/native-parity-issue30/round114.md)。11370195 三份启发式对手末牌检索原件通过。11380060 起点补齐刷新后强制弃牌及另一席手牌菜单核对，旧拒收原件 actor_rows 仍为空，仅新回归通过。六份重放通过，R113 原判不变。复核 2048 局、171130 条历史转移，建议先用冻结同起点模型验证跨批策略一致性。保留 R112 保护 A2 和原始 Critic，无训练。Gate E HOLD，#30 开放。

## R113　早期主阶段 Actor 系数对照

[报告](reports/native-parity-issue30/round113.md)及[资料索引](reports/native-parity-issue30/round113-index.json)。共用 512 局 42795 条转移，1.0 和 1.5 各 670 步。冻结 P 主比较 1536 组，起点/A/B 胜 767/778/779，B−A 仅 +0.07 个百分点，p=1。不晋升，保留带 R112 的 A2。辅助评估因 11370195 启发式对手检索和 11380060 翻牌刷新后弃牌审计两次停止，接续仅作描述，2302/2304 组三方有效。优先修复公共审计。七包本地校验，待受限同步。Gate E HOLD，#30 开放。

## R112　直接致命支付保护与早期信用分配

[报告](reports/native-parity-issue30/round112.md)。保护版 A2 保持冻结。可选 direct_clock_v1 保留完整菜单，R111 学习席 72 个直接致命窗口接受概率归零，其余 2565 个相关窗口不变。11161419 同种子拒付成功，终局仍负。早期主阶段优势偏弱，跨批收益方向不一。建议仅对照 Actor 早期主阶段损失系数，待授权。无训练、无晋升。Gate E HOLD，#30 开放。

## R111　冻结 A 复验

[报告](reports/native-parity-issue30/round111.md)。2304 组新留出全有效。对冻结 P 交叉 tuizi 均为 317/768，A 先手少 15 胜、后手多 15 胜，xingta 后手少 11 胜。不晋升 A。保护版 A2 保留为比较基线，11161419 出现一次直接致命支付，需区分于末牌风险。未训练。Gate E HOLD，#30 开放。

## R110　等预算连续与单批 PPO

[报告](reports/native-parity-issue30/round110.md)。保护版 A2 对冻结 P 交叉 543/1024，连续 A 为 564，单批 B 为 537。B−A −2.64 个百分点，p=.0773。A 的 tuizi 多赢 31/512，xingta 少赢 10/512。保留基线不晋升。Gate E HOLD，#30 开放。9 个受限增量包已本地汇总校验，待同步。

## R109　普通 PPO 学习效率

[报告](reports/native-parity-issue30/round109.md)。三批同起点普通 PPO 的跨批代理增量均值约为本批的 16.3%，连续两轮无稳定胜率增益。优先建议固定总局数比较 512+512 与单批 1024 的采样刷新节奏，需另行授权。保留保护版 A2、原始 Critic，未新增训练。Gate E HOLD，#30 开放。

## R108　同槽角色条件偏好收口

[报告](reports/native-parity-issue30/round108.md)。47 个同费窗口中 42 个两臂都部署了另一名角色。54 次跨局比较仅 1 组优势反向持续两个时间窗，缺少独立复现。保留保护版 A2 和原始 Critic，不加残差，未新增训练。Gate E HOLD，#30 开放。

## R107　Actor 与策略变化

[报告](reports/native-parity-issue30/round107.md)。复用 2,815 组历史配对条件，229,947 个 A2 多选项帧。两轮 PPO 已明显改变采样行为，净胜率差区间均跨零。tuizi 同槽角色相对排序跨局变化很少，建议只验证已有后继能否支持局面相关排序。保留保护版 A2 与原始 Critic，未新增训练，Gate E HOLD，#30 开放。

## R106　时计手牌残差收口

[报告](reports/native-parity-issue30/round106.md)。开局保持原值。另 2,816 局历史复核中，保护版 A2 的 tuizi 改善未复现，xingta 后手方向不稳定。停止该路线，不申请 PPO，保留保护版 A2 和原始 Critic。未新增训练，Gate E HOLD，#30 开放。

## R105　时计分阶段残差

[报告](reports/native-parity-issue30/round105.md)。复用 R104 全部历史帧。分阶段残差保留 tuizi 整体改善，但 R102 镜像开局 MSE 比原始高 .01431，xingta 后手未稳定恢复。暂不申请 PPO，保留保护版 A2。未更新参数，Gate E HOLD，#30 开放。

## R104　时计手牌价值分支

[报告](reports/native-parity-issue30/round104.md)。45 参数独立离线分支，复用 24,684 帧。R102 冻结 P 交叉 MSE 降 .00282，启发式未改善，镜像开局不稳定。暂不申请 PPO，不接生产，保留保护版 A2。Gate E HOLD，#30 开放。

## R103　开局价值与跨席位审计

[报告](reports/native-parity-issue30/round103.md)。复用 338,640 条转移、2,815 组有效留出。整体梯度未显示持续抵消，开局 Critic 难区分两牌组先手价值。仅建议下一步验证己方手牌聚合对独立价值分支的增量。10260457 三份同种子重放通过，保留历史拒收。未训练，A2 不变，Gate E HOLD，#30 开放。

## R102　冻结历史对手对照

[报告](reports/native-parity-issue30/round102.md)。两组各两轮 512 局，训练 2,048 局全量审计通过。留出 1,407/1,408 组有效。历史对手组相对普通组 tuizi 对冻结 P −1.76 个百分点，xingta 持平，未显示泛化收益。保留保护版 A2。10260457 跨席位后继拒收未改判。Gate E HOLD，#30 开放。

## R101　双种子连续 PPO

[报告](reports/native-parity-issue30/round101.md)。修复 Encore 退场后末牌刷新审计。两链各两轮共 2,048 局，留出 1,408 组全有效。tuizi 对 P 交叉 +1.17、+2.54 个百分点，未显著，启发式及镜像未复现。保留保护版 A2，不晋升。Gate E HOLD，#30 开放。

## R100　时计跳过回归与训练规模

[报告](reports/native-parity-issue30/round100.md)。9960248 两臂历史回归均通过，保留 R99 原判。74 项门禁及单元、98 项规则通过。建议两个独立训练种子分别短程续训，历史模型先保留作评估对手。未新增训练，Gate E HOLD，#30 开放。

## R99　选位机制收敛

[报告](reports/native-parity-issue30/round99.md)。冻结 R97 B 对 P，+3 与 +1.5 在 511 组有效配对中胜 259/260 局，未证实收益。可用空槽时覆盖 11→28 次。保留 +3，停止选位调参。9960248 双臂拒收，记录跳过时计询问的审计缺口。未训练、不晋升，Gate E HOLD，#30 开放。

## R98　隔离选位随机流后独立复验

[报告](reports/native-parity-issue30/round98.md)。冻结 A2/A/B 对 P，1024 组胜 523/545/547。B−A +0.20 pp，未确认收益。tuizi 后手 +3.91 pp，xingta 后手 +1.95 pp，均未显著。B 选位偏离教师 35/3462 次。未训练、不晋升。建议先固定 B 对照 +3 与 +1.5。Gate E HOLD，#30 开放。

## R97　效果选位受控 PPO

[报告](reports/native-parity-issue30/round97.md)。A2 同起点各 512 局，冻结 P 全新 512 组配对，教师 A 266 胜、模型 B 271 胜。主比较 +0.98 pp，95% 区间 [−4.30,6.25]，未通过。tuizi 后手净增 18 胜，xingta 后手减少 10 胜。B 仅 27/1677 次偏离教师。保留 P 与 A2，建议先冻结复验，不晋升。Gate E HOLD，#30 开放。

## R96　公共效果登场选位及末牌风险

[报告](reports/native-parity-issue30/round96.md)。A2 独立副本冻结批 16/16 回放，1,417 条转移含学习席 65 次选位。历史 3 次末牌风险均改为空选。PPO 无更新重算通过。教师首选概率 98.82%，需观察实际学习空间。可申请受控对照，未训练，Gate E HOLD，#30 开放。

## R95　A2 同起点时计检索隔离对照

[报告](reports/native-parity-issue30/round95.md)。普通 A 与隔离 B 各 512 局，43,183 条学习转移逐条匹配，每组 676 步。全新 512 组对冻结 P，A2/A/B 胜 246/255/255。B−A 0.00 pp，6 组胜负不同，各翻转 3 局。同菜单接受概率提高 2.17 pp，未证实净胜率收益。两候选没有实遇间接致命窗口，历史菜单仍约 99.2% 取末牌。保留 P、A2，不晋升、不扩大训练。Gate E HOLD，#30 开放。

## R94　公共末牌检索风险与隔离版无更新验证

[报告](reports/native-parity-issue30/round94.md)。可选取牌、空选、无目标和自动强制路径已区分。隔离版默认关闭，9,968 个历史窗口初始化一致。16 局 1,254 转移完成采样、独立审计、PPO 预检，无参数更新。风险仅观察，不保证模型会避险。可申请受控对照，不晋升模型。Gate E HOLD，#30 开放。

## R93　时计检索隔离与末牌风险

[报告](reports/native-parity-issue30/round93.md)。9,968 个费用窗口离线验证。冻结起点共享分数可消除大部分接受率漂移，但无条件使用会提高末牌风险窗口支付概率。限定版在风险窗口保持原分布。两次刷新败北都存在合法 skip，原模型取牌概率约 99%。仅实验工具，无训练或新对局，未接生产。Gate E HOLD，#30 开放。

## R92　费用接受率离线归因

[报告](reports/native-parity-issue30/round92.md)。R91 全部 3,072 局、R85 A 和 R90 A2 原始学习转移复核。P→A2 非直接致命时计菜单平均接受 logit 差约 92% 来自共享接受与拒绝权重。初始优势投影支持跨询问干扰假设。核实两次检索末牌后刷新升四，未把空检索归为必死。保留 R70，建议先验证条件风险与公共费用分数隔离。无新对局或更新，Gate E HOLD，#30 开放。

## R91　冻结复验

[报告](reports/native-parity-issue30/round91.md)。对冻结 P 的 1,024 组新配对中 P/A/A2 胜 515/534/560。A2 对 A 增 2.54 个百分点，区间跨零，未达主判据。累计改善集中在 tuizi 先手。时计检索使用与后续登场下降，发现双方各一例间接致命支付。保留 P 参考与 A2 候选，暂停扩训。无参数更新，Gate E HOLD，#30 开放。

## R90　普通 PPO 接续一轮

[报告](reports/native-parity-issue30/round90.md)。从 R85 A 新采 512 局，独立审计通过 42,924 条转移，双 Adam 接续 672 步。对冻结 P 的全新 512 组中 P/A/A2 胜 264/259/281。A2−A +4.30 pp，95% 区间 [0,8.59]，p=0.063。tuizi 后手多 8 胜，早期价值误差未确认改善。保留 P 与 R70，A2 待独立复验，不追加训练。Gate E HOLD。

## R89　学习效率离线诊断

[报告](reports/native-parity-issue30/round89.md)。复用 R85–R88 共 138,296 个基准模型决策帧。普通更新确实改变选择，但 tuizi 后手收益未复现，稀有动作正选及早期终局信号不足。仅建议有停止条件的短程续训对照，不直接扩大预算。保留 P、R70 和原门禁，无新对局、训练或参数修改。

## R88　镜像主阶段类别梯度隔离

[报告](reports/native-parity-issue30/round88.md)。复用 R85 B 已审计的 512 局，从 P 单次更新 C，隔离 2,495 条镜像主阶段转移的直接类别梯度。对冻结 P 全新留出 B/C 268/265 胜，tuizi 后手 51/49，xingta 173/170。未达到目标，不晋升 C，不启用默认隔离或扩大训练。保留 P 和 R70，Gate E HOLD。

## R87　跨牌组更新干扰诊断

[报告](reports/native-parity-issue30/round87.md)。离线复核 R85/R86。B 的镜像子集出现主阶段类别梯度冲突，未证实为两牌组共同退化原因。暂不扩大普通 PPO、不拆分网络，保留 P 与 R70。无新对局或更新，Gate E HOLD。

## R86　冻结 P 配对评估

[报告](reports/native-parity-issue30/round86.md)。已修复拒绝 RevealUpTo 后跨回合末张抽牌刷新的审计缺口。冻结 P 对手，512 组全部通过，P/A/B 各胜 264/277/277 局。A、B 增益均未达到预设标准，tuizi 后手无稳定改善。保留 P 和 R70 风险监督，暂不扩大普通 PPO，不晋升候选。未训练，Gate E HOLD。

## R85　25% 镜像训练对照

[报告](reports/native-parity-issue30/round85.md)。P 起点两组各 512 局均通过训练审计。交叉留出 8560511 的 A/B 共同拒收，未补跑。其余 511 组 P/A/B 胜 248/267/264，B−A 为 −0.59 个百分点，tuizi 后手 56 对 54。未证实 25% 镜像收益，不晋升。保留 M3、E、R70 和 P，Gate E HOLD。

## R84 对阵与风险复核

[报告](reports/native-parity-issue30/round84.md)。只读复算 R83 的 1,920 局留出及 1,024 局采样。B 对固定 Heuristic 时，对方从 tuizi 换为 xingta 后等权平均下降 20.12 个百分点。未证实 tuizi 特异克制。对 xingta 前六回合出场量接近，攻击和库存净流量落后。致命窗口接受倾向随更新漂移，保留 R70、M3、E 和 P，B 不晋升。建议优先固定预算检验镜像训练，历史模型先作评估。未训练，Gate E HOLD。

## R83 连续 PPO 与镜像评估

[报告](reports/native-parity-issue30/round83.md)。两轮各 512 局。第二轮采样中 A 发生一次真实致命支付，原零事件目标失败。按相同数据和超参完成隔离续训，保留负奖励。交叉对阵 P/A/B 各 249/249/251 胜（512 组），B 对 P 的 tuizi −6 胜，xingta +8 胜。镜像另计。未证实累计提升，不晋升；保留 R70 起点、M3、E，Gate E HOLD。

## R81 反事实监督路线收口

[报告](reports/native-parity-issue30/round81.md)。60 个 tuizi 窗口各 16 对未知牌序。R80 稳定子集复现 18/23，另有 2 个平局。全窗口分半仅 21/35 同向，公开特征留出定义 19/41，低于多数基线 21/41。结束本条偏好监督路线，仅保留诊断用途。未训练，M3、E 与 R70 风险监督保留，Gate E HOLD。

## R80 结束主阶段与发动效果的配对后继

[报告](reports/native-parity-issue30/round80.md)。60 个 tuizi 窗口 × 16 对，原始盘面内两半均有方向的 34 个窗口中 25 个同向。仅用公开资源和费用留出整类效果命中 21/47，低于多数基线 24/47。暂不接入偏好损失或新增训练。R70、M3、E 保留，Gate E HOLD。

## R79 PPO 更新影响复核

[报告](reports/native-parity-issue30/round79.md)。补算 R78 同条件父模型，P/A/B 胜场 236/238/239，tuizi 均为 93/256。A 相对 P 在 tuizi 有 28 负转胜与 28 胜转负。R78 训练中 tuizi 仅 1 次 ACT、0 次事件。建议先验证主阶段同状态配对偏好标签的可靠性，再决定是否增加辅助损失。未训练、未晋升，保留 R70 及旧权重，Gate E HOLD。

## R78 攻击类别残差对照

[报告](reports/native-parity-issue30/round78.md)。共同 R70 起点，A/B 各 512 局，独立配对留出对固定 Heuristic 为 238/512 与 239/512。tuizi 同为 93/256，xingta 145 与 146。仅一组胜负不同，未证实收益。不晋升，停止本支攻击专项。保留旧权重及 R70，Gate E HOLD，Issue #30 开放。

## R77 攻击方式诊断收口

[报告](reports/native-parity-issue30/round77.md)。32 对非零级防守窗口正攻与侧攻实际伤害合计 37/10，双方存活和返场资源存在取舍。默认关闭的五参数类别残差在 E 零初始化下保持行为，两个历史种子共 168 个模型动作通过重放。未更新权重，保留 R70。可申请受控 PPO 对照，未证明胜率收益。Gate E HOLD。

## R76 固定支付后的正攻与侧攻（隔离诊断）

[报告与复验索引](reports/native-parity-issue30/round76.md)。14 对均为零级防守，单次实际伤害逐对相同。侧攻保留己方攻击者 14/14、对方防守者 14/14，正攻为 6/14 和 4/14。攻击类别头对候选中双方力量、灵魂及防守等级变化无响应。固定偏向侧攻未满足双方存活条件，未接入生产或训练。R70 风险监督及 M3/E 保留，Gate E HOLD。

## R75 支付后战斗与返场核验（离线）

[报告与复验索引](reports/native-parity-issue30/round75.md)。6440390 的额外损失来自两次正面战斗倒置及辅助教师拒付返场。支付 60 时触发效果将其放回舞台。未发现撤销后排力量支援。三种候选评分均未守住逐局存活条件，未接入生产模块。M3/E、R70 风险增量不变，Gate E HOLD。

## R74 固定发动后的支付目标对照

[报告与复验索引](reports/native-parity-issue30/round74.md)。4 个历史决策点，8 个合法替代分支。6 个改付后排或非站立角色的分支均多攻击一次、多 1 库存，但其中一局的两个替代分支分别少保留 1、2 名原角色。choose 未绑定槽位，横置和倒置合并。未满足存活条件，保留现有生产编码与策略。R70、M3/E 不变，Gate E HOLD。

## R73 攻击机会与支付对象（离线）

[报告与复验索引](reports/native-parity-issue30/round73.md)。92 对短期窗口确认 88 次共同攻击、24 次替换、7 次新增和 16 次损失。送角色判顶的 7 次损失均为被支付实例，其中 4 次有站立前排角色以外的可选对象，尚未验证换对象的后继。公开特征未通过模块条件。无新对局或 PPO，R70 增量、M3/E 保留，Gate E HOLD。

## R72 公开战术特征离线对照

[报告与复验索引](reports/native-parity-issue30/round72.md)。47 个 tuizi 种子按局留一，显式空槽、费用预算与行动时机改善部署预测，未改善净攻击差。12 次入手角色攻击，仅 6 次多打一次。未满足预设条件，未接入学习模块，无新对局或 PPO。M3、E 和 R70 风险增量保持不变，Gate E HOLD。

## R71 非致命支付结果标签（离线）

[报告与复验索引](reports/native-parity-issue30/round71.md)。复用 tuizi 47 局 93 对非致命分支，区分主效果拿牌、同实例回收、未命中、资源差与后续部署。冻结策略对随后部署的同类排序为 74.83%，对接受才赢与拒绝才赢的排序为 51.72%。保留 R70 风险增量，不据此推断胜率改善。无新对局、无参数更新，Gate E HOLD。

## R70 致命支付辅助监督（离线）

[报告与复验索引](reports/native-parity-issue30/round70.md)。在 R69 B 副本上仅拟合两个已有系数。历史留出 12 个致命窗口平均接受概率 42.74% 降至 0.26%，335 个非致命同类窗口下降 0.026 个百分点。未证实能识别效果收益，未运行对局或 PPO，未晋升权重。Gate E HOLD。

## R69 可学习 yesno 配对 PPO 对照

[报告与受限复验索引](reports/native-parity-issue30/round69.md)。从 E 出发，两组各 512 局通过独立审计并完成更新。512 组独立留出中，仅去偏置 249 胜，可学习 248 胜。tuizi 少 1 胜，xingta 持平。两组均有 9/12 次致命费用实际支付后判负。未证实策略收益，不晋升候选，保留 M3/E，Gate E HOLD。

## R68 可学习 yesno（无更新验证）

[报告与复验索引](reports/native-parity-issue30/round68.md)。新增可选 20 参数 Actor 与仅去偏置对照，默认关闭。两组各 16 局、1264 条学习转移通过独立审计，初始行为一致。新增参数的 PPO 梯度有限且非零，未调用优化器。可申请独立小规模对照，现有诊断批次不足正式最低 64 局，不作训练数据。致命费用尚未学会拒付。Gate E HOLD。

## R67 条件化 yesno（仅推理）

[报告与复验索引](reports/native-parity-issue30/round67.md)。可选驱动仅处理已识别的公开付费窗口，默认关闭。R66 的 13 个致命窗口影子采样均拒付，非硬门禁。96 对单点重加权相对仅去偏置 +0.52 个百分点，未证实条件评分收益。暂不接入 PPO，保留 M3/E，Gate E HOLD。

## R66 yesno 语义与付费后继

[报告与复验索引](reports/native-parity-issue30/round66.md)。E 在 7034 帧接受概率均为 0.98484856，复现 R54 固定先验。tuizi 96 对同状态支付与拒付覆盖 47 个种子，分别胜 23 与 35，差值区间跨零。13 个历史窗口接受致命时计费用，未证实可挽回胜局。优先验证条件化 yesno，暂缓大型效果编码。未训练，Gate E HOLD。

## R65 效果价值离线诊断

[报告与复验索引](reports/native-parity-issue30/round65.md)。限定核验拒绝翻牌后相邻 Auto 的 PeekTop，R64 原始 1024 份 L1 复核无告警，历史裁决不变。tuizi 同槽位换角色 48 对，手牌变化不同 23 对，留出角色定义后基础、效果、打乱排序分数 58.7%、52.2%、63.0%。暂缓 R66，未训练或采集。Gate E HOLD。

## R64 固定 E 站位对照

[报告与复验索引](reports/native-parity-issue30/round64.md)。512 对中 511 对有效，原评分 237 胜、新评分 238 胜。6440091 双臂 L1 拒收。同实例站位改善未证实胜率收益，维持默认关闭。E、M3 不变，未训练，Gate E HOLD。

## R63 前排站位诊断

[报告与复验索引](reports/native-parity-issue30/round63.md)。240 对同状态分支，空线与强敌对照的对方回合留场为 72/80 与 36/80。新增可选推理评分，默认关闭。保留 M3 兼容性，未验证改动的整局胜率。无训练，Gate E HOLD。

## R62 tuizi 战术诊断

[报告与复验索引](reports/native-parity-issue30/round62.md)。五批 E 对固定 Heuristic 使用 tuizi 胜 409/1280。128 个配对条件 E 胜 36，双启发式 tuizi 胜 51。三类同状态干预各 48 对，未确认稳定收益，全空场角色排序偏好中前排。建议优先验证空线与强敌之间的位置判断。416 个诊断分支全部隔离，未训练、未改模型，Gate E HOLD。

## R61 Actor λ=1 跨种子验证

[报告与复验索引](reports/native-parity-issue30/round61.md)。三对模型使用同一批 512 组全新留出，λ=1 相对原方案分别少赢 2 局、少赢 1 局和持平。tuizi 平均下降 1.56 个百分点，xingta 平均提升 1.17 个百分点。未确认稳定收益，维持默认 λ=.95、M3 参考与 E 起点。Gate E HOLD。

## R60 早期校准与 Actor 优势对照

[实验报告](reports/native-parity-issue30/round60.md)。早期校准降低 MSE 但未改善梯度，单独测试 Actor λ=1。512 组新留出 E/A/M 胜 234/227/244。M 比 A 多赢 17 局，p=.118，未确认稳定提升。新选项默认关闭，保留 M3 和 E。Gate E HOLD。

## R59 离线优势与梯度诊断

[报告与复验索引](reports/native-parity-issue30/round59.md)。R58 的 66,638 条转移回报与 GAE 全部复算一致。早段预测误差接近恒零，主阶段与攻击方式方向波动明显，tuizi ACT 和事件各仅 4 次正选。建议优先离线验证价值校准。无新增训练、对局或参数更新，保留 M3 和 E，Gate E HOLD。

## R58 正常 PPO 三组独立验证

[报告与复验索引](reports/native-parity-issue30/round58.md)。从 E 分别新采 256 局并更新。512 组共同留出 E/A/B/C 胜 225/220/219/242。平均增益 +0.39 个百分点，tuizi 持平，xingta 方向不一。未稳定复现，不晋升。保留 M3，Gate E HOLD，仅本地。

## R57 本地候选编码冻结对照

[实验报告](reports/native-parity-issue30/round57.md)。512 组留出中 E 胜 222、正常更新胜 247、冻结胜 236。未证实冻结提升胜率，暂保留正常更新和 M3 参考权重。Gate E HOLD。仅本地。

## R55 本地单选校准与受控 PPO（2026-12-18）

[报告与复验索引](reports/native-parity-issue30/round55.md)。512 组独立复验中 C 对 M3 少赢 19 局。复用 R53 示范校准 choose，256 局审计通过并完成一次受控 PPO。另一批 512 组对固定 Heuristic，M3、C、初始化 E、更新 F 分别胜 215、226、232、226 局。F 自主决策占 85.50%，相对 E 在 tuizi 多赢 4 局、xingta 少赢 10 局，整体未确认增益。保留 M3，优先核查目标选择差异。仅本地，Gate E HOLD。

## R54 本地单选接管及二元先验（2026-12-18）

[报告与证据索引](reports/native-parity-issue30/round54.md)。模型单选经 --model-choose 显式启用，多选与缺少契约的请求仍交教师。M3 独立副本以 R53 示范校准两个 yesno 偏置。64 局八类审计通过，未执行 PPO 更新。128 组配对对固定 Heuristic，原六类、未校准七类、校准七类及校准八类分别胜 45、44、64、50 局。八类覆盖 87.07%，总体胜率收益未确认。保留 M3，优先复验校准七类。未推送，Gate E HOLD。

## R53 本地 yesno 决策接入（2026-12-18）

[报告与复验索引](reports/native-parity-issue30/round53.md)。Python 分层采集、独立审计和 PPO 支持显式 --model-yesno，默认保留六类。M3 冻结对照各 64 局，修正拒绝翻牌后的跨回合抽牌证据后原批复验通过。学习席模型覆盖率 56.09%→75.06%，845 次二元决策均进入候选批次。初始接受概率近 50%，未更新权重或验证学习收益。choose 仅核查，保留教师。Gate E HOLD，未推送。

## R52 本地受控 PPO 对照（2026-12-18）

[报告与受限资料索引](reports/native-parity-issue30/round52.md)。从 M3 出发，原结构 A 与 192 参数残差 B 各 512 局，关闭探索混合。修正跨回合抽牌归属后按原始哈希对账。独立留出 A、B 同为 227/512，M3 为 231/512。未确认 tuizi 改善或 xingta 退化。保留 M3，候选不晋升，Gate E 维持 HOLD，#30 未关闭。本地归档，未推送或上传。

## R51 本地离线诊断（2026-12-18）

从 R50 提交 `0f7d166` 接续路线图 P1-1。[R51 报告](reports/native-parity-issue30/round51.md)记录 19,049 个相关帧的候选消融、历史数据读出对照及零初始化兼容性检查。当前只建议后续独立验证类别残差，未集成、未训练，保留 M3 和 Gate E HOLD。未推送或更新 Issue。

依据 GitHub 上的提交、Issues 和 PR 恢复上下文。本页索引阶段事实和证据。任务负责人、进展和阻碍以关联 Issue 的最新确认记录为准。先读 [AGENTS.md](AGENTS.md) 的协作协议，再按任务阅读下方证据。

## 主线与目标

2026-12-12 已核实 [PR #33](https://github.com/jiuxia997-lab/ws-ai/pull/33) 合并至 [main 的 `e1f2d11f1be95170745d99c0f006a87b75513cb5`](https://github.com/jiuxia997-lab/ws-ai/commit/e1f2d11f1be95170745d99c0f006a87b75513cb5)，#29 已验收关闭。跨电脑协作沿用 [PR #32](https://github.com/jiuxia997-lab/ws-ai/pull/32)。#30 已获授权，正在分支上分批验证。最终目标是多牌组统一策略，在冻结的 CH-0.7、V6、模型和牌表上独立测试 100 局，平衡先攻与座位，达到至少 60% 胜率且 95% 置信区间下界高于 50%。报告截断、回退和有效分母。

### 已合并或已有证据

- [Python 模拟器](trainer/sim/) 继续承担高速预训练与自对弈。[原生插件](trainer/plugin/) 在 CH-0.7 无图形宿主用于同权重筛选、定位规则差异。真实客户端用于最终留出评测。省去全量规则移植，同时保留原生执行证据和 Python 吞吐。
- [ArenaNet 与共享编码](trainer/sim/arena.py)、[原生 Python 适配](trainer/sim/native_arena.py) 和 [原生动作执行](trainer/plugin/NativeArena.cs) 保留历史原生协议 v1，ACT 使用协议 v2、动作编码 v2、Arena 权重格式 v3。策略只读当前席位公开观测和允许可见的候选。实际执行回执以会话、对局、决策及候选索引关联。已有六类主流程决策、显式教师回退、终局及异常轨迹隔离。
- 原实验的最终插件完成 13 局正常终局。1,094 条同输入离线重算与在线输出、执行回执一致，保留 833 条可审计的混合策略候选记录。原实验的 49 项单元测试和 67 项引擎回归通过。夹具权重的 Python 筛选为 4/32，原生单席对 V6 为 0/6，两端条件不同。独立双引擎对照和正式 V6 验收仍待完成。见[第二阶段报告](第二阶段_原生强化学习环境与训练闭环验证报告.md)和[同权重筛选](reports/native-arena-phase2/screening.json)。

### 负责人确认的长期方向

沿用[方向记录](https://github.com/jiuxia997-lab/ws-ai/blob/a8606022151a9ebfcbaee899b503bd41ac9b6089/PROJECT_STATE.md)。Python 负责多牌组高速预训练和自对弈，原生无头引擎负责同权重筛选及后续高保真微调。39 个系列作为长期范围，近期按合法动作差异、错误结算、教师介入和实战收益排序。优先核对 [CyberWS](https://gitcode.com/WS-CN/CyberWS) 的合法性、支付和效果入口及冻结客户端回执。源码 `a65d117` 与冻结 DLL 的精确构建对应关系仍待证实。

质量门槛通过后再验证单 Worker 主动接口和小规模更新，依据实测瓶颈和筛选收益决定并行与模型调整。最终测试前由负责人确定置信区间方法、异常局和教师介入口径。保留[早期 BRD 自然执行摘录](https://github.com/jiuxia997-lab/ws-ai/blob/a8606022151a9ebfcbaee899b503bd41ac9b6089/reports/native-act-phase3c-brd-natural-excerpt.json)，与[独立复验批次](reports/native-act-d12-review/brd-natural.json)分开统计。

### 下一阶段与门槛

| 顺序 | 任务 | 阻碍与验收 |
|---|---|---|
| A | [#29 原生 ACT 身份映射](https://github.com/jiuxia997-lab/ws-ai/issues/29)（已合并、已关闭） | 任务 A 和 3C 按原范围通过验收，含自然 BRD 执行与定向 STS 结算。保留未覆盖能力的回退及实验训练隔离。见 [验收报告](reports/native-act-d12-review/README.md)。 |
| B | [#30 双引擎独立候选及执行对照](https://github.com/jiuxia997-lab/ws-ai/issues/30)（已启动，待验收） | 双方独立产生观测、候选、顺序、Mask 和执行证据。覆盖 bd2、xingta、tuizi、airen、双席位及每类至少 20 个自然帧，包含重排、隐藏信息不变性、升级高潮及复杂能力。按采集、编码、映射、规则归类首差。 |
| D | Trainer 主动训练接口 | A/B 质量门槛通过后验证 reset、observe、legal_actions、step、reward、terminated/truncated。隔离异常轨迹，在新 checkpoint 上做小规模更新验证。 |
| E/F | 并行性能与宿主优化 | 在质量验证后测 1/2/4/8 Worker，每档三个至少 60 秒的稳态窗口，保留至少 3 GiB 内存余量。记录有效决策吞吐、IPC 和回退等指标，仅按实测瓶颈优化。 |

## 协作状态

- [#28 本机基线](https://github.com/jiuxia997-lab/ws-ai/issues/28) 已验收关闭，探针路径修复及[复现报告](reports/native-probe-portability-issue28.md)已进入主线。特殊路径边界和不完整的 socket 异常栈仍待观察。
- [#29](https://github.com/jiuxia997-lab/ws-ai/issues/29) 的交付分支为 `feat/native-act-mapping`，已复核的实现及证据断点为 [`4fa502e4e44ddefefad7b8d98c83c767aaaee717`](https://github.com/jiuxia997-lab/ws-ai/commit/4fa502e4e44ddefefad7b8d98c83c767aaaee717)。任务 A 与 3C 已通过独立验收及 ChatGPT 远程复核，[审核头 a172614](https://github.com/jiuxia997-lab/ws-ai/commit/a17261455da5257600e3b2464a0bc653b01d154c) 已经 #33 合并，合并前后文件差异为零。记录包括 23/23 局正常终局、17 局自然对局中的 5 次自主发动并结算、0 条正式训练准入，以及 Python 104/104、正式规则 67/67、路径 13/13、反射 16/16、历史 Shadow 44/44 和 Release 构建。验收范围见[独立验收报告](reports/native-act-d12-review/README.md)。现有教师回退、调用后隔离及 STS 定向范围继续有效。任务 B 仅对真实费用风险或阻塞作最小修复，任务 C 暂缓，[#30](https://github.com/jiuxia997-lab/ws-ai/issues/30) 已启动，正式训练继续关闭。
- 远程 `feat/native-replay-first-divergence`（[`6edf954`](https://github.com/jiuxia997-lab/ws-ai/commit/6edf954df8ee7001d8f5db4a676982fdea15a206)）用于回放首差和费用证据，不作为 #29 的接续分支。

### #30 独立对照（已启动，未通过）

[第十一轮验收矩阵](reports/native-parity-issue30/round11.md)及[分层数据](reports/native-parity-issue30/round11.json)。R10-2 完整。明确自然 18 局隔离 3，13/15 严格到胜者，12/15 登记后继全过。冻结补采两局首差 R11-4:323、R11-5:148。反击与手牌能力样本数、正向执行及生产 Mask 范围仍有限，#30 未通过，训练关闭。

历史记录见[第十轮矩阵](reports/native-parity-issue30/round10.md)及[分层数据](reports/native-parity-issue30/round10.json)。R8-5、D1、D2 已核至胜者。冻结及定额补采 6 局，隔离 2，4 局有效共 735/735。旧采集缺失仍单列。R10-2:241、每类自然帧数、正向执行和全类型 Mask 仍有缺口。#30 未通过，正式训练关闭。

历史记录见[第九轮报告](reports/native-parity-issue30/round9.md)及[逐局分层](reports/native-parity-issue30/round9.json)。33 局自然输入隔离 5，24/28 无推断到胜者，20/28 的现有编码帧后继全过。5 局定向单列，手牌、事件反击、非空重排各有完整回放，助太刀仅有原生执行证据。仍有 R8-5:288、三处旧菜单缺失、两处定向首差和自然正向证据缺口。未通过，训练关闭。

历史基线见[第八轮报告](reports/native-parity-issue30/round8.md)及[逐局分层](reports/native-parity-issue30/round8.json)。31 局隔离 5，26 局有效，16 局无推断到胜者，12 局当前协议已检查后继全过。四处指定首差已核到胜者。仍缺自然正向反击、高潮、手牌发动和部分 ACT 映射，#30 未通过。未开启生产或训练。

[第七轮报告](reports/native-parity-issue30/round7.md)。R6 复验与 R7 新采合计 20 局，4 局隔离，16 局有效，9 局无推断到胜者，6 局已检查后继全过。反击空引用在关闭回放观测时也可复现。未验收，未训练。

[第六轮独立对照](reports/native-parity-issue30/round6.md)（代码 `2798a244e6e89afd007596f760f69327782e2bae`）。新采 13 局，3 局反击异常隔离。有效 10 局覆盖四副牌双席位，5 局核到胜者且无推断，其中 2 局已检查动作均有后继证明。19 个手牌能力菜单无自然发动，9 个反击前缀均放弃。仍缺正向执行、非主阶段分层样本及完整后继，生产准入和正式训练继续关闭。以下为早期记录。

分支 `feat/independent-engine-parity` 已有[首次无推断完整规则回放](REPLAY_CHECK.md)和[逐帧证据](reports/native-parity-issue30/round4c.json)。原 0–25 号 0/26，26–28 号采集异常隔离，修正后 29–31 号 1/3。29 号两工具分别核对 154/154 决策和胜者，38 个主阶段菜单及执行后状态一致，含 3 次双占用换位，6 个菜单涉及离线身份。[HandAction 定向回放已验证](reports/native-parity-issue30/round5.json)，仍缺自然执行与线上准入、更多完整对局、非空重排及非主阶段分层编码验收，未启动训练。写入权以 [Issue #30](https://github.com/jiuxia997-lab/ws-ai/issues/30) 最新评论为准。

1. 接续时确认回放分支负责人和可复用差异，固定双端版本、牌表、先攻、随机事件和动作前缀。先查舞台移动及主阶段菜单，保持既有训练配置。
2. 原生 GetActionList 与 Python Engine 独立枚举。建立实例一一对应，分开比较可见状态、语义多重集、顺序、编码张量、Mask、选中动作与执行后状态。缺证或映射不唯一时停止该轨迹，保留首差及最小回归。推断、教师回退和不支持单列。
3. 按四牌组及双席位分层，每个声明支持的决策类型至少 20 个自然可比帧。另按 [REPLAY_CHECK](REPLAY_CHECK.md) 验证至少 10 局不同真实日志。披露可比和不可比分母、失败与截断，合成边界用例单列。正式训练继续关闭。

### 已解决的 ACT 技术债务

[Python ACT 指纹](trainer/sim/python_acts.py#L12) 已包含 Block.rules_text 和递归授予来源。[仅改卡文反例](trainer/sim/test_recovery.py#L219) 验证旧绑定失效与效果指纹变化。保持历史权重和版本门禁。

### 换机或额度中断后从哪里继续

先查[对应 Issue](https://github.com/jiuxia997-lab/ws-ai/issues) 的最新负责人、授权、分支、完整 SHA、测试证据和下一步，再核对远程历史及[关联 PR](https://github.com/jiuxia997-lab/ws-ai/pulls)。按 [AGENTS.md 的交接流程](AGENTS.md#跨电脑接续与突然中断)确认唯一写入人，从最近已发布并核实的断点接续。WIP 仍待验收，未推送的成果需回原机核对。每次发布的细节记在原 Issue，本页只更新跨任务状态与门槛。

## 查证入口

- [运行说明](README.md)、[第一阶段实验](第一阶段_决策协议修复与原生无头实验报告.md)、[回放首差](REPLAY_CHECK.md)、[迁移验证](reports/migration-audit-2026-12-10/README.md)、[训练恢复与风险](reports/deep-risk-audit-2026-12-10/README.md)。
- [长期计划 v2](长期计划_v2_2026-12-09.md)用于追溯早期计划。当前执行顺序以上述阶段报告和已认领 Issue 为准。

### Issue #30 第十二轮（2026-12-13，未通过）

[验收报告与准入矩阵](reports/native-parity-issue30/round12.md) · [分局证据](reports/native-parity-issue30/round12.json)。冻结 fe0c635，V6 留出严格 3/4，8 反击异常隔离，普通 Tape 2/4。诊断 1/2，2:85 非法换位冲突保留，平均首差非强制决策序号 63（仅 1 局有可比首差）。独立策略 4/4 单列。150 项单测与 92 项正式规则通过。未启动训练，待独立复核。

### Issue #30 第十三轮（2026-12-13，未通过）

[生产准入矩阵与复核](reports/native-parity-issue30/round13.md) · [分局证据](reports/native-parity-issue30/round13.json)。冻结 e7017c3，隔离 Trainer 单席单局实测六类请求，整帧拒绝与支付后异常隔离分开验证。OSK/S133-079 正式 Python 绑定，不放开线上 ACT。自然留出严格及普通各 1/4，7:272 首差，8:248 胜负边界差异，9 反击异常隔离。有效 592/595，平均首差决策序号 194（仅 7 号有定义）。155 单测、92 正式规则通过。正式训练关闭。

### Issue #30 第十四轮（2026-12-13，待独立复核）

[验收矩阵与关闭建议](reports/native-parity-issue30/round14.md) · [分局证据](reports/native-parity-issue30/round14.json) · [两次冻结](reports/native-parity-issue30/round14-freeze.md)。开发分支 feat/independent-engine-parity 的代码冻结 73292c16c3e4e9569e7d8f7bf60c9d570876a91b。R13-7/8 原输入终局核对通过，保留原失败。恢复四个 Python 菜单，隔离主动接口两组各连续两局，零训练准入。N1:20 修复后原局与独立 N4 同卡通过。N3/N5 冻结 V6 空守方反击异常隔离。累计 28 份去重自然日志中有效 22，严格 21、登记后继全过 20、普通严格 15。161 单测、95 正式规则、13 路径及 16 反射检查通过。受控备用教师实际命中、换位冲突、StageSend 中间证据及低频正选仍需处理或审定范围。保持开放，禁止正式训练。

### Issue #30 R15 · 2026-12-13，未通过

[分层报告](reports/native-parity-issue30/round15.md)及[资料索引](reports/native-parity-issue30/round15.json)。冻结 726eadf，定向空守方合法放弃并隔离，连续三局 101 请求，100 回执、1 拒绝。自然增量 270/362，严格 1/2，普通 0/2，7:172 空查看参数，平均首差序号 121（1 局）。163/95 回归通过。代码已同步、资料交接不完整，4 个受限增量包待负责人转交，正式训练关闭。

### Issue #30 R41 · 2026-12-14，安全停止，待独立审查

[原生冻结验证](reports/native-parity-issue30/round41.md)。启动 1 局，P2 换位非法标记触发停止。7 条前缀回执复核，客户端终局、主动端截断，候选 0/1。无更新，保留整局隔离。#30 开放，资料待受限补传。

### Issue #30 R40 · 2026-12-14，待独立审查

[内付及登场后继旁证](reports/native-parity-issue30/round40.md)。R39 历史 6 次支付登场链一致、3 次无库存未询问、3 次额外返场拒收。未改变训练门禁。新增合格轨迹 0，未开新局或更新参数。资料待受限补传，#30 开放。

### Issue #30 R39 · 2026-12-14，待独立审查

[单任务对照与自然诊断](reports/native-parity-issue30/round39.md)。BC 261c42a20acf1c19409d02e3aa2d37bd7c27e74b，M1/M2/P1/P2 各 300 步已耗尽。M2 方式验证平衡准确率 66.35%，P1/P2 验证误停攻击均 131/131。优先评估阶段条件化停止评分。旧继续示范 251+77 未训练。诊断 82cdf2004788ad3f27d828b0268d611de0eb0a2f，4 局已耗尽，3 局终局、1 局截断、0 局准入。未更新 RL，未部署。224 非更新及 95 正式回归通过。

R39-audit.zip SHA256 d7c6e3382349beadde8b177ebf4d0285c2a747997dbf3ac5f5c2945ebd6562bc，94 项核验。代码已同步、资料交接不完整，待受限补传及确认。未进入 R40。

### Issue #30 R38 · 2026-12-14，待独立技术审查

采纳 Astra 评估，按实际学习和迁移收益分配投入。统一多牌组 ArenaNet 先以有足够优化预算的 V6 示范建立基础策略，同时准备 Python RL 准入，原生保真筛选和微调。保留原 #30 与最终 V6 验收标准。

[四类型 300 步对照](reports/native-parity-issue30/round38.md) 执行 189e03d006e890eb2086345f2448b292098b128e。A/B 从 R34 分别训练，各 300 次授权已耗尽。A20 与 R37 模型、Adam 完全相同。解冻状态的 B300 宏验证 1.35771，A300 1.45658，两组均全正面，应出误停 8/21 与 19/21，攻击角色退化。无部署或续训准入。建议先区分方式类别偏好、任务干扰和关系表示限制。费用前缀离线核对 975edd04086f757309ed1ecafdd78b4d4f04697d，未放开 RL，新增合格局 0。非更新 224、正式 95 通过。

R38-audit.zip SHA256 7f1761739917976a70372899d9e1051b5d24b3f46f6a969fd1283dac295db209，48 项本地校验。代码已同步、资料交接不完整，待负责人受限补传及接手者确认。未进入 R39。

### Issue #30 R37 · 2026-12-14，待独立审查

[四类 BC](reports/native-parity-issue30/round37.md) 执行 0f43377a8eb231c666d37eac0686a7fc6fc06f2b。R36 本批路径保留 49，旧 N4:6/8 实际隔离。911/327，唯一授权 20/20 已耗尽，最佳及最终 20。宏验证 NLL 1.679604 → 1.667343。结束验证 0/9，误停 0/21，方式全侧，可区分攻击角色 2/2 → 1/2。仅限隔离审查，不续训、不部署。224 非更新、95 正式规则通过。建议先补普通回合独立数据。#30 仍开放。
R37-audit.zip SHA256 1a4b7a35f79df661866442dc0ddeefe266ef30189942fe007d80cd707c60219b，23 项本地复核。代码已同步、资料交接不完整，待受限补传及对方确认。未进入 R38。

### Issue #30 R36 · 2026-12-14，待独立审查

[普通主阶段示范和教师路径](reports/native-parity-issue30/round36.md)。4 局自然采集预算已耗尽，N3 反击异常隔离。新增 49 条，其中普通回合 47 条。历史 R35 N4 查看实例关联存疑，原件保留并建议排除该训练对，当前建议 1238 条（911/327）。R34 未命中普通回合主动结束。未训练或进入 R37。#30 开放，受限包待补传。

### Issue #30 R35 · 2026-12-14，待独立审查

[首回合主阶段示范及评价](reports/native-parity-issue30/round35.md)。993 条筛查，新增 24 次出角色、24 次主动结束，均为先攻首回合。累计 1191 条（880/311），三版模型均未选中结束。无新对局、无参数更新。受限资料待补传，#30 开放，R36 未启动。

### Issue #30 R34 · 2026-12-14，单次实验授权已耗尽，待独立审查

[多类型隔离 BC 曲线](reports/native-parity-issue30/round34.md)。20 次 backward 和 20 次 Adam，第 20 步为合格最佳，宏验证 NLL 1.297086 → 1.278944。升级合理命中 52% → 76%，攻击方式仍全部选侧面，角色可区分子集未改善。未部署，禁止重跑。受限资料待补传，#30 开放，未进入 R35。

### Issue #30 R33 · 2026-12-14，待独立审查

[历史 V6 示范与无梯度评价](reports/native-parity-issue30/round33.md)。保留 90 条升级，新增方式 549、角色 504。共 27 局 1143 条，训练/验证 846/297，角色仅 19 条存在攻击者间优先级差异。未更新参数，未启动新对局或训练，#30 仍开放。R33 受限包待补传及接手确认；下一轮多类型 BC 仅申请。

### Issue #30 R32 · 2026-12-14，单步授权已消耗，待独立审查

[首次隔离 BC 单步](reports/native-parity-issue30/round32.md) 真实升级 65+25，CPU 副本一次反传、一次 Adam，冻结参数及原件不变，重载一致。验证 NLL 1.94495814→1.94384947，精确 6/25 不变。实验副本禁止部署或复跑，未开放其他更新入口。受限资料待补传，#30 开放。

### Issue #30 R31 · 2026-12-14，待独立审查及首次隔离更新授权

[可信 V6 示范及单步申请](reports/native-parity-issue30/round31.md)。正式路线共用 ArenaNet、编码与权重。A 优先可信 V6 模仿初始化，升级示范 65+25 已完成纯监督前向，待独立授权才可副本一步。通过管道及独立行为评估后再扩大。B Python 高速学习保留严格门禁，红色错误修复或隔离，黄色证据不足须验证授权，绿色才研究版本化轻量检查。C 原生负责真实检验与微调，优先复用原生规则，保留合法性、教师接管、回执及异常隔离。按有效吞吐、学习收益及迁移分配资源。各阶段独立验收，39 系列长期保留，未改变 #30 及最终 V6 标准。本轮未更新，资料待受限补传。

### Issue #30 R30 · 2026-12-14，待独立审查

[分层规则对照](reports/native-parity-issue30/round30.md) 选择方向二。相同四种子六批计时，严格/影子中位 4.652/4.115 秒，合格均 0/4。11 种变异版本均拒绝，数值扫描对已使用名称的意外写入仍有共同盲点。保留严格门禁，不切换、不冻结、不更新。224/95/13/16 通过，增量包待受限补传，#30 开放。

### Issue #30 R29 · 2026-12-14，待独立审查

[连续效果与候选评估](reports/native-parity-issue30/round29.md) 四开发种子验证 14/30 正文，静态义务 16411→10713，主动 255 不变，真实候选 0/4。补强教师父事务复核。建议审查确定性规则与高风险运行时核验的职责，未变更门禁。224/95/13/16 通过，未冻结、未更新。受限增量已核验，待补传。#30 仍开放。

### Issue #30 R28 · 2026-12-14，待独立审查

[公共效果与主阶段循环](reports/native-parity-issue30/round28.md)。限定证明 14 次，合成正例走通复核和无梯度预览。四种子仍拒收，冻结和更新禁用。增量包待受限转交。

### Issue #30 R27 · 2026-12-14，待独立审查

[Python 训练安全门禁及四牌组诊断](reports/native-parity-issue30/round27.md)。更新入口禁用，单/双进程结果一致。四个种子均拒收，暂缓 32 局冻结，未更新权重。原生结论不变，增量包待受限转交。

### Issue #30 R26 · 2026-12-14，待独立审查

[A+C 历史对账及收敛结论](reports/native-parity-issue30/round26.md)。R21-2 限定对账完成，独立 0/2，训练准入 0。建议保留公共证据，暂停扩展，优先评审 Python 训练安全门禁。增量包待受限转交。

### Issue #30 R25 · 2026-12-14，待审查

[证据契约、换位和教师控制边界](reports/native-parity-issue30/round25.md)。明确队列 11 条，支付 9 条，隔离定向一次。A 结论未变，C 无准入权，无新增自然样本。两包待受限转交。

### Issue #30 R24 · 2026-12-14，待独立审查

[刷新实证及 A/C 对照](reports/native-parity-issue30/round24.md)。一次隔离刷新，十局历史对照。C 只出局部见证，无准入权，未新增独立候选。两包待受限转交。

### Issue #30 R23 · 2026-12-14，待独立审查

[公共阻塞、支付证据及信任方案](reports/native-parity-issue30/round23.md)。3 次支付子链已核，刷新前观察待实机验证，R22 仍为 0/2。未改变信任边界，未新增对局或更新参数。

### Issue #30 R22 · 独立验证未通过

[R21 原包复验与冻结两局](reports/native-parity-issue30/round22.md)。历史损失复现，新候选 0/2，正库存复合支付和移区后继缺证。无参数更新，待独立审查及负责人受限转交三包。

### Issue #30 R21 · 2026-12-13，待独立审查

[教师效果、真实支付及候选复验](reports/native-parity-issue30/round21.md)。两局冻结实验，R21-2 经事后限定审计得到 1 条隔离候选，143 个模型动作完成无梯度批次及损失复算。R21-3 复合弃牌局部通过，整局拒收。正式准入 0，未更新参数。代码已同步、资料交接不完整，负责人待受限转交两包。

### Issue #30 R20 · 2026-12-13，未通过

[教师父效果、拒收和受限复验索引](reports/native-parity-issue30/round20.md)。R20-3 事务 36 独立核对公开、选择、实际弃牌、父返回及后继。两局 168 模型、17 强制回执，候选 0/2，未更新权重。代码已同步、资料交接不完整，三包待负责人受限转交。

### Issue #30 R19 · 2026-12-13，未通过

[证据、路线与复验索引](reports/native-parity-issue30/round19.md)。隔离启动异常消失，19 次空反击、1 次非空教师放弃，4 次完整 ACT 菜单采样前移交。79 词条 v2 测试夹具 404 条模型回执复算。教师完整后继未证，候选 0/4，未更新参数。代码已同步、资料交接不完整，六包待负责人受限转交。

### Issue #30 R18 · 2026-12-13，未通过

[随机策略、教师审计和复验索引](reports/native-parity-issue30/round18.md)。两局隔离，180 个执行回执复算，完整候选 0/2。存在截断、未授权委托、未映射动作和启动诊断异常。未更新权重。代码已同步、资料交接不完整，三包待负责人受限转交。

### Issue #30 R17 · 2026-12-13，未通过

[混合准入、证据及复验索引](reports/native-parity-issue30/round17.md)。开局换牌依赖教师，六类接口无法证明标准纯模型局。隔离第二局 19 贪心行无梯度预检，12 强制与 6 委托排除。两局启动异常，训练准入 0。代码已同步、资料交接不完整，两包待负责人受限转交。未启动训练。

### Issue #30 R16 · 2026-12-13，未通过

[验收矩阵](reports/native-parity-issue30/round16.md)与[索引](reports/native-parity-issue30/round16.json)。冻结 17f25a0。R15-7 实参为空、独立核实查看和归位，211/211。已知两局严格 2/2、普通 1/2，不改变留出结果。普通在线 31 回执，6 教师标记，混合轨迹准入 0。165/95 测试通过。代码已同步、资料交接不完整，两个增量包待受限转交。
