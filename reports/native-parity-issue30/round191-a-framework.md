# R191-A 多卡组策略与价值联合自博弈框架

**工程专项通过，尚未验证完整对局或正式训练。** 分支 feat/r191-a-joint-selfplay，源码提交 `f28cbd9c07a81c0a89d35de5f6c280250a9c7f22`。基准 R190-C0 `203468b540dee3bf2ae7e26e670c117a46ffc30c`，沿用其中的 A/B 集成。从 R189-A3/C2 `d61f43dfcf9bf7a09794e66213c76af1cd533c51` 仅引入 rules.py、training_gate.py 的终局保护及 training_cert.py 的续批认证。没有使用 R189-D、正式分片或运行中的 R190 产物。

## 工程证据

D:/temp/ws-d11-native-9bfda18/r191-a/summary.json 保存版本、指纹、计数、梯度和资产核验摘要。initial/ 保留首次核验。一次关键核验 11 组通过，集中修复后 13 组通过。累计 125 条合成轨迹记录、6 次 CPU 优化器更新，临时模型 ENGINEERING_ONLY。历史权重与插件按 r133/before.json 核验 85/85。没有比赛、自博弈采样、GPU 或历史全回归。

单进程，OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS、PYTHONUTF8、PYTHONDONTWRITEBYTECODE 均为 1，CUDA_VISIBLE_DEVICES=-1，torch 单线程，无 DataLoader 或子采样进程。测试入口 `python tools/test_r191_selfplay.py`，种子 191，摘要独占创建。保留原证据时复现应先将测试 OUT 指向新的同级目录。

## 模型和对局

- r191_policy.parent 校验 R171c H_yn_all3 SHA。research 校验指定文件 SHA、版本、父模型、配置摘要、训练块、词表及张量。B/C 还校验索引文件与语义元数据。A0/A1/A2/B/C 均以临时研究检查点完成 CPU 加载和前向。未读取 C1/C2 正式权重。
- Snapshot.freeze 深复制到 CPU，关闭梯度及训练态，按代、模式、结构权重和语义内容绑定版本。play 在每局前后检查快照。采样者只持有副本。forward 支持动态补齐、未知卡映射 0、原 yesno_v1 和可选 R190 语义。choose 分开记录先验和行为。模型模式按合法概率抽样，v4 只在支持的己方窗口启用，其他决策使用模型。搜索错误直接隔离。
- r191_rollout 使用 StrictEngine、TrackedState 和 ArenaDriver 的多选拆分逻辑。v4 的 SixWorldSearcher 仅接受冻结 CPU FP32 ArenaNetV3。必须显式选择 snapshot_base，B/C 使用完整语义根先验，分支用同一快照的 base 并记录其权重指纹，分支没有语义融合。实测覆盖后端构造和合成六世界证据，未执行真实搜索。
- r191_replay.registry 只读取登记牌表。配置默认十套，新增牌组提供 approvals 内容哈希。8yfc、wuyue 和六套留出均禁用。schedule 完整轮转含 45 组交叉及 10 组镜像，每组同种子换席，先手固定在席 0。每套各先后手 11 次。对手按 self、parent、history 权重抽取，history 由冻结版本列表扩展。模板比例只供接线。镜像且双方同版本时两局可能完全相同，统计独立样本量时按配对计。

## 输入、证据与认证

每对一个 JSON 分片，按代和 pair_id 命名。每局 spec 含 game_id、pair_id、seed、leg、先手、双方版本、牌表 SHA、代次和 split。models 和 pins 绑定模型结构、权重、规则、DSL、公开投影、语义词表及牌池。rows 按决策序号保存玩家、回合、阶段、公开 x、pick、executed、prior、behavior、critic、q、coverage、leaf、outcome、target 和收据。认证结果在配对清单，异常证据及原因在 quarantine.jsonl。

推理只取 x 的 state、candidates、mask、categories、actions、yesno。使用公开观察及合法菜单，实例编号只保留菜单内关系，卡号从动作查冻结词表。对手手牌、未知库存、里侧回忆和指示物的候选句柄拒收。牌库选择要求已知或显式公开的选项。按观察者置换隐藏分配并比较特征和搜索帧，选择后重投影校验。身份、未来结果和搜索标签不进入网络。置换属于运行时抽查，不能证明全部效果程序的信息安全。

终局证明检查真实赢家、结束后应答、允许的清理尾序与牌数守恒。根路径额外拦截终局后效果命令。规则异常、效果区残留、截断、非法动作、教师或回退、搜索异常、证据错配、单局未完成均使整对隔离。六世界按候选验证共同种子、末端来源和均值。摘要与收据用于本地一致性检查，不能替代独立重放。

Replay 按来源和 train/dev/diagnostic/independent 分目录，清单更新后整对 FIFO 淘汰，持久化去重并在重载时重算认证。只允许 train 采样，按决策方版本控制新旧比例和最大代差，样本不足报错。历史版本必须在加载清单时继续注册。stats 按版本记录胜率、阶段及动作供给和选择分布。跨实验划分仍需固定互斥计划，目录隔离不能识别外部重命名复制的相同轨迹。

## 联合学习

原 V3 的独立 Critic 末层为无界线性标量，沿用胜 +1、负 −1。outcome 是决策玩家真实终局结果，target 默认按剩余决策步折扣，可选 n-step 或 TD(λ)，跨席 bootstrap 变号。critic 是根估计，leaf 标明模拟终局或末端 Critic，q 是候选均值。校准将 (v+1)/2 限幅到 [0,1] 后计算 Brier 和十箱 ECE，MSE 保留原始值。

r191_losses.joint 按配置加权求和。policy 为搜索子集内温度软目标交叉熵，乘截幅优势差和六世界最佳相对次佳的严格胜出比例。rank 为子集内正差对的加权 softplus。未知候选不参与两项。value 用 MSE，kl 用父策略到当前策略的 KL，keep 对与父策略首选一致的行为做负对数似然，ent 为合法动作熵，取负权。可选 pg 使用停止梯度的目标减根估计，仅允许当前版本、模型抽样、行为概率可核对的单次更新。搜索行为概率为空，禁止用于概率比更新。

r191_train 提供单步更新、检查点及优化器恢复。Actor、Critic 和显式解冻的骨干分组独立学习率，逐组记录裁剪前梯度范数。训练入口使用 eval 模式保留梯度并关闭身份 dropout。冻结父模型用于 KL。候选独立落盘，绝不自动晋级。

## 后续入口和预算建议

`python tools/r191_selfplay.py tools/r191_config.json` 默认只预览。后续获批后使用独立配置，显式指定 `--stage collect|train|eval` 中的一个并附 `--config-sha <配置文件SHA256>`。current 和 history 可用 parent、research（path、sha、generation，B/C 另给 index）或 candidate（path、sha，语义版另给 index）。eval 只在隔离集汇总行为结果和候选价值校准，候选胜率必须来自该版本实际参赛记录。没有自动循环或晋级逻辑。

建议下一阶段先用 10 个交叉换席对验证端到端证据，再考虑一轮 55 对，单独预留独立验收种子。先核对隔离率、覆盖率、推理成本和回放容量，再决定更新预算。当前 CLI 按完整轮转生成，缩小试跑可调用 schedule 取首两轮交叉配对。此建议未执行。GPU、正式研究权重、完整比赛、运行时搜索、长时回放和实际学习收益均待验证。

R189-D 接入时更新 r191_rollout 的 StrictEngine、公开菜单、隐藏可见性及终局证明适配，复核 training_cert 与六世界分支，更新 pins 后重新认证。旧规则分片不得直接混入，恢复两套牌组须先完成独立认证和登记。
