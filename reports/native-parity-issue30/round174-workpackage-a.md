# R174 工作包 A 执行结果

**Gate R HOLD，A8 未通过。Gate C HOLD，SP5 FROZEN。** 16 个计划项全部尝试，14 局完赛，6 个完整对。两个失败前缀已修复并定向复测，不补局，不把修复后版本标为已完成冒烟。原始汇总的胜率、配对和 p 值无效。

## 范围和版本

基准 413ba91a29c7e266b7db6e645308db560682e1ed，分支 feat/r172-live-online-alphazero-search，main 3889830。[冻结制度](round174-gate-r-v1.md) · [证据索引](round174-workpackage-a-index.json)。原件位于 `D:\temp\ws-d11-native-9bfda18\r174\gate_r_a_413ba91`，下文路径均相对于该目录。证据文档提交不参与执行，不做自引用哈希。

- f4dc8039e61388f42ec8cb426dacf6284546c58f 执行唯一冒烟批次，原件在 smoke/。summary.json 是失败批次的原始输出，禁止用作统计证据。
- 4678c3da2f60413cd6b174e1981a426784e87e74 用于定向修复、回归、只读预检及失败复算，证据在 fix/。没有在此版本运行整局实验。
- 未修改模型、先验值、搜索预算、规则、牌表、历史记录与插件。正式 R174-A 未启动，R174-B 未授权，R175/R176 未启动。未训练、推送、合并或晋级。

## A1–A8

|项目|执行结果|入口或依据|
|---|---|---|
|A1|单组入口已实现。默认拒绝，正式执行拒绝，禁止复用目录|tools/r174_audit_livesearch_v4.py 的 main、run。正式拒绝使用 mock 测试|
|A2|单组复算及拒绝路径通过测试。实际批次拒收，原统计无效|tools/r174_gate_recount.py 的 expected、verify_search、validate、sign。历史 r174_recount.py 不变|
|A3|两席请求与候选推演均记录，原批次两次中止|CheckedSearch、traced_answer、play，trainer/sim/live_search.py 的 _rollout_candidate|
|A4|清单和两组只读计划可核验|tools/r174_gate_r.py 的 plan、inputs、protected，smoke/manifest.json、plan.json|
|A5|自然置换 76 组通过，1 组联合检查失败。受控场景补测里侧区域|search_step、tools/r174_observer_pairs.py 的 perturb|
|A6|发现同分遍历顺序问题，修复后定向通过，未重跑批次|live_search.py 的 select_action、tools/test_r174_gate_r.py 的 Branch|
|A7|两个执行版本分别跑完历史 212、引擎 111，新增 15 及 18。保护资产 85 项|history.log、engine.log、new.log 及 fix/ 对应日志，before.json 和 after.json|
|A8|未通过，16 条记录，14 个有效终局，6 对完整|smoke/games.jsonl、recount.err、fix/diagnose.json|

## 计划和环境

Python 3.11.9、PyTorch 2.15.0+cpu、四进程，OMP/MKL 各 1。固定 PYTHONUTF8=1、PYTHONDONTWRITEBYTECODE=1、PYTHONPATH=trainer\sim;tools、WS_GAME_ROOT=D:\CyberWS CH-0.7、WS_A2_CHECKPOINT=D:\temp\ws-d11-native-9bfda18\r113\guarded.pt。实际解释器、NumPy、320 个 Python 源文件、8 套牌、501 个静态定义文件、H_yn_all3 和 A2 的 SHA-256 见原始清单。两席使用同一候选权重，v4 K=6、max_cands=5，对照 raw。v3 K=4、max_cands=5，无 attack_mode，只读预检。

正式 raw 1741000000–1741000127、v3 1742000000–1742000127，均 64 个有序组合、128 个种子、每种子交换策略两局。两组、开发域和训练域六个交集均为空。核对 R171 AZS1–10 和 SMOKE1 共 11 个分片、201445 条、1280 个不同种子。预检还扫描 observer_sampling_v*/shards 下匹配分片，本机没有额外命中。开发种子避开已知 R171 调参和 R172 复用范围，保守排除 197000000–197999999。不保证未登记调参记录、其他训练源或其他电脑。preflight.json、raw.json、v3.json 及 fix/ 两份只读计划可复查。

## 唯一批次结果

物理 P1/P2 及先手在同一对内固定。表中胜负以 v4 为视角，括号内为逐局墙钟秒，保留一位。并发执行总墙钟 114.031 秒。

|种子|P1 / P2|先手|v4 坐 P1|v4 坐 P2|
|---|---|---|---|---|
|1749000000|tuizi / xingta|P1|胜 (28.5)|胜 (26.4)|
|1749000001|xingta / airen_v2|P2|负 (43.3)|胜 (21.4)|
|1749000002|airen_v2 / hyj|P1|胜 (19.3)|胜 (32.6)|
|1749000003|hyj / mxd|P2|胜 (17.4)|胜 (30.1)|
|1749000004|mxd / 8yfc|P1|中止 (0.8)|负 (24.2)|
|1749000005|8yfc / 8ytjll|P2|负 (18.1)|胜 (34.6)|
|1749000006|8ytjll / gay|P1|胜 (17.4)|胜 (34.6)|
|1749000007|gay / tuizi|P2|中止 (21.6)|胜 (25.7)|

### 来源和搜索诊断

全部记录含失败前缀，按请求计数，最后两个中止请求没有送回引擎。原始第 9 局最后一次已有分数，故原表记 searched，但其隔离检查失败。第 15 局最后一次在构建先验时中止。

|请求|model|forced|prior|searched|search_failure|
|---|---:|---:|---:|---:|---:|
|v4 实战|590|0|19|857|1|
|raw 实战|1265|3|0|0|0|
|v4 分支|107322|21|0|0|0|
|raw 分支|22409|0|0|0|0|

fallback、heuristic、teacher、unrepresented_teacher、未知来源、观测到的非法动作、候选未匹配、分支异常及安全限制均为 0。实际追踪 2735 项，分支回答 129752 项。877 个多选窗口中 857 次产生搜索结果（97.72%），19 次移动限制后合法保留先验，1 次未产生先验。含 19 个单候选在内共提出 2547 项，实际搜索 2528 个候选、15168 次推演，含 1680 次攻击者前缀。209 次计算选择改变先验（含第 9 局未送回动作），搜索计时累计 355.737 秒，含并发。中止、未知胜者各 2，已解释原因 2，未解释搜索失败 0。

StrictEffects 对程序语义的审计义务与教师调用分开记录。原始规则计数为 unverified program 9984、cost 425、menu 253、grants 91，另有 ALL/S127-016 continuous scope Assist 59 次。这些条目保存在各局 rules 字段，不证明全卡池规则认证，也没有据此调整策略。

### 信息与分支隔离

在实际入口每局各类首次完成搜索时，固定可见信息，重枚举动作，比较完整投影、模型输入、概率、反向遍历的逐候选逐种子分支回答、分数、选择及根状态快照（包含 RNG，排除共享静态库）。置换额外推演不计实战搜索量。下表只统计联合检查通过的组数和候选。

|窗口|实际搜索|置换通过|通过候选|
|---|---:|---:|---:|
|clock|96|16|52|
|main_action|331|15|49|
|climax_play|65|15|34|
|attack_choice|225|15|44|
|attack_mode|140|15|30|

76 组、209 个候选通过，另有 main_action 一组 3 个候选在完全同分时选择不同。通过组各扰动双方未知牌序和对手手牌 76 次，未知 Stock 3 次，保留 22 个已知牌库位置及 114 个已知 Stock 位置。自然样本没有里侧回忆和里侧指示物交换。受控 attack_mode 场景另测 1 组 2 候选，双方各交换 1 个里侧回忆、里侧指示物和未知 Stock，保留双方已知牌顶。既有 test_stage_usage_and_known_deck_projection 等覆盖嵌套授予、临时属性、次数、到期及隐藏区守恒。新增异常注入后重算同一候选和根快照一致。仅覆盖抽样窗口和受控场景。

### 失败复算与定向修复

1. 第 9 局第 4 请求。候选 1、6 的先验均为 0.22511065006256104，分数均为 0.0587592658897241。原 max 按分数字典插入顺序破同分，正序选 1、逆序选 6。修复为按原提案顺序破同分，保持正常路径语义。属于搜索顺序确定性缺陷，原始错误标签 illegal_frame 过宽。
2. 第 15 局第 167 请求。34 项概率的 FP32 和为 0.9999989867210388，双精度复算为 0.999998992838155。原校验误拒。trainer/sim/native_sync.py 的 _valid_mass 仅对带本地投影标记的 SimulationFrame FP32 输出允许双精度复核，边界为 1e-6 加一个 FP32 epsilon。普通原生帧仍用原阈值，未重归一化、改变候选或放宽非有限值检查。属于数值校验问题。
3. 旧汇总把无胜者按候选未胜纳入分母及配对。原始 16 局分母、4/3/1 配对和 p 值不得使用。严格复算在第 9 局拒收。诊断复算核对所有规格、请求、可用分支及来源，原始计数一致。14 个终局 11 胜 3 负，6 个完整对为双胜 4、平分 2、双负 0。四个统计字段撤销（含 wins，虽其数值相同），不得宣称独立复算零差异。修复后异常汇总不输出统计结论，--diagnose 固定非准入退出码 2。

prefix.py 与 prefix-before.log 保存原始复现。fix/target.log 对应 target.py，沿用原前缀，重建到失败请求即停止，分别完成 3×6 和 5×6 推演及其反序置换复核，两者均选 1。没有发送最后动作、续局或补局。新版本没有完整冒烟资格证明。

## 复核入口

仓库根目录，使用上述环境和 python -B -X utf8。以下只读命令以 $o 表示外部证据目录。历史实际运行命令在索引，切勿重新开局。

```powershell
python -B -X utf8 tools/r174_audit_livesearch_v4.py --group raw --dry-run
python -B -X utf8 tools/r174_audit_livesearch_v4.py --group v3 --dry-run
python -B -X utf8 tools/r174_gate_recount.py --group smoke --out "$o/smoke" --diagnose
```

阻断项为 A8 原始批次失格及对应统计不可采信，A5/A6 只完成局部修复复测。维持 HOLD。只安排一次冻结 Gate R 复核，复核后只针对失败准入项处理，任何新的完整批次都需要另行授权。B57、B59/E89、A106、A95、完整原生与标签认证按制度延期。
