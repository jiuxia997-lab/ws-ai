# R174 暂停记录（WIP，待 P0 审查）

按所有者指示暂停。分支 `feat/r172-live-online-alphazero-search`，起点 `af4e36c`。**门禁未完成，不晋级**。保留 R171c H_yn_all3 与 R172c 的历史冠军记录。R175、R176 未启动。

## 已有改动

- PlayerState 在初始化时冻结己方牌表集合。任务特征仅读取该集合，CH-0.7 接受显式牌表或使用可见区域。原实现遍历区域取集合，未发现使用牌序的证据。前排横置改读 CardInst.pos，原测试误写 position。
- Python 与 human_play 增加事件记库、公开区与舞台状态，修正正攻枚举、镜像战力、已知卡预留和移动过滤。搜索与评测实现仍在审查中。
- human_play 隔离插件编译成功，1 条 CS0169 警告。已部署的 r174b DLL 与服务修改仅在仓库外，未通过实机端到端认证。旧 DLL 备份在 human_play/release/r174/pre-r174.dll。勿视为已认证默认版本。

## 失败证据与边界

产物根目录为 `D:/temp/ws-d11-native-9bfda18/r174`。详见 [索引](round174-index.json)。

1. livesearch_v4_audit 的 14 局在静态牌表修复前中止，排除。
2. formal_static 使用 8 进程、八套牌、同种子固定牌组与先手并交换策略座位。双方共享修复后的重建逻辑，v3 对照为 K=4 关闭攻法搜索，未逐字节冻结历史代码。v4 K=6 对纯 H 完成 128 局，原始计数 88–40。对 v3 落盘 68 局后第 69 局发生 KeyError 1000。两组全部隔离，正式接纳 0 局，不报告晋级 Elo。
3. 种子 197440069，mxd 对 airen_v2。第 9 回合决策 80 的公开区和已知库存合计超出牌表同卡数量。旧重建补造未登记实例。发现置底效果改变库存顺序未通知记库器，已增加置底事件。原种子单局复验返回正常，见 replay69.log。之后又移除补造实例路径并加入帧不匹配检查，最终版本尚未复验。原失败日志与诊断均保留，未启动 formal_lifo。
4. 置底修复前运行 `python trainer/sim/test_engine.py --game-root "D:/CyberWS CH-0.7"` 通过 111 项，`python -m unittest test_arena test_arenanet_v2 test_native_arena test_r147_arenanet_v3 test_r163_quest_features test_r172_live_search` 通过 62 项，均零跳过。不得作为最终版本通过证据。
5. 收尾运行 `python tools/r174_verify.py`，85/85 匹配，r128/r138/r155 DLL 清单与开工一致。旧权重缺少可核验的当前版本效果签名，保留原文件。历史运行输入在 formal_static/inputs.json。

## 待处理

等待所有者的 P0 审查清单。需复核双方库存置底和未知区处理、重建守恒及隔离实机字段，核对最终回归后再决定是否重新评测。原入口 `python tools/r174_audit_livesearch_v4.py`，独立复算入口 `python tools/r174_recount.py`。本次停止时未运行新一轮评测。
